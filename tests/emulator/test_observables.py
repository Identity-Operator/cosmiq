"""The observables (plan §5, §3's T3 row): reduced from given probability vectors, against
brute force over the bitstrings, with the readout map and empty sites applied exactly."""

import functools
import itertools
from typing import Any

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad as fwad
from torch.autograd.gradcheck import gradcheck, gradgradcheck

from cosmiq._errors import FormatError
from cosmiq.emulator import (
    Observable,
    _observables,
    correlation,
    density,
    diagonal,
    probabilities,
    projector,
)
from cosmiq.emulator._observables import LARGE_BYTES, Readout, refuse_large

F64 = torch.float64
CPU = torch.device("cpu")


def random_probabilities(rows: int, atoms: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(rows, 2**atoms, generator=g, dtype=F64)
    return p / p.sum(1, keepdim=True)


def bits(atoms: int) -> np.ndarray[Any, Any]:
    """[D, N]: row b is basis state b, atom 0 the most significant bit."""
    return np.array(list(itertools.product([0, 1], repeat=atoms)), dtype=np.float64)


def read_map(p: np.ndarray[Any, Any], atoms: int, eps: float, eps2: float, filled: Any) -> Any:
    """The read distribution by brute force: P(read s) = Σ_t P(t)·Π_i M_i(s_i | t_i)."""
    table = bits(atoms)
    out = np.zeros_like(p)
    for s, read in enumerate(table):
        for t, true in enumerate(table):
            weight = 1.0
            for i in range(atoms):
                e, e2 = (eps, eps2) if filled[i] else (0.0, 0.0)
                if true[i] == 0:
                    weight *= e if read[i] == 1 else 1 - e
                else:
                    weight *= 1 - e2 if read[i] == 1 else e2
            out[s] += weight * p[t]
    return out


def evaluate(observable: Observable, readout: Readout, atoms: int) -> Any:
    return observable.bind(atoms, 1, CPU)(readout)


def test_densities_and_correlations_are_the_bitstring_sums() -> None:
    atoms = 3
    p = random_probabilities(2, atoms)
    readout = Readout(p, atoms)
    table = torch.tensor(bits(atoms))
    expected_density = p @ table
    expected_pairs = torch.einsum("rb,bi,bj->rij", p, table, table)
    value, weight = evaluate(density(), readout, atoms)
    assert weight is None
    torch.testing.assert_close(value, expected_density)
    pairs, weight = evaluate(correlation(), readout, atoms)
    assert weight is None
    torch.testing.assert_close(pairs, expected_pairs)
    torch.testing.assert_close(torch.diagonal(pairs, dim1=1, dim2=2), expected_density)
    assert not readout.maps
    assert readout.mapped is p


def test_atom_zero_is_the_most_significant_bit() -> None:
    p = torch.zeros(1, 4, dtype=F64)
    p[0, 2] = 1.0  # 0b10: atom 0 in r, atom 1 in g
    value, _ = evaluate(density(), Readout(p, 2), 2)
    assert value.tolist() == [[1.0, 0.0]]


@pytest.mark.parametrize("filled", [[1, 1, 1], [1, 0, 1]])
def test_the_readout_map_is_exact_on_every_observable(filled: list[int]) -> None:
    atoms, eps, eps2 = 3, 0.03, 0.11
    p = random_probabilities(1, atoms, seed=1)
    present = torch.tensor([filled], dtype=F64)
    readout = Readout(p, atoms, present, eps, eps2)
    assert readout.maps
    brute = read_map(p[0].numpy(), atoms, eps, eps2, filled)
    torch.testing.assert_close(readout.mapped[0], torch.tensor(brute))
    # Densities and correlations, from the closed forms (plan §3), equal the read
    # distribution's own marginals on the filled sites.
    table = bits(atoms)
    keep = [i for i in range(atoms) if filled[i]]
    n, weight = evaluate(density(), readout, atoms)
    assert weight is not None
    torch.testing.assert_close(weight, present)
    torch.testing.assert_close(n[0, keep], torch.tensor(brute @ table)[keep])
    assert float(n[0, 1]) == (0.0 if not filled[1] else pytest.approx(float(brute @ table[:, 1])))
    pairs, both = evaluate(correlation(), readout, atoms)
    assert both is not None
    torch.testing.assert_close(both[0], present[0, :, None] * present[0, None, :])
    expected = np.einsum("b,bi,bj->ij", brute, table, table)
    for i, j in itertools.product(keep, keep):
        assert float(pairs[0, i, j]) == pytest.approx(expected[i, j], abs=1e-14)


def test_the_correlation_cross_terms() -> None:
    # For i != j: ε² + ε(1 - ε - ε')(⟨nᵢ⟩ + ⟨nⱼ⟩) + (1 - ε - ε')²⟨nᵢnⱼ⟩ (audit m2).
    p = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=F64)  # |rr⟩
    eps, eps2 = 0.1, 0.2
    pairs = Readout(p, 2, None, eps, eps2).pairs
    keep = 1 - eps - eps2
    assert float(pairs[0, 0, 1]) == pytest.approx(eps**2 + eps * keep * 2 + keep**2)
    assert float(pairs[0, 0, 1]) == pytest.approx((1 - eps2) ** 2)  # both read r
    assert float(pairs[0, 0, 0]) == pytest.approx(1 - eps2)


def test_the_readout_map_keeps_gradients_in_its_errors() -> None:
    eps = torch.tensor(0.0, dtype=F64, requires_grad=True)
    p = torch.tensor([[1.0, 0.0]], dtype=F64)
    readout = Readout(p, 1, None, eps, 0.0)
    assert readout.maps  # a zero that requires grad still maps, so its gradient exists
    (grad,) = torch.autograd.grad(readout.density.sum(), [eps])
    assert float(grad) == pytest.approx(1.0)
    assert not Readout(p, 1, None, torch.tensor(0.0), 0.0).maps


def test_probabilities_projectors_and_diagonals_read_the_mapped_distribution() -> None:
    atoms = 2
    p = random_probabilities(1, atoms, seed=2)
    readout = Readout(p, atoms, None, 0.05, 0.1)
    mapped = readout.mapped
    value, weight = evaluate(probabilities(), readout, atoms)
    assert weight is None
    assert value is mapped
    assert float(value.sum()) == pytest.approx(1.0)
    both, _ = evaluate(projector(["01", "gr", [1, 1]]), readout, atoms)
    torch.testing.assert_close(both, mapped[:, 1] + mapped[:, 3])
    one, _ = evaluate(projector("11"), readout, atoms)
    torch.testing.assert_close(one, mapped[:, 3])
    weights = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=F64)
    for observable in (diagonal(weights), diagonal(weights.numpy()), diagonal(weights.tolist())):
        energy, _ = evaluate(observable, readout, atoms)
        torch.testing.assert_close(energy, mapped @ weights)
    count, _ = evaluate(diagonal(lambda b: b.sum(1).double(), name="count"), readout, atoms)
    torch.testing.assert_close(count, mapped @ torch.tensor([0.0, 1.0, 1.0, 2.0], dtype=F64))


def test_diagonal_weights_can_be_trained() -> None:
    weights = torch.tensor([1.0, 2.0], dtype=F64, requires_grad=True)
    p = torch.tensor([[0.25, 0.75]], dtype=F64)
    value, _ = evaluate(diagonal(weights), Readout(p, 1), 1)
    (grad,) = torch.autograd.grad(value.sum(), [weights])
    assert grad.tolist() == [0.25, 0.75]


def test_names_shapes_and_reprs() -> None:
    assert [o.name for o in (density(), correlation(), probabilities())] == [
        "density",
        "correlation",
        "probabilities",
    ]
    assert projector("0").name == "projector"
    assert diagonal([1.0], name="energy").name == "energy"
    assert density().shape(3) == (3,)
    assert correlation().shape(3) == (3, 3)
    assert probabilities().shape(3) == (8,)
    assert projector("000").shape(3) == ()
    assert diagonal([1.0] * 8).shape(3) == ()
    assert repr(density()) == "Density(name='density')"
    base = Observable("x")
    with pytest.raises(NotImplementedError):
        base.shape(1)
    with pytest.raises(NotImplementedError):
        base.bind(1, 1, CPU)
    with pytest.raises(FormatError, match="non-empty string"):
        Observable("")


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: projector([]), "at least one bitstring"),
        (lambda: projector("0x"), "written with 0/1 or g/r"),
        (lambda: projector([""]), "written with 0/1 or g/r"),
        (lambda: projector([[0, 2]]), "only 0 and 1"),
        (lambda: projector([[]]), "only 0 and 1"),
        (lambda: projector([3.5]), "a string or a sequence of 0/1"),  # type: ignore[list-item]
        (lambda: projector([["a"]]), "a string or a sequence of 0/1"),  # type: ignore[list-item]
        (lambda: diagonal(np.array([1j, 2])), "must be real"),
        (lambda: diagonal(torch.tensor([1j])), "must be real"),
        (lambda: diagonal(["a"]), "one vector of numbers"),
        (lambda: diagonal([[1.0], [1.0, 2.0]]), "one vector of numbers"),
        (lambda: projector(5), r"a bitstring or a list of them .*not int"),  # type: ignore[arg-type]
        (lambda: diagonal([[1.0]]), "one vector"),
        (lambda: diagonal([float("nan")]), "finite"),
        (lambda: probabilities(allow_large=1), "True or False"),  # type: ignore[arg-type]
    ],
)
def test_bad_observables_are_refused(make: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        make()


@pytest.mark.parametrize(
    ("observable", "message"),
    [
        (projector("010"), "has 3 bits for 2 atoms"),
        (diagonal([1.0, 2.0]), "need 4 entries"),
    ],
)
def test_observables_are_checked_against_the_register(observable: Observable, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        observable.bind(2, 1, CPU)


def test_a_diagonal_function_runs_once_when_prepared_and_is_checked_then() -> None:
    # 0.1.1 (plan M4): bind doesn't call the function; the emulator prepares it after its
    # memory check, and a direct evaluation prepares it first.
    calls: list[tuple[int, ...]] = []

    def count(bits: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(bits.shape))
        assert bits.dtype == torch.int64
        return bits.sum(1).double()

    evaluate = diagonal(count).bind(2, 1, CPU)
    assert calls == []
    p = random_probabilities(1, 2, seed=5)
    value, _ = evaluate(Readout(p, 2))
    evaluate(Readout(p, 2))
    _observables.prepare(evaluate)
    assert calls == [(4, 2)]
    assert torch.equal(value, p @ torch.tensor([0.0, 1.0, 1.0, 2.0], dtype=F64))
    wrong = diagonal(lambda b: torch.ones(3)).bind(2, 1, CPU)
    with pytest.raises(FormatError, match="need 4 entries"):
        _observables.prepare(wrong)


def test_a_diagonal_function_sees_0_1_0s_table() -> None:
    atoms = 5
    seen: list[torch.Tensor] = []

    def keep(bits: torch.Tensor) -> torch.Tensor:
        seen.append(bits.clone())
        return (bits * torch.arange(1, atoms + 1)).sum(1).double()

    _observables.prepare(diagonal(keep).bind(atoms, 1, CPU))
    index = torch.arange(2**atoms, dtype=torch.int64)
    shifts = torch.arange(atoms - 1, -1, -1, dtype=torch.int64)
    expected = (index[:, None] >> shifts) & 1  # 0.1.0's
    assert torch.equal(seen[0], expected)
    assert seen[0].stride() == expected.stride()


def test_probabilities_above_two_gib_are_refused() -> None:
    atoms = 28  # 2^28 float64 = 2 GiB per row
    assert 2**atoms * 8 == LARGE_BYTES
    refuse_large(1, atoms, False)
    with pytest.raises(MemoryError, match=r"take 4.0 GiB, above the 2 GiB limit; fix: pass"):
        refuse_large(2, atoms, False)
    refuse_large(2, atoms, True)
    with pytest.raises(MemoryError, match="allow_large=True"):
        probabilities().bind(29, 1, CPU)
    assert callable(probabilities(allow_large=True).bind(29, 1, CPU))


def test_reductions_in_blocks_give_the_same_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    atoms = 4
    p = random_probabilities(3, atoms, seed=3)
    whole = Readout(p, atoms)
    expected = (whole.raw_density, whole.raw_pairs)
    monkeypatch.setattr(_observables, "_BLOCK", 7)  # several blocks of a few states
    blocked = Readout(p, atoms)
    torch.testing.assert_close(blocked.raw_density, expected[0])
    torch.testing.assert_close(blocked.raw_pairs, expected[1])


# --- 0.1.1: the bit blocks made on the fly (plan v0.1.1 §2) ---------------------------------------


def _bit_blocks_010(n_atoms: int, device: torch.device, width: int) -> list[tuple[int, Any]]:
    """0.1.0's `_bit_blocks`, verbatim but for reading `_BLOCK` from the module (so a patched
    block size applies to both): every block built before the first is used."""
    size = 2**n_atoms
    block = max(1, min(size, _observables._BLOCK // max(1, width * n_atoms)))
    shifts = torch.arange(n_atoms - 1, -1, -1, dtype=torch.int64, device=device)
    out = []
    for start in range(0, size, block):
        index = torch.arange(start, min(size, start + block), dtype=torch.int64, device=device)
        out.append((start, ((index[:, None] >> shifts) & 1).to(torch.float64)))
    return out


class Readout010(Readout):
    """0.1.0's reductions, verbatim: the oracle the 0.1.1 blocks must equal bit for bit."""

    @functools.cached_property
    def raw_density(self) -> torch.Tensor:
        total = self.probabilities.new_zeros(self.probabilities.shape[0], self.n_atoms)
        for start, bits in _bit_blocks_010(self.n_atoms, self.probabilities.device, 1):
            total = total + self.probabilities[:, start : start + len(bits)] @ bits
        return total

    @functools.cached_property
    def raw_pairs(self) -> torch.Tensor:
        rows, n = self.probabilities.shape[0], self.n_atoms
        total = self.probabilities.new_zeros(rows, n, n)
        for start, bits in _bit_blocks_010(n, self.probabilities.device, rows * n):
            p = self.probabilities[:, start : start + len(bits)]
            total = total + (p[:, :, None] * bits).transpose(1, 2) @ bits
        return total


SPAM_CASES = ("off", "on", "grad")


def readings(
    kind: type[Readout],
    p: torch.Tensor,
    atoms: int,
    present: torch.Tensor | None,
    spam: str,
    device: torch.device = CPU,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Density and correlation as `kind` reads them (with the evaluate step's weights), and the
    leaves a gradient reaches (p, then ε and ε' when they require grad)."""
    leaves = [p]
    rates: tuple[Any, ...] = (0.0, 0.0)
    if spam == "on":
        rates = (0.03, 0.11)
    elif spam == "grad":
        rates = tuple(
            torch.tensor(v, dtype=F64, device=device, requires_grad=True) for v in (0.03, 0.11)
        )
        leaves += list(rates)
    reading = kind(p, atoms, present, *rates)
    rows = p.shape[0]
    values = [o.bind(atoms, rows, device)(reading)[0] for o in (density(), correlation())]
    return values, leaves


def compare(
    atoms: int, rows: int, masked: bool, spam: str, device: torch.device = CPU
) -> list[tuple[str, bool, float]]:
    """(what, bitwise equal, relative L2 difference) for the values and every gradient,
    0.1.1 against 0.1.0, on the same inputs."""
    g = torch.Generator().manual_seed(100 * atoms + rows)
    base = random_probabilities(rows, atoms, seed=atoms).to(device)
    present = None
    if masked:
        present = (torch.rand(rows, atoms, generator=g, dtype=F64) > 0.3).to(F64).to(device)
    weights = [
        torch.randn(rows, atoms, generator=g, dtype=F64).to(device),
        torch.randn(rows, atoms, atoms, generator=g, dtype=F64).to(device),
    ]
    results = []
    for kind in (Readout, Readout010):
        p = base.clone().requires_grad_(True)
        values, leaves = readings(kind, p, atoms, present, spam, device)
        loss = torch.stack([(v * w).sum() for v, w in zip(values, weights, strict=True)]).sum()
        grads = torch.autograd.grad(loss, leaves)
        constant = "on" if spam != "off" else "off"
        with torch.no_grad():
            plain, _ = readings(kind, base, atoms, present, constant, device)
        results.append([*values, *grads, *plain])
    out = []
    names = ["density", "correlation", "grad p", "grad eps", "grad eps'"][: len(results[0]) - 2]
    names += ["density (no grad)", "correlation (no grad)"]
    for name, new_value, old_value in zip(names, *results, strict=True):
        new, old = new_value.detach(), old_value.detach()
        diff = float((new - old).norm() / old.norm()) if old.norm() > 0 else float(new.norm())
        out.append((name, torch.equal(new, old), diff))
    return out


@pytest.mark.parametrize("keep", [True, False], ids=["blocks kept", "blocks remade"])
@pytest.mark.parametrize("block", [None, 256], ids=["0.1.0 blocks", "small blocks"])
@pytest.mark.parametrize("spam", SPAM_CASES)
@pytest.mark.parametrize("masked", [False, True], ids=["all filled", "empty sites"])
def test_the_blocks_equal_0_1_0_bit_for_bit(
    keep: bool, block: int | None, spam: str, masked: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plan v0.1.1 §2's rule: densities and correlations, values and gradients (p, and ε, ε'
    when they require grad), N = 1-12, batch 1 and 3, bitwise equal to 0.1.0's code. The small
    block size splits every size above 3 atoms into several blocks. Both backward paths: the
    forward's blocks kept (a table under KEEP_BITS_BYTES), and made again (above it)."""
    if block is not None:
        monkeypatch.setattr(_observables, "_BLOCK", block)
    if not keep:
        monkeypatch.setattr(_observables, "KEEP_BITS_BYTES", 0)
    for atoms in range(1, 13):
        for rows in (1, 3):
            for name, equal, diff in compare(atoms, rows, masked, spam):
                assert equal, (atoms, rows, name, diff)


def test_gradcheck_through_the_readout_with_errors_and_empty_sites() -> None:
    """Plan B1: the readout map's gradients with respect to p, ε and ε', with empty sites,
    through every observable, N = 3, first and second order."""
    atoms = 3
    present = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=F64)
    weights = torch.linspace(-1.0, 2.0, 2**atoms, dtype=F64)

    def f(p: torch.Tensor, eps: torch.Tensor, eps2: torch.Tensor) -> tuple[torch.Tensor, ...]:
        reading = Readout(p, atoms, present, eps, eps2)
        out = []
        for o in (density(), correlation(), probabilities(), diagonal(weights), projector("101")):
            out.append(o.bind(atoms, 2, CPU)(reading)[0])
        return tuple(out)

    inputs = (
        random_probabilities(2, atoms, seed=7).requires_grad_(True),
        torch.tensor(0.03, dtype=F64, requires_grad=True),
        torch.tensor(0.11, dtype=F64, requires_grad=True),
    )
    assert gradcheck(f, inputs)
    assert gradgradcheck(f, inputs)


@pytest.mark.parametrize("pairs", [False, True], ids=["density", "pairs"])
def test_kept_blocks_are_made_once_and_remade_ones_twice(
    pairs: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit §7: under KEEP_BITS_BYTES the backward pass reuses the forward's bit blocks, so
    each block is made once; above it, or when the readout may not keep them (a checkpointed
    chunk), each is made again in the backward pass. The gradients are the same bits."""
    atoms = 6
    made: list[int] = []
    bits_of = _observables._bits

    def spy(start: int, stop: int, shifts: torch.Tensor) -> torch.Tensor:
        made.append(start)
        return bits_of(start, stop, shifts)

    monkeypatch.setattr(_observables, "_bits", spy)
    monkeypatch.setattr(_observables, "_BLOCK", 64)  # several blocks
    assert _observables.kept_bits_bytes(20) == 8 * 20 * 2**20  # 160 MiB, kept
    assert _observables.kept_bits_bytes(21) == 0  # 336 MiB, above the cap: remade
    base = random_probabilities(2, atoms, seed=11)
    grads = []
    for keep_bits, cap in ((True, None), (False, None), (True, 0)):
        if cap is not None:
            monkeypatch.setattr(_observables, "KEEP_BITS_BYTES", cap)
        made.clear()
        p = base.clone().requires_grad_(True)
        reading = Readout(p, atoms, keep_bits=keep_bits)
        value = reading.raw_pairs if pairs else reading.raw_density
        forward = len(made)
        assert forward > 1
        (grad,) = torch.autograd.grad(value.sum(), p)
        kept = keep_bits and cap is None
        assert len(made) == (forward if kept else 2 * forward), (keep_bits, cap)
        grads.append(grad)
    assert all(torch.equal(grads[0], g) for g in grads[1:])


def test_the_readout_refuses_a_strided_distribution() -> None:
    """Audit m1: each block is a slice of |ψ|², and 0.1.0's numbers came from a contiguous
    one; a copy could change the kernels, so a strided one is an internal error."""
    p = random_probabilities(4, 3, seed=2)[::2]
    assert not p.is_contiguous()
    with pytest.raises(RuntimeError, match="internal: the readout's probabilities"):
        Readout(p, 3).raw_density  # noqa: B018 (the property raises)


@pytest.mark.parametrize("pairs", [False, True], ids=["density", "pairs"])
# torch's own forward-mode machinery warns on some versions (2.14: "torch.jit.script is
# deprecated", from inside torch), which isn't what this test is about.
@pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:FutureWarning")
def test_forward_mode_is_refused_through_the_bit_blocks(pairs: bool) -> None:
    """Audit m2, as the docs say: forward-mode differentiation through density() and
    correlation() raises (their Functions have no jvp), rather than giving a wrong tangent."""
    p = random_probabilities(1, 3, seed=1)
    with fwad.dual_level():
        dual = fwad.make_dual(p, torch.ones_like(p))  # type: ignore[no-untyped-call,unused-ignore]
        reading = Readout(dual, 3)
        with pytest.raises((NotImplementedError, RuntimeError), match="jvp"):
            reading.raw_pairs if pairs else reading.raw_density  # noqa: B018 (the property raises)


def test_the_bit_blocks_are_made_one_at_a_time() -> None:
    blocks = _observables._bit_blocks(4, CPU, 1)
    start, first = next(blocks)
    assert start == 0
    assert first.shape == (16, 4)
    assert torch.equal(first, torch.tensor(bits(4)))
    assert _observables.block_bytes(4, 1) == 2 * 8 * 64 + 8 * 16
    assert _observables.block_bytes(27, 1) == 2 * 8 * _observables._BLOCK + 8 * _observables._BLOCK
