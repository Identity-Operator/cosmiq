"""The observables (plan §5, §3's T3 row): reduced from given probability vectors, against
brute force over the bitstrings, with the readout map and empty sites applied exactly."""

import itertools
from typing import Any

import numpy as np
import pytest
import torch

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
        (diagonal(lambda b: torch.ones(3)), "need 4 entries"),
    ],
)
def test_observables_are_checked_against_the_register(observable: Observable, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        observable.bind(2, 1, CPU)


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
