"""`torch-kron`: the cyclic-layout GEMMs against the per-atom reference."""

import pytest
import torch

from cosmiq.emulator import _kron
from cosmiq.emulator._kron import Cyclic, atom_traces, groups, kron_factors
from cosmiq.emulator._split import inverse_pair, ref_rotate

C64, C128 = torch.complex64, torch.complex128


def unitaries(batch: int, atoms: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(batch, atoms, 2, 2, dtype=C128, generator=g)
    q: torch.Tensor = torch.linalg.qr(z)[0]
    return q


def states(rows: int, atoms: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, 1 << atoms, dtype=C128, generator=g)


@pytest.mark.parametrize("atoms", range(1, 17))
def test_groups_are_balanced_runs_of_at_most_five(atoms: int) -> None:
    plan = groups(atoms)
    sizes = [k for _, k in plan]
    assert sum(sizes) == atoms
    assert max(sizes) <= 5
    assert max(sizes) - min(sizes) <= 1
    assert [s for s, _ in plan] == [sum(sizes[:g]) for g in range(len(plan))]


def test_factors_are_kronecker_products_with_the_first_atom_on_top() -> None:
    u = unitaries(2, 7, seed=1)
    plan = groups(7)
    for (start, k), m in zip(plan, kron_factors(u, plan), strict=True):
        for b in range(2):
            expected = u[b, start]
            for t in range(1, k):
                expected = torch.kron(expected, u[b, start + t])
            assert torch.allclose(m[b], expected)


@pytest.mark.parametrize("atoms", [1, 3, 5, 6, 9, 11, 12])
def test_the_cyclic_gemms_match_one_einsum_per_atom(atoms: int) -> None:
    u = unitaries(3, atoms, seed=atoms)
    x = states(3, atoms, seed=atoms)
    plan = groups(atoms)
    cyclic = Cyclic(x.clone(), plan)
    for _ in range(2):  # twice: an odd number of groups ends in the other buffer
        cyclic.apply(kron_factors(u, plan))
    assert torch.allclose(cyclic.state, ref_rotate(ref_rotate(x, u), u), atol=1e-12)


def pair_inverses(u: torch.Tensor, plan: list[tuple[int, int]]) -> list[torch.Tensor]:
    """[2B, K, K]: the inverse layer's factors for ψ̄ (rows first) and λ, as the sweep has."""
    return [m.reshape(-1, m.shape[-1], m.shape[-1]) for m in kron_factors(inverse_pair(u), plan)]


@pytest.mark.parametrize("atoms", [2, 7, 11])
@pytest.mark.parametrize("dtype", [C128, C64])
def test_the_inverse_and_its_reductions(
    monkeypatch: pytest.MonkeyPatch, atoms: int, dtype: torch.dtype
) -> None:
    monkeypatch.setattr(_kron, "REDUCE_ROWS", 4)  # several float32 runs in complex64
    batch = 2
    u = unitaries(batch, atoms, seed=10 + atoms)
    plan = groups(atoms)
    psi, lam = states(batch, atoms, 1), states(batch, atoms, 2)
    pair = torch.stack([psi.conj(), lam], 0).to(dtype)
    acc = [torch.zeros(batch, 1 << k, 1 << k, dtype=C128) for _, k in plan]
    cyclic = Cyclic(pair.clone(), plan)
    cyclic.apply([m.to(dtype) for m in pair_inverses(u, plan)], acc)
    tol = 1e-12 if dtype == C128 else 1e-5
    back_psi, back_lam = ref_rotate(psi, u.mH), ref_rotate(lam, u.mH)
    assert torch.allclose(cyclic.state[0].to(C128), back_psi.conj(), atol=tol)
    assert torch.allclose(cyclic.state[1].to(C128), back_lam, atol=tol)
    # Gᵢ = Tr_{≠i}(λ·ψ^H) at the layer's output, atom by atom.
    traces = atom_traces(acc, plan)
    for i in range(atoms):
        shape = (batch, 1 << i, 2, 1 << (atoms - 1 - i))
        expected = torch.einsum("bajm,bakm->bjk", lam.reshape(shape), psi.reshape(shape).conj())
        assert torch.allclose(traces[:, i], expected, atol=100 * tol)


def test_no_reductions_without_an_accumulator() -> None:
    u = unitaries(1, 3, seed=3)
    plan = groups(3)
    pair = torch.stack([states(1, 3, 4), states(1, 3, 5)], 0)
    cyclic = Cyclic(pair.clone(), plan)
    cyclic.apply(pair_inverses(u, plan))
    assert torch.allclose(cyclic.state[1], ref_rotate(pair[1], u.mH))


# --- 0.2.0 C1-c and C1-d: the batched build and the flat layer loop, bitwise -------------------


def operands(shape: tuple[int, ...], atoms: int, seed: int) -> torch.Tensor:
    """Random complex128 [*shape, N, 2, 2], not unitary: every bit of the products shows."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, atoms, 2, 2, dtype=C128, generator=g)


@pytest.mark.parametrize("atoms", [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 16])
@pytest.mark.parametrize("dtype", [C128, C64])
def test_the_batched_build_is_kron_factors_bitwise(atoms: int, dtype: torch.dtype) -> None:
    plan = groups(atoms)
    for shape, order in (
        ((2, 5), None),  # [B, c]: a block of forward operands
        ((1, 3), None),
        ((3, 2, 4), None),  # [W, B, c]: every rotation weight at once
        ((2, 2, 5), (2, 0, 1)),  # [2, B, c] laid out [c, 2, B]: the inverse pair
    ):
        u = operands(shape, atoms, seed=100 * atoms + len(shape))
        lead = len(shape)
        layout = tuple(range(lead)) if order is None else order
        got = _kron.kron_blocks(u, plan, dtype, order)
        want = kron_factors(u, plan)
        assert len(got) == len(want) == len(plan)
        for m, (_, k), reference in zip(got, plan, want, strict=True):
            expected = reference.to(dtype).permute(*layout, lead, lead + 1)
            assert m.dtype == dtype
            assert m.shape == expected.shape == (*(shape[d] for d in layout), 1 << k, 1 << k)
            assert m.is_contiguous()
            assert torch.equal(m, expected)


def test_the_plan_is_made_once_and_each_call_gets_its_own_list() -> None:
    first, second = groups(12), groups(12)
    assert first == second == [(0, 4), (4, 4), (8, 4)]
    assert first is not second
    first.append((12, 1))
    assert groups(12) == second
    assert _kron._groups(12, _kron.GROUP) is _kron._groups(12, _kron.GROUP)


def phases(rows: int, atoms: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.polar(
        torch.ones(rows, 1 << atoms, dtype=torch.float64),
        torch.rand(rows, 1 << atoms, dtype=torch.float64, generator=g),
    )


@pytest.mark.parametrize("atoms", [2, 4, 7, 10, 11, 14])  # one, two and three groups
@pytest.mark.parametrize("dtype", [C128, C64])
@pytest.mark.parametrize("pre", [False, True])
def test_the_layers_are_apply_and_the_phase_in_turn_bitwise(
    atoms: int, dtype: torch.dtype, pre: bool
) -> None:
    plan = groups(atoms)
    batch, count = 2, 5
    u = operands((batch, count), atoms, seed=atoms)
    mats = [[m[:, c].to(dtype) for m in kron_factors(u, plan)] for c in range(count)]
    posts = [phases(1, atoms, seed=10 + c).to(dtype) for c in range(count)]
    first = phases(1, atoms, seed=99).to(dtype) if pre else None
    x = states(batch, atoms, seed=atoms + 1).to(dtype)
    by_step = Cyclic(x.clone(), plan)
    for c in range(count):
        if c == 0 and first is not None:
            by_step.state.mul_(first)
        by_step.apply(mats[c])
        by_step.state.mul_(posts[c])
    flat = Cyclic(x.clone(), plan)
    flat.layers(zip(mats, posts, strict=True), first)
    assert flat.current == by_step.current
    assert torch.equal(flat.state, by_step.state)
    again = Cyclic(x.clone(), plan)  # in two calls, the second from the other buffer
    again.layers(zip(mats[:3], posts[:3], strict=True), first)
    again.layers(zip(mats[3:], posts[3:], strict=True))
    assert torch.equal(again.state, by_step.state)
    alone = Cyclic(x.clone(), plan)  # no layers: the phase alone
    alone.layers([], first)
    assert torch.equal(alone.state, x * first if first is not None else x)
