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
