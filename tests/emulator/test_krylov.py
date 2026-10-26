"""`krylov`: batched Lanczos against dense, its per-row masks and its cell splitting."""

import pytest
import torch

from cosmiq.emulator import _krylov
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._dense import evolve_dense
from cosmiq.emulator._hamiltonian import interaction_diagonal
from cosmiq.emulator._krylov import evolve_krylov
from cosmiq.emulator._precision import KRYLOV_ROUNDING, renormalize, rounding_error

F64, C64, C128 = torch.float64, torch.complex64, torch.complex128
C6 = 5420158.53


def chain(
    atoms: int,
    cells: int,
    batch: int,
    *,
    seed: int,
    per_row: bool = False,
    spacing: float = 6.0,
    initial: torch.Tensor | None = None,
) -> Problem:
    g = torch.Generator().manual_seed(seed)
    grid = torch.stack([spacing * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    rows = batch if per_row else 1
    return Problem(
        dt=0.004,
        omega=10.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64),
        phase=torch.rand(batch, cells, generator=g, dtype=F64),
        detuning=20.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 10.0,
        positions=grid.expand(rows, atoms, 2)
        + 0.1 * torch.randn(rows, atoms, 2, generator=g, dtype=F64),
        c6=C6,
        initial=initial,
    )


def krylov(p: Problem, dtype: torch.dtype = C128, tol: float = 1e-10) -> tuple[torch.Tensor, float]:
    return evolve_krylov(p, interaction_diagonal(p.positions, p.c6), dtype, tol)


@pytest.mark.parametrize("per_row", [False, True])
def test_krylov_matches_dense(per_row: bool) -> None:
    p = chain(5, 12, 3, seed=1, per_row=per_row)
    state, error = krylov(p)
    assert torch.allclose(state, evolve_dense(p), atol=1e-10)
    assert 0.0 <= error <= 1e-10


def test_complex64_keeps_float64_coefficients() -> None:
    p = chain(4, 10, 2, seed=2)
    state, _ = krylov(p, C64, 1e-4)
    assert state.dtype == C64
    assert torch.allclose(state.to(C128), evolve_dense(p), atol=1e-5)


def test_a_hard_cell_is_split_and_the_split_relaxes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_krylov, "M_MAX", 12)
    p = chain(4, 6, 2, seed=3, spacing=20.0)
    with torch.no_grad():
        p.omega[:, 0] *= 100.0  # up to 1000 rad/µs: about 8 rad in the first cell
        p.omega[:, 1:] = 0.0  # then only the (weak) interaction: a few vectors suffice
        p.detuning[:, 1:] = 0.0
    state, _ = krylov(p, tol=1e-9)
    assert torch.allclose(state, evolve_dense(p), atol=1e-8)


def test_a_cell_that_cannot_be_resolved_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_krylov, "M_MAX", 2)
    monkeypatch.setattr(_krylov, "MAX_PIECES", 2)
    with pytest.raises(RuntimeError, match="couldn't resolve cell 0"):
        krylov(chain(4, 2, 1, seed=4, spacing=4.0))


def test_rows_stop_on_their_own_and_a_zero_row_stays_zero() -> None:
    # Row 0 is an eigenstate (no drive, a basis state): it stops at the first vector.
    initial = torch.zeros(3, 8, dtype=C128)
    initial[0, 5] = 1.0
    initial[2] = torch.full((8,), 8**-0.5, dtype=C128)
    p = chain(3, 4, 3, seed=5, initial=initial)
    with torch.no_grad():
        p.omega[0] = 0.0
    state, _ = krylov(p)
    assert torch.allclose(state, evolve_dense(p), atol=1e-10)
    assert torch.equal(state[1], torch.zeros(8, dtype=C128))


def test_lanczos_gives_up_past_m_max(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_krylov, "M_MAX", 2)
    p = chain(3, 1, 1, seed=6)
    v = interaction_diagonal(p.positions, p.c6)
    diag = v.clone()
    flip = torch.polar(p.omega[:, 0] / 2, p.phase[:, 0, None].expand(1, 3)).to(C128)
    psi = torch.zeros(1, 8, dtype=C128)
    psi[0, 0] = 1.0
    assert _krylov.lanczos(_krylov._Hamiltonian(diag, flip), psi, 0.004, 1e-14) is None


def test_the_estimate_carries_the_rounding_over_every_exponential() -> None:
    # No drive and a basis state: every cell's Lanczos stops at once with no truncation, so
    # the estimate is the rounding term alone.
    initial = torch.zeros(1, 8, dtype=C128)
    initial[0, 3] = 1.0
    p = chain(3, 50, 1, seed=7, initial=initial)
    with torch.no_grad():
        p.omega.zero_()
    for dtype in (C64, C128):
        _, error = krylov(p, dtype, 1e-4)
        assert error == pytest.approx(rounding_error(3, 50, dtype, KRYLOV_ROUNDING), rel=1e-3)


def test_complex64_ends_at_the_start_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    initial = torch.randn(2, 16, dtype=C128, generator=torch.Generator().manual_seed(9))
    initial = initial * torch.tensor([[1.0], [0.5]], dtype=F64) / initial.norm(dim=-1, keepdim=True)
    p = chain(4, 40, 2, seed=10, initial=initial)
    calls: list[int] = []
    real = renormalize

    def spy(x: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        calls.append(x.shape[0])
        return real(x, norms)

    monkeypatch.setattr(_krylov, "renormalize", spy)
    state, _ = krylov(p, C64, 1e-5)
    assert calls == [2]  # once, at the end
    norms = torch.linalg.vector_norm(state.to(C128), dim=-1)
    assert torch.allclose(norms, torch.tensor([1.0, 0.5], dtype=F64), rtol=1e-7)
    krylov(p, C128)
    assert calls == [2]  # complex128 isn't rescaled
