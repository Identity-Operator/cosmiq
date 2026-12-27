"""`krylov` (WP3, agent A; plan §3, D36): exp(-i·H·dt)·ψ per cell by Lanczos. Forward-only.

Each cell's H is diag(V - Σᵢ Δᵢsᵢ) plus the drive's flips, applied atom by atom. Lanczos runs
for every row at once, with a mask per row: a row stops at the first dimension whose a
posteriori estimate β₀·β_m·|[exp(-i·h·T_m)·e₁]_m| (Saad 1992) is within the cell's share of
`tol`, and keeps its own coefficients. A cell no dimension up to `M_MAX` resolves is split in
halves until it is. The tridiagonal T and every inner product and norm are float64.

On the CPU in complex128 the whole run is one call to the engine (`_rust_krylov`), the same
algorithm with the same stopping rule, estimate and refusals; this torch path is the fallback
(complex64, CUDA, and `backend="torch-kron"` or `"torch-ref"`). Its tridiagonal exponential
is the engine's too (`_exp_tridiagonal`), so both paths read the estimate's small entry to
nearly full relative precision.
"""

import torch

from cosmiq import _rs
from cosmiq._errors import refuse
from cosmiq.emulator import _rust_krylov
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._dense import initial_state
from cosmiq.emulator._hamiltonian import bit_sum
from cosmiq.emulator._memory import KRYLOV_M_MAX
from cosmiq.emulator._precision import (
    KRYLOV_ROUNDING,
    real_dtype,
    renormalize,
    rounding_error,
    row_dots,
    row_norms,
)

M_MAX = KRYLOV_M_MAX
MAX_PIECES = 1 << 16


def evolve_krylov(
    problem: Problem,
    v: torch.Tensor,
    dtype: torch.dtype,
    tol: float,
    *,
    native: bool = False,
    pieces: list[int] | None = None,
) -> tuple[torch.Tensor, float]:
    """ψ(T) [B, D] and its error estimate: the cells' Lanczos estimates summed, plus the
    rounding over every exponential. Runs without autograd. `native`: the whole run in the
    engine (`_rust_krylov`; complex128 on the CPU), the same algorithm. `pieces`: each cell's
    pieces are appended to it."""
    batch, cells, atoms = problem.batch_size, problem.n_cells, problem.n_atoms
    psi = initial_state(problem, dtype).detach().clone()
    if native:
        psi, total, exponentials = _rust_krylov.evolve(
            problem, psi, v, tol, M_MAX, MAX_PIECES, pieces
        )
        return psi, total + rounding_error(atoms, exponentials, dtype, KRYLOV_ROUNDING)
    norms = row_norms(psi)
    diag = torch.empty(batch, 1 << atoms, dtype=real_dtype(dtype), device=psi.device)
    share = tol / cells
    count, total, exponentials = 1, 0.0, 0
    for k in range(cells):
        bit_sum(-problem.detuning[:, k].detach().to(diag.dtype), diag).add_(v)
        omega = problem.omega[:, k].detach()
        flip = torch.polar(omega / 2, problem.phase[:, k, None].detach().expand_as(omega))
        hamiltonian = _Hamiltonian(diag, flip.to(dtype))
        while True:
            out, error, used = psi, 0.0, 0
            for _ in range(count):
                result = lanczos(hamiltonian, out, problem.dt / count, share / count)
                if result is None:
                    break
                out, piece_error, piece_used = result
                error, used = error + piece_error, max(used, piece_used)
            else:
                break
            if count >= MAX_PIECES:
                refuse("ENG_CONVERGE", cell=k, pieces=MAX_PIECES)
            count *= 2
        psi, total, exponentials = out, total + error, exponentials + count
        if pieces is not None:
            pieces.append(count)
        if count > 1 and 3 * used <= M_MAX:
            count //= 2
    if dtype == torch.complex64:
        renormalize(psi, norms)  # the unitary steps keep the norm: drop the rounding's drift
    return psi, total + rounding_error(atoms, exponentials, dtype, KRYLOV_ROUNDING)


class _Hamiltonian:
    """H·w for one cell: the diagonal, plus Ωᵢe^{±iφ}/2 between g and r of each atom."""

    def __init__(self, diag: torch.Tensor, flip: torch.Tensor) -> None:
        self.diag, self.flip, self.flip_conj = diag, flip, flip.conj().resolve_conj()

    def __call__(self, w: torch.Tensor) -> torch.Tensor:
        out = self.diag * w
        atoms = self.flip.shape[1]
        for i in range(atoms):
            shape = (w.shape[0], 1 << i, 2, 1 << (atoms - 1 - i))
            src, dst = w.view(shape), out.view(shape)
            dst[:, :, 0].addcmul_(self.flip_conj[:, i, None, None], src[:, :, 1])
            dst[:, :, 1].addcmul_(self.flip[:, i, None, None], src[:, :, 0])
        return out


def lanczos(
    apply: _Hamiltonian, psi: torch.Tensor, h: float, tol: float
) -> tuple[torch.Tensor, float, int] | None:
    """exp(-i·H·h)·ψ for every row, the largest row's estimate and the dimension used, or
    None when some row needs more than M_MAX."""
    batch, device = psi.shape[0], psi.device
    beta0 = row_norms(psi)
    basis = [psi / torch.where(beta0 > 0, beta0, 1.0).to(psi.dtype)[:, None]]
    alphas: list[torch.Tensor] = []
    betas: list[torch.Tensor] = []
    active = torch.ones(batch, dtype=torch.bool, device=device)
    coeffs = torch.zeros(batch, M_MAX, dtype=torch.complex128, device=device)
    errors = torch.zeros(batch, dtype=torch.float64, device=device)
    for j in range(M_MAX):
        w = apply(basis[j])
        if j > 0:
            w -= betas[-1].to(w.dtype)[:, None] * basis[j - 1]
        alpha = row_dots(basis[j], w).real
        w -= alpha.to(w.dtype)[:, None] * basis[j]
        beta = row_norms(w)
        alphas.append(alpha)
        betas.append(beta)
        y = _exp_tridiagonal(alphas, betas[:-1], h)
        estimate = beta0 * beta * y[:, -1].abs()
        done = active & (estimate <= tol)
        coeffs[done, : j + 1] = y[done]
        errors[done] = estimate[done]
        active &= ~done
        if not bool(active.any()):
            break
        scale = torch.where(active, beta, 1.0).reciprocal() * active
        basis.append(w * scale.to(w.dtype)[:, None])
    else:
        return None
    out = torch.zeros_like(psi)
    weights = coeffs * beta0[:, None]
    for j, vector in enumerate(basis):
        out += weights[:, j, None].to(psi.dtype) * vector
    return out, float(errors.max()), len(basis)


def _exp_tridiagonal(
    alphas: list[torch.Tensor], betas: list[torch.Tensor], h: float
) -> torch.Tensor:
    """exp(-i·h·T)·e₁ for every row's tridiagonal T (float64), [B, m] complex128, on T's device.

    Each row's on the engine (`_rs.kry_tri_exp`, kry.rs `tri_exp`, `_rust_krylov`'s own), on
    the CPU for CUDA rows too (T is at most M_MAX by M_MAX): every entry to a few eps relative
    to its own size where they decay along the band, so the estimate, which reads the last
    one (about tol at a stop), carries no rounding noise. An eigendecomposition gives the
    entries to about eps in absolute terms only, a relative noise of 1e-4 and more there."""
    a = torch.stack(alphas, -1).cpu().tolist()
    b = torch.stack(betas, -1).cpu().tolist() if betas else [[] for _ in a]
    parts = torch.tensor(
        [_rs.kry_tri_exp(x, y, h) for x, y in zip(a, b, strict=True)], dtype=torch.float64
    )
    return torch.complex(parts[:, 0], parts[:, 1]).to(alphas[0].device)
