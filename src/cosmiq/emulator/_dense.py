"""`dense` (WP1, agent A; plan §2): the exact product of per-cell matrix exponentials.

ψ(T) = U_{n_t}···U_1·ψ₀ with U_k = exp(-i·dt·H_k), H_k = Σᵢ hᵢ + diag(V) built as a full
D x D matrix in complex128. It's the reference every other method converges to, and it's
differentiable by plain autograd. Refused above `MAX_ATOMS` atoms.
"""

import torch

from cosmiq._errors import FormatError
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_h

MAX_ATOMS = 12


def initial_state(problem: Problem, dtype: torch.dtype) -> torch.Tensor:
    """ψ₀ as [B, D] in `dtype`: the problem's own, or |g…g⟩."""
    if problem.initial is not None:
        return problem.initial.to(dtype)
    psi = torch.zeros(
        problem.batch_size, 1 << problem.n_atoms, dtype=dtype, device=problem.omega.device
    )
    psi[:, 0] = 1.0
    return psi


def hamiltonians(h: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """H = Σᵢ hᵢ + diag(V), [B, D, D], from one cell's h [B, N, 2, 2] and V [P, D]."""
    batch, atoms = h.shape[0], h.shape[1]
    size = 1 << atoms
    out = torch.zeros(batch, size, size, dtype=torch.complex128, device=h.device)
    torch.diagonal(out, dim1=1, dim2=2).add_(v)
    for i in range(atoms):
        above, below = 1 << i, 1 << (atoms - 1 - i)
        blocks = out.view(batch, above, 2, below, above, 2, below)
        # δ(a, a')·hᵢ[j, k]·δ(m, m'): the diagonal over a and over m, as a view.
        diag = torch.diagonal(torch.diagonal(blocks, dim1=1, dim2=4), dim1=2, dim2=4)
        diag.add_(h[:, i, :, :, None, None])
    return out


def check_size(atoms: int) -> None:
    """FormatError above MAX_ATOMS."""
    if atoms > MAX_ATOMS:
        raise FormatError(
            f"dense builds {2**atoms} x {2**atoms} matrices; it's refused above {MAX_ATOMS}"
            f" atoms (this problem has {atoms}); use 'split'"
        )


def evolve_dense(problem: Problem) -> torch.Tensor:
    """ψ(T), [B, D] complex128. Without grad, runs of identical cells share one exponential
    (raised to their count by repeated squaring)."""
    check_size(problem.n_atoms)
    v = interaction_diagonal(problem.positions, problem.c6)
    h = single_atom_h(problem.omega, problem.phase, problem.detuning)
    psi = initial_state(problem, torch.complex128)
    tracked = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (problem.omega, problem.phase, problem.detuning, problem.initial)
    )
    k = 0
    while k < problem.n_cells:
        run = 1
        if not tracked:
            while k + run < problem.n_cells and _same_cell(problem, k, k + run):
                run += 1
        u = torch.linalg.matrix_exp(-1j * problem.dt * hamiltonians(h[:, k], v))
        if run > 1:
            u = torch.linalg.matrix_power(u, run)
        psi = (u @ psi[..., None])[..., 0]
        k += run
    return psi


def _same_cell(problem: Problem, a: int, b: int) -> bool:
    return bool(
        torch.equal(problem.omega[:, a], problem.omega[:, b])
        and torch.equal(problem.phase[:, a], problem.phase[:, b])
        and torch.equal(problem.detuning[:, a], problem.detuning[:, b])
    )
