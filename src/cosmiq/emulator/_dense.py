"""`dense` (WP1, agent A; plan §2): the exact product of per-cell matrix exponentials.

ψ(T) = U_{n_t}···U_1·ψ₀ with U_k = exp(-i·dt·H_k), H_k = Σᵢ hᵢ + diag(V) built as a full
D x D matrix in complex128. It's the reference every other method converges to, and it's
differentiable by plain autograd. Refused above `MAX_ATOMS` atoms.

0.2.0 (B2): the cells' exponentials are built in chunks, one batched `matrix_exp` each
(`DENSE_CHUNK_BYTES`), then applied cell by cell; `method="auto"` runs it on the CPU up to
`_engine.N_DENSE` atoms.

0.3.0: on the CPU up to `_rust_dense.MAX_ATOMS` atoms the engine runs the whole cell loop, with
its own eigensolver (`_rust_dense`); this module's torch path does the rest, and second-order
gradients.
"""

import torch

from cosmiq._errors import refuse
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_h

MAX_ATOMS = 12
DENSE_CHUNK_BYTES = 64 << 20
"""Bytes of cell exponentials built at once (one chunked matrix_exp, then a matvec per cell).
With a gradient, a quarter as many cells a chunk: the backward takes the exponential of each
cell's 2D x 2D block [[Aᴴ, G], [0, Aᴴ]], four times the bytes (`chunk_cells`)."""
GRAD_BLOCK = 4
"""matrix_exp's backward exponentiates blocks of four times its input's bytes."""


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
        refuse("DENSE_SIZE", size=2**atoms, limit=MAX_ATOMS, atoms=atoms)


def chunk_cells(atoms: int, batch: int, tracked: bool) -> int:
    """Cells whose exponentials one `matrix_exp` builds: as many as fit DENSE_CHUNK_BYTES (a
    quarter of it with a gradient), at least one."""
    matrices = (16 << (2 * atoms)) * batch * (GRAD_BLOCK if tracked else 1)
    return max(1, DENSE_CHUNK_BYTES // matrices)


def evolve_dense(problem: Problem, *, native: bool = False) -> torch.Tensor:
    """ψ(T), [B, D] complex128. `native` (`_rust_dense.chosen`): the engine's path; else
    torch's: the cells' exponentials from one batched
    matrix_exp per chunk of `chunk_cells` cells, then ψ ← U_k·ψ cell by cell. Without grad,
    runs of identical cells share one exponential (raised to their count by repeated
    squaring)."""
    check_size(problem.n_atoms)
    from cosmiq.emulator import _rust_dense

    if native:
        return _rust_dense.evolve(problem)
    return torch_evolve(problem)


def torch_evolve(problem: Problem) -> torch.Tensor:
    """`evolve_dense` in torch: batched matrix_exp, plain autograd (any order)."""
    atoms, batch = problem.n_atoms, problem.batch_size
    size = 1 << atoms
    v = interaction_diagonal(problem.positions, problem.c6)
    h = single_atom_h(problem.omega, problem.phase, problem.detuning)  # [B, n_t, N, 2, 2]
    psi = initial_state(problem, torch.complex128)
    tracked = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (problem.omega, problem.phase, problem.detuning, problem.initial)
    )
    firsts, counts = _runs(problem, tracked)
    step = chunk_cells(atoms, batch, tracked)
    for start in range(0, len(firsts), step):
        cells = firsts[start : start + step]
        picked = h[:, cells[0] : cells[-1] + 1] if tracked else h[:, cells]
        rows = batch * len(cells)
        # Row b·c + k of the chunk is row b's k-th cell: V repeats per cell when it's per row.
        vv = v if v.shape[0] == 1 else v.repeat_interleave(len(cells), dim=0)
        a = -1j * problem.dt * hamiltonians(picked.reshape(rows, atoms, 2, 2), vv)
        u = torch.linalg.matrix_exp(a).view(batch, len(cells), size, size)
        for k, matrix in enumerate(u.unbind(1)):
            count = counts[start + k]
            if count > 1:
                matrix = torch.linalg.matrix_power(matrix, count)
            psi = (matrix @ psi[..., None])[..., 0]
    return psi


def _runs(problem: Problem, tracked: bool) -> tuple[list[int], list[int]]:
    """The first cell of every run of identical cells (every row's Ω, φ and Δ equal to the
    cell before's) and the run's length; with a gradient, every cell on its own."""
    cells = problem.n_cells
    if tracked:
        return list(range(cells)), [1] * cells
    omega, phase, detuning = problem.omega, problem.phase, problem.detuning
    moved = (
        (omega[:, 1:] != omega[:, :-1]).any(-1)
        | (phase[:, 1:] != phase[:, :-1])
        | (detuning[:, 1:] != detuning[:, :-1]).any(-1)
    ).any(0)
    firsts = [0, *(torch.nonzero(moved).flatten() + 1).tolist()]
    counts = [b - a for a, b in zip(firsts, [*firsts[1:], cells], strict=True)]
    return firsts, counts
