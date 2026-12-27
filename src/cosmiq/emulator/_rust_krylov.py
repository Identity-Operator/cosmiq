"""`krylov`, natively: every cell of a run in one call to `cosmiq._rs` (`rust/src/kry.rs`), in
complex128 on the CPU.

The same algorithm as `_krylov.evolve_krylov`: per cell, each row's Lanczos stops at the first
dimension whose a posteriori estimate (Saad 1992) is within the piece's share of `tol`; a cell
some row can't resolve within `M_MAX` vectors is split into twice the pieces, up to
`MAX_PIECES` (then ENG_CONVERGE), and after a cell that needed few vectors the next starts from
half. The tridiagonal and every inner product and norm are float64, as there. The engine holds
the state in the frame of the cell's laser phase, where H is real (`kry.rs`), and sums every
inner product in a fixed order, so a result is the same bits at every thread count.
"""

import torch

from cosmiq import _rs
from cosmiq._errors import refuse
from cosmiq.emulator import _rust
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._rust import view

C128, F64 = torch.complex128, torch.float64


def evolve(
    problem: Problem,
    psi: torch.Tensor,
    v: torch.Tensor,
    tol: float,
    m_max: int,
    max_pieces: int,
    pieces: list[int] | None,
) -> tuple[torch.Tensor, float, int]:
    """ψ(T) [B, D] from ψ₀ (`psi`, complex128, overwritten), the cells' estimates summed and
    the exponentials; each cell's pieces appended to `pieces` when given."""
    batch, cells, atoms = problem.batch_size, problem.n_cells, problem.n_atoms
    x = psi.contiguous()
    om, de = (t.detach().to(F64).contiguous() for t in (problem.omega, problem.detuning))
    ph = problem.phase.detach().to(F64).expand(batch, cells).contiguous()
    vv = v.detach().to(F64).contiguous()
    counts = torch.zeros(cells, dtype=torch.int64)
    _rust.threads()
    total, exponentials, failed = _rs.kry_forward(
        view(om),
        view(ph),
        view(de),
        view(vv),
        batch,
        cells,
        atoms,
        problem.dt,
        tol / cells,
        m_max,
        max_pieces,
        view(x),
        view(counts),
    )
    if failed >= 0:
        refuse("ENG_CONVERGE", cell=failed, pieces=max_pieces)
    if pieces is not None:
        pieces.extend(int(c) for c in counts)
    return x, total, exponentials
