"""`dense`, natively: the same cell model (U_k = exp(-i·dt·H_k), H_k = Σᵢ hᵢ + diag(V)), every
cell built, decomposed and applied in `cosmiq._rs`, and the exact gradient (Daleckii-Krein).

The engine has its own eigensolver: H_k = P·H_r·P^H exactly, with P = diag(e^{iφ·|x|}) and H_r
real symmetric (Ωᵢ/2 on each single flip, V - Σᵢ Δᵢxᵢ on the diagonal), decomposed by Householder
tridiagonalisation and implicit QL. Each cell is one thread's work in a fixed order, so results
are the same bits at every thread count. A row's runs of identical cells (bitwise equal Ω, φ and
Δ, one after another) are decomposed once, e^{-i·dt·count·Λ} forward; the gradient still gives
every cell its own exact value.

Memory: a gradient run keeps each cell's input state ([B, n_t, D]); the engine's other buffers
are per chunk of `chunk_cells` cells, within `CHUNK_BYTES`, less than what the memory model
counts for torch's path (`_memory`, its batched matrix_exp) for as many cells. A second-order
gradient (create_graph) takes torch's path for its backward. Only the CPU, up to `MAX_ATOMS`
atoms, with positions that don't need a gradient, takes this path; `_dense.evolve_dense` does
the rest.
"""

import dataclasses
from typing import Any

import torch

from cosmiq import _rs
from cosmiq.emulator import _rust
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._rust import opt, view

C128, F64 = torch.complex128, torch.float64
MAX_ATOMS = 6
"""Up to 64 x 64 per cell (O(D³) a cell); above it torch's batched matrix_exp."""
CHUNK_BYTES = 16 << 20
"""The engine's per-chunk buffers, for `chunk_cells` cells of every row (`cell_bytes` each)."""


def cell_bytes(atoms: int) -> int:
    """The engine's buffers per (row, cell) of a chunk: a piece's matrix, reflectors and QL
    rotations, or its R and R^T (48·D² bytes, the rotations' typical count included), and the
    gradient's linear forms (16·(2N + 1)·D)."""
    size = 1 << atoms
    return 48 * size * size + 16 * (2 * atoms + 1) * size


def chunk_cells(atoms: int, batch: int) -> int:
    """Cells per engine chunk: as many as `CHUNK_BYTES` holds for `batch` rows, at least one.
    The forward and backward calls take the same, so they cut the same pieces."""
    return max(1, CHUNK_BYTES // (batch * cell_bytes(atoms)))


def chosen(problem: Problem, backend: str) -> bool:
    """Whether `dense` runs natively: the `rust` backend (`_rust.chosen`), on the CPU, up to
    `MAX_ATOMS` atoms, with positions that don't need a gradient."""
    return (
        _rust.chosen(backend, problem.omega.device, C128)
        and problem.omega.device.type == "cpu"
        and problem.n_atoms <= MAX_ATOMS
        and not problem.positions.requires_grad
    )


Drive = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _drive(
    problem: Problem, omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor
) -> Drive:
    """Ω, φ, Δ and V as the engine takes them: float64, contiguous, detached."""
    from cosmiq.emulator._hamiltonian import interaction_diagonal

    v = interaction_diagonal(problem.positions.detach(), problem.c6)
    om, ph, de, vv = (t.detach().to(F64).contiguous() for t in (omega, phase, detuning, v))
    return om, ph, de, vv


class _Dense(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any,
        omega: torch.Tensor,
        phase: torch.Tensor,
        detuning: torch.Tensor,
        initial: torch.Tensor,
        problem: Problem,
    ) -> torch.Tensor:
        batch, cells, atoms = problem.batch_size, problem.n_cells, problem.n_atoms
        need = any(ctx.needs_input_grad[:4])
        drive = _drive(problem, omega, phase, detuning)
        psi = initial.detach().to(C128).clone(memory_format=torch.contiguous_format)
        states = torch.empty(batch, cells, 1 << atoms, dtype=C128) if need else None
        chunk = chunk_cells(atoms, batch)
        _rust.threads()
        om, ph, de, v = drive
        _rs.dense_forward(
            view(om),
            view(ph),
            view(de),
            view(v),
            batch,
            cells,
            atoms,
            float(problem.dt),
            chunk,
            view(psi),
            opt(states),
        )
        if need:
            ctx.save_for_backward(omega, phase, detuning, states)
            ctx.problem, ctx.initial, ctx.drive, ctx.chunk = problem, initial, drive, chunk
        return psi

    @staticmethod
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        if torch.is_grad_enabled():  # create_graph: the torch path, differentiable again
            return _torch_backward(ctx, grad)
        states = ctx.saved_tensors[3]
        problem: Problem = ctx.problem
        omega, phase, detuning, v = ctx.drive
        bar = grad.to(C128).clone(memory_format=torch.contiguous_format)
        g = [torch.empty_like(t) for t in (omega, phase, detuning)]
        _rust.threads()
        _rs.dense_backward(
            view(omega),
            view(phase),
            view(detuning),
            view(v),
            problem.batch_size,
            problem.n_cells,
            problem.n_atoms,
            float(problem.dt),
            ctx.chunk,
            view(states),
            view(bar),
            view(g[0]),
            view(g[1]),
            view(g[2]),
        )
        need = ctx.needs_input_grad
        return (
            g[0] if need[0] else None,
            g[1] if need[1] else None,
            g[2] if need[2] else None,
            bar if need[3] else None,
            None,
        )


def _torch_backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
    """Second order: the cotangents from torch's dense path, with their own graph."""
    from cosmiq.emulator._dense import torch_evolve

    omega, phase, detuning = ctx.saved_tensors[:3]
    inputs = (omega, phase, detuning, ctx.initial)
    with torch.enable_grad():
        problem = dataclasses.replace(
            ctx.problem, omega=omega, phase=phase, detuning=detuning, initial=ctx.initial
        )
        psi = torch_evolve(problem)
        wanted = [t for t, n in zip(inputs, ctx.needs_input_grad[:4], strict=True) if n]
        grads = iter(torch.autograd.grad(psi, wanted, grad, create_graph=True, allow_unused=True))
    return (*(next(grads) if n else None for n in ctx.needs_input_grad[:4]), None)


def evolve(problem: Problem) -> torch.Tensor:
    """`_dense.evolve_dense`'s ψ(T), [B, D] complex128."""
    from cosmiq.emulator._dense import initial_state

    psi0 = initial_state(problem, C128)
    out: torch.Tensor = _Dense.apply(  # type: ignore[no-untyped-call,unused-ignore]
        problem.omega, problem.phase, problem.detuning, psi0, problem
    )
    return out


def eigh(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The engine's eigensolver on real symmetric a [M, D, D]: λ [M, D] (unsorted) and R
    [M, D, D] with a = R·diag(λ)·Rᵀ (column j for λ_j)."""
    m, d = a.shape[0], a.shape[-1]
    lam = torch.empty(m, d, dtype=F64)
    rt = torch.empty(m, d, d, dtype=F64)
    _rust.threads()
    _rs.dense_eigh(view(a.detach().to(F64).contiguous()), m, d, view(lam), view(rt))
    return lam, rt.mT


def cell_eigh(problem: Problem) -> tuple[torch.Tensor, torch.Tensor]:
    """Every cell's H = Q·diag(λ)·Q^H as the engine builds and decomposes it: λ [B, n_t, D] and
    Q [B, n_t, D, D] (column j for λ_j)."""
    batch, cells, atoms = problem.batch_size, problem.n_cells, problem.n_atoms
    size = 1 << atoms
    om, ph, de, v = _drive(problem, problem.omega, problem.phase, problem.detuning)
    lam = torch.empty(batch, cells, size, dtype=F64)
    q = torch.empty(batch, cells, size, size, dtype=C128)
    _rust.threads()
    _rs.dense_cell_eigh(
        view(om), view(ph), view(de), view(v), batch, cells, atoms, view(lam), view(q)
    )
    return lam, q
