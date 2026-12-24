"""`dense`, natively: the same cell model (U_k = exp(-i·dt·H_k), H_k = Σᵢ hᵢ + diag(V)), each
cell's exponential from its eigendecomposition (`torch.linalg.eigh`, batched) and the product
and its exact gradient (Daleckii-Krein) in `cosmiq_rs`.

The cells go in the chunks `_dense.chunk_cells` gives torch's path, so the memory estimate
holds: a gradient run keeps each cell's input state ([B, n_t, D]) and recomputes a chunk's
eigendecomposition in its backward pass. A second-order gradient (create_graph) takes torch's
path for its backward. Only the CPU, up to `MAX_ATOMS` atoms, with positions that don't need a
gradient, takes this path; `_dense.evolve_dense` does the rest.
"""

import dataclasses
from typing import Any

import torch

from cosmiq import _rs
from cosmiq.emulator import _rust
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._rust import view

C128, F64 = torch.complex128, torch.float64
MAX_ATOMS = 6
"""Up to 64 x 64 per cell: O(D³) per cell natively; above it torch's batched matrix_exp."""


def chosen(problem: Problem, backend: str) -> bool:
    """Whether `dense` runs natively: the `rust` backend (`_rust.chosen`), on the CPU, up to
    `MAX_ATOMS` atoms, with positions that don't need a gradient."""
    return (
        _rust.chosen(backend, problem.omega.device, C128)
        and problem.omega.device.type == "cpu"
        and problem.n_atoms <= MAX_ATOMS
        and not problem.positions.requires_grad
    )


def _eig(
    problem: Problem, h: torch.Tensor, v: torch.Tensor, first: int, last: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """λ [B·c, D] and Q [B·c, D, D] of cells [first, last) (row-major: row b's cells together)."""
    from cosmiq.emulator._dense import hamiltonians

    atoms, batch, cells = problem.n_atoms, problem.batch_size, last - first
    vv = v if v.shape[0] == 1 else v.repeat_interleave(cells, dim=0)
    big = hamiltonians(h[:, first:last].reshape(batch * cells, atoms, 2, 2), vv)
    lam, q = torch.linalg.eigh(big)
    return lam.contiguous(), q.contiguous()


def _parts(
    problem: Problem, omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    from cosmiq.emulator._dense import chunk_cells
    from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_h

    v = interaction_diagonal(problem.positions, problem.c6)
    h = single_atom_h(omega, phase, detuning)  # [B, n_t, N, 2, 2]
    step = chunk_cells(problem.n_atoms, problem.batch_size, True)
    chunks = [(c, min(c + step, problem.n_cells)) for c in range(0, problem.n_cells, step)]
    return v, h, chunks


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
        batch, size = problem.batch_size, 1 << problem.n_atoms
        need = any(ctx.needs_input_grad[:4])
        v, h, chunks = _parts(problem, omega.detach(), phase.detach(), detuning.detach())
        psi = initial.detach().to(C128).clone().contiguous()
        if not need:
            # runs of identical cells: one eigendecomposition each, applied `count` times (the
            # same products as a gradient run's, which takes every cell on its own)
            from cosmiq.emulator._dense import _runs

            firsts, counts = _runs(problem, False)
            picked = h[:, firsts]
            for start in range(0, len(firsts), max(1, chunks[0][1] - chunks[0][0])):
                stop = min(start + chunks[0][1] - chunks[0][0], len(firsts))
                lam, q = _eig(problem, picked, v, start, stop)
                _rust.threads()
                _rs.dense_forward(
                    view(q),
                    view(lam),
                    batch,
                    stop - start,
                    size,
                    float(problem.dt),
                    view(psi),
                    None,
                    [float(c) for c in counts[start:stop]],
                )
            return psi
        # a gradient run keeps every cell's input state and eigendecomposition (within what
        # the memory model gives torch's path: its scaled H and U per cell)
        states = torch.empty(batch, problem.n_cells, size, dtype=C128)
        eig = []
        for first, last in chunks:
            lam, q = _eig(problem, h, v, first, last)
            part = torch.empty(batch, last - first, size, dtype=C128)
            _rust.threads()
            _rs.dense_forward(
                view(q),
                view(lam),
                batch,
                last - first,
                size,
                float(problem.dt),
                view(psi),
                view(part),
                [],
            )
            states[:, first:last] = part
            eig.append((lam, q))
        ctx.save_for_backward(omega, phase, detuning, states)
        ctx.problem, ctx.initial, ctx.eig, ctx.chunks = problem, initial, eig, chunks
        return psi

    @staticmethod
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        if torch.is_grad_enabled():  # create_graph: the torch path, differentiable again
            return _torch_backward(ctx, grad)
        omega, phase, _, states = ctx.saved_tensors
        problem: Problem = ctx.problem
        atoms, batch = problem.n_atoms, problem.batch_size
        size = 1 << atoms
        bar = grad.to(C128).clone().contiguous()
        g = torch.empty(batch, problem.n_cells, atoms, 2, 2, dtype=C128)
        for (first, last), (lam, q) in zip(reversed(ctx.chunks), reversed(ctx.eig), strict=True):
            part = states[:, first:last].contiguous()
            gpart = torch.empty(batch, last - first, atoms, 2, 2, dtype=C128)
            _rust.threads()
            _rs.dense_backward(
                view(q),
                view(lam),
                batch,
                last - first,
                size,
                atoms,
                float(problem.dt),
                view(part),
                view(bar),
                view(gpart),
            )
            g[:, first:last] = gpart
            del part
        # hᵢ = [[0, Ω e^{-iφ}/2], [Ω e^{iφ}/2, -Δ]]: dL/dp = Re Σ conj(G)·∂h/∂p
        phi = phase[..., None].expand_as(omega)
        e = torch.polar(torch.ones_like(phi), phi)
        g01, g10, g11 = g[..., 0, 1], g[..., 1, 0], g[..., 1, 1]
        d_omega = (g01.conj() * e.conj() / 2 + g10.conj() * e / 2).real
        d_detuning = -g11.real
        d_phase = (
            g01.conj() * (-1j) * omega * e.conj() / 2 + g10.conj() * 1j * omega * e / 2
        ).real.sum(-1)
        need = ctx.needs_input_grad
        return (
            d_omega if need[0] else None,
            d_phase.sum_to_size(phase.shape) if need[1] else None,
            d_detuning if need[2] else None,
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
