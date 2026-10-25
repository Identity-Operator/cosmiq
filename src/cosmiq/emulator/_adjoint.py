"""The reversible adjoint (WP4, agent A; plan §3, audit B1): one autograd Function per run.

Forward: integrate, and keep only ψ(T) (plus the per-cell u and ψ₀, which are inputs).

Backward, given λ = torch's `grad_output` for ψ(T): sweep the steps in reverse, applying each
step's inverse to ψ and λ together. At every rotation layer ψ_out = (⊗ᵢ uᵢ)·ψ_in, torch's
rule for a matrix product gives the cotangent of uᵢ as a leaf:

    ∂uᵢ = Gᵢ·uᵢ,   Gᵢ = Tr_{≠i}(λ·ψ^H) at the layer's output (2 x 2).

A cell's uᵢ is the same in each of its substeps, so its cotangent is (Σ_s Gᵢ)·uᵢ. The Function
returns these [B, n_t, N, 2, 2] cotangents and λ₀, and ordinary autograd differentiates the
closed-form uᵢ(Ωᵢ, φ, Δᵢ): no hand-written gradient formula. The backward pass is
differentiable once: a second-order gradient through it is refused, not silently zero.

The sweep also rebuilds ψ₀, so ‖ψ₀^rebuilt - ψ₀‖₂ (the worst row) is the certificate. Above
the dtype's limit, `gradient="auto"` recomputes the gradient by √n checkpointing over the
n = n_t·n_sub steps: ψ is stored every ⌈√n⌉ steps, and each block is recomputed forward, so
that path never uses an inverse.
"""

import functools
import math
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch.autograd.function import once_differentiable

from cosmiq.emulator._contracts import EngineInfo
from cosmiq.emulator._precision import row_norms
from cosmiq.emulator._split import Steps


@dataclass
class Run:
    """What the backward pass needs, besides the saved ψ(T)."""

    steps: Steps
    initial: torch.Tensor | None
    """ψ₀ in the storage dtype, or None for |g…g⟩."""
    info: EngineInfo
    mode: str
    """"auto", "adjoint" or "checkpoint"."""
    limit: float
    """The certificate's limit."""
    checkpoint_bytes: int
    max_memory: int
    precomputed: torch.Tensor | None = None
    """ψ(T), when the error control already computed it."""

    def basis(self, like: torch.Tensor) -> torch.Tensor:
        if self.initial is not None:
            return self.initial
        psi = torch.zeros_like(like)
        psi[:, 0] = 1.0
        return psi


class SplitFunction(torch.autograd.Function):
    """ψ(T) = split(u, ψ₀); `run` carries everything else."""

    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any, u: torch.Tensor, initial: torch.Tensor | None, run: Run
    ) -> torch.Tensor:
        if run.precomputed is not None:
            state = run.precomputed
        else:
            steps = run.steps
            batch, size = int(u.shape[0]), 1 << int(u.shape[2])
            x = run.basis(torch.empty(batch, size, dtype=steps.dtype, device=u.device)).clone()
            state = steps.forward(x, 0, steps.count)
        ctx.run = run
        ctx.save_for_backward(state)
        return state

    @staticmethod
    @once_differentiable  # type: ignore[untyped-decorator,unused-ignore]
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        run = cast(Run, ctx.run)
        (state,) = ctx.saved_tensors
        need_u = bool(ctx.needs_input_grad[0])
        info = run.info
        if run.mode == "checkpoint":
            grad_u, lam0 = checkpoint_backward(run, state, grad, need_u)
            info.gradient_mode = "checkpoint"
        else:
            grad_u, pair = adjoint_backward(run.steps, state, grad, need_u)
            lam0 = pair[:, 1]
            certificate = float(row_norms(pair[:, 0] - run.basis(state)).max())
            info.certificate, info.gradient_mode = certificate, "adjoint"
            if certificate > run.limit:
                if run.mode == "auto":
                    if run.checkpoint_bytes > run.max_memory:
                        raise MemoryError(
                            f"the adjoint's certificate {certificate:.1e} is above"
                            f" {run.limit:.0e}, and the √n checkpoint fallback needs about"
                            f" {run.checkpoint_bytes / 2**30:.2f} GiB, more than max_memory"
                            f" ({run.max_memory / 2**30:.2f} GiB); use precision='double'"
                            " or a smaller batch"
                        )
                    grad_u, lam0 = checkpoint_backward(run, state, grad, need_u)
                    info.gradient_mode = "checkpoint"
                    note = (
                        f"certificate {certificate:.1e} above {run.limit:.0e}: the gradient"
                        " was recomputed by √n checkpointing"
                    )
                else:
                    note = (
                        f"certificate {certificate:.1e} above {run.limit:.0e}; gradient='adjoint'"
                        " keeps the adjoint's gradient"
                    )
                info.notes = (*info.notes, note)
        lam = lam0 if ctx.needs_input_grad[1] else None
        return grad_u, lam, None


def adjoint_backward(
    steps: Steps, state: torch.Tensor, grad: torch.Tensor, need_u: bool
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """The reverse sweep from (ψ(T), λ(T)): the cotangents of u (or None) and the pair
    [B, 2, D] it ends with, (ψ₀^rebuilt, λ₀)."""
    sweep = _Sweep(steps, torch.stack([state, grad.to(state.dtype)], 1), need_u)
    with torch.no_grad():
        sweep.back(steps.count, 0)
        return sweep.finish()


def checkpoint_backward(
    run: Run, state: torch.Tensor, grad: torch.Tensor, need_u: bool
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """The same cotangents, from states recomputed forward instead of rebuilt by inverses."""
    steps = run.steps
    count = steps.count
    block = math.ceil(math.sqrt(count))
    with torch.no_grad():
        marks: dict[int, torch.Tensor] = {}
        x = run.basis(state).clone()
        for start in range(0, count, block):
            marks[start] = x.clone()
            x = steps.forward(x, start, min(start + block, count))
        del x
        sweep = _Sweep(steps, torch.stack([state, grad.to(state.dtype)], 1), need_u)
        for start in reversed(range(0, count, block)):
            stop = min(start + block, count)
            kept: dict[int, torch.Tensor] = {}
            steps.forward(marks.pop(start), start, stop, functools.partial(_keep, kept))
            sweep.back(stop, start, kept)
        grad_u, pair = sweep.finish()
    return grad_u, pair[:, 1]


def _keep(store: dict[int, torch.Tensor], j: int, state: torch.Tensor) -> None:
    store[j] = state.clone()


class _Sweep:
    """The backward sweep's state: the pair (ψ, λ) in its runner, and the cotangents."""

    def __init__(self, steps: Steps, pair: torch.Tensor, need_u: bool) -> None:
        self.steps = steps
        conj = steps.phases.conj()
        self.half, self.full = conj.half[:, None], conj.full[:, None]
        backend = steps.backend
        self.runner = backend.back_runner(pair)
        batch, atoms = int(pair.shape[0]), int(steps.u.shape[2])
        self.grad_u = torch.zeros_like(steps.u) if need_u else None
        self.acc = backend.new_acc(batch, atoms, pair.device) if need_u else None

    def back(self, stop: int, start: int, exact: dict[int, torch.Tensor] | None = None) -> None:
        """Undo steps [start, stop), last first. `exact[j]`, when given, is the state after
        step j, used in place of the rebuilt one."""
        steps, runner = self.steps, self.runner
        last = steps.count - 1
        for j in range(stop - 1, start - 1, -1):
            if exact is not None:
                runner.state[:, 0].copy_(exact.pop(j))
            cell = j // steps.n_sub
            runner.state.mul_(self.half if j == last else self.full)
            runner.back(steps.op(cell, inverse=True), self.acc)
            if self.grad_u is not None and j % steps.n_sub == 0:
                self.grad_u[:, cell] = steps.backend.traces(self.acc) @ steps.u[:, cell]
                self.acc = steps.backend.new_acc(
                    self.runner.state.shape[0], steps.u.shape[2], steps.u.device
                )

    def finish(self) -> tuple[torch.Tensor | None, torch.Tensor]:
        pair = self.runner.state.mul_(self.half)
        return self.grad_u, pair
