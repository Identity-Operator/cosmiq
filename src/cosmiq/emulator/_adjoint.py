"""The reversible adjoint: one autograd Function per run.

Forward: integrate, and keep only ψ(T). It, ψ₀, u and the phases are tensors autograd saves,
so they're freed after the backward pass (unless the graph is retained); the `Run` the graph
holds keeps none of them.

Backward, given λ = torch's `grad_output` for ψ(T): sweep the steps in reverse, applying each
step's inverse to ψ and λ together. The sweep carries ψ̄ (conjugated), so that the
reductions below are plain GEMMs. At every rotation layer ψ_out = (⊗ᵢ uᵢ)·ψ_in, torch's
rule for a matrix product gives the cotangent of uᵢ as a leaf:

    ∂uᵢ = Gᵢ·uᵢ,   Gᵢ = Tr_{≠i}(λ·ψ^H) at the layer's output (2 x 2).

A cell's uᵢ of one rotation weight is the same in every substep and stage that uses it, so its
cotangent is (Σ Gᵢ)·uᵢ over those layers. The Function returns these cotangents, one set per
weight ([W, B, n_t, N, 2, 2]), and λ₀, and ordinary autograd differentiates the closed-form
uᵢ(Ωᵢ, φ, Δᵢ, b·τ): no hand-written gradient formula. The backward pass is
differentiable once: a second-order gradient through it is refused, not silently zero.

The sweep also rebuilds ψ₀, so ‖ψ₀^rebuilt - ψ₀‖₂ (the worst row) is the certificate. Above
the dtype's limit, `gradient="auto"` recomputes the gradient by checkpointing over the
n = n_t·n_sub·S steps (S stages a substep): states recomputed forward from stored marks, so
that path never uses an inverse. Its marks are capped (`_memory.CHECKPOINT_SLOTS`), so its
memory doesn't grow with n_t: √n marks while they fit, more levels of recomputation after.
"""

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch.autograd.function import once_differentiable

from cosmiq._errors import refuse
from cosmiq.emulator._contracts import EngineInfo
from cosmiq.emulator._memory import CHECKPOINT_SLOTS, checkpoint_plan
from cosmiq.emulator._precision import column_step, renormalize, row_norms
from cosmiq.emulator._split import Steps, finish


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
    slots: int = CHECKPOINT_SLOTS
    """States the checkpoint path may store at once."""
    _given: bool = field(default=False, init=False)

    def pack(self) -> list[torch.Tensor]:
        """ψ₀, u and the phases, for autograd to save: it frees them after the backward pass
        (unless the graph is retained), while the run, which the graph keeps until it's
        dropped, holds none of them until `unpack`."""
        self._given = self.initial is not None
        tensors = ([] if self.initial is None else [self.initial]) + self.steps.pack()
        self.initial = self.precomputed = None
        return tensors

    def unpack(self, tensors: Sequence[torch.Tensor]) -> None:
        rest = list(tensors)
        self.initial = rest.pop(0) if self._given else None
        self.steps.unpack(rest)

    def release(self) -> None:
        self.initial = None
        self.steps.release()

    def start_state(self) -> torch.Tensor:
        """ψ₀, as a tensor of its own (the integration overwrites it)."""
        if self.initial is not None:
            return self.initial.clone()
        u = self.steps.u
        psi = torch.zeros(u.shape[1], 1 << u.shape[3], dtype=self.steps.dtype, device=u.device)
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
            start = run.start_state()
            norms = row_norms(start)
            state = finish(run.steps.forward(start, 0, run.steps.count), norms)
        ctx.run, ctx.u_shape = run, u.shape
        ctx.save_for_backward(state, *run.pack())
        return state

    @staticmethod
    @once_differentiable  # type: ignore[untyped-decorator,unused-ignore]
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        run = cast(Run, ctx.run)
        state, *tensors = ctx.saved_tensors
        run.unpack(tensors)
        try:
            return _backward(ctx, run, state, grad)
        finally:
            run.release()


def _backward(
    ctx: Any, run: Run, state: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
    need_u = bool(ctx.needs_input_grad[0])
    info = run.info
    if run.mode == "checkpoint":
        grad_u, lam0 = checkpoint_backward(run, state, grad, need_u)
        info.gradient_mode = "checkpoint"
    else:
        grad_u, pair = adjoint_backward(run.steps, state, grad, need_u)
        certificate = rebuild_error(pair[0], run.initial)
        info.certificate, info.gradient_mode = certificate, "adjoint"
        lam0 = pair[1]
        if certificate > run.limit:
            if run.mode == "auto":
                del pair, lam0, grad_u  # the fallback needs their memory
                if run.checkpoint_bytes > run.max_memory:
                    why = (
                        f"the adjoint's certificate {certificate:.1e} is above"
                        f" {run.limit:.0e}, and the checkpoint fallback needs about"
                        f" {run.checkpoint_bytes / 2**30:.2f} GiB, more than max_memory"
                        f" ({run.max_memory / 2**30:.2f} GiB); use precision='double'"
                        " or a smaller batch"
                    )
                    refuse("ENG_MEMORY", why=why)
                grad_u, lam0 = checkpoint_backward(run, state, grad, need_u)
                info.gradient_mode = "checkpoint"
                note = (
                    f"certificate {certificate:.1e} above {run.limit:.0e}: the gradient"
                    " was recomputed by checkpointing"
                )
            else:
                note = (
                    f"certificate {certificate:.1e} above {run.limit:.0e}; gradient='adjoint'"
                    " keeps the adjoint's gradient"
                )
            info.notes = (*info.notes, note)
    lam = lam0 if ctx.needs_input_grad[1] else None
    shaped = None if grad_u is None else grad_u.reshape(ctx.u_shape)
    return shaped, lam, None


def adjoint_backward(
    steps: Steps, state: torch.Tensor, grad: torch.Tensor, need_u: bool
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """The reverse sweep from (ψ(T), λ(T)): the cotangents of u (or None) and the pair
    [2, B, D] it ends with, (conj(ψ₀^rebuilt), λ₀)."""
    if steps.fused:
        from cosmiq.emulator import _rust

        if _rust.native(state):
            with torch.no_grad():
                return _rust.backward(steps, _pair(state, grad), need_u)
    sweep = _Sweep(steps, _pair(state, grad), need_u)
    with torch.no_grad():
        sweep.back(steps.count, 0)
        return sweep.finish()


def checkpoint_backward(
    run: Run, state: torch.Tensor, grad: torch.Tensor, need_u: bool
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """The same cotangents, from states recomputed forward instead of rebuilt by inverses,
    storing at most `run.slots` states (`_memory.checkpoint_plan`)."""
    steps = run.steps
    _, fan = checkpoint_plan(steps.count, run.slots)
    with torch.no_grad():
        sweep = _Sweep(steps, _pair(state, grad), need_u)
        _reverse(steps, sweep, run.start_state(), 0, steps.count, fan)
        grad_u, pair = sweep.finish()
    return grad_u, pair[1]


def _reverse(
    steps: Steps, sweep: "_Sweep", x: torch.Tensor, start: int, stop: int, fan: int
) -> None:
    """Undo steps [start, stop), given x, the state before `start` (overwritten): at most
    `fan` steps are stored whole; longer ranges are cut in `fan` pieces, whose starting
    states are kept while the pieces are undone, last first."""
    if stop - start <= fan:
        kept: dict[int, torch.Tensor] = {}
        steps.forward(x, start, stop, functools.partial(_keep, kept))
        sweep.back(stop, start, kept)
        return
    piece = math.ceil((stop - start) / fan)
    marks = []
    for first in range(start, stop, piece):
        marks.append((first, x.clone()))
        x = steps.forward(x, first, min(first + piece, stop))
    del x
    while marks:
        first, mark = marks.pop()
        _reverse(steps, sweep, mark, first, min(first + piece, stop), fan)


def rebuild_error(rebuilt_bar: torch.Tensor, initial: torch.Tensor | None) -> float:
    """The certificate ‖ψ₀^rebuilt - ψ₀‖₂ of the worst row, from conj(ψ₀^rebuilt) [B, D], a
    chunk at a time."""
    total = torch.zeros(rebuilt_bar.shape[0], dtype=torch.float64, device=rebuilt_bar.device)
    step = column_step(rebuilt_bar.shape[0])
    for begin in range(0, rebuilt_bar.shape[1], step):
        part = rebuilt_bar[:, begin : begin + step]
        if initial is not None:
            diff = part - initial[:, begin : begin + step].conj()
        else:
            diff = part.clone()
            if begin == 0:
                diff[:, 0] -= 1.0
        total += row_norms(diff) ** 2
    return float(total.sqrt().max())


def _pair(state: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """The sweep's [2, B, D] start: (ψ̄(T), λ(T))."""
    return torch.stack([state.conj(), grad.to(state.dtype)], 0)


def _keep(store: dict[int, torch.Tensor], j: int, state: torch.Tensor) -> None:
    store[j] = state.clone()


class _Sweep:
    """The backward sweep's state: the pair (ψ̄, λ) in its runner, and the cotangents of u,
    accumulated per rotation weight over each cell's substeps and stages."""

    def __init__(self, steps: Steps, pair: torch.Tensor, need_u: bool) -> None:
        self.steps = steps
        backend = steps.backend
        self.runner = backend.back_runner(pair)
        weights, batch, atoms = len(steps.u), int(pair.shape[1]), int(steps.u.shape[3])
        self.grad_u = torch.zeros_like(steps.u) if need_u else None
        # complex64: ψ̄ and λ are rescaled to their norms after every cell (both are kept by
        # the unitary steps), so the rounding's norm drift doesn't build up.
        self.norms = (
            [row_norms(pair[0]), row_norms(pair[1])] if pair.dtype == torch.complex64 else None
        )
        self.acc = backend.new_acc(weights, batch, atoms, pair.device) if need_u else None
        self.parts = [
            None if self.acc is None else backend.weight_acc(self.acc, w) for w in range(weights)
        ]

    def _phase(self, phase: torch.Tensor) -> None:
        """Undo a phase P: ψ̄ takes P itself, λ takes conj(P), as conj(P·conj(λ)) in place, so
        no conjugate of a phase array is stored (order 4 has five). Bitwise the product with
        conj(P): IEEE rounding is symmetric under negation."""
        state = self.runner.state
        lam = state[1]
        lam.conj_physical_()
        state.mul_(phase)
        lam.conj_physical_()

    def back(self, stop: int, start: int, exact: dict[int, torch.Tensor] | None = None) -> None:
        """Undo steps [start, stop), last first. `exact[j]`, when given, is the state after
        step j, used in place of the rebuilt one."""
        steps, runner = self.steps, self.runner
        last = steps.count - 1
        for j in range(stop - 1, start - 1, -1):
            if exact is not None:
                runner.state[0].copy_(exact.pop(j).conj())
            cell, stage = j // steps.per_cell, j % steps.stages
            weight = steps.weight[stage]
            self._phase(steps.end if j == last else steps.post[stage])
            runner.back(steps.op(cell, weight, inverse=True), self.parts[weight])
            if j % steps.per_cell == 0:
                if self.grad_u is not None:
                    traces = steps.backend.traces(self.acc)
                    self.grad_u[:, :, cell] = traces @ steps.u[:, :, cell]
                    steps.backend.zero(self.acc)
                if self.norms is not None:
                    for half, norms in zip(runner.state, self.norms, strict=True):
                        renormalize(half, norms)

    def finish(self) -> tuple[torch.Tensor | None, torch.Tensor]:
        self._phase(self.steps.start)
        return self.grad_u, self.runner.state
