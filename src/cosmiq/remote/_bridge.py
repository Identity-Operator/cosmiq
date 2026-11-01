"""The autograd bridge (Stage 4 plan §3): a remote result's expectations, attached to the
caller's graph through the schedule's slots.

The box differentiates with respect to the slots only; the laptop holds θ → slots (drive(),
any torch code, the straight-through rounding included). So `loss.backward()` applies
(∂y/∂slots)ᵀ·ȳ here, and autograd carries it from the slots back to θ: exactly local
autograd's chain rule.

- With the Jacobian, ∂y/∂slots came back with y, and the backward pass contracts it here.
- On the vjp path, the backward pass sends ȳ in a second job and gets ∂L/∂slots back.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch.autograd.function import once_differentiable

Pullback = Callable[[Sequence[torch.Tensor]], torch.Tensor]
"""ȳ, one tensor per observable in order, to ∂L/∂slots [B, S] float64."""


class _Attach(torch.autograd.Function):
    """values = f(slots), with f's vector-Jacobian product given by a pullback."""

    @staticmethod
    def forward(ctx: Any, pullback: Pullback, slots: torch.Tensor, *values: torch.Tensor) -> Any:
        ctx.pullback = pullback
        ctx.where = (slots.dtype, slots.device)
        return tuple(value.clone() for value in values)

    @staticmethod
    @once_differentiable  # type: ignore[untyped-decorator,unused-ignore]
    def backward(ctx: Any, *grads: torch.Tensor) -> Any:
        dtype, device = ctx.where
        grad = ctx.pullback(grads).to(dtype=dtype, device=device)
        return (None, grad, *(None for _ in grads))


def attach(
    slots: torch.Tensor, values: Mapping[str, torch.Tensor], pullback: Pullback
) -> dict[str, torch.Tensor]:
    """`values`, attached to `slots`' graph: their backward pass is `pullback`."""
    names = list(values)
    out = _Attach.apply(pullback, slots, *(values[name] for name in names))  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
    return dict(zip(names, out, strict=True))


def jacobian(names: Sequence[str], derivatives: Mapping[str, torch.Tensor]) -> Pullback:
    """The pullback of a Jacobian per observable, [B, *value_shape, S]:
    ∂L/∂s[b] = Σ_o ȳ[b, o]·J[b, o, s]."""

    def pullback(grads: Sequence[torch.Tensor]) -> torch.Tensor:
        parts = []
        for name, grad in zip(names, grads, strict=True):
            matrix = derivatives[name]
            batch, width = matrix.shape[0], matrix.shape[-1]
            weights = grad.detach().to(device="cpu", dtype=torch.float64).reshape(batch, -1)
            parts.append(torch.einsum("bo,bos->bs", weights, matrix.reshape(batch, -1, width)))
        total = parts[0]  # a gradient is asked for only with observables
        for part in parts[1:]:
            total = total + part
        return total

    return pullback
