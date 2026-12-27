"""The readouts' sums on the engine (`cosmiq._rs.obs_sums`, `obs_spread`, `obs_dot`), for runs
the engine evolved: `density()`, `correlation()` and a diagonal's weights over |ψ|², dense or
sparse (blockade's keys).

torch hands these to BLAS, whose split of a long sum can follow the thread count, so the same
run could read other bits at another count; the engine's sums run in an order fixed by the
sizes, so they don't. Each map is linear in p with constant bits, and each one's backward is
the other (`_Sums` ↔ `_Spread`), so gradients of any order go through the engine too. Values
agree with the torch readout to rounding (tests/emulator/test_rust_obs.py).
"""

from typing import Any

import torch

from cosmiq import _rs
from cosmiq.emulator._rust import view


def fits(p: torch.Tensor) -> bool:
    """Whether the engine can read p: float64, on the CPU, contiguous, rows by elements."""
    return (
        p.dtype == torch.float64 and p.device.type == "cpu" and p.dim() == 2 and p.is_contiguous()
    )


def sums(
    p: torch.Tensor, n_atoms: int, pairs: bool, keys: torch.Tensor | None = None
) -> torch.Tensor:
    """[R, N] (or [R, N, N] with `pairs`) from p [R, L]: L = 2^N (index s, atom 0 the most
    significant bit), or L = len(keys) (bit q of a key = atom q)."""
    out: torch.Tensor = _Sums.apply(p, n_atoms, pairs, keys)  # type: ignore[no-untyped-call,unused-ignore]
    return out


def dot(p: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """[R] = p [R, L] @ weights [L], weights constant (they don't require grad)."""
    out: torch.Tensor = _Dot.apply(p, weights)  # type: ignore[no-untyped-call,unused-ignore]
    return out


def _keys(keys: torch.Tensor | None) -> Any:
    return None if keys is None else view(keys.contiguous())


class _Sums(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any, p: torch.Tensor, n_atoms: int, pairs: bool, keys: torch.Tensor | None
    ) -> torch.Tensor:
        rows, length = (int(s) for s in p.shape)
        ctx.n_atoms, ctx.pairs, ctx.keys, ctx.length = n_atoms, pairs, keys, length
        shape = (rows, n_atoms, n_atoms) if pairs else (rows, n_atoms)
        out = torch.empty(shape, dtype=torch.float64)
        _rs.obs_sums(
            view(p.detach().contiguous()), rows, length, n_atoms, pairs, _keys(keys), view(out)
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:  # type: ignore[override,unused-ignore]
        spread: torch.Tensor = _Spread.apply(grad, ctx.n_atoms, ctx.pairs, ctx.keys, ctx.length)  # type: ignore[no-untyped-call,unused-ignore]
        return spread, None, None, None


class _Spread(torch.autograd.Function):
    """`_Sums`' transpose: a cotangent [R, N] or [R, N, N] -> the cotangent of p, [R, L]."""

    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any,
        grad: torch.Tensor,
        n_atoms: int,
        pairs: bool,
        keys: torch.Tensor | None,
        length: int,
    ) -> torch.Tensor:
        ctx.n_atoms, ctx.pairs, ctx.keys = n_atoms, pairs, keys
        rows = int(grad.shape[0])
        g = grad.detach().to(torch.float64).contiguous()
        out = torch.empty(rows, length, dtype=torch.float64)
        _rs.obs_spread(view(g), rows, length, n_atoms, pairs, _keys(keys), view(out))
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:  # type: ignore[override,unused-ignore]
        return sums(grad.contiguous(), ctx.n_atoms, ctx.pairs, ctx.keys), None, None, None, None


class _Dot(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, p: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:  # type: ignore[override,unused-ignore]
        rows, length = (int(s) for s in p.shape)
        ctx.save_for_backward(weights)
        w = weights.detach().to(torch.float64).contiguous()
        out = torch.empty(rows, dtype=torch.float64)
        _rs.obs_dot(view(p.detach().contiguous()), rows, length, view(w), view(out))
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:  # type: ignore[override,unused-ignore]
        (weights,) = ctx.saved_tensors
        # One product per element: no sum, so no order to fix; differentiable again in grad.
        return grad[:, None] * weights[None, :], None
