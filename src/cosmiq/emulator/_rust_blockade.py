"""The blockade fast mode's cells, native (`cosmiq_rs.blk_forward` / `blk_backward`).

The same formulas as `_blockade.Subspace.step` and `chebyshev` (the SW3 coefficients, the
Gershgorin interval, the series to |J_k| < 1e-13), run for every cell in one call. The gradient
is reverse-mode through each cell's Chebyshev recurrence with its interval held fixed: what
autograd differentiates in the torch path, without the graph or the checkpointing. The states
between cells are kept when they fit `STATES_BYTES`, and rebuilt by the reverse step otherwise.
Only complex128 on the CPU, without a `watch` callback, takes this path.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from cosmiq.emulator import _rust

if TYPE_CHECKING:
    from cosmiq.emulator._blockade import Subspace

C128, F64, I64 = torch.complex128, torch.float64, torch.int64

STATES_BYTES = 1 << 29
"""A gradient run keeps every cell's input state up to this many bytes (exact cotangents);
above it, the reverse sweep rebuilds them with the exact reverse step."""


def available(dtype: torch.dtype, device: torch.device) -> bool:
    return _rust.available() and dtype == C128 and device.type == "cpu"


def _arrays(sub: "Subspace") -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
    """The subspace's arrays in `blk.rs`'s order, contiguous (kept alive by the caller)."""

    def f(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t.detach().to(F64).contiguous()

    def i(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(I64).contiguous()

    tensors = [
        i(sub.tab),
        f(sub.wq),
        f(sub.vd),
        f(sub.pop),
        i(sub.s1a),
        f(sub.s1de),
        f(sub.s1w),
        i(sub.h2_e1),
        i(sub.h2_e2),
        i(sub.h2_pos),
        i(sub.s2_ex),
        i(sub.s2_ey),
        f(sub.s2_sx),
        f(sub.s2_sy),
        f(sub.s2_de),
        f(sub.s2_dpop),
        f(sub.s2w),
        i(sub.t_s2),
        f(sub.t_w),
        i(sub.t_m),
        i(sub.m_pos),
        i(sub.m_pos_t),
        f(sub.wdeg),
        None,
        i(sub.offdiag.crow),
        i(sub.offdiag.col),
    ]
    pointers = [(0, 0) if t is None else (t.data_ptr(), t.numel()) for t in tensors]
    return [t for t in tensors if t is not None], pointers


def _kicks(kicks: Mapping[int, float] | None, cells: int) -> list[float]:
    out = [0.0] * cells
    for k, dphi in (kicks or {}).items():
        out[k] = float(dphi)
    return out


class _Evolve(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any,
        omega: torch.Tensor,
        deff: torch.Tensor,
        sub: "Subspace",
        dt: float,
        kicks: list[float],
    ) -> torch.Tensor:
        keep, pointers = _arrays(sub)
        om = [float(x) for x in omega.detach().to(F64)]
        de = [float(x) for x in deff.detach().to(F64)]
        cells = len(om)
        chi = sub.initial(C128).contiguous()
        grad = torch.is_grad_enabled() and (omega.requires_grad or deff.requires_grad)
        states = None
        if grad and cells * sub.d1 * 16 <= STATES_BYTES:
            states = torch.empty(cells, sub.d1, dtype=C128)
        args = (sub.geometry.n, sub.d1, sub.nnz_m, pointers, om, de, kicks, dt)
        _rust._native.blk_forward(*args, chi.data_ptr(), 0 if states is None else states.data_ptr())
        del keep
        ctx.sub, ctx.args, ctx.cells = sub, (om, de, kicks, dt), cells
        ctx.save_for_backward(omega, deff, chi, *([] if states is None else [states]))
        ctx.kept = states is not None
        return chi

    @staticmethod
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        omega, deff, chi, *rest = ctx.saved_tensors
        states = rest[0] if ctx.kept else None
        sub = ctx.sub
        om, de, kicks, dt = ctx.args
        if torch.is_grad_enabled():  # create_graph: torch's checkpointed path, differentiable again
            from cosmiq.emulator._blockade import evolve as torch_evolve

            with torch.enable_grad():
                kicked = {k: d for k, d in enumerate(kicks) if d != 0.0}
                out = torch_evolve(
                    sub, omega, deff, dt, kicks=kicked, checkpointed=True, native=False
                )
                need = ctx.needs_input_grad[:2]
                wanted = [t for t, n in zip((omega, deff), need, strict=True) if n]
                grads = iter(torch.autograd.grad(out, wanted, grad, create_graph=True))
            return (*(next(grads) if n else None for n in need), None, None, None)
        keep, pointers = _arrays(sub)
        state = chi.detach().clone().contiguous()
        bar = grad.detach().to(C128).clone().contiguous()
        g_om = torch.zeros(ctx.cells, dtype=F64)
        g_de = torch.zeros(ctx.cells, dtype=F64)
        _rust._native.blk_backward(
            sub.geometry.n,
            sub.d1,
            sub.nnz_m,
            pointers,
            om,
            de,
            kicks,
            dt,
            state.data_ptr(),
            bar.data_ptr(),
            0 if states is None else states.data_ptr(),
            g_om.data_ptr(),
            g_de.data_ptr(),
        )
        del keep
        return g_om, g_de, None, None, None


def evolve(
    sub: "Subspace",
    omega: torch.Tensor,
    deff: torch.Tensor,
    dt: float,
    kicks: Mapping[int, float] | None = None,
) -> torch.Tensor:
    """`_blockade.evolve` (complex128, CPU, no `watch`): every cell in one native call."""
    out: torch.Tensor = _Evolve.apply(  # type: ignore[no-untyped-call,unused-ignore]
        omega, deff, sub, dt, _kicks(kicks, int(omega.shape[0]))
    )
    return out
