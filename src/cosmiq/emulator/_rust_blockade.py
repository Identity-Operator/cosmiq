"""The blockade fast mode's cells, native (`cosmiq._rs.blk_forward` / `blk_backward`).

The same formulas as `_blockade.Subspace.step` and `chebyshev` (the SW3 coefficients, the
Gershgorin interval, the series to |J_k| < 1e-13), run for every cell in one call. The gradient
is reverse-mode through each cell's Chebyshev recurrence with its interval held fixed: what
autograd differentiates in the torch path, without the graph or the checkpointing. The states
between cells are kept when they fit `STATES_BYTES`, and rebuilt by the reverse step otherwise.
Only complex128 on the CPU, without a `watch` callback, takes this path. Both calls run at
`_threads`' choice for threads="auto" (the only setting space="blockade" takes), keyed on the
subspace's dimension: `TABLE`, held to the usable CPUs.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from cosmiq import _rs
from cosmiq.emulator import _threads
from cosmiq.emulator._rust import opt, threads, view

if TYPE_CHECKING:
    from cosmiq.emulator._blockade import Subspace

C128, F64, I64 = torch.complex128, torch.float64, torch.int64
CPU = torch.device("cpu")

STATES_BYTES = 1 << 29
"""A gradient run keeps every cell's input state up to this many bytes (exact cotangents);
above it, the reverse sweep rebuilds them with the exact reverse step."""


def available(dtype: torch.dtype, device: torch.device) -> bool:
    """Whether the blockade fast mode's cells run natively: complex128 on the CPU."""
    return dtype == C128 and device.type == "cpu"


Arrays = tuple[list[Any], list[Any]]


def _arrays(sub: "Subspace") -> Arrays:
    """The subspace's index arrays (int64) and float arrays (float64, or None) as numpy views,
    in `blk.rs`'s order (`Sub::new`), contiguous."""

    def f(t: torch.Tensor | None) -> Any:
        return None if t is None else view(t.detach().to(F64).contiguous())

    def i(t: torch.Tensor) -> Any:
        return view(t.detach().to(I64).contiguous())

    ints = [
        i(sub.tab),
        i(sub.s1a),
        i(sub.h2_e1),
        i(sub.h2_e2),
        i(sub.h2_pos),
        i(sub.s2_ex),
        i(sub.s2_ey),
        i(sub.t_s2),
        i(sub.t_m),
        i(sub.m_pos),
        i(sub.m_pos_t),
        i(sub.offdiag.crow),
        i(sub.offdiag.col),
    ]
    floats = [
        f(sub.wq),
        f(sub.vd),
        f(sub.pop),
        f(sub.s1de),
        f(sub.s1w),
        f(sub.s2_sx),
        f(sub.s2_sy),
        f(sub.s2_de),
        f(sub.s2_dpop),
        f(sub.s2w),
        f(sub.t_w),
        f(sub.wdeg),
    ]
    return ints, floats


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
        ints, floats = _arrays(sub)
        om = [float(x) for x in omega.detach().to(F64)]
        de = [float(x) for x in deff.detach().to(F64)]
        cells = len(om)
        chi = sub.initial(C128).contiguous()
        # grad mode is off inside forward: whether a backward will come is needs_input_grad's
        grad = any(ctx.needs_input_grad[:2])
        states = None
        if grad and cells * sub.d1 * 16 <= STATES_BYTES:
            states = torch.empty(cells, sub.d1, dtype=C128)
        args = (sub.geometry.n, sub.d1, sub.nnz_m, ints, floats, om, de, kicks, dt)
        with _threads.applied(sub.geometry.n, 1, "auto", CPU, rows=sub.d1):
            threads()
            _rs.blk_forward(*args, view(chi), opt(states))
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
            first, second = (next(grads) if n else None for n in need)
            return first, second, None, None, None
        ints, floats = _arrays(sub)
        state = chi.detach().clone().contiguous()
        bar = grad.detach().to(C128).clone().contiguous()
        g_om = torch.zeros(ctx.cells, dtype=F64)
        g_de = torch.zeros(ctx.cells, dtype=F64)
        with _threads.applied(sub.geometry.n, 1, "auto", CPU, rows=sub.d1):
            threads()
            _rs.blk_backward(
                sub.geometry.n,
                sub.d1,
                sub.nnz_m,
                ints,
                floats,
                om,
                de,
                kicks,
                dt,
                view(state),
                view(bar),
                opt(states),
                view(g_om),
                view(g_de),
            )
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
