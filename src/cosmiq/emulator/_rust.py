"""`rust`: the split engine's step sequence and adjoint sweep in one native call each
(`cosmiq_rs`, an optional compiled extension).

Same model and step order as `Steps.forward` and `_adjoint._Sweep`, so results agree with
`torch-kron` to rounding. The native path takes the interaction as V's couplings J_ij (and the
damping's rates), never a D-sized phase array, and works on the state in place: a forward run
holds the state alone, a backward sweep the pair. Only complex128 on the CPU, N >= 2, takes it;
any other case, a forward pass with a per-step callback (checkpointing) and the per-cell path of
open problems run on `torch-kron`'s operands, which this backend inherits.
"""

import os
from typing import TYPE_CHECKING, Any

import torch
from torch.autograd.function import once_differentiable

from cosmiq.emulator._split import KronBackend

if TYPE_CHECKING:
    from cosmiq.emulator._split import Steps

try:
    import cosmiq_rs as _native  # type: ignore[import-untyped,unused-ignore]
except ImportError:  # pragma: no cover - the extension is optional
    _native = None  # type: ignore[assignment,unused-ignore]

NAME = "rust"


def available() -> bool:
    """The extension is importable (and not switched off by COSMIQ_RUST=0)."""
    return _native is not None and os.environ.get("COSMIQ_RUST", "1") != "0"


def native(x: torch.Tensor) -> bool:
    """Whether a state of this dtype, device and size runs natively."""
    return (
        available() and x.dtype == torch.complex128 and x.device.type == "cpu" and x.shape[-1] >= 4
    )


class RustBackend(KronBackend):
    """`rust`: torch-kron's operands for the fallbacks, the native kernel for the rest."""

    name = NAME
    fused = True

    def __init__(self, atoms: int) -> None:
        super().__init__(atoms)
        self.atoms = atoms


def _couplings(v: torch.Tensor, atoms: int) -> torch.Tensor:
    """J [P, N, N] float64 from V [P, D]: J_ij = V(only atoms i and j excited)."""
    bit = [1 << (atoms - 1 - i) for i in range(atoms)]
    index = torch.tensor(
        [[bit[i] | bit[j] if i != j else 0 for j in range(atoms)] for i in range(atoms)]
    )
    j = v[:, index.flatten()].reshape(v.shape[0], atoms, atoms).to(torch.float64)
    j[:, range(atoms), range(atoms)] = 0.0
    return j.contiguous()


def _plan(steps: "Steps") -> tuple[list[torch.Tensor], tuple]:
    """The tensors to keep alive through the call, and the scalar arguments."""
    u = steps.u.contiguous()
    v, tau, damping, weights = steps.phases.source
    weights = list(weights)
    index = {c: i for i, c in enumerate(weights)}
    w, b, t, n = (int(s) for s in u.shape[:4])
    cached = getattr(steps.phases, "_native", None)
    if cached is None:
        j = _couplings(v, n)
        gamma = None
        if damping is not None:
            gamma = torch.stack([damping[1 << (n - 1 - i)] for i in range(n)]).to(torch.float64)
            gamma = gamma.contiguous()
        steps.phases._native = cached = (j, gamma)
    j, gamma = cached
    scheme = steps.scheme
    args = (
        n,
        w,
        b,
        t,
        list(steps.weight),
        [index[c] for c in steps.post_weights],
        index[scheme.phases[0]],
        index[scheme.phases[-1]],
        steps.n_sub,
        u.data_ptr(),
        [c * tau for c in weights],
        j.data_ptr(),
        int(j.shape[0]),
        0 if gamma is None else gamma.data_ptr(),
    )
    return [u, j, gamma], args


def forward(steps: "Steps", x: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Steps [start, stop) on x [B, D] in place (natively)."""
    if not x.is_contiguous():
        x = x.contiguous()
    keep, args = _plan(steps)
    _native.forward(x.data_ptr(), *args, start, stop)
    del keep
    return x


def backward(
    steps: "Steps", pair: torch.Tensor, need_u: bool
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """The whole reverse sweep from pair [2, B, D] (psi_bar(T), lambda(T)), in place: the
    cotangents of u (or None) and the pair it ends with, as `adjoint_backward` returns them."""
    pair = pair.contiguous()
    keep, (n, *rest) = _plan(steps)
    grad_u = torch.zeros_like(keep[0]) if need_u else None
    _native.backward(pair.data_ptr(), 0 if grad_u is None else grad_u.data_ptr(), n, *rest)
    del keep
    return grad_u, pair


def native_u(omega: torch.Tensor) -> bool:
    """Whether uᵢ's closed form runs natively for these inputs (float64 on the CPU)."""
    return available() and omega.dtype == torch.float64 and omega.device.type == "cpu"


def _u_args(
    omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    om, de = omega.detach().contiguous(), detuning.detach().contiguous()
    ph = phase.detach().to(torch.float64).expand(omega.shape[:2]).contiguous()
    return om, ph, de


def scheme_u(
    omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor, taus: list[float]
) -> torch.Tensor:
    """`_split.scheme_u`, natively: u [W, B, n_t, N, 2, 2] for τ = taus[w], bitwise the torch
    closed form's values."""
    om, ph, de = _u_args(omega, phase, detuning)
    b, t, n = (int(s) for s in om.shape)
    out = torch.empty(len(taus), b, t, n, 2, 2, dtype=torch.complex128)
    _native.scheme_u(om.data_ptr(), ph.data_ptr(), de.data_ptr(), b, t, n, taus, out.data_ptr())
    return out


class TrackedU(torch.autograd.Function):
    """`_split.tracked_scheme_u`, natively: the same values, and the cotangents of Ω, φ and Δ
    from u's in one loop (no graph is built or rebuilt)."""

    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any,
        omega: torch.Tensor,
        phase: torch.Tensor,
        detuning: torch.Tensor,
        taus: list[float],
    ) -> torch.Tensor:
        ctx.save_for_backward(omega, phase, detuning)
        ctx.taus = taus
        return scheme_u(omega, phase, detuning, taus)

    @staticmethod
    @once_differentiable  # type: ignore[untyped-decorator,unused-ignore]
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        omega, phase, detuning = ctx.saved_tensors
        om, ph, de = _u_args(omega, phase, detuning)
        b, t, n = (int(s) for s in om.shape)
        need = ctx.needs_input_grad
        g_om = torch.zeros_like(om) if need[0] else None
        g_ph = torch.zeros(b, t, dtype=torch.float64) if need[1] else None
        g_de = torch.zeros_like(de) if need[2] else None
        g = grad.to(torch.complex128).contiguous()
        _native.scheme_u_vjp(
            om.data_ptr(),
            ph.data_ptr(),
            de.data_ptr(),
            b,
            t,
            n,
            ctx.taus,
            g.data_ptr(),
            0 if g_om is None else g_om.data_ptr(),
            0 if g_ph is None else g_ph.data_ptr(),
            0 if g_de is None else g_de.data_ptr(),
        )
        if g_ph is not None and phase.shape != g_ph.shape:
            g_ph = g_ph.sum_to_size(phase.shape)
        return g_om, g_ph, g_de, None


def _channel(
    c: Any,
) -> tuple[Any, tuple[int, list[tuple[int, float]], list[tuple[int, float, float]]]]:
    mask = None if c.mask is None else c.mask.to(torch.float64).contiguous()
    pointer = 0 if mask is None else mask.data_ptr()
    return mask, (
        pointer,
        [(int(i), float(w)) for i, w in c.transfers],
        [(int(i), float(k), float(h)) for i, k, h in c.explicit],
    )


def density_forward(
    density: Any,
    x: torch.Tensor,
    u: torch.Tensor,
    half: torch.Tensor,
    pair: Any,
    rows: slice,
    n_sub: int,
) -> torch.Tensor:
    """`_density.Density._forward`, natively: rho [R, D²] through every cell, in place."""
    ends, inner = pair
    x = x.contiguous()
    u = u.to(torch.complex128).contiguous()
    half = half.to(torch.complex128).contiguous()
    m_ends, a_ends = _channel(ends)
    m_inner, a_inner = _channel(inner)
    loss = None
    if density.loss_cell is not None:
        loss = density.loss_cell[rows].to(torch.int64).contiguous()
    _native.dm_forward(
        x.data_ptr(),
        int(x.shape[0]),
        density.atoms,
        u.data_ptr(),
        int(u.shape[1]),
        n_sub,
        half.data_ptr(),
        int(half.shape[0]),
        a_ends,
        a_inner,
        0 if loss is None else loss.data_ptr(),
    )
    del m_ends, m_inner, loss
    return x


def forward_cell(steps: "Steps", x: torch.Tensor, cell: int) -> None:
    """`Steps.cell` natively, on x [B, D] (contiguous) in place: the cell's steps as a run of
    one cell, its first phase before them and its last after."""
    full = steps.u
    steps.u = full[:, :, cell : cell + 1].contiguous()
    try:
        keep, args = _plan(steps)
        _native.forward(x.data_ptr(), *args, 0, steps.per_cell)
    finally:
        steps.u = full
    del keep
