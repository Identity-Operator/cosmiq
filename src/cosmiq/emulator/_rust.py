"""`rust`: the split engine's step sequence and adjoint sweep in one native call each
(`cosmiq._rs`, the compiled engine that ships in every wheel).

Same model and step order as `Steps.forward` and `_adjoint._Sweep`, so results agree with
`torch-kron` to rounding. The native path takes the interaction as V's couplings J_ij (and the
damping's rates), never a D-sized phase array, and works on the state in place: a forward run
holds the state alone, a backward sweep the pair. Only complex128 on the CPU, N >= 2, takes it;
any other case, a forward pass with a per-step callback (checkpointing) and the per-cell path of
open problems run on `torch-kron`'s operands, which this backend inherits.
"""

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from cosmiq import _rs
from cosmiq.emulator._split import KronBackend, Source

if TYPE_CHECKING:
    from cosmiq.emulator._split import Steps

NAME = "rust"


def view(t: torch.Tensor) -> "np.ndarray[Any, Any]":
    """A CPU tensor's memory as a numpy array, with no copy: what `cosmiq._rs` takes. The engine
    checks its dtype, C-contiguity and length against the call's sizes, so a tensor that isn't
    contiguous is refused there rather than read wrongly; callers make it contiguous first."""
    return t.detach().numpy()


def opt(t: torch.Tensor | None) -> "np.ndarray[Any, Any] | None":
    return None if t is None else view(t)


def threads() -> None:
    """The engine's next calls on this thread run at torch's intra-op count, so `threads=`,
    `threads="auto"`'s table and OMP_NUM_THREADS apply to them as to torch."""
    _rs.set_threads(torch.get_num_threads())


def native(x: torch.Tensor) -> bool:
    """Whether a state of this dtype, device and size runs natively."""
    return x.dtype == torch.complex128 and x.device.type == "cpu" and x.shape[-1] >= 4


def chosen(backend: str, device: torch.device, dtype: torch.dtype) -> bool:
    """Whether a run with this `backend` option on `device` in `dtype` takes the native
    engine: "rust", or "auto" on the CPU in complex128."""
    return backend == NAME or (
        backend == "auto" and device.type == "cpu" and dtype == torch.complex128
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


# The plan's arguments to _rs.forward and _rs.backward, after the state (and backward's grad_u)
# and before forward's range.
Args = tuple[
    int, int, int, int, list[int], list[int], int, int, int, Any, list[float], Any, int, Any
]


def _plan(steps: "Steps") -> tuple[torch.Tensor, Args]:
    """u (contiguous, kept alive by the caller) and the engine's arguments after the state."""
    u = steps.u.contiguous()
    src = cast(Source, steps.phases.source)  # fused steps always have one
    weights = list(src.weights)
    index = {c: i for i, c in enumerate(weights)}
    w, b, t, n = (int(s) for s in u.shape[:4])
    if steps.phases.native is None:
        j = _couplings(src.v, n)
        gamma = None
        if src.damping is not None:
            damping = src.damping
            gamma = torch.stack([damping[1 << (n - 1 - i)] for i in range(n)]).to(torch.float64)
            gamma = gamma.contiguous()
        steps.phases.native = (j, gamma)
    j, gamma = steps.phases.native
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
        view(u),
        [c * src.tau for c in weights],
        view(j),
        int(j.shape[0]),
        opt(gamma),
    )
    return u, args


def forward(steps: "Steps", x: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Steps [start, stop) on x [B, D] in place (natively)."""
    if not x.is_contiguous():
        x = x.contiguous()
    _, args = _plan(steps)
    threads()
    _rs.forward(view(x), *args, start, stop)
    return x


def backward(
    steps: "Steps", pair: torch.Tensor, need_u: bool
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """The whole reverse sweep from pair [2, B, D] (psi_bar(T), lambda(T)), in place: the
    cotangents of u (or None) and the pair it ends with, as `adjoint_backward` returns them."""
    pair = pair.contiguous()
    u, args = _plan(steps)
    grad_u = torch.zeros_like(u) if need_u else None
    threads()
    _rs.backward(view(pair), opt(grad_u), *args)
    return grad_u, pair


def native_u(omega: torch.Tensor, phase: torch.Tensor) -> bool:
    """Whether uᵢ's closed form can run natively for these inputs (float64 on the CPU)."""
    doubles = omega.dtype == torch.float64 and phase.dtype == torch.float64
    return doubles and omega.device.type == "cpu"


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
    _rs.scheme_u(view(om), view(ph), view(de), b, t, n, taus, view(out))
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
        outs = (opt(g_om), opt(g_ph), opt(g_de))
        _rs.scheme_u_vjp(view(om), view(ph), view(de), b, t, n, ctx.taus, view(g), *outs)
        if g_ph is not None and phase.shape != g_ph.shape:
            g_ph = g_ph.sum_to_size(phase.shape)
        return g_om, g_ph, g_de, None


def _channel(c: Any) -> tuple[Any, list[tuple[int, float]], list[tuple[int, float, float]]]:
    mask = None if c.mask is None else view(c.mask.to(torch.float64).contiguous())
    return (
        mask,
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
    u = u.to(torch.complex128).resolve_conj().contiguous()
    half = half.to(torch.complex128).contiguous()
    loss = None
    if density.loss_cell is not None:
        loss = density.loss_cell[rows].to(torch.int64).contiguous()
    threads()
    _rs.dm_forward(
        view(x),
        int(x.shape[0]),
        density.atoms,
        view(u),
        int(u.shape[1]),
        n_sub,
        view(half),
        int(half.shape[0]),
        _channel(ends),
        _channel(inner),
        opt(loss),
    )
    return x


def forward_cell(steps: "Steps", x: torch.Tensor, cell: int) -> None:
    """`Steps.cell` natively, on x [B, D] (contiguous) in place: the cell's steps as a run of
    one cell, its first phase before them and its last after."""
    full = steps.u
    steps.u = full[:, :, cell : cell + 1].contiguous()
    try:
        _, args = _plan(steps)
        threads()
        _rs.forward(view(x), *args, 0, steps.per_cell)
    finally:
        steps.u = full
