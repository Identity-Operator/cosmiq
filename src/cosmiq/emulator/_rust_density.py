"""`method="density_matrix"` on the `rust` engine (`cosmiq._rs.dm_forward` / `dm_backward`):
rho's evolution and its adjoint, every cell in one native call each.

The same model and step order as `_density.Density`'s torch path, so results agree with
`torch-kron` to rounding. The engine takes the interaction as V's couplings J_ij and the
channels as their rates, never a D²-sized phase or channel array, and works on rho in place.
Rows with their own positions run in the same call.

The gradient is the engine's adjoint: rho at each cell's end, before its losses, is kept (one
[D²] row a cell), and the cotangent runs back through the exact adjoint of each step, the
rotation layers by split's reversible sweep, with rho run back beside it over the cell. With
channels too strong to run back within `GROWTH` (`recomputes`), each cell's input is kept
instead and the cell recomputed from it. It returns u's cotangent (then Ω's, φ's and Δ's
through `_rust.TrackedU`) and rho₀'s (then ψ₀'s through rho₀ = |ψ₀⟩⟨ψ₀|). A second-order
gradient (create_graph) takes the torch path instead, checkpointed per cell.
"""

import math
from typing import TYPE_CHECKING, Any

import torch

from cosmiq import _rs
from cosmiq.emulator import _rust
from cosmiq.emulator._hamiltonian import couplings
from cosmiq.emulator._rust import opt, threads, view

if TYPE_CHECKING:
    from cosmiq.emulator._contracts import Problem
    from cosmiq.emulator._density import Density

C128, F64, I64 = torch.complex128, torch.float64, torch.int64

Args = tuple[int, Any, int, int, float, Any, int, Any, Any, Any]
"""The engine's arguments after rho's row count and before `keep`."""


MAX_ATOMS = 12
"""The most atoms the engine's density kernels take (dm.rs's check): `_density.MAX_ATOMS`, so a
run past it is one that only `unverified=` lets through (DM_SIZE), and it takes torch-kron's path,
as every density_matrix run did before the engine."""


def chosen(atoms: int, backend: str, device: torch.device) -> bool:
    """Whether a density_matrix run of `atoms` atoms takes the engine: the `rust` backend
    (`_rust.chosen`), up to `MAX_ATOMS` atoms."""
    return _rust.chosen(backend, device, C128) and atoms <= MAX_ATOMS


GROWTH = 16.0
"""dm.rs's GROWTH: the most a cell's inverse channels may scale an entry for the adjoint to run
rho back over the cell, Π_i e^{(Γ₁ + max(Γ₁, Γ₁/2 + Γ_φ))·dt} (`Chan::rev`)."""


def recomputes(problem: "Problem") -> bool:
    """Whether the engine's adjoint recomputes every cell (its channels are above `GROWTH`),
    holding n_sub - 1 more rows per row running (`_memory.native_density`). Decided with a
    margin of 1e-9 on the engine's own test, so that rounding in the sum never says no when it
    says yes."""
    channels = problem.channels
    if channels is None:
        return False
    relax = channels.relaxation.detach().to(F64).cpu()
    dephase = channels.dephasing.detach().to(F64).cpu()
    rate = float((relax + torch.maximum(relax, relax / 2 + dephase)).sum())
    return rate * problem.dt > math.log(GROWTH) * (1 - 1e-9)


def _args(
    density: "Density", u: torch.Tensor, n_sub: int, tau: float
) -> tuple[Args, tuple[torch.Tensor | None, ...]]:
    """The engine's arguments after rho's row count (n, u, cells, n_sub, tau, J and its rows,
    the rates, the losses), and the tensors they view, which the caller keeps alive."""
    p = density.problem
    atoms = density.atoms
    channels = p.channels
    zeros = torch.zeros(atoms, dtype=F64)
    relax = zeros if channels is None else channels.relaxation.detach().to(F64).cpu()
    dephase = zeros if channels is None else channels.dephasing.detach().to(F64).cpu()
    j = couplings(p.positions, p.c6).to(F64).contiguous()
    loss = None if density.loss_cell is None else density.loss_cell.to(I64).contiguous()
    return (
        atoms,
        view(u),
        int(u.shape[1]),
        n_sub,
        tau,
        view(j),
        int(j.shape[0]),
        view(relax.contiguous()),
        view(dephase.contiguous()),
        opt(loss),
    ), (j, relax, dephase, loss)


def _u(u: torch.Tensor) -> torch.Tensor:
    return u.detach().to(C128).resolve_conj().contiguous()


def _run(
    density: "Density",
    rho: torch.Tensor,
    u: torch.Tensor,
    n_sub: int,
    tau: float,
    keep: torch.Tensor | None,
) -> torch.Tensor:
    """rho(T) [B, D²] from rho₀ [B, D²] by one engine call; `keep` ([cells + 1, B, D²] or None)
    is written with each cell's input and rho(T) for the adjoint."""
    x = rho.detach().to(C128).clone().contiguous()
    args, alive = _args(density, _u(u), n_sub, tau)
    threads()
    _rs.dm_forward(view(x), int(x.shape[0]), *args, opt(keep))
    del alive
    return x


def _keep(rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """The adjoint's checkpoints for rho [B, D²] and u [B, n_t, ...]: [n_t + 1, B, D²]."""
    return torch.empty(int(u.shape[1]) + 1, rho.shape[0], rho.shape[1], dtype=C128)


def forward(
    density: "Density", rho: torch.Tensor, u: torch.Tensor, n_sub: int, tau: float
) -> torch.Tensor:
    """rho(T) [B, D²] from rho₀ [B, D²] (`Density.run`, natively, without autograd): u is
    [B, n_t, 2N, 2, 2] (uᵢ, then ūᵢ)."""
    return _run(density, rho, u, n_sub, tau, None)


Kept = tuple[int, torch.Tensor, torch.Tensor]
"""A forward run's (n_sub, rho(T), its checkpoints), for `evolve` to reuse."""


def forward_kept(
    density: "Density",
    rho: torch.Tensor,
    u: torch.Tensor,
    n_sub: int,
    tau: float,
    keep: torch.Tensor | None,
) -> Kept:
    """`forward`, keeping the adjoint's checkpoints (in `keep` when given, a previous run's
    buffer, else a new one): a gradient run's error-control probe (`Density.run`)."""
    keep = _keep(rho, u) if keep is None else keep
    return n_sub, _run(density, rho, u, n_sub, tau, keep), keep


def evolve(
    density: "Density",
    u: torch.Tensor,
    rho: torch.Tensor,
    n_sub: int,
    tau: float,
    kept: Kept | None = None,
) -> torch.Tensor:
    """rho(T) [B, D²] with the engine's adjoint as its backward (`Density.tracked`). `kept`: a
    probe's run (`forward_kept`); at this n_sub its rho(T) and checkpoints are this run's
    (the same inputs, so the same bits), otherwise its buffer is reused."""
    out: torch.Tensor = _Evolve.apply(u, rho, density, n_sub, tau, kept)  # type: ignore[no-untyped-call,unused-ignore]
    return out


class _Evolve(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any,
        u: torch.Tensor,
        rho: torch.Tensor,
        density: "Density",
        n_sub: int,
        tau: float,
        kept: Kept | None,
    ) -> torch.Tensor:
        # `Density.tracked` calls this only when u or rho is tracked: a backward may follow,
        # so each cell's input row, and rho(T), are kept for it
        if kept is not None and kept[0] == n_sub:
            _, x, keep = kept
        else:
            keep = _keep(rho, u) if kept is None else kept[2]
            x = _run(density, rho, u, n_sub, tau, keep)
        ctx.density, ctx.n_sub, ctx.tau = density, n_sub, tau
        ctx.save_for_backward(u, rho, keep)
        return x

    @staticmethod
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        u, rho, keep = ctx.saved_tensors
        density, n_sub, tau = ctx.density, ctx.n_sub, ctx.tau
        need = ctx.needs_input_grad[:2]
        if torch.is_grad_enabled():  # create_graph: torch's checkpointed path, differentiable again
            with torch.enable_grad():
                out = density.autograd(u, rho, n_sub)
                wanted = [t for t, n in zip((u, rho), need, strict=True) if n]
                grads = iter(torch.autograd.grad(out, wanted, grad, create_graph=True))
            first, second = (next(grads) if n else None for n in need)
            return first, second, None, None, None, None
        uc = _u(u)
        lam = grad.detach().to(C128).resolve_conj().clone().contiguous()
        grad_u = torch.empty_like(uc) if need[0] else None
        args, alive = _args(density, uc, n_sub, tau)
        threads()
        _rs.dm_backward(view(lam), opt(grad_u), int(lam.shape[0]), *args, view(keep))
        del alive
        return grad_u, (lam if need[1] else None), None, None, None, None
