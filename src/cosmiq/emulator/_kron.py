"""`torch-kron` (WP2, agent A; plan §2.3): the rotation layer ⊗ᵢ uᵢ, five atoms per GEMM.

The atoms are cut into balanced groups of consecutive atoms, at most `GROUP` each. A group's
2^k x 2^k Kronecker product M_g acts on its bits; the other bits are spectators. One batched
GEMM applies it to every row at once, with no permute copy, by a cyclic layout:

- view the state as [R, Y, K], with the group on the K lowest bits;
- write M_g·ψᵀ, which is [R, K, Y]: the group's bits are now on top, and the next group
  down is the lowest;
- after every group, the bits are back in their order.

The adjoint's reductions ride on the same layout: when group g is lowest, ψ^H·λ over Y is one
[B, K, K] GEMM, and its partial traces give each atom's 2 x 2 (plan §3, audit m1). The inverses
already applied to the other groups don't change it, since they act on both ψ and λ.
"""

import torch

from cosmiq.emulator._precision import CHUNK

GROUP = 5
"""Atoms per GEMM: 32 x 32 matrices."""


def groups(atoms: int, size: int = GROUP) -> list[tuple[int, int]]:
    """Balanced runs of consecutive atoms, as (first atom, count), atom 0's group first."""
    count = -(-atoms // size)
    base, extra = divmod(atoms, count)
    out, start = [], 0
    for g in range(count):
        k = base + (1 if g < extra else 0)
        out.append((start, k))
        start += k
    return out


def kron_factors(u: torch.Tensor, plan: list[tuple[int, int]]) -> list[torch.Tensor]:
    """M_g = u_s ⊗ u_{s+1} ⊗ … for every group, [..., K, K], from u [..., N, 2, 2]. The
    group's first atom is the most significant index, as in the state."""
    out = []
    for start, k in plan:
        m = u[..., start, :, :]
        for t in range(1, k):
            m = torch.einsum("...ij,...kl->...ikjl", m, u[..., start + t, :, :])
            m = m.reshape(*m.shape[:-4], 2 << t, 2 << t)
        out.append(m)
    return out


class Cyclic:
    """A state and a spare buffer, with the views that run a plan's GEMMs between them.

    `state` is [R, D], or [B, 2, D] for the backward sweep's pair (ψ, λ), whose GEMMs then
    take [2B, K, K] matrices. The views are made once, so a step is only its GEMMs."""

    def __init__(self, state: torch.Tensor, plan: list[tuple[int, int]]) -> None:
        self.buffers = (state, torch.empty_like(state))
        self.current = 0
        self.flips = len(plan) % 2
        size = state.shape[-1]
        rows = state.numel() // size
        order = list(range(len(plan) - 1, -1, -1))
        self.gemms: list[list[tuple[int, torch.Tensor, torch.Tensor]]] = []
        self.halves: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        for first in (0, 1):
            gemms, halves = [], []
            for t, g in enumerate(order):
                k = 1 << plan[g][1]
                src = self.buffers[first ^ (t % 2)]
                dst = self.buffers[first ^ ((t + 1) % 2)]
                gemms.append(
                    (g, src.view(rows, size // k, k).transpose(1, 2), dst.view(rows, k, -1))
                )
                if state.dim() == 3:
                    view = src.view(state.shape[0], 2, size // k, k)
                    halves.append((view[:, 0], view[:, 1], view[:, 0].mH))
            self.gemms.append(gemms)
            self.halves.append(halves)

    @property
    def state(self) -> torch.Tensor:
        return self.buffers[self.current]

    def apply(self, mats: list[torch.Tensor], acc: list[torch.Tensor] | None = None) -> None:
        """state ← (⊗_g M_g)·state. With `acc` (pairs only), first adds ψ^H·λ over the
        spectator bits into acc[g] [B, K, K] for every group."""
        for t, (g, src, dst) in enumerate(self.gemms[self.current]):
            if acc is not None:
                psi, lam, psi_h = self.halves[self.current][t]
                reduce_into(acc[g], psi, lam, psi_h)
            torch.bmm(mats[g], src, out=dst)
        self.current ^= self.flips


def reduce_into(
    acc: torch.Tensor, psi: torch.Tensor, lam: torch.Tensor, psi_h: torch.Tensor | None = None
) -> None:
    """acc += ψ^H·λ for [B, Y, K] views, in complex128 (complex64 is widened in chunks).
    `psi_h`, when given, is ψ.mH, made once."""
    if psi.dtype == torch.complex128:
        acc.baddbmm_(psi.mH if psi_h is None else psi_h, lam)
        return
    rows = max(1, CHUNK // psi.shape[-1])
    for start in range(0, psi.shape[1], rows):
        a = psi[:, start : start + rows].to(torch.complex128)
        b = lam[:, start : start + rows].to(torch.complex128)
        acc.baddbmm_(a.mH, b)


def atom_traces(acc: list[torch.Tensor], plan: list[tuple[int, int]]) -> torch.Tensor:
    """Gᵢ = Tr_{≠i}(λ·ψ^H), [B, N, 2, 2], from every group's ψ^H·λ (acc[g] = G_gᵀ)."""
    out = []
    for (_, k), a in zip(plan, acc, strict=True):
        g = a.transpose(-1, -2)
        for t in range(k):
            above, below = 1 << t, 1 << (k - 1 - t)
            view = g.reshape(g.shape[0], above, 2, below, above, 2, below)
            out.append(torch.einsum("bajcakc->bjk", view))
    return torch.stack(out, 1)
