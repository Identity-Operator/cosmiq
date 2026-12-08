"""`torch-kron` (WP2, agent A; plan §2.3): the rotation layer ⊗ᵢ uᵢ, five atoms per GEMM.

The atoms are cut into balanced groups of consecutive atoms, at most `GROUP` each. A group's
2^k x 2^k Kronecker product M_g acts on its bits; the other bits are spectators. One batched
GEMM applies it to every row at once, with no permute copy, by a cyclic layout:

- view the state as [R, Y, K], with the group on the K lowest bits;
- write M_g·ψᵀ, which is [R, K, Y]: the group's bits are now on top, and the next group
  down is the lowest;
- after every group, the bits are back in their order.

The adjoint's reductions ride on the same layout: when group g is lowest, λᵀ·ψ̄ over Y is one
[B, K, K] GEMM, and its partial traces give each atom's 2 x 2 (plan §3, audit m1). The inverses
already applied to the other groups don't change it, since they act on both ψ and λ. The
sweep carries ψ̄, the conjugated state, so that GEMM has no conjugate operand to copy.
"""

import functools
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

import torch

GROUP = 5
"""Atoms per GEMM: 32 x 32 matrices."""
REDUCE_ROWS = 1024
"""complex64 reductions add up this many amplitudes in float32 before the float64 sum."""


def groups(atoms: int, size: int = GROUP) -> list[tuple[int, int]]:
    """Balanced runs of consecutive atoms, as (first atom, count), atom 0's group first. The
    plan depends on `atoms` and `size` alone, so it's made once per process (0.2.0 C1-c); each
    call gets a list of its own."""
    return list(_groups(atoms, size))


@functools.cache
def _groups(atoms: int, size: int) -> tuple[tuple[int, int], ...]:
    count = -(-atoms // size)
    base, extra = divmod(atoms, count)
    out, start = [], 0
    for g in range(count):
        k = base + (1 if g < extra else 0)
        out.append((start, k))
        start += k
    return tuple(out)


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


def kron_blocks(
    u: torch.Tensor,
    plan: list[tuple[int, int]],
    dtype: torch.dtype,
    order: Sequence[int] | None = None,
) -> list[torch.Tensor]:
    """`kron_factors`' M_g in `dtype`, bitwise, for operands (no autograd), with u's leading
    dims laid out in `order` (by default u's own): group g's [*lead[order], K, K], contiguous.

    The same products in the same order as `kron_factors`' einsums, built with fewer ops: the
    groups of one size (a balanced plan has at most two sizes) at once, a group's last product
    written straight into its place in the result, and one cast per size. Each product is one
    elementwise complex multiply, whose loop runs over two entries whatever the batch, so the
    batching doesn't move a bit (`tests/emulator/test_kron.py` holds it to `torch.equal`).
    Peak bytes per result entry: its complex128 product and a quarter for the product it's made
    from, and the cast when `dtype` is complex64; no reordered copy."""
    lead = tuple(u.shape[:-3])
    n = len(lead)
    layout = tuple(range(n)) if order is None else tuple(order)
    shape = [lead[d] for d in layout]
    # A dim d of u's leading dims sits at 1 + layout.index(d) in a buffer [G, *shape, ...].
    to_lead = [1 + layout.index(d) for d in range(n)]
    out: list[torch.Tensor] = []
    first = 0
    while first < len(plan):
        start, k = plan[first]
        count = 1
        while first + count < len(plan) and plan[first + count][1] == k:
            count += 1
        size = 1 << k
        buf = torch.empty(count, *shape, size, size, dtype=u.dtype, device=u.device)
        x = u[..., start : start + count * k, :, :].unflatten(-3, (count, k))  # [*lead, G, k, 2, 2]
        if k == 1:
            buf.view(count, *shape, 2, 2).permute(*to_lead, 0, n + 1, n + 2).copy_(x[..., 0, :, :])
        else:
            m = x[..., 0, :, :]
            for t in range(1, k):
                a, b = m[..., :, None, :, None], x[..., t, None, :, None, :]
                if t < k - 1:
                    m = (a * b).reshape(*lead, count, 2 << t, 2 << t)
                    continue
                half = size >> 1
                into = buf.view(count, *shape, half, 2, half, 2)
                torch.mul(a, b, out=into.permute(*to_lead, 0, *range(n + 1, n + 5)))
            del m
        if dtype != buf.dtype:
            buf = buf.to(dtype)
        out.extend(buf.unbind(0))
        first += count
    return out


class Reduction(Protocol):
    """G_g += λᵀ·ψ̄ over one group's spectator bits, from its [B, Y, K] views of the pair."""

    def into(self, acc: torch.Tensor) -> None:
        """Add this layer's G_g [B, K, K] to `acc` (complex128)."""


class Cyclic:
    """A state and a spare buffer, with the views that run a plan's GEMMs between them.

    `state` is [R, D], or [2, B, D] for the backward sweep's pair (ψ̄, λ), whose GEMMs then
    take [2B, K, K] matrices (ψ̄'s rows first). The views are made once, so a step is only its
    GEMMs, and for the pair its reductions: `reduction(ψ̄, λ)` per group and layout, from the
    group's [B, Y, K] views (torch-kron's `_Reduction`, or `_triton`'s kernel)."""

    def __init__(
        self,
        state: torch.Tensor,
        plan: list[tuple[int, int]],
        reduction: Callable[[torch.Tensor, torch.Tensor], Reduction] | None = None,
    ) -> None:
        make = _Reduction if reduction is None else reduction
        self.buffers = (state, torch.empty_like(state))
        self.current = 0
        self.flips = len(plan) % 2
        size = state.shape[-1]
        rows = state.numel() // size
        order = list(range(len(plan) - 1, -1, -1))
        self.gemms: list[list[tuple[int, torch.Tensor, torch.Tensor]]] = []
        self.reductions: list[list[Reduction]] = []
        for first in (0, 1):
            gemms, reductions = [], []
            for t, g in enumerate(order):
                k = 1 << plan[g][1]
                src = self.buffers[first ^ (t % 2)]
                dst = self.buffers[first ^ ((t + 1) % 2)]
                gemms.append(
                    (g, src.view(rows, size // k, k).transpose(1, 2), dst.view(rows, k, -1))
                )
                if state.dim() == 3:
                    view = src.view(2, state.shape[1], size // k, k)
                    reductions.append(make(view[0], view[1]))
            self.gemms.append(gemms)
            self.reductions.append(reductions)

    @property
    def state(self) -> torch.Tensor:
        return self.buffers[self.current]

    def apply(self, mats: list[torch.Tensor], acc: list[torch.Tensor] | None = None) -> None:
        """state ← (⊗_g M_g)·state. With `acc` (pairs only), first adds λᵀ·ψ̄ over the
        spectator bits into acc[g] [B, K, K] for every group."""
        for t, (g, src, dst) in enumerate(self.gemms[self.current]):
            if acc is not None:
                self.reductions[self.current][t].into(acc[g])
            torch.bmm(mats[g], src, out=dst)
        self.current ^= self.flips

    def layers(
        self,
        steps: Iterable[tuple[Sequence[torch.Tensor], torch.Tensor]],
        pre: torch.Tensor | None = None,
    ) -> None:
        """For each (mats, post) in turn, `apply(mats)` and then state ← post·state; with
        `pre`, state ← pre·state first. The same kernels on the same buffers in the same order
        as those calls (0.2.0 C1-d), in one loop, with one and two groups written out."""
        bmm, buffers, cur = torch.bmm, self.buffers, self.current
        if pre is not None:
            buffers[cur].mul_(pre)
        plans = self.gemms
        if len(plans[0]) == 1:  # one group: the buffers alternate
            (_, src0, dst0), (_, src1, dst1) = plans[0][0], plans[1][0]
            sources, targets = (src0, src1), (dst0, dst1)
            phased = (buffers[1].mul_, buffers[0].mul_)
            for mats, post in steps:
                bmm(mats[0], sources[cur], out=targets[cur])
                phased[cur](post)
                cur ^= 1
        elif len(plans[0]) == 2:  # two groups: back in the same buffer after each layer
            (g1, src1, dst1), (g2, src2, dst2) = plans[cur]
            phase = buffers[cur].mul_
            for mats, post in steps:
                bmm(mats[g1], src1, out=dst1)
                bmm(mats[g2], src2, out=dst2)
                phase(post)
        else:
            flips = self.flips
            for mats, post in steps:
                for g, src, dst in plans[cur]:
                    bmm(mats[g], src, out=dst)
                cur ^= flips
                buffers[cur].mul_(post)
        self.current = cur


class _Reduction:
    """G_g += λᵀ·ψ̄ for one group's [B, Y, K] views: one GEMM, with no conjugate operand.

    complex128 accumulates in place. complex64 multiplies in float32 over runs of
    `REDUCE_ROWS` amplitudes, and sums the runs' results in float64: one GEMM and one sum,
    not a widened copy of the states."""

    def __init__(self, psi_bar: torch.Tensor, lam: torch.Tensor) -> None:
        batch, rows, k = psi_bar.shape
        self.wide = psi_bar.dtype == torch.complex128
        if self.wide:
            self.lam_t, self.psi_bar = lam.transpose(1, 2), psi_bar
            return
        run = min(rows, REDUCE_ROWS)
        self.runs = rows // run
        self.lam_t = lam.reshape(batch * self.runs, run, k).transpose(1, 2)
        self.psi_bar = psi_bar.reshape(batch * self.runs, run, k)
        self.part = torch.empty(batch * self.runs, k, k, dtype=psi_bar.dtype, device=psi_bar.device)
        self.shape = (batch, self.runs, k, k)

    def into(self, acc: torch.Tensor) -> None:
        if self.wide:
            acc.baddbmm_(self.lam_t, self.psi_bar)
            return
        torch.bmm(self.lam_t, self.psi_bar, out=self.part)
        if self.runs == 1:
            acc += self.part
        else:
            acc += self.part.view(self.shape).sum(1, dtype=torch.complex128)


def atom_traces(acc: list[torch.Tensor], plan: list[tuple[int, int]]) -> torch.Tensor:
    """Gᵢ = Tr_{≠i}(λ·ψ^H), [R, N, 2, 2], from every group's accumulated G_g [R, K, K]."""
    out = []
    for (_, k), g in zip(plan, acc, strict=True):
        rows = g.shape[0]
        for t in range(k):
            above, below = 1 << t, 1 << (k - 1 - t)
            view = g.view(rows, above, 2, below, above, 2, below)
            # The diagonal over the other atoms' indices, summed: [R, 2, 2].
            diagonal = torch.diagonal(torch.diagonal(view, dim1=1, dim2=4), dim1=2, dim2=4)
            out.append(diagonal.sum((-1, -2)))
    return torch.stack(out, 1)
