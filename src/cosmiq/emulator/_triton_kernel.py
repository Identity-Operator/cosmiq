"""The fused split pass and the backward's reductions in Triton (WP5, agent A; Stage 6a, agent
B): only the code that can't run without Triton. Imported only by `_triton.kernels()`, after
`_triton.available()` said Triton ≥ 3 is there; TRITON_INTERPRET=1, when set by then, runs it
on the CPU. `_triton.launches` plans the passes, `_triton.reduce_launch` the reductions.

From bench/linux/speed/sv_triton.py (ours), with its bug fixed: Triton turns a constexpr
expression assigned to a local name into a tensor, so the prototype's `T = 1 << (K + C)`
couldn't feed `tl.arange`. Here T is a constexpr argument, and every other shape is written
inline where it's used.

Tile layout: a tile has T = 2^(K+C) amplitudes, with flat index e = t·2^C + c. t runs over the
target bits [S, S+K) and c over the C lowest bits, which are contiguous in memory. Program
axis 0 enumerates the remaining bits; axis 1 is a group of `per` rows, which the program loops
over (shared phases are loaded once for the whole group).
"""

import importlib
from typing import TYPE_CHECKING, Any

import torch

triton: Any = importlib.import_module("triton")
tl: Any = importlib.import_module("triton.language")

if TYPE_CHECKING:
    constexpr = int
else:
    constexpr = tl.constexpr
"""The annotation that makes Triton treat an argument as a compile-time constant. It must be
the real `tl.constexpr`: the interpreter (TRITON_INTERPRET=1) doesn't read string annotations."""


# Runtime arguments carry no annotation: Triton's compiler resolves annotations as globals, and
# `Any` isn't one it may read. Only the constexprs are annotated.
def _split_pass(  # type: ignore[no-untyped-def]
    x_ptr,
    pre_ptr,
    post_ptr,
    u_ptr,
    rows,
    size,
    atoms,
    per,
    phase_stride,
    S: constexpr,  # noqa: N803
    K: constexpr,  # noqa: N803
    C: constexpr,  # noqa: N803
    T: constexpr,  # noqa: N803
    PRE: constexpr,  # noqa: N803
    POST: constexpr,  # noqa: N803
    SHARED: constexpr,  # noqa: N803
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    b0 = tl.program_id(1) * per
    b1 = tl.minimum(b0 + per, rows)
    low = pid & ((1 << (S - C)) - 1)
    high = pid >> (S - C)
    base = (high << (S + K)) | (low << C)
    e = tl.arange(0, T).to(tl.int64)
    idx = base + ((e >> C) << S) + (e & ((1 << C) - 1))
    two = tl.arange(0, 2).to(tl.int64)
    pair = (idx * 2)[:, None] + two[None, :]
    if SHARED:
        if PRE:
            ar, ai = tl.split(tl.load(pre_ptr + pair))
        if POST:
            br, bi = tl.split(tl.load(post_ptr + pair))
    for b in range(b0, b1):
        row = tl.cast(b, tl.int64)
        offs = row * size * 2 + pair
        xr, xi = tl.split(tl.load(x_ptr + offs))
        if PRE:
            if not SHARED:
                ar, ai = tl.split(tl.load(pre_ptr + row * phase_stride * 2 + pair))
            xr, xi = xr * ar - xi * ai, xr * ai + xi * ar
        for j in tl.static_range(K):
            ub = u_ptr + (row * atoms + S + j) * 8
            u00r = tl.load(ub + 0)
            u00i = tl.load(ub + 1)
            u01r = tl.load(ub + 2)
            u01i = tl.load(ub + 3)
            u10r = tl.load(ub + 4)
            u10i = tl.load(ub + 5)
            u11r = tl.load(ub + 6)
            u11i = tl.load(ub + 7)
            # Bit C + j of e: (outer, 2, inner), then split into its g and r halves.
            gr, rr = tl.split(
                tl.permute(tl.reshape(xr, (T >> (C + j + 1), 2, 1 << (C + j))), (0, 2, 1))
            )
            gi, ri = tl.split(
                tl.permute(tl.reshape(xi, (T >> (C + j + 1), 2, 1 << (C + j))), (0, 2, 1))
            )
            ngr = u00r * gr - u00i * gi + u01r * rr - u01i * ri
            ngi = u00r * gi + u00i * gr + u01r * ri + u01i * rr
            nrr = u10r * gr - u10i * gi + u11r * rr - u11i * ri
            nri = u10r * gi + u10i * gr + u11r * ri + u11i * rr
            xr = tl.reshape(tl.permute(tl.join(ngr, nrr), (0, 2, 1)), (T,))
            xi = tl.reshape(tl.permute(tl.join(ngi, nri), (0, 2, 1)), (T,))
        if POST:
            if not SHARED:
                br, bi = tl.split(tl.load(post_ptr + row * phase_stride * 2 + pair))
            xr, xi = xr * br - xi * bi, xr * bi + xi * br
        tl.store(x_ptr + offs, tl.join(xr, xi))


split_pass: Any = triton.jit(_split_pass)


def fused_step(
    x: torch.Tensor,
    u_bits: torch.Tensor,
    pre: torch.Tensor | None,
    post: torch.Tensor,
    launches: list[Any],
) -> None:
    """`_triton.fused_step`'s launches: the float views, then one kernel call per pass."""
    rows, size = x.shape
    atoms = u_bits.shape[1]
    shared = post.shape[0] == 1
    real = torch.view_as_real(x)
    factors = torch.view_as_real(u_bits)
    after = torch.view_as_real(post)
    before = after if pre is None else torch.view_as_real(pre)
    for launch in launches:
        split_pass[launch.grid](
            real,
            before,
            after,
            factors,
            rows,
            size,
            atoms,
            launch.per,
            0 if shared else size,
            S=launch.s,
            K=launch.k,
            C=launch.c,
            T=1 << (launch.k + launch.c),
            PRE=launch.pre,
            POST=launch.post,
            SHARED=shared,
            num_warps=launch.warps,
        )


# --- the backward sweep's reductions (contracts §A3) ------------------------------------------
#
# A group's views of the pair are [B, Y, K] complex, so a spectator row y is 2K contiguous
# floats (re, im interleaved). One real GEMM over a tile of rows, R = Λᵀ·Ψ̄ on those float rows,
# holds all four real products: R[2j + a, 2k + c] = Σ_y λ[y, j]_a·ψ̄[y, k]_c (a, c: re 0, im 1),
# so G[j, k] = (R00 - R11) + i·(R01 + R10): tl.dot over tiles of BLOCK rows in float32 (ieee, no
# TF32), an outer product a row in float64. One program sums one run of rows; its partial goes to
# its own slot of `part` [B, runs, K, K], and torch sums the runs (`_triton._TritonReduction`).
# DIRECT (a single run): `part` is the complex128 accumulator [B, K, K], and the program adds to it.


def _reduce_runs(  # type: ignore[no-untyped-def]
    psi_ptr,
    lam_ptr,
    part_ptr,
    rows,
    run,
    runs,
    K: constexpr,  # noqa: N803
    KP: constexpr,  # noqa: N803
    BLOCK: constexpr,  # noqa: N803
    WIDE: constexpr,  # noqa: N803
    DIRECT: constexpr,  # noqa: N803
) -> None:
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    first = r * run
    end = first + run
    col = tl.arange(0, 2 * KP).to(tl.int64)
    keep = col < 2 * K
    if WIDE:
        # Triton 3.4 has no float64 tl.dot, and on an RTX 3090 the float64 rate bounds either
        # form: an outer product a spectator row, each loaded in the layout it's used in.
        acc = tl.zeros((2 * KP, 2 * KP), dtype=tl.float64)
        for y in range(first, end):
            at = (b * rows + y) * (2 * K)
            lam_col = tl.load(lam_ptr + at + col[:, None], mask=keep[:, None], other=0.0)
            psi_row = tl.load(psi_ptr + at + col[None, :], mask=keep[None, :], other=0.0)
            acc += lam_col * psi_row
    else:
        acc = tl.zeros((2 * KP, 2 * KP), dtype=tl.float32)
        for y0 in range(0, run, BLOCK):
            y = first + y0 + tl.arange(0, BLOCK).to(tl.int64)
            offs = ((b * rows + y) * (2 * K))[:, None] + col[None, :]
            mask = (y < end)[:, None] & keep[None, :]
            psi = tl.load(psi_ptr + offs, mask=mask, other=0.0)
            lam = tl.load(lam_ptr + offs, mask=mask, other=0.0)
            acc = tl.dot(tl.trans(lam), psi, acc, input_precision="ieee")
    # [j, a, k, c] -> [j, k, a, c]: split c (the last), then a.
    quad = tl.permute(tl.reshape(acc, (KP, 2, KP, 2)), (0, 2, 1, 3))
    c0, c1 = tl.split(quad)
    r00, r10 = tl.split(c0)
    r01, r11 = tl.split(c1)
    j = tl.arange(0, KP).to(tl.int64)
    entry = (j * K)[:, None] + j[None, :]
    slot = ((b * runs + r) * (K * K) + entry) * 2
    inside = (j < K)[:, None] & (j < K)[None, :]
    re = r00 - r11
    im = r01 + r10
    if DIRECT:
        re = re.to(tl.float64) + tl.load(part_ptr + slot, mask=inside, other=0.0)
        im = im.to(tl.float64) + tl.load(part_ptr + slot + 1, mask=inside, other=0.0)
    tl.store(part_ptr + slot, re, mask=inside)
    tl.store(part_ptr + slot + 1, im, mask=inside)


reduce_runs: Any = triton.jit(_reduce_runs)


def reduction(psi_bar: torch.Tensor, lam: torch.Tensor, part: torch.Tensor, launch: Any) -> None:
    """`_triton._TritonReduction`'s launch: part[b, r] ← Σ_{y in run r} λ[b, y]ᵀ·ψ̄[b, y] for
    the group's [B, Y, K] views (contiguous, one complex dtype) into part [B, runs, K, K]; with
    `launch.direct` (one run), part[b] += that sum instead, part being the complex128 [B, K, K]
    accumulator."""
    reduce_runs[launch.grid](
        torch.view_as_real(psi_bar),
        torch.view_as_real(lam),
        torch.view_as_real(part),
        launch.rows,
        launch.run,
        launch.grid[0],
        K=launch.width,
        KP=launch.padded,
        BLOCK=launch.block,
        WIDE=launch.wide,
        DIRECT=launch.direct,
        num_warps=launch.warps,
    )


def _group_traces(  # type: ignore[no-untyped-def]
    g_ptr,
    out_ptr,
    atoms,
    start,
    K: constexpr,  # noqa: N803
    BITS: constexpr,  # noqa: N803
) -> None:
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, K)
    above = i[:, None]
    below = i[None, :]
    offs = (row * (K * K) + above * K + below) * 2
    gr = tl.load(g_ptr + offs)
    gi = tl.load(g_ptr + offs + 1)
    other = above ^ below
    for t in tl.static_range(BITS):
        # Atom t of the group is bit BITS - 1 - t: the group's first atom is its top bit.
        bit = BITS - 1 - t
        same = (other | (1 << bit)) == (1 << bit)
        row_bit = (above >> bit) & 1
        col_bit = (below >> bit) & 1
        for a in tl.static_range(2):
            for c in tl.static_range(2):
                take = same & (row_bit == a) & (col_bit == c)
                re = tl.sum(tl.sum(tl.where(take, gr, 0.0), axis=1), axis=0)
                im = tl.sum(tl.sum(tl.where(take, gi, 0.0), axis=1), axis=0)
                at = ((row * atoms + start + t) * 4 + a * 2 + c) * 2
                tl.store(out_ptr + at, re)
                tl.store(out_ptr + at + 1, im)


group_traces: Any = triton.jit(_group_traces)


def traces(groups: list[torch.Tensor], plan: list[tuple[int, int]], out: torch.Tensor) -> None:
    """`_triton.TritonBackend.traces`'s launches: out [R, N, 2, 2] ← each group's per-atom
    partial traces of its G_g [R, K, K] (complex128, contiguous), one program per row."""
    rows, atoms = out.shape[0], out.shape[1]
    real = torch.view_as_real(out)
    for (start, k), g in zip(plan, groups, strict=True):
        group_traces[(rows,)](torch.view_as_real(g), real, atoms, start, K=1 << k, BITS=k)
