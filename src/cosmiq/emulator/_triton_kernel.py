"""The fused split pass in Triton (WP5, agent A): only the code that can't run without
Triton. Imported only by `_triton.kernels()`, after `_triton.available()` said Triton ≥ 3 is
there; TRITON_INTERPRET=1, when set by then, runs it on the CPU. `_triton.launches` plans the
passes.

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
