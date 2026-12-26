"""`space="tensor"`'s time evolution (Stage 8.2, contracts B1): symmetric two-site TDVP on the
emulator's 20 ns cells (Haegeman et al. 2011 and 2016; Lubich, Oseledets & Vandereycken 2015;
Paeckel et al. 2019).

**A cell** takes H at its midpoint (`_tensor_mpo.at`) and runs `n_sub` substeps of τ = dt/n_sub.
A substep is one sweep pair, each with τ/2: left to right, each pair (j, j+1) evolves forward
by τ/2, is split by the SVD (`_tensor_svd`, truncated: s_i/s_1 >= 1e-10, at most χ values,
renormalised), and its right site evolves backward by τ/2 (but at the last pair); then right
to left, the mirror image. The state starts each substep right-canonical with its centre at
site 0, and ends it so.

**Local exponentials** are Lanczos (Hochbruck & Lubich 1997), stopped once the residual
estimate β_m·|[e^{-iτT_m}]_{m,1}| is at most 1e-12, with m <= 40; at m = 40 the run carries on
up to `LANCZOS_REFUSE`, warned about and reported, and above it is refused (TN_LANCZOS). No
reorthogonalisation (as TeNPy's default). The estimate's entry comes from the engine's
tridiagonal exponential (`_tail`), accurate relative to its own size. A forward run, without
autograd, builds the basis in place and takes its coefficients from that same exponential
(`_expm_plain`); a gradient run's are torch's matrix_exp, differentiable (`_expm_autograd`).
Where the bonds are large, H_eff takes L·W and W·R by their physical blocks (`_left`,
`_right`: every MPO block but the single-atom term is diagonal in the physical index), through
torch's matrix products either way.

**Gradients** are reverse-mode autograd through this discrete map, each cell under
`torch.utils.checkpoint` (as `_blockade.py`). A cell's first call records its trace (every
Lanczos length and kept rank, in call order); the checkpoint's recompute replays it, so the
backward differentiates the very map the forward ran.

**The trace** (`Trace`) is also the frozen replay of contracts B1 (M3): a run given a trace
uses exactly its lengths and ranks, with no tolerance stop and no cutoff decision; the exits'
finite differences replay the central run's.

**The guard:** a run whose summed discarded weight passes w_max = 1e-6 raises TN_TRUNCATION.
The weight is a diagnostic, not an error bound or estimate (D64).
"""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from cosmiq import _rs
from cosmiq._errors import refuse
from cosmiq.emulator import _tensor, _tensor_mpo, _tensor_svd

C128, F64 = torch.complex128, torch.float64
LANCZOS_TOL = 1e-12
"""The Lanczos residual estimate at which a local exponential stops."""
LANCZOS_MAX = 40
"""The most Lanczos vectors per local exponential."""
LANCZOS_REFUSE = 20 * 3.441643285379835e-09
"""A stop at m = 40 above this residual is refused (TN_LANCZOS): 20 times the worst passing
stop recorded among the graded runs. Between 1e-12 and this, the run warns. A convergence
guard: the accuracy claims rest on E2 and E3 at the tested programs, not on the residual."""
W_MAX = 1e-6
"""The summed discarded weight above which a run raises TN_TRUNCATION."""
N_SUB = 1
"""Substeps per 20 ns cell, frozen by the probe (contracts B4)."""

Apply = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class CellTrace:
    """One cell's discrete choices, in call order: Lanczos lengths and kept ranks."""

    lengths: list[int] = field(default_factory=list)
    ranks: list[int] = field(default_factory=list)
    done: bool = False


@dataclass
class Trace:
    """A run's discrete choices, per cell: what a replay uses (contracts B1, M3)."""

    cells: list[CellTrace]


@dataclass
class Stats:
    """A run's diagnostics."""

    discarded: float = 0.0
    """The summed discarded weight (a diagnostic, not an error bound or estimate)."""
    max_bond: int = 1
    residual: float = 0.0
    """The worst Lanczos residual estimate at a stop (0 in a replay, which doesn't stop on it)."""
    lanczos: int = 0
    matvecs: int = 0


class _Cursor:
    """Reads (replay) or writes (record) one cell's trace; counts into `stats` when given (a
    checkpoint's recompute passes None)."""

    def __init__(self, trace: CellTrace, stats: Stats | None) -> None:
        self.trace, self.stats = trace, stats
        self.replay = trace.done
        self._length = self._rank = 0

    def fixed(self) -> int | None:
        """The recorded Lanczos length of the next exponential, or None when recording."""
        if not self.replay:
            return None
        self._length += 1
        return self.trace.lengths[self._length - 1]

    def stopped(self, m: int, residual: float) -> None:
        if not self.replay:
            self.trace.lengths.append(m)
        if self.stats is not None:
            self.stats.lanczos += 1
            self.stats.matvecs += m
            self.stats.residual = max(self.stats.residual, residual)
        if residual > LANCZOS_REFUSE:
            refuse("TN_LANCZOS", residual=residual, limit=LANCZOS_REFUSE)

    def rank(self, s: torch.Tensor, chi: int) -> int:
        """How many values to keep: the recorded rank (replay) or the rule's (record). Adds the
        discarded weight and checks the guard."""
        if self.replay:
            self._rank += 1
            k = self.trace.ranks[self._rank - 1]
        else:
            k = _tensor_svd.keep(s, chi)
            self.trace.ranks.append(k)
        if self.stats is not None:
            self.stats.discarded += _tensor_svd.discarded(s, k)
            self.stats.max_bond = max(self.stats.max_bond, k)
            if self.stats.discarded > W_MAX:
                refuse("TN_TRUNCATION", weight=self.stats.discarded, limit=W_MAX)
        return k


def _tail(alphas: list[float], betas: list[float], step: float) -> tuple[list[float], list[float]]:
    """e^{-i·step·T}·e₁ of the Lanczos tridiagonal T (m by m, `betas` one shorter) as (re, im),
    detached, on the engine (`_rs.kry_tri_exp`, kry.rs `tri_exp`, Krylov's own): every entry to
    a few eps relative to its own size where they decay along the band, so the residual
    estimate, which reads the last one (about 1e-12 at a stop), carries no rounding noise. An
    eigendecomposition gives the entries to about eps in absolute terms only, a relative noise
    of 1e-4 and more there. One thread, a fixed order: the same bits at any thread count."""
    return _rs.kry_tri_exp(alphas, betas, step)


def expm(apply: Apply, v: torch.Tensor, step: float, cursor: _Cursor) -> torch.Tensor:
    """e^{-i·step·H}·v by Lanczos (the module docstring); `apply` is H. With grad mode on it
    is differentiable (`_expm_autograd`); without it, a forward run's, the same Lanczos in
    place (`_expm_plain`)."""
    if torch.is_grad_enabled():
        return _expm_autograd(apply, v, step, cursor)
    return _expm_plain(apply, v, step, cursor)


def _expm_autograd(apply: Apply, v: torch.Tensor, step: float, cursor: _Cursor) -> torch.Tensor:
    """`expm` for autograd: the tridiagonal's entries as tensors, its exponential by torch's
    matrix_exp."""
    shape = v.shape
    beta0 = torch.linalg.vector_norm(v)
    basis = [(v / beta0).reshape(-1)]
    alphas: list[torch.Tensor] = []
    betas: list[torch.Tensor] = []
    a_float: list[float] = []
    b_float: list[float] = []
    fixed = cursor.fixed()
    residual, k = 0.0, 0
    while True:
        w = apply(basis[k].reshape(shape)).reshape(-1)
        alpha = torch.vdot(basis[k], w).real
        w = w - alpha * basis[k]
        if k:
            w = w - betas[k - 1] * basis[k - 1]
        beta = torch.linalg.vector_norm(w)
        alphas.append(alpha)
        a_float.append(float(alpha.detach()))
        m = k + 1
        if fixed is not None:
            if m == fixed:
                break
        else:
            re, im = _tail(a_float, b_float, step)
            residual = float(beta.detach()) * math.hypot(re[-1], im[-1])
            if residual <= LANCZOS_TOL or m == LANCZOS_MAX:
                break
        betas.append(beta)
        b_float.append(float(beta.detach()))
        basis.append(w / beta)
        k += 1
    cursor.stopped(m, residual)
    t = torch.diag(torch.stack(alphas))
    if m > 1:
        off = torch.stack(betas[: m - 1])
        t = t + torch.diag(off, 1) + torch.diag(off, -1)
    c = torch.linalg.matrix_exp(t.to(C128) * (-1j * step))[:, 0]
    out: torch.Tensor = beta0 * (torch.stack(basis[:m]).mT @ c)
    return out.reshape(shape)


def _expm_plain(apply: Apply, v: torch.Tensor, step: float, cursor: _Cursor) -> torch.Tensor:
    """`expm` without autograd: the same Lanczos (the same tridiagonal, stops and coefficients
    but for rounding), the tridiagonal's entries as floats, the orthogonalisation in place, and
    the coefficients the tail's own exponential (`_tail`), so no torch call builds or
    exponentiates T."""
    shape = v.shape
    beta0 = float(torch.linalg.vector_norm(v))
    basis = [v.reshape(-1) / beta0]
    a_float: list[float] = []
    b_float: list[float] = []
    fixed = cursor.fixed()
    residual, k = 0.0, 0
    re: list[float] = []
    im: list[float] = []
    while True:
        q = basis[k]
        w = apply(q.view(shape)).reshape(-1)
        alpha = torch.vdot(q, w).item().real
        w.sub_(q, alpha=alpha)
        if k:
            w.sub_(basis[k - 1], alpha=b_float[k - 1])
        beta = float(torch.linalg.vector_norm(w))
        a_float.append(alpha)
        m = k + 1
        if fixed is not None:
            if m == fixed:
                re, im = _tail(a_float, b_float, step)
                break
        else:
            re, im = _tail(a_float, b_float, step)
            residual = beta * math.hypot(re[-1], im[-1])
            if residual <= LANCZOS_TOL or m == LANCZOS_MAX:
                break
        b_float.append(beta)
        basis.append(w.div_(beta))
        k += 1
    cursor.stopped(m, residual)
    c = torch.complex(torch.tensor(re, dtype=F64), torch.tensor(im, dtype=F64)).mul_(beta0)
    out: torch.Tensor = c @ torch.stack(basis)
    return out.view(shape)


def grow_left(left: torch.Tensor, a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """L'[c, v, b] = Σ conj(A[x, t, c])·L[x, w, y]·W[w, v, t, s]·A[y, s, b] (bra, MPO, ket), in
    three products, each output in the next one's layout: [x·w, y]·[y, (s, b)], then per x
    [(t, v), (w, s)]·[(w, s), b], then [(x, t), c]ᴴ·[(x, t), (v, b)]."""
    x, wl, y = left.shape
    wr, c, b = w.shape[1], a.shape[2], a.shape[2]
    t = left.reshape(x * wl, y) @ a.reshape(y, 2 * b)
    t = w.permute(2, 1, 0, 3).reshape(2 * wr, wl * 2) @ t.view(x, wl * 2, b)
    out = a.conj().reshape(x * 2, c).mT @ t.view(x * 2, wr * b)
    return out.view(c, wr, b)


def grow_right(right: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """R'[e, w, a] = Σ conj(B[e, t, y])·W[w, v, t, s]·B[a, s, c]·R[y, v, c] (bra, MPO, ket), in
    three products, each output in the next one's layout: [(e, t), y]*·[y, (v, c)], then per e
    [(w, s), (t, v)]·[(t, v), c], then [(e, w), (s, c)]·[(s, c), a]."""
    y, wr, c = right.shape
    e, a, wl = b.shape[0], b.shape[0], w.shape[0]
    t = b.conj().reshape(e * 2, y) @ right.reshape(y, wr * c)
    t = w.permute(0, 3, 2, 1).reshape(wl * 2, 2 * wr) @ t.view(e, 2 * wr, c)
    out = t.view(e * wl, 2 * c) @ b.reshape(a, 2 * c).mT
    return out.view(e, wl, a)


BLOCKS = 1 << 17
"""x·D·a·b from which H_eff takes L·W by its physical blocks (`blocks`): below it the plain
products, with fewer torch calls, ran faster (timed at χ = 16 against χ = 32 and 64, on the
chain's MPO, at 1 and 4 threads)."""


def blocks(x: int, d: int, a: int, b: int) -> bool:
    """Whether H_eff applies L·W by its physical blocks (`_left`), at bonds x, a, b and the MPO's
    bond d after the site."""
    return x * d * a * b >= BLOCKS


def _left(left: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """L·W by the physical index: its diagonal blocks [t, (x, u), a] (s = t), and its last
    column's other blocks [t, x, a] (s = 1 - t). Every W[w, u] of the automaton is diagonal in
    (t, s) but the single-atom term at (S, F), in the first row and the last column
    (`_tensor_mpo`), so these two hold all of L·W, at half its entries (a dense L·W holds every
    2x2 block)."""
    x, _, a = left.shape
    wr = w.shape[1]
    diagonal = torch.diagonal(w, dim1=2, dim2=3)  # [w, u, t]
    diag = torch.einsum("xwa,wut->txua", left, diagonal).reshape(2, x * wr, a)
    off = torch.stack([w[:, wr - 1, 0, 1], w[:, wr - 1, 1, 0]])  # [t, w]
    return diag, torch.einsum("xwa,tw->txa", left, off)


def _apply_left(diag: torch.Tensor, off: torch.Tensor, v: torch.Tensor, wr: int) -> torch.Tensor:
    """Σ_{a, s} (L·W)[x, t, u, a, s]·v[a, s, n] as [t, x, u, n], for v [a, 2, n] (`_left`):
    one product per t, then the last column's off-diagonal part."""
    vt = v.transpose(0, 1)  # [s, a, n]
    out = torch.bmm(diag, vt)
    x = off.shape[1]
    view = out.view(2, x, wr, -1)
    view[:, :, wr - 1] += torch.bmm(off, vt.flip(0))
    return view


def _right(w: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W·R by the physical index, as `_left` mirrored: its diagonal blocks [q, (u, b), y]
    (r = q), and its first row's other blocks [q, b, y] (r = 1 - q). The single-atom term at
    (S, F) is also in the first row."""
    diagonal = torch.diagonal(w, dim1=2, dim2=3)  # [u, v, q]
    y, b = right.shape[0], right.shape[2]
    diag = torch.einsum("uvq,yvb->quby", diagonal, right).reshape(2, w.shape[0] * b, y)
    off = torch.stack([w[0, :, 1, 0], w[0, :, 0, 1]])  # [q, v]
    return diag, torch.einsum("qv,yvb->qby", off, right)


def two_site(left: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, right: torch.Tensor) -> Apply:
    """H_eff on a pair θ[a, s, q, b]: two matrix products through L·W₁ and W₂·R, or, where the
    bonds are large (`blocks`), through their physical blocks (`_left`, `_right`): half the
    multiply-adds, in batches over (t, q) with no copies of the large intermediate."""
    x, mid, a = left.shape[0], w1.shape[1], left.shape[2]
    y, b = right.shape[0], right.shape[2]
    if blocks(x, mid, a, b):
        return _two_blocks(left, w1, w2, right)
    lw = torch.einsum("xwa,wuts->xtuas", left, w1).reshape(x * 2 * mid, a * 2)
    rw = torch.einsum("uvrq,yvb->uqbry", w2, right).reshape(mid * 2 * b, 2 * y)

    def apply(theta: torch.Tensor) -> torch.Tensor:
        t = (lw @ theta.reshape(a * 2, 2 * b)).reshape(x * 2, mid * 2 * b)
        return (t @ rw).reshape(x, 2, 2, y)

    return apply


def _pairs(t: torch.Tensor, outer: bool) -> torch.Tensor:
    """[2, ...] as [(t, q), ...]: indexed by t (`outer`, the same block for both q) or by q."""
    pair = t[:, None] if outer else t[None]
    return pair.expand(2, 2, *t.shape[1:]).reshape(4, *t.shape[1:])


def _two_blocks(
    left: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, right: torch.Tensor
) -> Apply:
    """`two_site` by physical blocks: [(t, q), (x, u), b] = L·W₁'s diagonal block t times θ[:, t,
    q], plus its last column's other blocks times θ[:, 1 - t, q]; then per (t, r = q)
    [x, (u, b)] times W₂·R's diagonal block r, plus its first row's other blocks from q = 1 - r."""
    x, mid, a = left.shape[0], w1.shape[1], left.shape[2]
    y, b = right.shape[0], right.shape[2]
    ld, lo = (_pairs(t, True) for t in _left(left, w1))
    rd, ro = (_pairs(t, False) for t in _right(w2, right))

    def apply(theta: torch.Tensor) -> torch.Tensor:
        v = theta.view(a, 4, b).transpose(0, 1)  # [(s, q), a, b]
        t = torch.bmm(ld, v)  # [(t, q), (x, u), b]
        view = t.view(2, 2, x, mid, b)
        view[:, :, :, mid - 1] += torch.bmm(lo, v.view(2, 2, a, b).flip(0).reshape(4, a, b)).view(
            2, 2, x, b
        )
        out = torch.bmm(t.view(4, x, mid * b), rd)  # [(t, r), x, y]
        out += torch.bmm(
            view[:, :, :, 0].flip(1).reshape(4, x, b), ro.view(2, 2, b, y).flip(1).reshape(4, b, y)
        )
        return out.view(2, 2, x, y).permute(2, 0, 1, 3)

    return apply


def one_site(left: torch.Tensor, w: torch.Tensor, right: torch.Tensor) -> Apply:
    """H_eff on a site M[a, s, b], as two matrix products: through L·W, or its physical blocks
    (`_left`, two thirds of the multiply-adds) where they are large (`blocks`), then R."""
    x, mid, a = left.shape[0], w.shape[1], left.shape[2]
    y, b = right.shape[0], right.shape[2]
    rm = right.permute(1, 2, 0).reshape(mid * b, y)
    if blocks(x, mid, a, b):
        diag, off = _left(left, w)

        def apply_blocks(site: torch.Tensor) -> torch.Tensor:
            t = _apply_left(diag, off, site.view(a, 2, b), mid)  # [t, x, u, b]
            return (t.reshape(2 * x, mid * b) @ rm).view(2, x, y).transpose(0, 1)

        return apply_blocks
    lw = torch.einsum("xwa,wuts->xtuas", left, w).reshape(x * 2 * mid, a * 2)

    def apply(site: torch.Tensor) -> torch.Tensor:
        t = (lw @ site.reshape(a * 2, b)).reshape(x * 2, mid * b)
        return (t @ rm).reshape(x, 2, y)

    return apply


def _split(
    theta: torch.Tensor, chi: int, cursor: _Cursor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """θ[a, s, q, b] -> (U [a, s, k], S [k] renormalised, Vh [k, q, b]), truncated."""
    a, b = theta.shape[0], theta.shape[3]
    u, s, vh = _tensor_svd.svd(theta.reshape(a * 2, 2 * b))
    k = cursor.rank(s, chi)
    kept = s[:k] / torch.linalg.vector_norm(s[:k])
    return u[:, :k].reshape(a, 2, k), kept, vh[:k].reshape(k, 2, b)


def _forward(
    mps: list[torch.Tensor],
    mpo: list[torch.Tensor],
    lefts: list[torch.Tensor],
    rights: list[torch.Tensor],
    j: int,
    half: float,
    cursor: _Cursor,
) -> torch.Tensor:
    """The pair (j, j+1) evolved forward by `half`."""
    left, right = mps[j], mps[j + 1]
    a, b, c = left.shape[0], left.shape[2], right.shape[2]
    theta = (left.reshape(a * 2, b) @ right.reshape(b, 2 * c)).view(a, 2, 2, c)
    return expm(two_site(lefts[j], mpo[j], mpo[j + 1], rights[j + 2]), theta, half, cursor)


def sweep_pair(
    mps: list[torch.Tensor],
    mpo: list[torch.Tensor],
    lefts: list[torch.Tensor],
    rights: list[torch.Tensor],
    tau: float,
    chi: int,
    cursor: _Cursor,
) -> None:
    """One substep in place: L→R then R→L, each τ/2 (the module docstring). `rights[j]` for
    j >= 2 must hold the right environments of the current state; on return `lefts` and
    `rights` hold this state's."""
    n = len(mps)
    half = tau / 2
    for j in range(n - 1):
        u, s, vh = _split(_forward(mps, mpo, lefts, rights, j, half, cursor), chi, cursor)
        mps[j] = u
        lefts[j + 1] = grow_left(lefts[j], u, mpo[j])
        centre = s[:, None, None] * vh
        if j < n - 2:
            h = one_site(lefts[j + 1], mpo[j + 1], rights[j + 2])
            centre = expm(h, centre, -half, cursor)
        mps[j + 1] = centre
    for j in range(n - 2, -1, -1):
        u, s, vh = _split(_forward(mps, mpo, lefts, rights, j, half, cursor), chi, cursor)
        mps[j + 1] = vh
        rights[j + 1] = grow_right(rights[j + 2], vh, mpo[j + 1])
        centre = u * s[None, None, :]
        if j > 0:
            centre = expm(one_site(lefts[j], mpo[j], rights[j + 1]), centre, -half, cursor)
        mps[j] = centre


class _Cell:
    """One cell as a function of (sites..., Ω, Δ), for `checkpoint`: its first call records
    (or replays a given trace) and counts; a recompute replays and doesn't count."""

    def __init__(
        self,
        mpo: _tensor_mpo.Static,
        n_sub: int,
        tau: float,
        chi: int,
        trace: CellTrace,
        stats: Stats,
    ) -> None:
        self.mpo, self.n_sub, self.tau, self.chi = mpo, n_sub, tau, chi
        self.trace, self.stats = trace, stats
        self.calls = 0

    def __call__(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        cursor = _Cursor(self.trace, self.stats if self.calls == 0 else None)
        self.calls += 1
        n = len(tensors) - 2
        mps = list(tensors[:n])
        mpo = _tensor_mpo.at(self.mpo, tensors[n], tensors[n + 1])
        one = torch.ones(1, 1, 1, dtype=C128)
        lefts = [one] + [one] * n
        rights = [one] * (n + 1)
        for j in range(n - 1, 1, -1):
            rights[j] = grow_right(rights[j + 1], mps[j], mpo[j])
        for _ in range(self.n_sub):
            sweep_pair(mps, mpo, lefts, rights, self.tau, self.chi, cursor)
        self.trace.done = True
        return tuple(mps)


def evolve(
    mpo: _tensor_mpo.Static,
    omega: torch.Tensor,
    delta: torch.Tensor,
    *,
    dt: float,
    n_sub: int = N_SUB,
    chi: int,
    checkpointed: bool,
    trace: Trace | None = None,
) -> tuple[list[torch.Tensor], Trace, Stats]:
    """The state after every cell of (Ω, Δ) [n_cells] from |g…g⟩, its trace and diagnostics.
    `trace` replays an earlier run's choices (the exits' finite differences). Warns when a
    Lanczos stop was above 1e-12 (m = 40)."""
    if checkpointed:
        # Imported here, not at the top: torch.utils.checkpoint's import pulls in sympy (about
        # 0.6 s on torch 2.5.1), which only a gradient run needs.
        from torch.utils.checkpoint import checkpoint
    n_cells = int(omega.shape[0])
    mps = _tensor.product(len(mpo.sites))
    trace = trace or Trace([CellTrace() for _ in range(n_cells)])
    stats = Stats()
    tau = dt / n_sub
    for c in range(n_cells):
        cell = _Cell(mpo, n_sub, tau, chi, trace.cells[c], stats)
        if checkpointed:
            out = checkpoint(
                cell, *mps, omega[c], delta[c], use_reentrant=False, preserve_rng_state=False
            )
        else:
            out = cell(*mps, omega[c], delta[c])
        mps = list(out)
    if stats.residual > LANCZOS_TOL:
        warnings.warn(
            f"space='tensor': a Lanczos exponential stopped at m = {LANCZOS_MAX} with its "
            f"residual estimate {stats.residual!r} above {LANCZOS_TOL!r} (recorded in the "
            "report's tensor diagnostics)",
            RuntimeWarning,
            stacklevel=2,
        )
    return mps, trace, stats
