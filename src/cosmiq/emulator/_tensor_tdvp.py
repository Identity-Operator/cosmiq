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
up to 6.883286570759669e-08 (20 times 3.441643285379835e-09), warned about and reported (the lead's
ruling, 14 Nov), and above it is refused (TN_LANCZOS, 8.2 audit m2). No reorthogonalisation
(as TeNPy's default).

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

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from cosmiq._errors import refuse
from cosmiq.emulator import _tensor, _tensor_mpo, _tensor_svd

C128 = torch.complex128
LANCZOS_TOL = 1e-12
"""The Lanczos residual estimate at which a local exponential stops."""
LANCZOS_MAX = 40
"""The most Lanczos vectors per local exponential."""
LANCZOS_REFUSE = 20 * 3.441643285379835e-09
"""A stop at m = 40 above this residual is refused (TN_LANCZOS; 8.2 audit m2; the lead's rule):
20 times the worst recorded passing stop among the graded runs, 3.441643285379835e-09 (class B
at N = 16, χ = 64, whose E2 difference was 7.161967560675997e-07, in the N = 16 retest).
Between 1e-12 and this, the run warns. A convergence guard: the accuracy claims rest on E2 and
E3 at the tested programs, not on the residual."""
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


def _tail(alphas: list[float], betas: list[float], step: float) -> float:
    """|[e^{-i·step·T}]_{m,1}| of the Lanczos tridiagonal T (m by m), detached."""
    t = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
    values, vectors = np.linalg.eigh(t)
    c = vectors @ (np.exp(-1j * step * values) * vectors[0])
    return float(abs(c[-1]))


def expm(apply: Apply, v: torch.Tensor, step: float, cursor: _Cursor) -> torch.Tensor:
    """e^{-i·step·H}·v by Lanczos (the module docstring), differentiable; `apply` is H."""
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
            residual = float(beta.detach()) * _tail(a_float, b_float, step)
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


def grow_left(left: torch.Tensor, a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """L'[c, v, b] = Σ conj(A[x, t, c])·L[x, w, y]·W[w, v, t, s]·A[y, s, b] (bra, MPO, ket)."""
    t = torch.einsum("xwa,asb->xwsb", left, a)
    t = torch.einsum("xwsb,wvts->xtvb", t, w)
    return torch.einsum("xtvb,xtc->cvb", t, a.conj())


def grow_right(right: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """R'[e, w, a] = Σ conj(B[e, t, y])·W[w, v, t, s]·B[a, s, c]·R[y, v, c] (bra, MPO, ket)."""
    t = torch.einsum("asc,yvc->asyv", b, right)
    t = torch.einsum("asyv,wvts->awty", t, w)
    return torch.einsum("awty,ety->ewa", t, b.conj())


def two_site(left: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, right: torch.Tensor) -> Apply:
    """H_eff on a pair θ[a, s, q, b], as two matrix products."""
    x, mid, a = left.shape[0], w1.shape[1], left.shape[2]
    y, b = right.shape[0], right.shape[2]
    lw = torch.einsum("xwa,wuts->xtuas", left, w1).reshape(x * 2 * mid, a * 2)
    rw = torch.einsum("uvrq,yvb->uqbry", w2, right).reshape(mid * 2 * b, 2 * y)

    def apply(theta: torch.Tensor) -> torch.Tensor:
        t = (lw @ theta.reshape(a * 2, 2 * b)).reshape(x * 2, mid * 2 * b)
        return (t @ rw).reshape(x, 2, 2, y)

    return apply


def one_site(left: torch.Tensor, w: torch.Tensor, right: torch.Tensor) -> Apply:
    """H_eff on a site M[a, s, b], as two matrix products."""
    x, mid, a = left.shape[0], w.shape[1], left.shape[2]
    y, b = right.shape[0], right.shape[2]
    lw = torch.einsum("xwa,wuts->xtuas", left, w).reshape(x * 2 * mid, a * 2)
    rm = right.permute(1, 2, 0).reshape(mid * b, y)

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
    theta = torch.einsum("asb,bqc->asqc", mps[j], mps[j + 1])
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
