"""The blockade fast mode's engine (Stage 6b, contracts §B1): local SW3 at r_c = 2 in the
blockade subspace, read in the lab frame.

A port of round 4's feasibility prototype (its `Geo4`, `Space4`, `Sub4`, `cheb4` and `regime`),
with round 5's r_c = 2 filter (`g.allowed(2, "euclid", a)` there) and its phase-step kick and
jump rule (`jump_est`):

- **P** is the blockade subspace: the configurations with no two excited atoms on a blockade
  edge (the independent sets of the graph). Each P configuration's dressed amplitude evolves
  under the third-order Schrieffer-Wolff Hamiltonian (Bravyi-DiVincenzo-Loss, configuration
  dependent denominators), with the per-atom drive weights w and static local detuning folded
  in. Local SW3 keeps only the third-order terms whose two flips are within r_c = 2 lattice
  spacings of the register's nominal positions.
- **The cells** are the 20 ns midpoint staircase: per cell, Ω and Δ_eff = Δ - φ̇ at its
  midpoint, and one Chebyshev expansion of exp(-i H_eff dt) to |J_k| < 1e-13.
- **The readout** maps the dressed state to the lab frame with the first-order e^{-S1}, at the
  last cell's (Ω, Δ_eff): amplitudes on P and on Q1 (the configurations one blockade violation
  away), whose |·|² is the distribution of bitstrings.
- **A phase step** δφ before cell k is the kick e^{-iδφ·n} on the dressed state (round 3's).
- **Gradients** are autograd through every cell (the Chebyshev recurrence differentiated
  as a polynomial in H, with its interval held fixed), checkpointed cell by cell.

Keys are int64 bit masks with bit q = atom q (the prototype's order; `cosmiq_index` turns one
into `CONVENTIONS.state_order`, atom 0 the most significant bit). Every state vector has
D_P + 1 entries: the last is a sentinel that stays 0 (a flip that leaves P points to it).
The envelope (which registers and programs may run) is `_blockade_envelope`'s; this module
runs whatever it is given.
"""

import cmath
import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import refuse

F64, F32 = torch.float64, torch.float32
C128, C64 = torch.complex128, torch.complex64
I64, I32 = torch.int64, torch.int32
Floats = npt.NDArray[np.float64]
Scalar = float | torch.Tensor

KAPPA = 10.0
"""The regime check's κ: a run needs G/(Ω·w) >= κ on every blockade edge in every driven cell
(round 4's formula, kept in round 5)."""
RC = 2
"""Local SW3's radius, in lattice spacings (Euclidean, nominal positions): round 5's model."""
CHEB_TOL = 1e-13
"""A cell's Chebyshev series stops after two terms below this (the prototype's `cheb4`)."""
FRAME_TOL = 1e-18
"""The e^{-S1} series stops when a term is below this times the state's largest entry."""
FRAME_TERMS = 80
"""More terms than the frame series needs: a run that doesn't converge raises."""
JUMP_LIMIT = 1e-4
"""Round 3's phase-step rule: (Ω·w/2G)²·4 sin²(δφ/2) <= this on every blockade edge."""
GRAPH_MARGIN = 1.001
"""A pair is a blockade edge (and in local SW3's reach) up to this times the nominal radius."""
_BITS_CHUNK = 1 << 21
"""Keys turned into a [chunk, N] bit array at once."""
_CHUNK = 1 << 24
"""Entries per pass in the SW3 build and its per-cell coefficients (the prototype's)."""

_FORWARD = (1.0, -1j, -1.0, 1j)
"""(-i)^k: the Chebyshev series of exp(-i x z) is Σ_k (2 - δ_k0) (-i)^k J_k(z) T_k(x)."""


# --- geometry ----------------------------------------------------------------------------


class Geometry:
    """The couplings V from the actual positions, the blockade graph and local SW3's reach
    from the nominal ones (`Geo4`, with `allowed(RC, "euclid", spacing)`).

    - `positions`, `nominal`: [N, 2] µm. The nominal positions are the tested shape's; the
      actual ones may differ from them by the envelope's tolerance.
    - `radius`: the blockade graph's reach in µm (nearest neighbours: the spacing; kings:
      the diagonal), times `GRAPH_MARGIN`.
    - `dloc`: static local detuning per atom, rad/µs (<= 0); `weights`: per-atom Ω weights.
    """

    def __init__(
        self,
        positions: Any,
        nominal: Any,
        spacing: float,
        radius: float,
        c6: float,
        dloc: Any = None,
        weights: Any = None,
    ) -> None:
        self.positions = np.asarray(positions, dtype=np.float64)
        self.nominal = np.asarray(nominal, dtype=np.float64)
        self.n = n = len(self.positions)
        self.spacing = float(spacing)
        self.V = c6 / _distances(self.positions) ** 6
        nominal_d = _distances(self.nominal)
        reach = GRAPH_MARGIN * float(radius)
        self.edges = [(i, j) for i in range(n) for j in range(i + 1, n) if nominal_d[i, j] <= reach]
        self.masks = [0] * n
        for i, j in self.edges:
            self.masks[i] |= 1 << j
            self.masks[j] |= 1 << i
        self.allowed = nominal_d <= RC * self.spacing * GRAPH_MARGIN
        self.dloc = np.zeros(n) if dloc is None else np.asarray(dloc, dtype=np.float64)
        self.weights = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)


def _distances(positions: Floats) -> Floats:
    d: Floats = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return d


def regime(geometry: Geometry, omega: Any, deff: Any) -> float:
    """min over the cells with Ω > 0 and the blockade edges (j, k) of G/(Ω·max(w_j, w_k)),
    G = V_jk - max(Δ_eff + dloc_j, Δ_eff + dloc_k): round 4's formula (`sw4.regime`),
    verbatim. inf when nothing is driven."""
    if not geometry.edges:
        return math.inf
    i = np.array([a for a, _ in geometry.edges])
    j = np.array([b for _, b in geometry.edges])
    v = geometry.V[i, j]
    w = np.maximum(geometry.weights[i], geometry.weights[j])
    dl = np.maximum(geometry.dloc[i], geometry.dloc[j])
    om = np.asarray(omega, dtype=np.float64)
    gap = v[None, :] - (np.asarray(deff, dtype=np.float64)[:, None] + dl[None, :])
    drive = om[:, None] * w[None, :]
    driven = drive > 0
    if not driven.any():
        return math.inf
    return float((gap[driven] / drive[driven]).min())


def jump(geometry: Geometry, omega: float, deff: float, dphi: float) -> float:
    """Round 3's leakage of a phase step δφ at a cell with (Ω, Δ_eff): the largest over the
    blockade edges of (Ω·w/2G)²·4 sin²(δφ/2), G as in `regime` (`run5.jump_est`)."""
    worst = 0.0
    for i, j in geometry.edges:
        gap = geometry.V[i, j] - max(deff + geometry.dloc[i], deff + geometry.dloc[j])
        w = max(geometry.weights[i], geometry.weights[j])
        worst = max(worst, (omega * w / (2 * gap)) ** 2 * 4 * math.sin(dphi / 2) ** 2)
    return worst


# --- the subspace ------------------------------------------------------------------------


def bits(keys: torch.Tensor, n: int) -> torch.Tensor:
    """[len(keys), n] float64 occupations, column q = atom q."""
    return ((keys[:, None] >> torch.arange(n, device=keys.device)) & 1).to(F64)


def cosmiq_index(keys: torch.Tensor, n: int) -> torch.Tensor:
    """The `CONVENTIONS.state_order` index of each key: atom 0 the most significant bit."""
    out = torch.zeros_like(keys)
    for q in range(n):
        out |= ((keys >> q) & 1) << (n - 1 - q)
    return out


def independent_sets(geometry: Geometry, device: torch.device) -> torch.Tensor:
    """The sorted keys of P (`feas_t.indep`)."""
    lower = [0] * geometry.n
    for i, j in geometry.edges:
        lower[j] |= 1 << i
    x = torch.zeros(1, dtype=I64, device=device)
    for q in range(geometry.n):
        ok = (x & lower[q]) == 0
        x = torch.cat([x, x[ok] | (1 << q)])
    return torch.sort(x).values


def _energies(
    keys: torch.Tensor, geometry: Geometry, vt: torch.Tensor, dl: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each key's Δ-independent energy b·V·b/2 - dloc·b, and its population."""
    e = torch.zeros(len(keys), dtype=F64, device=keys.device)
    pop = torch.zeros(len(keys), dtype=F64, device=keys.device)
    for s in range(0, len(keys), _BITS_CHUNK):
        b = bits(keys[s : s + _BITS_CHUNK], geometry.n)
        e[s : s + len(b)] = 0.5 * ((b @ vt) * b).sum(1) - b @ dl
        pop[s : s + len(b)] = b.sum(1)
    return e, pop


def _expand(counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For counts c_g: each entry's group g and its offset within it."""
    total = int(counts.sum())
    group = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    start = torch.cumsum(counts, 0) - counts
    return group, torch.arange(total, device=counts.device) - start[group]


def _crow(rows: torch.Tensor, size: int) -> torch.Tensor:
    zero = torch.zeros(1, dtype=I64, device=rows.device)
    return torch.cat([zero, torch.cumsum(torch.bincount(rows, minlength=size), 0)]).to(I32)


@dataclass
class _Sparse:
    """A [rows, cols] CSR pattern whose values come per call, and its transpose's pattern:
    A^T's value j is A's value `t_perm[j]`. A symmetric pattern whose values are symmetric too
    is its own transpose (`t_perm` None)."""

    crow: torch.Tensor
    col: torch.Tensor
    shape: tuple[int, int]
    t_crow: torch.Tensor
    t_col: torch.Tensor
    t_perm: torch.Tensor | None = None
    _rows: torch.Tensor | None = None

    def matrix(self, values: torch.Tensor) -> torch.Tensor:
        return _csr(self.crow, self.col, values, self.shape)

    def transposed(self, values: torch.Tensor) -> torch.Tensor:
        if self.t_perm is None:
            return self.matrix(values)
        return _csr(self.t_crow, self.t_col, values[self.t_perm], (self.shape[1], self.shape[0]))

    def rows(self) -> torch.Tensor:
        if self._rows is None:
            counts = (self.crow[1:] - self.crow[:-1]).to(I64)
            self._rows = torch.repeat_interleave(
                torch.arange(self.shape[0], device=counts.device), counts
            )
        return self._rows


def _csr(
    crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, shape: tuple[int, int]
) -> torch.Tensor:
    with warnings.catch_warnings():  # torch calls its CSR support beta, once per process
        warnings.filterwarnings("ignore", "Sparse CSR tensor support is in beta")
        return torch.sparse_csr_tensor(crow, col, values, shape, check_invariants=False)


def _product(a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """A @ v for a real sparse A and a complex vector v."""
    return torch.view_as_complex((a @ torch.view_as_real(v)).contiguous())


class _SpMV(torch.autograd.Function):
    """y = A(values) @ v, differentiable in the real `values` and the complex `v`."""

    @staticmethod
    def forward(ctx: Any, pattern: _Sparse, values: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ctx.pattern = pattern
        ctx.save_for_backward(values, v)
        return _product(pattern.matrix(values), v)

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[None, torch.Tensor | None, torch.Tensor | None]:
        values, v = ctx.saved_tensors
        pattern: _Sparse = ctx.pattern
        grad_values = grad_v = None
        if ctx.needs_input_grad[1]:
            rows, cols = pattern.rows(), pattern.col.to(I64)
            grad_values = (grad[rows] * v[cols].conj()).real.to(values.dtype)
        if ctx.needs_input_grad[2]:
            grad_v = _product(pattern.transposed(values), grad)
        return None, grad_values, grad_v


def _spmv(pattern: _Sparse, values: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    out: torch.Tensor = _SpMV.apply(pattern, values, v)  # type: ignore[no-untyped-call,unused-ignore]
    return out


class Subspace:
    """Local SW3 on P for one geometry: its structure, built once (`Sub4(g, 3, allowed)`),
    and the per-cell Hamiltonian, frame and readout."""

    def __init__(self, geometry: Geometry, device: torch.device | str = "cpu") -> None:
        self.geometry = g = geometry
        self.device = device = torch.device(device)
        n = g.n
        vt = torch.tensor(g.V, dtype=F64, device=device)  # 0 on the diagonal
        dl = torch.tensor(g.dloc, dtype=F64, device=device)
        self.wq = torch.tensor(g.weights, dtype=F64, device=device)
        self.weighted = not bool(np.all(g.weights == 1.0))
        bitv = torch.tensor([1 << q for q in range(n)], dtype=I64, device=device)

        x = independent_sets(g, device)
        self.keys_p, self.dp = x, len(x)
        dp = self.dp
        self.d1 = dp + 1
        e_p, pop_p = _energies(x, g, vt, dl)
        self.e_p, self.pop_p = e_p, pop_p
        self.vd = torch.cat([e_p, torch.zeros(1, dtype=F64, device=device)])
        self.pop = torch.cat([pop_p, torch.zeros(1, dtype=F64, device=device)])
        # Partners within P: tab[q, r] is r with atom q flipped, or the sentinel dp.
        tab = torch.full((n, self.d1), dp, dtype=I64, device=device)
        for s in range(0, dp, _BITS_CHUNK):
            y = x[s : s + _BITS_CHUNK, None] ^ bitv[None, :]
            i = torch.searchsorted(x, y)
            ok = x[i.clamp(max=dp - 1)] == y
            tab[:, s : s + len(y)] = torch.where(ok, i, torch.full_like(i, dp)).T
        self.tab = tab
        self.wdeg = torch.zeros(self.d1, dtype=F64, device=device)
        for q in range(n):
            self.wdeg += self.wq[q] * (tab[q] != dp).to(F64)

        # Q1 and the S1 entries (P config a, flip q -> Q1 config c).
        blocked, flipped = [], []
        for q in range(n):
            m = (((x >> q) & 1) == 0) & ((x & g.masks[q]) != 0)
            blocked.append(m)
            flipped.append(x[m] | (1 << q))
        xq = torch.unique(torch.cat(flipped), sorted=True)
        self.keys_q, self.dq = xq, len(xq)
        e_q, pop_q = _energies(xq, g, vt, dl)
        self.e_q, self.pop_q = e_q, pop_q
        a_, c_, q_ = [], [], []
        for q in range(n):
            ia = torch.nonzero(blocked[q]).squeeze(1)
            a_.append(ia)
            c_.append(torch.searchsorted(xq, x[ia] | (1 << q)))
            q_.append(torch.full_like(ia, q))
        a1, c1, q1 = torch.cat(a_), torch.cat(c_), torch.cat(q_)
        order = torch.argsort(a1 * n + q1)
        a1, c1, q1 = a1[order], c1[order], q1[order]
        self.ns1 = len(a1)
        self.s1a = a1
        self.s1de = e_q[c1] - e_p[a1]
        self.s1w = self.wq[q1] if self.weighted else None
        s1pos = torch.full((n, dp + 1), -1, dtype=I64, device=device)
        s1pos[q1, a1] = torch.arange(self.ns1, device=device)
        t_perm = torch.argsort(c1 * dp + a1)
        self.frame_p = _Sparse(
            _crow(a1, dp),
            c1.to(I32),
            (dp, self.dq),
            t_crow=_crow(c1, self.dq),
            t_col=a1[t_perm].to(I32),
            t_perm=t_perm,
        )
        self.frame_q = _Sparse(
            self.frame_p.t_crow,
            self.frame_p.t_col,
            (self.dq, dp),
            t_crow=self.frame_p.crow,
            t_col=self.frame_p.col,
            t_perm=torch.argsort(t_perm),
        )
        self.frame_perm = t_perm

        # Second order: the paths P a -> Q1 c -> P b through two S1 entries (e1, e2).
        pc = torch.argsort(c1, stable=True)
        cnt = torch.bincount(c1, minlength=self.dq)
        group, off = _expand(cnt[c1[pc]])
        e1 = pc[group]
        start = torch.cumsum(cnt, 0) - cnt
        e2 = pc[start[c1[e1]] + off]
        distinct = e1 != e2
        self.h2_e1, self.h2_e2 = e1[distinct], e2[distinct]
        key2 = a1[self.h2_e1] * dp + a1[self.h2_e2]
        key3 = self._third(s1pos, x, xq)
        u2, inv2 = torch.unique(key2, sorted=True, return_inverse=True)
        wk = torch.sort(torch.cat([u2, key3])).values
        self.h2_pos = torch.searchsorted(wk, u2)[inv2]
        self.m_pos = torch.searchsorted(wk, self.m_keys)
        self.m_pos_t = torch.searchsorted(wk, (self.m_keys % dp) * dp + self.m_keys // dp)
        del self.m_keys
        self.nnz = len(wk)
        rows = wk // dp
        crow, col = _crow(rows, self.d1), (wk % dp).to(I32)
        self.offdiag = _Sparse(crow, col, (self.d1, self.d1), crow, col)
        self.ones = torch.ones((self.d1, 1), dtype=F64, device=device)

    def _third(self, s1pos: torch.Tensor, x: torch.Tensor, xq: torch.Tensor) -> torch.Tensor:
        """Local SW3's S2 entries (P a -> Q1 c by two flips x, y within r_c) and their triples
        (S2 entry, then the flip s of c back to a P config b): `Sub4._build3`. Returns the
        unique (a, b) and (b, a) keys of the third-order term's pattern."""
        g, n, dp, dq = self.geometry, self.geometry.n, self.dp, self.dq
        ia_, ic_, xs_, ys_ = [], [], [], []
        for p in range(n):
            for r in range(p + 1, n):
                if not g.allowed[p, r]:
                    continue
                for s in range(0, dp, _CHUNK):
                    cp = x[s : s + _CHUNK] ^ ((1 << p) | (1 << r))
                    i = torch.searchsorted(xq, cp)
                    ok = xq[i.clamp(max=dq - 1)] == cp
                    hit = torch.nonzero(ok).squeeze(1)
                    ia_.append(hit + s)
                    ic_.append(i[hit])
                    xs_.append(torch.full((len(hit),), p, dtype=I64, device=x.device))
                    ys_.append(torch.full((len(hit),), r, dtype=I64, device=x.device))
        empty = torch.zeros(0, dtype=I64, device=x.device)
        ia = torch.cat([empty, *ia_])
        ic = torch.cat([empty, *ic_])
        xs = torch.cat([empty, *xs_])
        ys = torch.cat([empty, *ys_])
        self.ns2 = ns2 = len(ia)
        ex = torch.empty(ns2, dtype=I64, device=x.device)
        ey = torch.empty(ns2, dtype=I64, device=x.device)
        sx = torch.empty(ns2, dtype=F64, device=x.device)
        sy = torch.empty(ns2, dtype=F64, device=x.device)
        for f, h, eo, so in ((xs, ys, ex, sx), (ys, xs, ey, sy)):
            t1 = s1pos[f, ia]
            b = self.tab[f, ia]
            t2 = s1pos[h, b.clamp(max=dp)]
            first = t1 >= 0
            e = torch.where(first, t1, t2)
            eo.copy_(e)
            so.copy_(torch.where(first, 1.0, -1.0))
        self.s2_ex, self.s2_ey, self.s2_sx, self.s2_sy = ex, ey, sx, sy
        self.s2_de = self.e_q[ic] - self.e_p[ia]
        self.s2_dpop = (self.pop_q[ic] - self.pop_p[ia]).round()
        self.s2w = self.wq[xs] * self.wq[ys] if self.weighted else None
        # Every flip s of c that lands in P closes a triple (S2 entry, s) -> M[a, b].
        qc_, qb_, qs_ = [], [], []
        for s_ in range(n):
            m = ((xq >> s_) & 1) == 1
            c = torch.nonzero(m).squeeze(1)
            b = xq[c] ^ (1 << s_)
            ib = torch.searchsorted(x, b)
            ok = x[ib.clamp(max=dp - 1)] == b
            qc_.append(c[ok])
            qb_.append(ib[ok])
            qs_.append(torch.full((int(ok.sum()),), s_, dtype=I64, device=x.device))
        qc, qb, qs = torch.cat(qc_), torch.cat(qb_), torch.cat(qs_)
        order = torch.argsort(qc)
        qc, qb, qs = qc[order], qb[order], qs[order]
        qcnt = torch.bincount(qc, minlength=dq)
        qstart = torch.cumsum(qcnt, 0) - qcnt
        group, off = _expand(qcnt[ic])
        j = qstart[ic[group]] + off
        self.t_s2 = group
        self.t_w = self.wq[qs[j]] if self.weighted else None
        mk = ia[group] * dp + qb[j]
        m_keys, self.t_m = torch.unique(mk, sorted=True, return_inverse=True)
        self.m_keys = m_keys
        self.nnz_m = len(m_keys)
        both = torch.cat([m_keys, (m_keys % dp) * dp + m_keys // dp])
        out: torch.Tensor = torch.unique(both, sorted=True)
        return out

    # --- the Hamiltonian per cell --------------------------------------------------------

    def coefficients(self, om: Scalar, de: Scalar) -> tuple[torch.Tensor, torch.Tensor]:
        """H_eff's diagonal [D_P + 1] and off-diagonal values [nnz] at (Ω, Δ_eff), φ = 0
        (`Sub4.coeffs`). Differentiable in Ω and Δ_eff."""
        h = om / 2
        inv1 = 1.0 / (de - self.s1de)
        sh = inv1 if self.s1w is None else inv1 * self.s1w * self.s1w
        d = (self.vd - de * self.pop).index_add(0, self.s1a, (h * h) * sh)
        val = (0.5 * h * h) * (inv1[self.h2_e1] + inv1[self.h2_e2])
        if self.s1w is not None:
            val = val * self.s1w[self.h2_e1] * self.s1w[self.h2_e2]
        w = torch.zeros(self.nnz, dtype=F64, device=self.device).index_add(0, self.h2_pos, val)
        num = self.s2_sx * inv1[self.s2_ex] + self.s2_sy * inv1[self.s2_ey]
        s2 = (h * h * h) * num / (de * self.s2_dpop - self.s2_de)
        if self.s2w is not None:
            s2 = s2 * self.s2w
        contrib = s2[self.t_s2]
        if self.t_w is not None:
            contrib = contrib * self.t_w
        m = torch.zeros(self.nnz_m, dtype=F64, device=self.device).index_add(0, self.t_m, contrib)
        w = w.index_add(0, self.m_pos, 0.5 * m).index_add(0, self.m_pos_t, 0.5 * m)
        return d, w

    def bounds(self, om: float, d: torch.Tensor, w: torch.Tensor) -> tuple[float, float]:
        """An interval holding H_eff's spectrum (Gershgorin)."""
        radius = (self.offdiag.matrix(w.detach().abs()) @ self.ones).squeeze(1)
        radius = radius + (om / 2) * self.wdeg
        d = d.detach()
        return float((d - radius).min()), float((d + radius).max())

    def matvec(
        self, h: Scalar, d: torch.Tensor, w: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """v -> H_eff v: the weighted drive within P (Σ_q w_q X_q v, times h), the diagonal and
        the SW terms. The weights are constants, so a gradient run keeps one drive vector per
        product, not one per atom."""
        weights = [float(x) for x in self.geometry.weights]

        def apply(v: torch.Tensor) -> torch.Tensor:
            drive = v.index_select(0, self.tab[0]) * weights[0]
            for q in range(1, self.geometry.n):
                drive += v.index_select(0, self.tab[q]) * weights[q]
            out = drive * h
            out += d * v
            out += _spmv(self.offdiag, w, v)
            return out

        return apply

    def step(
        self, chi: torch.Tensor, om: Scalar, de: Scalar, dt: float, sign: float = 1.0
    ) -> torch.Tensor:
        """One cell: chi <- exp(-i·sign·H_eff·dt) chi, in chi's precision. complex64 centres
        the diagonal on the spectrum before the cast (`Sub4.ham`), and takes Ω's drive term as
        a constant, so it refuses an Ω that needs a gradient (it would be silently wrong)."""
        if chi.dtype == C64 and isinstance(om, torch.Tensor) and om.requires_grad:
            refuse("BLK_C64_OMEGA_GRAD")
        d, w = self.coefficients(om, de)
        lo, hi = self.bounds(_value(om), d, w)
        shift = 0.0
        h: Scalar = om / 2
        if chi.dtype == C64:
            shift = 0.5 * (lo + hi)
            d, w = (d - shift).to(F32), w.to(F32)
            lo, hi = lo - shift, hi - shift
            h = _value(om) / 2
        return chebyshev(self.matvec(h, d, w), lo, hi, dt, chi, sign, shift)

    # --- the frame and the readout -------------------------------------------------------

    def lab(self, chi: torch.Tensor, om: Scalar, de: Scalar) -> tuple[torch.Tensor, torch.Tensor]:
        """The lab-frame amplitudes on P and on Q1 of the dressed state chi (complex128),
        through e^{-S1} at (Ω, Δ_eff) (`Sub4.to_lab`)."""
        chi = chi.to(C128)
        p = chi[: self.dp]
        q = torch.zeros(self.dq, dtype=C128, device=self.device)
        if _value(om) == 0.0:
            return p, q
        val = (om / 2) / (de - self.s1de)
        if self.s1w is not None:
            val = val * self.s1w
        wp, wq = p, q
        tp, tq = p, q
        scale = max(float(p.detach().abs().max()), 1e-300)
        for k in range(1, FRAME_TERMS):
            tp, tq = (
                -_spmv(self.frame_p, val, tq) / k,
                _spmv(self.frame_q, val[self.frame_perm], tp) / k,
            )
            wp, wq = wp + tp, wq + tq
            if (
                max(float(tp.detach().abs().max()), float(tq.detach().abs().max()))
                < FRAME_TOL * scale
            ):
                return wp, wq
        refuse("BLK_FRAME")

    def distribution(
        self, chi: torch.Tensor, om: Scalar, de: Scalar
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(keys, probabilities): the lab distribution of bitstrings on P then Q1."""
        wp, wq = self.lab(chi, om, de)
        keys = torch.cat([self.keys_p, self.keys_q])
        p = torch.cat([wp.real**2 + wp.imag**2, wq.real**2 + wq.imag**2])
        return keys, p

    def initial(self, dtype: torch.dtype = C128) -> torch.Tensor:
        """|g…g⟩: key 0 is P's first."""
        chi = torch.zeros(self.d1, dtype=dtype, device=self.device)
        chi[0] = 1
        return chi

    def kick(self, chi: torch.Tensor, dphi: float) -> torch.Tensor:
        """A phase step δφ: chi·e^{-iδφ·n} (round 3's kick; the sentinel stays 0)."""
        return chi * torch.exp(-1j * dphi * self.pop).to(chi.dtype)


def _value(x: Scalar) -> float:
    """A cell value as a float, without touching its graph."""
    return float(x.detach()) if isinstance(x, torch.Tensor) else float(x)


def chebyshev(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    lo: float,
    hi: float,
    dt: float,
    psi: torch.Tensor,
    sign: float = 1.0,
    shift: float = 0.0,
) -> torch.Tensor:
    """psi <- exp(-i·sign·(H + shift)·dt) psi for H with spectrum in [lo, hi] (`cheb4`): terms
    to |J_k| < CHEB_TOL. sign = -1 is the exact reverse step."""
    c, r = 0.5 * (hi + lo), 0.5 * (hi - lo) + 1e-9
    coefficients, last = series(r * dt)
    j = [float(x) for x in coefficients]
    mi = _FORWARD if sign > 0 else tuple(complex(m).conjugate() for m in _FORWARD)

    # In place where autograd allows it: no tensor modified here is saved for a backward.
    t0, t1 = psi, matvec(psi).sub_(psi, alpha=c).mul_(1.0 / r)
    out = psi * j[0]
    out.add_(t1, alpha=2 * mi[1] * j[1])  # type: ignore[arg-type,unused-ignore]
    for k in range(2, last + 1):
        t0, t1 = t1, matvec(t1).sub_(t1, alpha=c).mul_(2.0 / r).sub_(t0)
        out.add_(t1, alpha=2 * mi[k % 4] * j[k])  # type: ignore[arg-type,unused-ignore]
    return out.mul_(cmath.exp(-1j * sign * (c + shift) * dt))  # type: ignore[arg-type,unused-ignore]


def series(z: float) -> tuple[Floats, int]:
    """`chebyshev`'s coefficients J_0 … J_{count-1}(z) and its last term: the first k past z
    with J_k and J_{k+1} below CHEB_TOL (the memory guard bounds its terms with it)."""
    count = int(z + 12 * max(z, 1) ** (1 / 3) + 30)
    coefficients = bessel_j(count, z)
    small = np.abs(coefficients) < CHEB_TOL
    done = small & np.append(small[1:], True)  # J_k and J_{k+1} below the tolerance
    done[: int(z) + 1] = False
    last = int(np.argmax(done)) if done.any() else count - 1
    return coefficients, last


def bessel_j(count: int, z: float) -> Floats:
    """J_0 … J_{count-1}(z) by Miller's backward recurrence, normalised by
    J_0 + 2 Σ J_2k = 1 (`feas_t.besselj_seq`)."""
    m = int(max(count, z)) + 40 + int(math.sqrt(40 * max(count, z)))
    m += m % 2
    j = np.zeros(m + 2)
    j[m] = 1e-30
    for k in range(m, 0, -1):
        j[k - 1] = 2 * k / z * j[k] - j[k + 1]
        if abs(j[k - 1]) > 1e250:
            j[k - 1 :] *= 1e-250
    out: Floats = j[:count] / (j[0] + 2 * j[2::2].sum())
    return out


# --- a run -------------------------------------------------------------------------------


def evolve(
    sub: Subspace,
    omega: torch.Tensor,
    deff: torch.Tensor,
    dt: float,
    *,
    kicks: Mapping[int, float] | None = None,
    dtype: torch.dtype = C128,
    checkpointed: bool = False,
    watch: Callable[[int, torch.Tensor], None] | None = None,
    native: bool = True,
) -> torch.Tensor:
    """The dressed state after every cell of (Ω, Δ_eff) [n_t], from |g…g⟩. `kicks[k]` = δφ
    is a phase step before cell k. `checkpointed` wraps each cell in torch's checkpoint (a
    gradient run keeps one state per cell). `watch(k, chi)` sees the state after cell k."""
    from cosmiq.emulator import _rust_blockade

    if native and watch is None and _rust_blockade.available(dtype, sub.device):
        return _rust_blockade.evolve(sub, omega, deff, dt, kicks)
    if checkpointed:
        # Imported here, not at the top: torch.utils.checkpoint's import pulls in sympy (about
        # 0.6 s on torch 2.5.1), which only a gradient run needs.
        from torch.utils.checkpoint import checkpoint
    chi = sub.initial(dtype)
    kicks = kicks or {}
    for k in range(omega.shape[0]):
        if k in kicks:
            chi = sub.kick(chi, kicks[k])
        if checkpointed:
            if chi.dtype == C64 and omega.requires_grad:
                # Refused (BLK_C64_OMEGA_GRAD) here, outside the checkpoint: on torch 2.5.1 and
                # 2.8.0 an exception inside a non-reentrant checkpoint's forward leaves its state
                # behind, and a later checkpoint in the process recomputes this step instead.
                sub.step(chi, omega[k], deff[k], dt)
            chi = checkpoint(
                sub.step, chi, omega[k], deff[k], dt, use_reentrant=False, preserve_rng_state=False
            )
        else:
            chi = sub.step(chi, omega[k], deff[k], dt)
        if watch is not None:
            watch(k, chi)
    return chi
