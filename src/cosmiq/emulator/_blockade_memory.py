"""N1, the blockade memory guard (Stage 6c-1, contracts C7): before anything of size D_P is
allocated, count the subspace, estimate the bytes of the whole call, and refuse it as LIMIT
(BLK_MEMORY) above the budget, so that a large run is refused instead of killed by the OS.
A register of more than 63 atoms is refused first (BLK_ATOMS_63): the keys are int64 bit masks.
The guard runs only for a call that bypassed a refusal through `unverified=` (D75): a tested
call, strict or through an unverified emulator, runs as in 6b, with no guard.

**The counts.** Every size `_blockade.Subspace` builds is counted here exactly, from the
blockade graph G (the geometry's edges), by a dynamic program over the atoms whose state is the
occupation of the previous w atoms, w the band width of the atom order (rows first, as the
register is built, or columns first, whichever is narrower; the count doesn't depend on the
order). Python ints; no key is stored. P is the independent sets of G, N(q) an atom's
neighbours in G, N[q] = N(q) and q.

- **D_P** = |P|.
- **N_S1** (S1 entries: a in P, q not in a with a neighbour in a) = N·D_P - 2·Σ_q occ(q), occ(q)
  = #{a in P: q in a}: of the D_P - occ(q) sets without q, those with no neighbour of q in
  them are exactly the sets a + q (occ(q) of them).
- **A Q1 config c = a + q has at most 2 flips back to P.** Its violated edges are all at q
  (a is independent) and there is at least one; removing an atom s leaves an independent set
  only if s is on every violated edge. Two distinct edges share at most one atom, so with two
  or more violated edges only q works; with one, (q, u), both q and u do. So each c has 1 or 2
  S1 entries, 2 exactly when it has a single violated edge, and the c with one violated edge
  (u, v) are I + u + v, I independent in G - N[u] - N[v]: E1 = Σ_(u,v) IS(G - N[u] - N[v]).
  D_Q = N_S1 - E1, and the second-order paths (two distinct S1 entries into one c) number
  h2 = 2·E1.
- **ns2** (S2 entries: a in P and an allowed pair (p, r), r_c = 2, with c = a ⊕ {p, r} in Q1):
  per pair, the a with p in a and r not (c = a - p + r; c is in Q1 exactly when r has a
  neighbour in a - p), the same with p and r swapped, and the a with neither (c = a + p + r,
  in Q1 exactly when its violated edges share one atom: for adjacent p, r, when N(p) or N(r)
  meets nothing in a; otherwise, when only one of them has occupied neighbours, or both have
  exactly one, the same z). Each is a count of independent sets with atoms forced in or out,
  and a difference of two such counts.
- **The triples** (an S2 entry, then a flip of c back to P) = ns2 + the S2 entries whose c has
  a single violated edge (each c has 1 or 2 flips back), counted the same way.
- **The third-order keys** (a, b) are unique pairs of the triples': nnz_m <= triples. A
  triple's b differs from a by one atom (the flip back undoes one of p, r) or by three (it
  removes the single violated edge's other atom, or the shared z). The ordered pairs of sets
  of P that differ by one atom number exactly 2·Σ_q occ(q) (a pair (a, a - p) per occupied p,
  and its reverse), and the three-atom ones are at most the triples that make them, counted
  like the rest: so nnz_m <= 2·Σ occ + three, and the pattern's keys `unique(both)` (the pairs
  and their transposes) <= 2·Σ occ + 2·three, and <= 2·nnz_m. The second-order keys (a, b)
  differ by two atoms, so they never meet these: nnz <= h2 + `unique(both)`.

**The estimate** is the sum of the categories below, each a sum of per-tensor bounds over the
code that allocates them (`_blockade.py`, `_blockade_api.py`), in bytes, and one measured
allowance (N). A sum, not a max: every transient is counted as if it lived the whole call
(contracts C7).

- **S, the persistent structure** `Subspace.__init__` keeps: the keys, energies and populations
  of P and Q1, `tab` (N·(D_P + 1) int64), the S1, S2 and triple index arrays and values, the
  frames' and the off-diagonal pattern's CSR arrays (int32 and int64), `wdeg` and `ones`.
- **T, the build:** the locals `__init__` keeps until it returns (`blocked`, N·D_P bytes;
  `s1pos`, N·(D_P + 1)·8; the S1 lists and their sorted copies; the second-order expansion; the
  key arrays), plus the largest of its steps' temporaries: `independent_sets`' cat and sort,
  the chunked energies and `tab` (2^21 entries at a time, N columns), the S1 sort, the
  second-order expansion, `_third` (its pair loop over chunks of 2^24, its lists and their
  concatenations, the triple expansion and its two `unique`s) and the final pattern.
- **W, a cell:** the Chebyshev vectors (10 live D_P + 1 vectors: t_k, t_k+1, the sum, the
  drive and its gathers, the diagonal and off-diagonal products), one cell's `coefficients`
  temporaries, `bounds`, complex64's casts and a sparse product's index copies.
- **L, the frame and the distribution,** always complex128 (`lab`, `distribution`): six
  D_P + D_Q vectors of the frame series, its coupling values, the keys and the squared
  amplitudes.
- **R, the readout:** per observable asked (a projector per bitstring), chunks of
  min(D_P + D_Q, 2^21) x N float64 arrays (3 at once for densities and correlations, 5 for a
  projector); `probabilities()`'s dense 2^N arrays (2 while it's built, 5 through the readout
  map of T3 errors, the row's result among them, with the earlier rows' results; one per row
  while anything else peaks; 2 per row at the rows' concatenation); the shots' draws and
  labels. A row reads them one after another, so their temporaries peak one at a time; with a
  gradient, every chunk the graph saves (1, 2 and 3 per chunk) stays until the backward pass,
  for every row.
- **F, the frame series with a gradient:** FRAME_TERMS (80) terms of 2·(D_P + D_Q)·16 bytes per
  row (each term saves its input vectors and its gathered couplings, N_S1 <= 2·D_Q), the
  couplings' graph and the distribution kept per row, and one term's backward temporaries.
- **G, the saved states with a gradient:** one (D_P + 1) state per cell per row (each cell's
  checkpoint input), and the kick's product.
- **B, the backward recompute of one cell:** K x 2 saved (D_P + 1) vectors (each Chebyshev
  term's input and its drive), twice `coefficients`' temporaries for its graph and their
  gradients, and the sparse product's backward (a gather of the gradient and of the vector per
  nonzero, their product and its real part, the cached row indices, the accumulated value
  gradient), for the cell with the most terms. A cell's K is `chebyshev`'s last term at z, plus
  TERM_MARGIN, z = r·dt, with r bounded from that cell's own |Ω| and |Δ_eff|: half the spread
  of the diagonal (the non-blockaded pairs' V, the local detuning, the detuning times the
  largest independent set, both signs) plus the drive's Gershgorin radius plus 3·N·Ω·w/(4κ) for
  the Schrieffer-Wolff terms. That last allowance takes every Schrieffer-Wolff denominator to be
  at least κ·Ω·w, which the regime check enforces for the first order (it runs before anything
  is allocated) but nothing enforces for the third: near a two-photon resonance a cell may need
  more terms, and its backward pass and graph more memory, than this bound.
- **N, the checkpointed cells' autograd graph with a gradient:** the non-reentrant checkpoint
  keeps every node of every cell until the backward pass (it drops only the saved tensors'
  data): per row, the sum over its cells of K x (3·N + 8) + 64 operations (a `matvec` is a
  gather, a product and a sum per atom and 5 more, and each term 3 in-place updates and a
  sum), and the frame series' 80 x 16, at `NODE_BYTES` (4096) each. This term is fitted, not
  derived: without it the derived estimate was below the measured peak in 4 of exit 7c's 6
  gradient cells (chain 16, tri 4x6 and kings 4x6 at batches 1 and 8), so NODE_BYTES was
  fitted on those 6 cells (from the 1.4 to 1.9 KB per operation the gate box measured on chain
  8, chain 16 and kings 4x6, torch 2.14.1, CPU) and then checked against the same peaks. The
  cells it wasn't fitted on are exit 7c's chain 24 gradient and D75's held-out check
  (bench/stage6c/results.md).
- **The runtime:** 256 MiB for the call's first use of torch's kernels, its threads and the
  allocator's arenas (the measured peak is RSS, contracts C8 exit 7c).

**The budget** is `max_memory=`, else `default_budget(device)`: on the CPU half the machine's
total RAM or, on Linux, the memory available now, whichever is less (off Linux free memory
isn't checked); on CUDA 80% of the free memory.
Exit 7c measures estimate against peak RSS on the gate box; the ratio is reported, not a rule.
"""

import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from cosmiq._errors import refuse
from cosmiq.emulator import _blockade as engine
from cosmiq.emulator import _memory
from cosmiq.emulator._blockade_envelope import Shape

MAX_ATOMS = 63
"""Keys are int64 bit masks with bit q = atom q (`_blockade.independent_sets`)."""
RUNTIME = 256 * 2**20
"""Bytes for the call's first use of torch's kernels, threads and allocator arenas."""
KINDS = frozenset({"density", "correlation", "projector", "probabilities"})
"""The observables space='blockade' reads, by `Observable.name`'s kind (`_blockade_api`)."""
CHEBYSHEV_VECTORS = 10
"""Live (D_P + 1) vectors in a cell's Chebyshev recurrence (`_blockade.chebyshev`, `matvec`)."""
FRAME_VECTORS = 6
"""Live D_P + D_Q vectors in the frame series (`Subspace.lab`)."""
SW_ALLOWANCE = 3
"""Schrieffer-Wolff terms per atom in the spectral bound, each at most Ω·w/(4κ)."""
NODE_BYTES = 4096
"""Bytes per autograd operation a checkpointed cell keeps until the backward pass: the
non-reentrant checkpoint drops its tensors' data but keeps every node and saved-tensor
record. Fitted, not derived (the module docstring): the 6c-1 gate box measured 1.4 to 1.9 KB
per operation on chain 8 and 16 and kings 4x6 gradient rows (bench/stage6c/node_probe.py,
torch 2.14.1, CPU), and this, about twice the largest, was checked against the same exit 7c
gradient cells it was fitted on."""
MATVEC_OPS = 3
"""Autograd operations per atom in one `matvec` (a gather, a product, a sum), plus 8 per term
(the diagonal and off-diagonal products, the recurrence's in-place updates, the sum)."""
TERM_MARGIN = 2
"""K = `_blockade.series`' last term at the bounding z, plus this: the terms k = 0 … last, and
one more for rounding at the CHEB_TOL threshold (J_k(z) grows with z for k > z, so a cell with
a smaller z stops no later; J_{last+2} is further below the tolerance than J_{last+1})."""
MEMINFO = Path("/proc/meminfo")
"""Where Linux says how much memory a new allocation can take (MemAvailable)."""


def atoms(shape: Shape) -> None:
    """BLK_ATOMS_63: a register of more than 63 atoms (step 4 of contracts C7)."""
    if shape.n > MAX_ATOMS:
        refuse("BLK_ATOMS_63", shape=shape.name, n=shape.n)


def available() -> int:
    """The memory a new allocation can take now, Linux's MemAvailable; sys.maxsize where it
    isn't there (off Linux), so the default budget is half the total RAM. Free memory isn't
    checked off Linux (re-check n2): SC_AVPHYS_PAGES counts only free pages, which on macOS is
    a small part of what a run could get."""
    try:
        text = MEMINFO.read_text()
    except OSError:
        return sys.maxsize
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return sys.maxsize


def default_budget(device: torch.device) -> int:
    """The guard's budget without `max_memory=` (audit m3): on CUDA 80% of the free memory
    (`_memory.default_max_memory`); on the CPU half the machine's total RAM or, on Linux, the
    memory available now, whichever is less, so a loaded machine refuses instead of swapping
    (off Linux, half the total RAM). The full space keeps `_memory.default_max_memory` (its
    engine choices assume a fixed one)."""
    budget = _memory.default_max_memory(device)
    if device.type == "cuda":
        return budget
    return min(budget, available())


# --- the counts -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Counts:
    """The sizes `_blockade.Subspace` builds, counted (the module docstring)."""

    n: int
    pairs: int
    """p₃: the allowed pairs (r_c = 2) of the third order."""
    dp: int
    dq: int
    ns1: int
    h2: int
    ns2: int
    triples: int
    pop: int = 0
    """Σ_q occ(q): the occupied atoms over P."""
    three: int = 0
    """The triples whose flip back leaves b three atoms from a."""
    largest: int = 0
    """The largest independent set (0: not counted, N is used)."""

    @property
    def nnz_m(self) -> int:
        """At most: the third-order keys are unique pairs of the triples', one or three atoms
        apart."""
        return min(self.triples, 2 * self.pop + self.three)

    @property
    def key3(self) -> int:
        """At most: `unique(both)` of the third-order keys and their transposes."""
        return min(2 * self.nnz_m, 2 * self.pop + 2 * self.three)

    @property
    def nnz(self) -> int:
        """At most: the second-order keys (<= h2) and the third-order ones."""
        return self.h2 + self.key3


@dataclass
class _Graph:
    """The blockade graph in the narrower atom order, and its constrained counts."""

    shape: Shape
    geometry: engine.Geometry
    _memo: dict[tuple[frozenset[int], frozenset[int]], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        g = self.geometry
        n = g.n
        self.near: list[frozenset[int]] = [
            frozenset(j for j in range(n) if g.masks[i] >> j & 1) for i in range(n)
        ]
        rows_first = list(range(n))
        columns_first = sorted(range(n), key=lambda q: (q % self.shape.cols, q // self.shape.cols))
        self.order = min((rows_first, columns_first), key=self._width)
        self.width = self._width(self.order)
        place = {q: k for k, q in enumerate(self.order)}
        self.back = [0] * n
        for i, j in g.edges:
            later, earlier = (i, j) if place[i] > place[j] else (j, i)
            self.back[place[later]] |= 1 << (place[later] - place[earlier] - 1)

    def _width(self, order: list[int]) -> int:
        place = {q: k for k, q in enumerate(order)}
        return max([1, *(abs(place[i] - place[j]) for i, j in self.geometry.edges)])

    def largest(self) -> int:
        """The largest independent set's size (the most atoms a P configuration excites)."""
        full = (1 << self.width) - 1
        states = {0: 0}
        for k in range(len(self.order)):
            following: dict[int, int] = {}
            for s, most in states.items():
                t = (s << 1) & full
                following[t] = max(following.get(t, 0), most)
                if not s & self.back[k]:
                    following[t | 1] = max(following.get(t | 1, 0), most + 1)
            states = following
        return max(states.values())

    def count(self, inside: Iterable[int] = (), outside: Iterable[int] = ()) -> int:
        """The independent sets with the atoms `inside` occupied and `outside` empty."""
        key = (frozenset(inside), frozenset(outside))
        if key not in self._memo:
            self._memo[key] = self._count(*key)
        return self._memo[key]

    def _count(self, inside: frozenset[int], outside: frozenset[int]) -> int:
        full = (1 << self.width) - 1
        states = {0: 1}
        for k, q in enumerate(self.order):
            following: dict[int, int] = {}
            for s, c in states.items():
                t = (s << 1) & full
                if q not in inside:
                    following[t] = following.get(t, 0) + c
                if q not in outside and not s & self.back[k]:
                    following[t | 1] = following.get(t | 1, 0) + c
            states = following
        return sum(states.values())


def count_subspace(shape: Shape, geometry: engine.Geometry) -> int:
    """D_P, the independent sets of the blockade graph, without building any key."""
    return _Graph(shape, geometry).count()


def counts(shape: Shape, geometry: engine.Geometry) -> Counts:
    """Every size `Subspace` builds (the module docstring has each derivation)."""
    g = _Graph(shape, geometry)
    n, near = geometry.n, g.near
    dp = g.count()
    pop = sum(g.count([q]) for q in range(n))
    ns1 = n * dp - 2 * pop
    e1 = sum(g.count([], near[u] | near[v] | {u, v}) for u, v in geometry.edges)
    pairs = [(p, r) for p in range(n) for r in range(p + 1, n) if geometry.allowed[p, r]]
    ns2 = triples = three = 0
    for p, r in pairs:
        two, one, far = _second(g, p, r)
        ns2 += two
        triples += two + one
        three += far
    largest = g.largest()
    return Counts(n, len(pairs), dp, ns1 - e1, ns1, 2 * e1, ns2, triples, pop, three, largest)


def _second(g: _Graph, p: int, r: int) -> tuple[int, int, int]:
    """For the allowed pair (p, r): the S2 entries (a in P with a ⊕ {p, r} in Q1), those of
    them whose c has a single violated edge (two flips back), and the triples whose flip back
    leaves b three atoms from a."""
    near = g.near
    entries = single = far = 0
    for a, b in ((p, r), (r, p)):  # a in the set, b not: c = set - a + b
        others = near[b] - {a}
        entries += g.count([a], [b]) - g.count([a], others | {b})
        one = sum(g.count([a, x], (others - {x}) | {b}) for x in others)
        single += one
        far += one  # removing x: b = set - a + b - x
    both = near[p] | near[r] | {p, r}
    alone = g.count([], near[p] | {p, r}) + g.count([], near[r] | {p, r})
    if r in near[p]:
        entries += alone - g.count([], both)
        single += g.count([], both)  # c's only violated edge is (p, r): b = set + p or + r
    else:
        entries += alone - 2 * g.count([], both)
        shared = sum(g.count([z], both - {z}) for z in near[p] & near[r])
        entries += shared
        far += shared  # removing z
        for mine, theirs in ((near[p], near[r]), (near[r], near[p])):
            one = sum(g.count([y], (mine - {y}) | theirs | {p, r}) for y in mine)
            single += one
            far += one  # removing y
    return entries, single, far


# --- the estimate -----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Spectrum:
    """The drive-free parts of the bound of r (the module docstring): the non-blockaded pairs'
    V plus the local detuning, the largest weight, N, and the most atoms a configuration
    excites."""

    fixed: float
    w: float
    n: int
    most: int


def _spectrum(geometry: engine.Geometry, largest: int | None) -> _Spectrum:
    n = geometry.n
    edges = set(geometry.edges)
    free_v = sum(
        float(geometry.V[i, j]) for i in range(n) for j in range(i + 1, n) if (i, j) not in edges
    )
    local = float(abs(geometry.dloc).sum())
    most = n if largest is None else largest
    return _Spectrum(free_v + local, float(np.max(geometry.weights)), n, most)


def _terms(s: _Spectrum, omega: float, detuning: float, dt: float) -> int:
    spread = s.fixed + 2.0 * detuning * s.most
    drive = 0.5 * omega * s.w * s.n  # a configuration flips to at most N others
    sw = SW_ALLOWANCE * s.n * omega * s.w / (4.0 * engine.KAPPA)
    z = (0.5 * spread + drive + sw + 1e-9) * dt
    _, last = engine.series(z)
    return last + TERM_MARGIN


def chebyshev_terms(
    geometry: engine.Geometry, omega: float, detuning: float, dt: float, largest: int | None = None
) -> int:
    """K, an upper bound of the terms `chebyshev` takes in a cell with |Ω| <= omega and
    |Δ_eff| <= detuning: the module docstring's bound z of r·dt (under its Schrieffer-Wolff
    assumption), then `_blockade.series`' last term at z, and TERM_MARGIN. `largest` is the
    largest independent set (a configuration's population), N by default."""
    return _terms(_spectrum(geometry, largest), abs(omega), abs(detuning), dt)


def cell_terms(
    geometry: engine.Geometry,
    omega: float | engine.Floats,
    detuning: float | engine.Floats,
    dt: float,
    batch: int,
    n_cells: int,
    largest: int | None = None,
) -> tuple[int, int]:
    """(K summed over every row's cells, the largest K), each cell's K from its own |Ω| and
    |Δ_eff| (audit M3). `omega` and `detuning` are [batch, n_cells] arrays, or a float for
    every cell."""
    s = _spectrum(geometry, largest)
    om = np.broadcast_to(np.abs(np.asarray(omega, dtype=np.float64)), (batch, n_cells))
    de = np.broadcast_to(np.abs(np.asarray(detuning, dtype=np.float64)), (batch, n_cells))
    pairs, inverse = np.unique(
        np.stack([om.reshape(-1), de.reshape(-1)], 1), axis=0, return_inverse=True
    )
    ks = np.array([_terms(s, float(a), float(b), dt) for a, b in pairs], dtype=np.int64)
    return int(ks[inverse.reshape(-1)].sum()), max(map(int, ks), default=0)


def estimate_bytes(
    shape: Shape,
    geometry: engine.Geometry,
    d_p: int,
    *,
    batch: int,
    n_cells: int,
    grad: bool,
    itemsize: int,
    dt: float,
    omega: float | engine.Floats,
    detuning: float | engine.Floats,
    kinds: Iterable[str] = ("density",),
    shots: int | None = None,
    maps: bool = True,
    counted: Counts | None = None,
) -> int:
    """The bytes a call would need: S + T + W + L + R + F + G + B + N and the runtime (the module
    docstring). `omega` and `detuning` are every row's cells' |Ω| and |Δ_eff|, [batch, n_cells]
    (K per cell, for B and N), or a float bounding every cell; `kinds` the observables' kinds
    (a projector once per bitstring), `itemsize` the state's (16 complex128, 8 complex64),
    `maps` whether readout errors map the distribution."""
    parts = categories(
        shape,
        geometry,
        d_p,
        batch=batch,
        n_cells=n_cells,
        grad=grad,
        itemsize=itemsize,
        dt=dt,
        omega=omega,
        detuning=detuning,
        kinds=kinds,
        shots=shots,
        maps=maps,
        counted=counted,
    )
    return sum(parts.values())


def categories(
    shape: Shape,
    geometry: engine.Geometry,
    d_p: int,
    *,
    batch: int,
    n_cells: int,
    grad: bool,
    itemsize: int,
    dt: float,
    omega: float | engine.Floats,
    detuning: float | engine.Floats,
    kinds: Iterable[str] = ("density",),
    shots: int | None = None,
    maps: bool = True,
    counted: Counts | None = None,
) -> dict[str, int]:
    """`estimate_bytes` by category: S, T, W, L, R, F, G, B, N and the runtime."""
    c = counts(shape, geometry) if counted is None else counted
    n, d, q = c.n, d_p, c.dq
    d1, dq_all = d + 1, d + q
    s1, h2, s2, t, m, nnz = c.ns1, c.h2, c.ns2, c.triples, c.nnz_m, c.nnz
    weighted = not bool((geometry.weights == 1.0).all())
    wt = 8 if weighted else 0
    chunk = engine._BITS_CHUNK
    c_p, c_q, c_r, c_3 = min(d, chunk), min(q, chunk), min(dq_all, chunk), min(d, engine._CHUNK)

    persistent = (
        24 * d
        + 32 * d1
        + 8 * n * d1
        + 24 * q
        + (40 + wt) * s1
        + 4 * (d + 1)
        + 4 * (q + 1)
        + 24 * h2
        + 16 * m
        + (48 + wt) * s2
        + (16 + wt) * t
        + 4 * (d1 + 1)
        + 4 * nnz
        + 16 * n * n
    )
    build = _build(c, d, c_p, c_q, c_3, wt)
    coefficients = _coefficients(c, d1, wt)
    cell = max(
        coefficients,
        8 * d1 + 8 * nnz + 8 * nnz + 40 * d1,  # d and w, and `bounds`
        8 * d1 + 8 * nnz + 12 * d1 + 4 * nnz,  # complex64's casts
        8 * d1 + 8 * nnz + CHEBYSHEV_VECTORS * d1 * itemsize + 8 * nnz + 8 * d1,
    )
    frame = 16 * FRAME_VECTORS * dq_all + 32 * s1 + 8 * dq_all + (16 * d1 if itemsize == 8 else 0)
    frame += 16 * dq_all + 24 * dq_all  # the distribution: keys and probabilities, its squares

    wanted = [k for k in kinds if k in KINDS]
    readout = _readout(n, dq_all, c_r, wanted, batch, shots, grad, maps)

    framed = saved = backward = graph = 0
    if grad:
        framed = (
            batch * (engine.FRAME_TERMS * 2 * dq_all * 16 + 24 * s1 + 24 * dq_all)
            + (3 * 16 + 24) * s1
        )
        saved = batch * (n_cells + 2) * d1 * itemsize
        total, k = cell_terms(geometry, omega, detuning, dt, batch, n_cells, c.largest or None)
        graph = (total * (MATVEC_OPS * n + 8) + batch * n_cells * 64) * NODE_BYTES
        graph += batch * engine.FRAME_TERMS * 16 * NODE_BYTES  # the frame series' nodes
        backward = k * 2 * d1 * itemsize + 2 * coefficients  # the costliest cell's recompute
        backward += (3 * itemsize + 24) * nnz + 4 * d1 * itemsize
    return {
        "S": persistent,
        "T": build,
        "W": cell,
        "L": frame,
        "R": readout,
        "F": framed,
        "G": saved,
        "B": backward,
        "N": graph,
        "runtime": RUNTIME,
    }


def _build(c: Counts, d: int, c_p: int, c_q: int, c_3: int, wt: int) -> int:
    """T: the peak over `Subspace.__init__`'s steps of what each holds besides the persistent
    structure: the locals made before it (they live until `__init__` returns) and its own
    temporaries (contracts C7; the module docstring)."""
    n, q, s1, h2, s2, t, m, nnz = c.n, c.dq, c.ns1, c.h2, c.ns2, c.triples, c.nnz_m, c.nnz
    d1, x2 = d + 1, c.ns1 + c.h2
    tab = 17 * n * c_p  # the last chunk's y, i (int64) and ok
    flips = n * d + 9 * d + 8 * s1  # blocked, the last mask and nonzero, flipped
    lists = 24 * s1  # a_, c_, q_
    ordered = 24 * s1  # order, c1, q1
    places = 8 * n * d1  # s1pos
    second = 8 * s1 + 16 * q + 33 * x2 + 8 * h2  # pc, cnt and start, the expansion, key2
    final = 8 * c.key3 + 16 * h2 + 16 * nnz + 8 * m  # key3, u2 and inv2, wk and rows, m_keys
    # `_third`'s locals at its triple expansion: its pair lists and their concatenations, the
    # S2 loop's last tensors, the last flip's masks, the flip lists, their order, qcnt, qstart.
    held = 97 * s2 + 42 * q + 56 * s1
    # Then, one after another: the expansion (with off), j, mk, unique(mk), and both.
    third = held + max(16 * s2 + 24 * t, 40 * t, 49 * t + 8 * m, 24 * t + 58 * m)
    third = max(third, 32 * s2 + 40 * c_3, 121 * s2, 97 * s2 + 83 * q + 24 * s1)
    third = max(third, 97 * s2 + 26 * q + 96 * s1) + wt * (s2 + t)
    end = max(25 * h2, 16 * nnz, 24 * m, 24 * d1 + 8 * nnz)
    early = tab + flips
    steps = (
        33 * d,  # independent_sets: the last cat, then the sort
        (24 * n + 24) * c_p,  # P's energies, one chunk's bits and products
        (6 * 8 + 2) * n * c_p,  # tab, one chunk (with the last one's)
        tab + 17 * d1,  # wdeg
        early + 33 * d,  # blocked and flipped, one atom's masks
        early + 33 * s1,  # unique(flipped)
        early + (24 * n + 24) * c_q,  # Q1's energies
        early + lists + 16 * d,  # the S1 lists, one atom's
        early + lists + 56 * s1,  # their cat, argsort and reorder
        early + lists + ordered + 16 * s1 + wt * s1,  # s1de, s1w
        early + lists + ordered + places + 32 * s1 + 24 * (d1 + q),  # the frames' patterns
        early + lists + ordered + places + second + 24 * s1 + 16 * x2,  # the second order
        early + lists + ordered + places + second + 24 * h2,  # key2
        early + lists + ordered + places + second + third,  # the third order
        early + lists + ordered + places + second + final + end,  # the pattern
    )
    return max(steps)


def _coefficients(c: Counts, d1: int, wt: int) -> int:
    """One cell's `Subspace.coefficients`: the larger of its two peaks (computing S2's values,
    and summing the third-order terms into w), weighted terms included."""
    s1, h2, s2, t, m, nnz = c.ns1, c.h2, c.ns2, c.triples, c.nnz_m, c.nnz
    common = 8 * s1 + 8 * d1 + 8 * h2  # inv1, d, val
    peak = max(common + 8 * nnz + 40 * s2, common + 16 * s2 + 8 * t + 16 * m + 24 * nnz)
    return peak + wt * (2 * s1 + 2 * h2 + s2 + t)


def _readout(
    n: int,
    size: int,
    chunk: int,
    kinds: list[str],
    batch: int,
    shots: int | None,
    grad: bool,
    maps: bool = True,
) -> int:
    """R: the readout's bytes (the module docstring). Without a gradient a row's observables
    are read one after another, so their chunks' temporaries peak one at a time; what each row
    keeps (and, with a gradient, every chunk its graph saves) adds up. `probabilities()`'s
    dense rows are composed by phase (audit M4): while a row's distribution is built (2 dense
    arrays, 5 through the readout map of T3 errors, its own result among them) the earlier
    rows' results are kept, at most batch - 1; while any other temporary peaks, at most
    batch; and the rows' concatenation at the end holds 2 per row."""
    arrays = {"density": 3, "correlation": 3, "projector": 5}
    """float64 [chunk, N] arrays at once: the bits and their products (`SparseReadout`)."""
    graph = {"density": 1, "correlation": 2, "projector": 3}
    """Of those, the ones a gradient's graph saves, per chunk."""
    dense = 8 << n
    peaks = [arrays.get(kind, 0) * chunk * n * 8 for kind in kinds]
    kept = 2 * batch * (n + n * n) * 8  # the expectations, and their concatenation
    if shots is not None:
        peaks.append(8 * shots * (1 + 2 * n) + 16 * size + 40 * shots + 30 * shots * n)
        kept += 3 * batch * shots * n
    if grad:
        chunks = math.ceil(size / chunk) if chunk else 0
        kept += batch * sum(graph.get(kind, 0) for kind in kinds) * chunks * chunk * n * 8
        if "probabilities" in kinds:
            kept += batch * (n + 2) * dense
    held = max([0, *peaks])
    if "probabilities" in kinds:
        # The dense distribution and its index_add, the index; the readout map's loop.
        built = (5 if maps else 2) * dense + 32 * size
        held = max(held + batch * dense, built + (batch - 1) * dense, 2 * batch * dense)
    return held + kept


def check(
    shape: Shape,
    geometry: engine.Geometry,
    *,
    budget: int,
    batch: int,
    n_cells: int,
    grad: bool,
    itemsize: int,
    dt: float,
    omega: float | engine.Floats,
    detuning: float | engine.Floats,
    kinds: Iterable[str],
    shots: int | None,
    maps: bool = True,
) -> tuple[Counts, int]:
    """BLK_MEMORY when the estimate is above `budget` (step 5 of contracts C7, before the
    regime check and before `Subspace`). Returns the counts and the estimate."""
    counted = counts(shape, geometry)
    estimate = estimate_bytes(
        shape,
        geometry,
        counted.dp,
        batch=batch,
        n_cells=n_cells,
        grad=grad,
        itemsize=itemsize,
        dt=dt,
        omega=omega,
        detuning=detuning,
        kinds=kinds,
        shots=shots,
        maps=maps,
        counted=counted,
    )
    if estimate > budget:
        refuse("BLK_MEMORY", shape=shape.name, estimate=estimate, dp=counted.dp, budget=budget)
    return counted, estimate
