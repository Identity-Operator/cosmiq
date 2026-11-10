"""The blockade fast mode's envelope (Stage 6b, contracts §B2, D64): a run is allowed only on
a cell round 5 tested and passed, and everything else is refused with a message naming the
limit. Nothing here estimates an error.

A request is matched in three steps:
1. **the register** against the whitelisted shapes (`recognise`): chains and the row-offset
   triangular patches at 4.8 µm, the square lattices at 4.8 µm, and `blockade="kings"` on the
   square lattices at the three (spacing, Ω) pairs. Every atom must be within 0.01 µm
   (Euclidean) of its position, atom order row by row as `Register.chain`, `.triangular` and
   `.rectangular` build them; a translation is allowed, a rotation or reflection isn't.
2. **each batch row's program** against the classes (`classify`), as functions of time: a
   sweep, b constant drive, d the kings programs, e one phase step at exactly 2 µs inside a, b
   or d, f round 4's Q1 pulse layout (the gradient class). Class c, the feature programs, is
   refused through the API: see `FEATURES_REFUSED`.
3. **the cell** (`allowed`): the family, class, size, precision and device against the
   table, which also says which observables the cell supports. A cell that failed a test, or
   whose test wasn't run, is refused by name (`REFUSED`; on CUDA, `CUDA_REFUSED`), and on CUDA
   a step runs only inside the base program it was tested in (`CUDA_STEP_BASES`).

The numbers are round 5's (its raw records, `bench/stage6b-feasibility-5/programs5.json` and
`results_box/results/*.json`) and the 6b exits'.

**Stage 6c-1** (contracts C1-C3): every refusal here has a registered code and goes through the
call's `Checks`. A bypassable one (UNTESTED or FAILED: a size outside the table, a cell, a
precision or device that wasn't run, the observables of a density-only cell, gradients outside
class f) is recorded and the check continues with a defined value (contracts C3.2): `recognise`
returns the family shape at any size, and `allowed` returns `NONE`, no claim. The hard ones
(unrecognised registers and programs, the band, phase gradients) raise at once. Called without
`checks`, each function checks strictly on its own, as before 6c.
"""

import contextlib
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import Checks
from cosmiq._schedule import Schedule
from cosmiq._wire import ChannelName

Floats = npt.NDArray[np.float64]

SPACING = 4.8
"""µm: the only spacing tested for chains, triangles and squares (round 5, P1-P3)."""
POSITION_TOLERANCE = 0.01
"""µm: how far (Euclidean) an atom may be from the whitelisted shape's position, after a
translation."""
KINGS_PAIRS = ((4.8, 3.4), (5.2, 2.2), (5.6, 1.4))
"""(spacing µm, peak Ω rad/µs): the kings pairs round 5's P3 ran (`run5.KINGS_PAIRS`)."""
REFUSED_BAND = (5.15, 5.45)
"""µm: the band P4 sampled, refused for every family (contracts §B2, audit B1)."""
C6 = 5420158.53
"""rad·µm⁶/µs: the C6 every round ran with (`feas_t.C6`, cosmiq-ref-1's species.c6)."""
OMEGA_MAX = 15.079644737231007
"""rad/µs: the sweep's and the constant drive's Ω (`feas_t.OM`, 2π·2.4 MHz)."""
DELTA_MAX = 113.09733552923255
"""rad/µs: the sweep's last detuning (`feas_t.DMAX`, 2π·18 MHz)."""
DT = 0.02
"""µs: the cells every round ran on (round 3's 20 ns midpoint staircase)."""
DURATION = 4.0
"""µs: classes a, b, d, e and f."""
STEP_TIME = 2.0
"""µs: class e's step time (round 5's P5)."""
STEP_CELL = 100
"""Class e's step comes before this cell: t = 2 µs."""
STEP_MAX = 0.3
"""rad: class e's largest |δφ| (P5 ran ±0.05, 0.1, 0.2, 0.3)."""
VALUE_TOLERANCE = 1e-6
"""rad/µs: how far a program's Ω or Δ may be from the class program's at any time (float
noise only)."""
TIME_TOLERANCE = 1e-9
"""µs: how far a class f breakpoint or class e's step may be from its time (float noise only;
sampling's own tolerance, `_schedule.DT_TOLERANCE`)."""
SWEEP_TIMES = (0.0, 0.5, 3.5, 4.0)
"""µs: the sweep's breakpoints (the constant drive has none inside)."""
SWEEP, CONSTANT = "sweep", "constant"
"""A base program's drive (`Program.drive`): the sweep or the constant drive."""

TRI_SHAPES = {9: (3, 3), 12: (3, 4), 16: (4, 4), 20: (4, 5), 24: (4, 6)}
TRI_SHAPES.update({28: (4, 7), 30: (5, 6), 32: (4, 8), 35: (5, 7)})
"""N -> (rows, cols) of the triangular patches round 5 ran (`feas_t.TRI_RC`)."""
SQUARE_SHAPES = {12: (3, 4), 16: (4, 4), 20: (4, 5), 24: (4, 6)}
"""N -> (rows, cols) of the square lattices round 5 ran (`run5.SQ_RC` without 3x3)."""
KINGS_SHAPES = {9: (3, 3), **SQUARE_SHAPES}
"""N -> (rows, cols) of the kings lattices round 5 ran (`run5.SQ_RC`)."""

ALL = "all"
"""A cell's observables: densities, correlations (the blockade graph's pairs claimed), the
bitstring distribution, projectors (not claimed) and shots."""
DENSITY = "density"
"""A cell's observables: densities only (the stored sweeps at 28-35, which ran no P6, and
complex64, compared with complex128 in densities only)."""
NONE = "none claimed"
"""No cell at all: a run that bypassed a refusal through `unverified=` (contracts C3.2). Every
observable runs as asked, and no accuracy claim applies."""

CHAIN_SIZES = (8, 12, 16, 20, 24, 28)
"""The chain lengths round 5 ran; no other length is allowed (D67: no interpolation)."""


def _sizes(levels: Mapping[int, str], sizes: Sequence[int] | range, level: str) -> dict[int, str]:
    return {**levels, **dict.fromkeys(sizes, level)}


CELLS: Mapping[tuple[str, str], Mapping[int, str]] = {
    # Chains: only at the tested lengths (D67 drops D65's in-between sizes).
    ("chain", "a"): _sizes(dict.fromkeys((8, 12, 16, 20, 24), ALL), (28,), DENSITY),
    ("chain", "b"): dict.fromkeys(CHAIN_SIZES, ALL),
    ("chain", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("chain", "f"): dict.fromkeys((8, 12, 16), ALL),
    ("tri", "a"): _sizes(dict.fromkeys((9, 12, 16, 20, 24), ALL), (28, 30, 32, 35), DENSITY),
    ("tri", "b"): dict.fromkeys(TRI_SHAPES, ALL),
    ("tri", "c"): {32: ALL},
    ("tri", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("tri", "f"): dict.fromkeys((12, 16), ALL),
    ("square", "a"): dict.fromkeys(SQUARE_SHAPES, ALL),
    ("square", "c"): {24: ALL},
    ("square", "e"): dict.fromkeys(SQUARE_SHAPES, ALL),
    ("square", "f"): dict.fromkeys((12, 16, 20), ALL),
    ("kings", "c"): dict.fromkeys(KINGS_SHAPES, ALL),
    ("kings", "d"): dict.fromkeys(KINGS_SHAPES, ALL),
    ("kings", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("kings", "f"): dict.fromkeys((12, 16, 20, 24), ALL),
}
"""complex128 cells (contracts §B2's table, less D66's refusals): (family, class) ->
{N: observables}."""
REFUSED: Mapping[tuple[str, str, int], str] = {
    ("tri", "f", 9): (
        "against the full space on the device's 4 ns clock its densities missed the 1e-3 rule "
        "(1.0022708198137997e-3, round 4's random pulse r2; exit B3.3)"
    ),
    ("square", "f", 24): (
        "its Jacobians against round 5's stored reference Jacobians weren't run (exit B3.2: the "
        "CPU box ran out of memory, and 24 checkpointed backward passes per pulse didn't fit the "
        "GPU session)"
    ),
}
"""Cells of contracts §B2 that failed a 6b test or whose test wasn't run, refused by name
(D66)."""
REFUSED_CODES: Mapping[tuple[str, str, int], str] = {
    ("tri", "f", 9): "BLK_FAILED",
    ("square", "f", 24): "BLK_UNRUN",
}
"""Each `REFUSED` cell's code: tri 3x3's failed its rule (FAILED), square 4x6's wasn't run
(UNTESTED; audit m6)."""
C64_CELLS: Mapping[tuple[str, str], Mapping[int, str]] = {
    ("chain", "a"): {24: DENSITY},
    ("chain", "b"): dict.fromkeys((24, 28), DENSITY),
    ("tri", "a"): dict.fromkeys((24, 28, 32), DENSITY),
    ("tri", "b"): dict.fromkeys((24, 28, 32), DENSITY),
}
"""complex64 cells, on CUDA only, densities only: the cells the GPU session passed in complex64
against complex128 (densities within 1e-4, forward-then-reverse drift within 1e-4). Not run
there, so refused: the chain sweep at 28, tri 35."""
CUDA_CELLS: Mapping[tuple[str, str], frozenset[int]] = {
    ("chain", "a"): frozenset({24}),
    ("chain", "b"): frozenset({24, 28}),
    ("chain", "e"): frozenset({24}),
    ("tri", "a"): frozenset({24, 28, 32}),
    ("tri", "b"): frozenset({24, 28, 30, 32}),
    ("tri", "e"): frozenset({24}),
    ("square", "e"): frozenset({24}),
    ("kings", "d"): frozenset({24}),
    ("kings", "e"): frozenset({24}),
    ("kings", "f"): frozenset({24}),
}
"""complex128 on CUDA: the cells the GPU session passed (production against round 5's
prototype rerun on the same box and its stored numbers, within 1e-8; kings 4x6's gradients
against the CPU's Jacobian), all at N >= 24. Smaller registers run on the CPU; tri 35, the tri
sweep at 30 and the chain sweep at 28 weren't run on CUDA. Square e at 24 passed its case, but
its base, the square 4x6 sweep, is refused on CUDA (`CUDA_REFUSED`), so it is refused all the
same; a step runs only inside its tested base (`CUDA_STEP_BASES`)."""
CUDA_REFUSED: Mapping[tuple[str, str, int], str] = {
    ("square", "a", 24): (
        "the GPU session ran no case of its own: its only square 4x6 case was round 5's P5 "
        "sweep, whose branches all step the phase at 2 µs, so the sweep without a step was "
        "compared only up to 2 µs"
    ),
}
"""complex128 cells refused on CUDA by name (fix audit M1); they stay allowed on the CPU."""
CUDA_STEP_BASES: Mapping[str, tuple[str, str]] = {
    "chain": ("b", CONSTANT),
    "tri": ("b", CONSTANT),
    "square": ("a", SWEEP),
    "kings": ("d", CONSTANT),
}
"""Class e on CUDA, per family: the base program (kind, drive) the GPU session's step case ran
in (round 5's P5 at N = 24: the constant drive on chain, tri and kings, the sweep on square).
The other base's cases weren't run on CUDA (their lane produced nothing), so a step inside it is
refused there (fix audit m1)."""
KINGS_ONLY_FIRST_PAIR = frozenset({"e", "f"})
"""Kings classes tested only at (4.8 µm, 3.4): the phase step (P5) and gradients (P3 FD)."""

CLASS_NAMES = {
    "a": "the sweep (class a)",
    "b": "the constant drive (class b)",
    "c": "a feature program (class c)",
    "d": "a kings program (class d)",
    "e": "one phase step (class e)",
    "f": "the gradient layout (class f)",
}
BASE_NAMES: Mapping[tuple[str, str], str] = {
    ("a", SWEEP): "the sweep (class a)",
    ("b", CONSTANT): "the constant drive (class b)",
    ("d", SWEEP): "the kings sweep (class d)",
    ("d", CONSTANT): "the kings constant drive (class d)",
}
"""The base programs a step can sit inside, (kind, drive) -> name."""

# Class f: round 4's Q1 layout (`q1.OMK`, `q1.DEK`), knot values within the tested pulses'.
F_OMEGA_TIMES = (0.0, 0.5, 2.0, 3.5, 4.0)
F_DELTA_TIMES = (0.0, 2.0, 4.0)
F_FREE_OMEGA = frozenset({1, 2, 3})
F_FREE_DELTA = frozenset({0, 1, 2})
F_RANGES = {
    # Chains, triangles, squares: min/max over the Q1 pulses' knots (sweep, r1-r3),
    # bench/stage6b-feasibility-5/refs4q1/q1_*.json and results_box/results/p3fd_square*.json
    # "theta0", exactly (the tested pulses themselves must pass).
    "nearest": ((6.2127201606066995, OMEGA_MAX), (-89.59489001081295, 113.0)),
    # Kings at (4.8, 3.4): results_box/results/p3fd_kings*.json "theta0" (25.5 is the
    # energy-scaled sweep's last knot).
    "kings": ((1.4007789251102427, 3.4), (-99.21035395202898, 25.5)),
}
"""(Ω knot range, Δ knot range), rad/µs, per graph."""


@dataclass(frozen=True)
class Caps:
    """Class c's per-family caps, at the tested values."""

    delta: tuple[float, float]
    """rad/µs: the cells' Δ."""
    peak: float
    """rad/µs: the largest Ω."""
    gap: float
    """The smallest G/(Ω·w) (`_blockade.regime`)."""


FEATURE_CAPS: Mapping[tuple[str, float], Caps] = {
    # bench/stage6b-feasibility-5/programs5.json (the GoverOm_min equal the results JSON's),
    # exactly: set p2, class dev, tri 32 (20 programs).
    ("tri", SPACING): Caps(
        (-109.28081767806789, 110.81103049219308), 13.895108369684367, 25.329780854399598
    ),
    # set p2, class dev, square 24 (20 programs).
    ("square", SPACING): Caps(
        (-102.3139054792758, 112.55242495633841), 14.870034777260875, 27.234538832233827
    ),
    # Kings at 4.8 µm has no caps: its programs (set p2 kings 24, Δ up to 40.03, and set p3k
    # pair 0, N 9-24) differ by N, so should class c open, they need caps per (family, N).
    # set p3k pair 1 (15 programs, N 9-24).
    ("kings", 5.2): Caps(
        (-108.03822005252809, -6.304398862800552), 2.163653582157075, 17.422630436680482
    ),
    # set p3k pair 2 (15 programs, N 9-24).
    ("kings", 5.6): Caps(
        (-112.5367968792992, 5.483488984288645), 1.298969819135193, 34.38140970831619
    ),
}
"""Class c, per family (kings per spacing): `run5.gen_program`'s P2 and P3 programs (dead
while class c is refused through the API)."""
FEATURE_DURATION = (2.0, 5.0)
FEATURE_SLEW = (200.0, 2000.0)
"""rad/µs²: Ω and Δ slew (`gen_program`; cosmiq-ref-1's slew_max)."""
FEATURE_LOCAL = (-DELTA_MAX, 0.0)
"""rad/µs: the static local detuning's range (`run5.DLOC_MAX`)."""
FEATURES_REFUSED = (
    "feature programs (class c) aren't open through the API: the tested ones (round 5's P2 "
    "and P3) all had a φ ramp and per-atom Ω weights, and a cosmiq program can express "
    "neither (the phase is piecewise-constant, R16, and the weights are the local "
    "detuning's), so no cosmiq program matches a tested one"
)
"""Why class c is refused (contracts §B2's c can't be met; written up for the lead)."""


# --- the register --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Shape:
    """A whitelisted register: `nominal` is the shape's positions, translated onto the
    user's atom 0."""

    family: str
    rows: int
    cols: int
    spacing: float
    nominal: Floats

    @property
    def n(self) -> int:
        return self.rows * self.cols

    @property
    def radius(self) -> float:
        """µm: the blockade graph's reach (kings: the diagonal)."""
        return self.spacing * (math.sqrt(2) if self.family == "kings" else 1.0)

    @property
    def omega(self) -> float:
        """rad/µs: the peak Ω of the family's classes a, b and d."""
        return dict(KINGS_PAIRS)[self.spacing] if self.family == "kings" else OMEGA_MAX

    @property
    def name(self) -> str:
        if self.family == "chain":
            return f"chain {self.n}"
        at = f" at {self.spacing:g} µm" if self.family == "kings" else ""
        return f"{self.family} {self.rows}x{self.cols}{at}"


def canonical(family: str, rows: int, cols: int, spacing: float) -> Floats:
    """The shape's positions, row by row: x = column, y = row (triangles: odd rows shifted by
    half a spacing, rows √3/2 apart), as `Register` builds them."""
    pitch = math.sqrt(3) / 2 if family == "tri" else 1.0
    shift = 0.5 if family == "tri" else 0.0
    grid = [(c + shift * (r % 2), r * pitch) for r in range(rows) for c in range(cols)]
    return np.array(grid, dtype=np.float64) * spacing


def _candidates(n: int, kings: bool) -> list[tuple[str, int, int, float]]:
    if kings:
        rc = KINGS_SHAPES.get(n)
        return [("kings", *rc, a) for a, _ in KINGS_PAIRS] if rc else []
    out = [("chain", 1, n, SPACING)] if n in CHAIN_SIZES else []
    for family, table in (("tri", TRI_SHAPES), ("square", SQUARE_SHAPES)):
        if n in table:
            out.append((family, *table[n], SPACING))
    return out


def _families(n: int, kings: bool) -> list[tuple[str, int, int, float]]:
    """Every shape of a tested family with n atoms at its tested spacing, in the order
    `unverified=` tries them (contracts C3.2): the chain (1 x n), then triangles, then squares
    (rows >= 2 and columns >= 2, both r x c and c x r, fewer rows first); with
    blockade="kings", kings lattices only, at the three pairs."""
    grids = [(r, n // r) for r in range(2, n // 2 + 1) if n % r == 0 and n // r >= 2]
    if kings:
        return [("kings", r, c, a) for r, c in grids for a, _ in KINGS_PAIRS]
    out = [("chain", 1, n, SPACING)] if n >= 2 else []
    for family in ("tri", "square"):
        out += [(family, r, c, SPACING) for r, c in grids]
    return out


def _match(positions: Floats, family: str, rows: int, cols: int, a: float) -> Shape | None:
    nominal = canonical(family, rows, cols, a)
    moved = positions - positions[0]
    if np.linalg.norm(moved - (nominal - nominal[0]), axis=1).max() <= POSITION_TOLERANCE:
        return Shape(family, rows, cols, a, nominal - nominal[0] + positions[0])
    return None


@contextlib.contextmanager
def _collecting(checks: Checks | None) -> Iterator[Checks]:
    """The call's checks; without them, strict checks of this function's own, closed (and so
    raised) when it returns."""
    own = Checks(allow_unverified=False) if checks is None else checks
    yield own
    if checks is None:
        own.close()


def recognise(positions: Floats, blockade: str | None, checks: Checks | None = None) -> Shape:
    """The whitelisted shape these positions are. A tested family's shape at another size is
    a BLK_SIZE hit (the shape is returned); anything else is refused (BLK_REGISTER, or
    BLK_BAND in the 5.15-5.45 µm band)."""
    with _collecting(checks) as own:
        shape = _recognise(np.asarray(positions, dtype=np.float64), blockade, own)
    return shape


def _recognise(positions: Floats, blockade: str | None, checks: Checks) -> Shape:
    n, kings = len(positions), blockade == "kings"
    for family, rows, cols, a in _candidates(n, kings):
        shape = _match(positions, family, rows, cols, a)
        if shape is not None:
            return shape
    d = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    nearest = float(np.min(d[~np.eye(n, dtype=bool)])) if n > 1 else 0.0
    if kings:
        tested = (
            "blockade='kings' takes the square lattices 3x3, 3x4, 4x4, 4x5 and 4x6 "
            "(rows x columns, Register.rectangular) at 4.8, 5.2 or 5.6 µm"
        )
    else:
        tested = (
            "space='blockade' takes chains of 8, 12, 16, 20, 24 or 28 atoms (Register.chain; "
            "no lengths in between), the triangular patches 3x3, 3x4, 4x4, 4x5, 4x6, 4x7, 5x6, "
            "4x8 and 5x7 (rows x columns, Register.triangular) and the square lattices 3x4, "
            "4x4, 4x5 and 4x6 (Register.rectangular), all at 4.8 µm"
        )
    rest = (
        f"{tested}, every atom within {POSITION_TOLERANCE} µm, row by row; rotated or reflected "
        "registers don't match"
    )
    for family, rows, cols, a in _families(n, kings):
        shape = _match(positions, family, rows, cols, a)
        if shape is not None:
            subject = (
                f"this register of {n} atoms ({shape.name}, nearest neighbours {nearest:.3f} µm) "
                "isn't a tested shape"
            )
            checks.hit("BLK_SIZE", subject=subject, why=rest)
            return shape
    common = {"n": n, "nearest": nearest, "tested": tested, "tolerance": POSITION_TOLERANCE}
    if REFUSED_BAND[0] <= nearest <= REFUSED_BAND[1]:
        checks.fail("BLK_BAND", low=REFUSED_BAND[0], high=REFUSED_BAND[1], **common)
    checks.fail("BLK_REGISTER", **common)


# --- the programs ------------------------------------------------------------------------


@dataclass(frozen=True)
class Program:
    """A batch row's class: `kind` is a, b, d or f; `step` is class e's δφ (inside a, b or
    d), None otherwise; `drive` is the program a, b or d draws, `SWEEP` or `CONSTANT` (kings d
    is either), None for f."""

    kind: str
    step: float | None = None
    drive: str | None = None

    @property
    def cell(self) -> str:
        """The table's column: e for a stepped program, else its kind."""
        return "e" if self.step is not None else self.kind


def _interp(t: Floats, times: Sequence[float] | Floats, values: Sequence[float] | Floats) -> Floats:
    out: Floats = np.interp(t, times, values)
    return out


def sweep(t: Floats, omega: float, scale: float = 1.0) -> tuple[Floats, Floats]:
    """Round 1's sweep at the times t: Ω ramps 0 -> omega over 0.5 µs, holds, and
    ramps down over the last 0.5 µs; Δ goes linearly from -40·scale to 113.097·scale over
    4 µs (`sw4.sweep_prog`)."""
    om = _interp(t, SWEEP_TIMES, (0.0, omega, omega, 0.0))
    return om, _interp(t, (0.0, DURATION), (-40.0 * scale, DELTA_MAX * scale))


def constant(t: Floats, omega: float) -> tuple[Floats, Floats]:
    """The constant drive: Ω = omega, Δ = 0 (`sw4.const_prog`)."""
    return np.full_like(t, omega), np.zeros_like(t)


def kings_scale(spacing: float, omega: float) -> float:
    """The kings sweep's energy scale s at a pair (`run5.kings_sweep_scale`): Ω/Ω_max at
    (4.8, 3.4), round 4's value; elsewhere 0.995·(V_diag - κΩ)/(-40 + (Δ_max + 40)·3.5/4),
    the sweep's Δ at 3.5 µs (93.96016858807848), which keeps G/Ω >= κ."""
    if spacing == KINGS_PAIRS[0][0]:
        return omega / OMEGA_MAX
    v_diag = C6 / (spacing * math.sqrt(2)) ** 6
    return 0.995 * (v_diag - 10.0 * omega) / (-40.0 + (DELTA_MAX + 40.0) * 3.5 / DURATION)


def _near(times: Sequence[float], layout: Sequence[float]) -> bool:
    return len(times) == len(layout) and all(
        abs(a - b) <= TIME_TOLERANCE for a, b in zip(times, layout, strict=True)
    )


def classify(
    schedule: Schedule,
    row: int,
    shape: Shape,
    gradient: bool = False,
    checks: Checks | None = None,
) -> Program:
    """Row `row`'s class, or a refusal naming why it is none of them (BLK_PROGRAM, BLK_STEP,
    BLK_FEATURES, all hard; class f's knots outside the tested ranges are BLK_GRAD_KNOTS).

    The program is compared with each class's as a function of time, not on the 20 ns cells:
    Ω and Δ are piecewise linear (R16), so they match a class within `VALUE_TOLERANCE` at
    every time exactly when they do at every breakpoint of either, and a program that
    differs between the cell midpoints doesn't match. Class f is the pwl layout itself (5 Ω
    and 3 Δ knots at its times). With `gradient`, a program in that layout is class f even
    when its knots draw the sweep or a kings program, since gradients are taken only there."""
    with _collecting(checks) as own:
        program = _classify(schedule, row, shape, gradient, own)
    return program


def _classify(
    schedule: Schedule, row: int, shape: Shape, gradient: bool, checks: Checks
) -> Program:
    where = f"batch row {row}: " if schedule.batch_size > 1 else ""
    if "local_detuning" in schedule.channels:
        checks.fail("BLK_FEATURES", where=where, why=FEATURES_REFUSED)
    amplitude, detuning = schedule.channels["amplitude"], schedule.channels["detuning"]
    if amplitude.kind != "pwl" or detuning.kind != "pwl":
        why = f"Ω and Δ must be piecewise linear, as every tested program was; {_unknown(shape)}"
        checks.fail("BLK_PROGRAM", where=where, why=why)
    step = _step(schedule, row, where, checks)
    if not math.isclose(schedule.duration, DURATION, abs_tol=TIME_TOLERANCE):
        why = (
            f"the program lasts {schedule.duration:g} µs; classes a, b, d, e and f last 4 µs, "
            f"and {FEATURES_REFUSED}"
        )
        checks.fail("BLK_PROGRAM", where=where, why=why)
    layout = _near(amplitude.times, F_OMEGA_TIMES) and _near(detuning.times, F_DELTA_TIMES)
    if not (gradient and layout):
        base = _base(schedule, row, shape)
        if base is not None:
            return Program(base[0], step, base[1])
    if layout:
        if step is not None:
            why = (
                "a phase step inside the gradient layout (class f); a step is allowed only "
                "inside the sweep or the constant drive (class e)"
            )
            checks.fail("BLK_STEP", where=where, why=why)
        _check_knots(schedule, row, shape, where, checks)
        return Program("f")
    checks.fail("BLK_PROGRAM", where=where, why=_unknown(shape))


def _step(schedule: Schedule, row: int, where: str, checks: Checks) -> float | None:
    """Class e's δφ: the phase (piecewise constant, R16) may change once, at exactly 2 µs,
    by at most `STEP_MAX`; None when it never changes."""
    phase = schedule.channels["phase"]
    values = phase.values[row].detach().cpu().numpy()
    edges = [k for k in range(1, len(values)) if values[k] != values[k - 1]]
    if len(edges) > 1:
        why = (
            f"the phase steps {len(edges)} times; space='blockade' allows one step, at t = 2 µs "
            f"with |δφ| <= {STEP_MAX} (class e)"
        )
        checks.fail("BLK_STEP", where=where, why=why)
    if not edges:
        return None
    k = edges[0]
    at, dphi = phase.times[k], float(values[k] - values[k - 1])
    if abs(at - STEP_TIME) > TIME_TOLERANCE or abs(dphi) > STEP_MAX:
        why = (
            f"a phase step of {dphi:+.4g} rad at t = {at!r} µs; space='blockade' allows one "
            f"step, at t = 2 µs exactly with |δφ| <= {STEP_MAX} (class e)"
        )
        checks.fail("BLK_STEP", where=where, why=why)
    return dphi


def _base(schedule: Schedule, row: int, shape: Shape) -> tuple[str, str] | None:
    """(a, b or d, its drive) when the row's Ω and Δ are that class's program at every time,
    else None."""
    omega = shape.omega
    targets: list[tuple[str, str, Callable[[Floats], tuple[Floats, Floats]]]]
    if shape.family == "kings":
        s = kings_scale(shape.spacing, omega)
        targets = [
            ("d", SWEEP, lambda t: sweep(t, omega, s)),
            ("d", CONSTANT, lambda t: constant(t, omega)),
        ]
    else:
        targets = [
            ("a", SWEEP, lambda t: sweep(t, omega)),
            ("b", CONSTANT, lambda t: constant(t, omega)),
        ]
    amplitude, detuning = schedule.channels["amplitude"], schedule.channels["detuning"]
    # Both sides are linear between consecutive points of this union, so their largest
    # difference is at one of its points.
    t = np.union1d(np.union1d(amplitude.times, detuning.times), SWEEP_TIMES)
    om = _interp(t, amplitude.times, amplitude.values[row].detach().cpu().numpy())
    de = _interp(t, detuning.times, detuning.values[row].detach().cpu().numpy())
    for kind, drive, program in targets:
        want_om, want_de = program(t)
        if max(np.abs(om - want_om).max(), np.abs(de - want_de).max()) <= VALUE_TOLERANCE:
            return kind, drive
    return None


def _check_knots(schedule: Schedule, row: int, shape: Shape, where: str, checks: Checks) -> None:
    (o_lo, o_hi), (d_lo, d_hi) = F_RANGES["kings" if shape.family == "kings" else "nearest"]
    om = schedule.channels["amplitude"].values[row].detach().cpu().numpy()
    de = schedule.channels["detuning"].values[row].detach().cpu().numpy()
    if om[0] != 0.0 or om[-1] != 0.0:
        why = "the gradient layout (class f) starts and ends at Ω = 0"
        checks.hit("BLK_GRAD_KNOTS", where=where, why=why)
    inner = om[1:-1]
    if inner.min() < o_lo or inner.max() > o_hi:
        why = (
            f"the gradient layout's Ω knots must be in [{o_lo:g}, {o_hi:g}] rad/µs (the tested "
            f"pulses'); got {inner.min():.4g} .. {inner.max():.4g}"
        )
        checks.hit("BLK_GRAD_KNOTS", where=where, why=why)
    if de.min() < d_lo or de.max() > d_hi:
        why = (
            f"the gradient layout's Δ knots must be in [{d_lo:g}, {d_hi:g}] rad/µs (the tested "
            f"pulses'); got {de.min():.4g} .. {de.max():.4g}"
        )
        checks.hit("BLK_GRAD_KNOTS", where=where, why=why)


def _unknown(shape: Shape) -> str:
    if shape.family == "kings":
        omega, s = shape.omega, kings_scale(shape.spacing, shape.omega)
        tested = (
            f"blockade='kings' at {shape.spacing:g} µm runs the energy-scaled sweep (Ω ramps "
            f"0 -> {omega:g} over 0.5 µs, holds, ramps down over the last 0.5 µs; Δ linear from "
            f"{-40 * s:.6g} to {DELTA_MAX * s:.6g}) or the constant drive (Ω = {omega:g}, Δ = 0), "
            "both 4 µs (class d)"
        )
        if shape.spacing == KINGS_PAIRS[0][0]:
            tested += ", and round 4's gradient layout (class f)"
    else:
        tested = (
            f"the sweep (Ω ramps 0 -> {OMEGA_MAX!r} over 0.5 µs, holds, ramps down over the last "
            f"0.5 µs; Δ linear from -40 to {DELTA_MAX!r}; 4 µs; class a), the constant drive "
            f"(Ω = {OMEGA_MAX!r}, Δ = 0, 4 µs; class b) and round 4's gradient layout (Ω knots "
            "at 0, 0.5, 2, 3.5, 4 µs starting and ending at 0, Δ knots at 0, 2, 4 µs; class f)"
        )
    return f"this program isn't a tested class: {tested}; on 20 ns cells; {FEATURES_REFUSED}"


# --- the cells ---------------------------------------------------------------------------


def allowed(
    shape: Shape, program: Program, single: bool, cuda: bool, checks: Checks | None = None
) -> str:
    """The cell's observables (ALL or DENSITY), or NONE after a bypassable hit: a size outside
    the table (BLK_SIZE), a class not tested on the family (BLK_CELL), a cell refused by name
    (BLK_UNRUN, BLK_FAILED), complex64 (BLK_C64) or CUDA (BLK_CUDA) where it wasn't run. A
    phase step (class e) runs only inside a program that is allowed on its own at the same
    cell, and on CUDA only inside the base program it was tested in."""
    with _collecting(checks) as own:
        level = _allowed(shape, program, single, cuda, own)
    return level


def _allowed(
    shape: Shape,
    program: Program,
    single: bool,
    cuda: bool,
    checks: Checks,
    prefix: str = "",
    **inside: object,
) -> str:
    """`allowed`. `prefix` and `inside` are a class e base call's (`_base_allowed`): its hits
    stand with their own codes, their text prefixed and their detail marked (contracts m2)."""
    level = ALL
    hit = program.step is not None and _base_allowed(shape, program, single, cuda, checks) == NONE
    cell = program.cell
    key = (shape.family, cell)
    label = f"{prefix}{CLASS_NAMES[cell]} on {shape.name}"
    if shape.family == "kings" and cell in KINGS_ONLY_FIRST_PAIR and shape.spacing != 4.8:
        why = f"kings run {CLASS_NAMES[cell]} only at (4.8 µm, Ω 3.4)"
        checks.hit("BLK_CELL", label=label, why=why, **inside)
        hit = True
    reason = REFUSED.get((shape.family, cell, shape.n))
    sizes = CELLS.get(key, {})
    if reason is not None:
        if REFUSED_CODES[(shape.family, cell, shape.n)] == "BLK_FAILED":
            checks.hit("BLK_FAILED", label=label, reason=reason, **inside)
        else:
            checks.hit("BLK_UNRUN", label=label, reason=reason, **inside)
        hit = True
    elif not sizes:
        why = f"this class wasn't tested on {shape.family} registers"
        checks.hit("BLK_CELL", label=label, why=why, **inside)
        hit = True
    elif shape.n not in sizes:
        why = f"tested only at N {_listed(sizes)}; got N = {shape.n}"
        checks.hit("BLK_SIZE", subject=label, why=why, **inside)
        hit = True
    else:
        level = sizes[shape.n]
    if single:
        c64 = C64_CELLS.get(key, {})
        if shape.n not in c64:
            where = f"at N {_listed(c64)}" if c64 else "nowhere"
            checks.hit("BLK_C64", label=label, where=f"{where} for it", **inside)
            hit = True
        elif not cuda:
            where = "only on CUDA, where it was tested"
            checks.hit("BLK_C64", label=label, where=where, **inside)
            hit = True
        else:
            level = c64[shape.n]
    elif cuda and not _cuda_allowed(shape, program, label, checks, **inside):
        hit = True
    return NONE if hit else level


def _cuda_allowed(
    shape: Shape, program: Program, label: str, checks: Checks, **inside: object
) -> bool:
    """complex128 on CUDA: a cell the GPU session passed, not refused by name, and a step only
    inside the base program it was tested in. False after a BLK_CUDA hit (the first one: the
    others would say the same)."""
    cell = program.cell
    reason = CUDA_REFUSED.get((shape.family, cell, shape.n))
    if reason is not None:
        checks.hit("BLK_CUDA", label=label, why=f" is refused on CUDA: {reason}", **inside)
        return False
    tested = sorted(CUDA_CELLS.get((shape.family, cell), frozenset()))
    if shape.n not in tested:
        where = f"at N {_listed(dict.fromkeys(tested, ALL))} only" if tested else "nowhere"
        why = f": on CUDA it was tested {where} (the GPU session ran N >= 24)"
        checks.hit("BLK_CUDA", label=label, why=why, **inside)
        return False
    if program.step is None:
        return True
    base = CUDA_STEP_BASES[shape.family]
    held = (program.kind, program.drive or "")
    if held != base:
        why = (
            f": on CUDA it was tested only inside {BASE_NAMES[base]} (round 5's P5 at N = 24), "
            f"not inside {BASE_NAMES.get(held, CLASS_NAMES[program.kind])}"
        )
        checks.hit("BLK_CUDA", label=label, why=why, **inside)
        return False
    return True


def _base_allowed(shape: Shape, program: Program, single: bool, cuda: bool, checks: Checks) -> str:
    """The base program of a step (class e) at the same cell: its hits stand with their own
    codes, marked inside="class e"."""
    prefix = (
        f"one phase step (class e) on {shape.name} runs only inside a program allowed there on "
        "its own, and "
    )
    base = Program(program.kind, drive=program.drive)
    return _allowed(shape, base, single, cuda, checks, prefix, inside="class e")


def _listed(sizes: Mapping[int, str]) -> str:
    """ "8-24 (all observables), 25-28 (density only)"."""
    runs: list[tuple[int, int, str]] = []
    for n in sorted(sizes):
        if runs and runs[-1][1] == n - 1 and runs[-1][2] == sizes[n]:
            runs[-1] = (runs[-1][0], n, sizes[n])
        else:
            runs.append((n, n, sizes[n]))
    parts = []
    for lo, hi, level in runs:
        span = f"{lo}" if lo == hi else f"{lo}-{hi}"
        parts.append(span + (" (density only)" if level == DENSITY else ""))
    return ", ".join(parts)


def check_features(
    shape: Shape,
    omega: Floats,
    delta: Floats,
    duration: float,
    gap: float,
    slews: tuple[float, float],
    local: tuple[float, float],
) -> list[str]:
    """Class c's limits on one program (the generator's, with the per-family caps): the
    broken ones, in words; empty when the program is within them. `slews` are its largest
    Ω and Δ slews, `local` its static local detuning's range, `gap` its G/(Ω·w)."""
    caps = FEATURE_CAPS.get((shape.family, shape.spacing))
    if shape.n not in CELLS.get((shape.family, "c"), {}):
        return [f"class c wasn't tested on {shape.name}"]
    if caps is None:
        return [f"class c has no caps pinned for {shape.name}"]
    broken = []
    if not FEATURE_DURATION[0] <= duration <= FEATURE_DURATION[1]:
        broken.append(f"T = {duration:g} µs is outside 2-5 µs")
    if omega[0] != 0.0 or omega[-1] != 0.0:
        broken.append("Ω must start and end at 0")
    if slews[0] > FEATURE_SLEW[0] or slews[1] > FEATURE_SLEW[1]:
        broken.append(
            f"slews {slews[0]:g}/{slews[1]:g} above {FEATURE_SLEW[0]:g}/{FEATURE_SLEW[1]:g}"
        )
    if local[0] < FEATURE_LOCAL[0] or local[1] > FEATURE_LOCAL[1]:
        broken.append(f"local detuning outside [{FEATURE_LOCAL[0]:.6g}, 0]")
    if np.min(delta) < caps.delta[0] or np.max(delta) > caps.delta[1]:
        broken.append(f"Δ outside the tested [{caps.delta[0]:g}, {caps.delta[1]:g}]")
    peak = float(np.max(omega))
    if peak > caps.peak:
        broken.append(f"peak Ω {peak:.4g} above the tested {caps.peak:g}")
    if gap < caps.gap:
        broken.append(f"G/(Ωw) {gap:.4g} below the tested {caps.gap:g}")
    return broken


# --- the requests --------------------------------------------------------------------------


def check_gradient(schedule: Schedule, program: Program, checks: Checks | None = None) -> None:
    """A gradient run differentiates only class f's six knot values (contracts §B2 f):
    another class is BLK_GRAD_CLASS, other knots BLK_GRAD_KNOTS (both bypassable, and then
    autograd runs on whatever requires grad), the phase or local detuning BLK_GRAD_PHASE
    (hard: their gradient would be 0)."""
    with _collecting(checks) as own:
        _check_gradient(schedule, program, own)


def _check_gradient(schedule: Schedule, program: Program, checks: Checks) -> None:
    if program.kind != "f":
        checks.hit("BLK_GRAD_CLASS", cls=CLASS_NAMES[program.cell])
    channels = schedule.channels
    fixed: tuple[ChannelName, ...] = ("phase", "local_detuning")
    for name in fixed:
        if name in channels and channels[name].values.requires_grad:
            checks.fail("BLK_GRAD_PHASE", name=name)
    if program.kind != "f":
        return
    knots: tuple[tuple[ChannelName, frozenset[int]], ...] = (
        ("amplitude", F_FREE_OMEGA),
        ("detuning", F_FREE_DELTA),
    )
    for name, free in knots:
        loose = {k for k, f in enumerate(channels[name].free) if f} - free
        if channels[name].values.requires_grad and loose:
            why = (
                f"gradients in space='blockade' are taken with respect to class f's six knot "
                f"values only; the {name}'s knot(s) {sorted(loose)} depend on parameters too"
            )
            checks.hit("BLK_GRAD_KNOTS", where="", why=why)


def requires_grad(schedule: Schedule) -> bool:
    return any(channel.values.requires_grad for channel in schedule.channels.values())


def any_requires_grad(values: Sequence[object]) -> bool:
    return any(isinstance(v, torch.Tensor) and v.requires_grad for v in values)
