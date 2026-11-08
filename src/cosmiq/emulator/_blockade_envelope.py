"""The blockade fast mode's envelope (Stage 6b, contracts §B2, D64): a run is allowed only on
a cell round 5 tested and passed, and everything else is refused with a message naming the
limit. Nothing here estimates an error.

A request is matched in three steps:
1. **the register** against the whitelisted shapes (`recognise`): chains and the row-offset
   triangular patches at 4.8 µm, the square lattices at 4.8 µm, and `blockade="kings"` on the
   square lattices at the three (spacing, Ω) pairs. Positions must match within 0.01 µm,
   atom order row by row as `Register.chain`, `.triangular` and `.rectangular` build them; a
   translation is allowed, a rotation or reflection isn't.
2. **each batch row's program** against the classes (`classify`): a sweep, b constant drive,
   d the kings programs, e one phase step at 2 µs inside a, b or d, f round 4's Q1 pulse layout
   (the gradient class). Class c, the feature programs, is refused through the API: see
   `FEATURES_REFUSED`.
3. **the cell** (`allowed`): the family, class, size and precision against the table, which
   also says which observables the cell supports.

The numbers are round 5's: `notes/stage-6b-feasibility-5.md` and its raw records,
`bench/stage6b-feasibility-5/programs5.json` and `results_box/results/*.json`.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import CapabilityError
from cosmiq._schedule import Samples, Schedule
from cosmiq._wire import ChannelName

Floats = npt.NDArray[np.float64]

SPACING = 4.8
"""µm: the only spacing tested for chains, triangles and squares (round 5, P1-P3)."""
POSITION_TOLERANCE = 0.01
"""µm: how far an atom may be from the whitelisted shape's position (after a translation)."""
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
STEP_CELL = 100
"""Class e's step comes before this cell: t = 2 µs (round 5's P5)."""
STEP_MAX = 0.3
"""rad: class e's largest |δφ| (P5 ran ±0.05, 0.1, 0.2, 0.3)."""
VALUE_TOLERANCE = 1e-6
"""rad/µs: how far a cell's Ω or Δ may be from the class program's (float noise only)."""
TIME_TOLERANCE = 1e-9
"""µs: how far a class f breakpoint may be from round 4's layout."""

TRI_SHAPES = {9: (3, 3), 12: (3, 4), 16: (4, 4), 20: (4, 5), 24: (4, 6)}
TRI_SHAPES.update({28: (4, 7), 30: (5, 6), 32: (4, 8), 35: (5, 7)})
"""N -> (rows, cols) of the triangular patches round 5 ran (`feas_t.TRI_RC`)."""
SQUARE_SHAPES = {12: (3, 4), 16: (4, 4), 20: (4, 5), 24: (4, 6)}
"""N -> (rows, cols) of the square lattices round 5 ran (`run5.SQ_RC` without 3x3)."""
KINGS_SHAPES = {9: (3, 3), **SQUARE_SHAPES}
"""N -> (rows, cols) of the kings lattices round 5 ran (`run5.SQ_RC`)."""

ALL = "all"
"""A cell's observables: densities, correlations (nearest-neighbour pairs claimed), the
bitstring distribution, projectors (not claimed) and shots."""
DENSITY = "density"
"""A cell's observables: densities only (the stored sweeps at 28-35, which ran no P6)."""

_CHAIN = range(8, 29)


def _sizes(levels: Mapping[int, str], sizes: Sequence[int] | range, level: str) -> dict[int, str]:
    return {**levels, **dict.fromkeys(sizes, level)}


CELLS: Mapping[tuple[str, str], Mapping[int, str]] = {
    # Chains: tested at N = 8, 12, 16, 20, 24, 28; in-between chain sizes are allowed by
    # interpolation (D65), in the same class, precision and observables.
    ("chain", "a"): _sizes(dict.fromkeys(range(8, 25), ALL), range(25, 29), DENSITY),
    ("chain", "b"): dict.fromkeys(_CHAIN, ALL),
    ("chain", "e"): dict.fromkeys(range(12, 25), ALL),
    ("chain", "f"): dict.fromkeys(range(8, 17), ALL),
    ("tri", "a"): _sizes(dict.fromkeys((9, 12, 16, 20, 24), ALL), (28, 30, 32, 35), DENSITY),
    ("tri", "b"): dict.fromkeys(TRI_SHAPES, ALL),
    ("tri", "c"): {32: ALL},
    ("tri", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("tri", "f"): dict.fromkeys((9, 12, 16), ALL),
    ("square", "a"): dict.fromkeys(SQUARE_SHAPES, ALL),
    ("square", "c"): {24: ALL},
    ("square", "e"): dict.fromkeys(SQUARE_SHAPES, ALL),
    ("square", "f"): dict.fromkeys(SQUARE_SHAPES, ALL),
    ("kings", "c"): dict.fromkeys(KINGS_SHAPES, ALL),
    ("kings", "d"): dict.fromkeys(KINGS_SHAPES, ALL),
    ("kings", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("kings", "f"): dict.fromkeys((12, 16, 20, 24), ALL),
}
"""complex128 cells (contracts §B2's table): (family, class) -> {N: observables}."""
C64_CELLS: Mapping[tuple[str, str], Mapping[int, str]] = {
    ("chain", "a"): _sizes({24: ALL}, range(25, 29), DENSITY),
    ("chain", "b"): dict.fromkeys(range(24, 29), ALL),
    ("tri", "a"): _sizes({24: ALL}, (28, 30, 32, 35), DENSITY),
    ("tri", "b"): dict.fromkeys((24, 28, 30, 32, 35), ALL),
}
"""complex64 cells, on CUDA only (m1): chain 25-27 and tri 30 by D65."""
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
    # set p2 kings 24 (20 programs) and set p3k pair 0 (15 programs, N 9-24).
    ("kings", 4.8): Caps(
        (-108.14731998633813, 40.02621538452529), 3.368204424825833, 17.06310099083183
    ),
    # set p3k pair 1 (15 programs, N 9-24).
    ("kings", 5.2): Caps(
        (-108.03822005252809, -6.304398862800552), 2.163653582157075, 17.422630436680482
    ),
    # set p3k pair 2 (15 programs, N 9-24).
    ("kings", 5.6): Caps(
        (-112.5367968792992, 5.483488984288645), 1.298969819135193, 34.38140970831619
    ),
}
"""Class c, per family (kings per spacing): `run5.gen_program`'s P2 and P3 programs."""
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
    out = [("chain", 1, n, SPACING)] if n in _CHAIN else []
    for family, table in (("tri", TRI_SHAPES), ("square", SQUARE_SHAPES)):
        if n in table:
            out.append((family, *table[n], SPACING))
    return out


def recognise(positions: Floats, blockade: str | None) -> Shape:
    """The whitelisted shape these positions are, or CapabilityError naming the limit."""
    positions = np.asarray(positions, dtype=np.float64)
    n, kings = len(positions), blockade == "kings"
    for family, rows, cols, a in _candidates(n, kings):
        nominal = canonical(family, rows, cols, a)
        moved = positions - positions[0]
        if np.abs(moved - (nominal - nominal[0])).max() <= POSITION_TOLERANCE:
            return Shape(family, rows, cols, a, nominal - nominal[0] + positions[0])
    d = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    nearest = float(np.min(d[~np.eye(n, dtype=bool)])) if n > 1 else 0.0
    band = ""
    if REFUSED_BAND[0] <= nearest <= REFUSED_BAND[1]:
        band = f"; the {REFUSED_BAND[0]}-{REFUSED_BAND[1]} µm band is refused (round 5's P4)"
    if kings:
        allowed = (
            "blockade='kings' takes the square lattices 3x3, 3x4, 4x4, 4x5 and 4x6 "
            "(rows x columns, Register.rectangular) at 4.8, 5.2 or 5.6 µm"
        )
    else:
        allowed = (
            "space='blockade' takes chains of 8-28 atoms (Register.chain), the triangular "
            "patches 3x3, 3x4, 4x4, 4x5, 4x6, 4x7, 5x6, 4x8 and 5x7 (rows x columns, "
            "Register.triangular) and the square lattices 3x4, 4x4, 4x5 and 4x6 "
            "(Register.rectangular), all at 4.8 µm"
        )
    raise CapabilityError(
        f"this register of {n} atoms (nearest neighbours {nearest:.3f} µm{band}) isn't a "
        f"tested shape: {allowed}, every atom within {POSITION_TOLERANCE} µm, row by row; "
        "rotated or reflected registers don't match"
    )


# --- the programs ------------------------------------------------------------------------


@dataclass(frozen=True)
class Program:
    """A batch row's class: `kind` is a, b, d or f; `step` is class e's δφ (inside a, b or
    d), None otherwise."""

    kind: str
    step: float | None = None

    @property
    def cell(self) -> str:
        """The table's column: e for a stepped program, else its kind."""
        return "e" if self.step is not None else self.kind


def _interp(t: Floats, times: Sequence[float], values: Sequence[float]) -> Floats:
    out: Floats = np.interp(t, times, values)
    return out


def sweep(t: Floats, omega: float, scale: float = 1.0) -> tuple[Floats, Floats]:
    """Round 1's sweep at the cell midpoints t: Ω ramps 0 -> omega over 0.5 µs, holds, and
    ramps down over the last 0.5 µs; Δ goes linearly from -40·scale to 113.097·scale over
    4 µs (`sw4.sweep_prog`)."""
    om = _interp(t, (0.0, 0.5, DURATION - 0.5, DURATION), (0.0, omega, omega, 0.0))
    return om, _interp(t, (0.0, DURATION), (-40.0 * scale, DELTA_MAX * scale))


def constant(t: Floats, omega: float) -> tuple[Floats, Floats]:
    """The constant drive: Ω = omega, Δ = 0 (`sw4.const_prog`)."""
    return np.full_like(t, omega), np.zeros_like(t)


def kings_scale(spacing: float, omega: float) -> float:
    """The kings sweep's energy scale s at a pair (`run5.kings_sweep_scale`): Ω/Ω_max at
    (4.8, 3.4), round 4's value; elsewhere 0.995·(V_diag - κΩ)/93.9, which keeps G/Ω >= κ."""
    if spacing == KINGS_PAIRS[0][0]:
        return omega / OMEGA_MAX
    v_diag = C6 / (spacing * math.sqrt(2)) ** 6
    return 0.995 * (v_diag - 10.0 * omega) / (-40.0 + (DELTA_MAX + 40.0) * 3.5 / DURATION)


def _matches(cells: tuple[Floats, Floats], target: tuple[Floats, Floats]) -> bool:
    return all(np.abs(a - b).max() <= VALUE_TOLERANCE for a, b in zip(cells, target, strict=True))


def _near(times: Sequence[float], layout: Sequence[float]) -> bool:
    return len(times) == len(layout) and all(
        abs(a - b) <= TIME_TOLERANCE for a, b in zip(times, layout, strict=True)
    )


def classify(schedule: Schedule, samples: Samples, row: int, shape: Shape) -> Program:
    """Row `row`'s class, or CapabilityError naming why it is none of them."""
    where = f"batch row {row}: " if schedule.batch_size > 1 else ""
    if samples.local_detuning is not None:
        raise CapabilityError(
            f"{where}a local detuning makes a feature program: {FEATURES_REFUSED}"
        )
    t = samples.t.detach().cpu().numpy()
    om = samples.amplitude[row].detach().cpu().numpy()
    de = samples.detuning[row].detach().cpu().numpy()
    phase = samples.phase[row].detach().cpu().numpy()
    steps = np.nonzero(np.diff(phase))[0] + 1
    step = None
    if len(steps) > 1:
        raise CapabilityError(
            f"{where}the phase steps {len(steps)} times; space='blockade' allows one step, at "
            f"t = 2 µs with |δφ| <= {STEP_MAX} (class e)"
        )
    if len(steps) == 1:
        k, dphi = int(steps[0]), float(phase[steps[0]] - phase[steps[0] - 1])
        if k != STEP_CELL or abs(dphi) > STEP_MAX:
            raise CapabilityError(
                f"{where}a phase step of {dphi:+.4g} rad at t = {k * DT:g} µs; space='blockade' "
                f"allows one step, at t = 2 µs with |δφ| <= {STEP_MAX} (class e)"
            )
        step = dphi
    if not math.isclose(schedule.duration, DURATION, abs_tol=TIME_TOLERANCE):
        raise CapabilityError(
            f"{where}the program lasts {schedule.duration:g} µs; classes a, b, d, e and f last "
            f"4 µs, and {FEATURES_REFUSED}"
        )
    cells = (om, de)
    if shape.family == "kings":
        omega = shape.omega
        if _matches(cells, sweep(t, omega, kings_scale(shape.spacing, omega))) or _matches(
            cells, constant(t, omega)
        ):
            return Program("d", step)
    elif _matches(cells, sweep(t, OMEGA_MAX)):
        return Program("a", step)
    elif _matches(cells, constant(t, OMEGA_MAX)):
        return Program("b", step)
    if _is_layout(schedule):
        if step is not None:
            raise CapabilityError(
                f"{where}a phase step inside the gradient layout (class f); a step is allowed "
                "only inside the sweep or the constant drive (class e)"
            )
        _check_knots(schedule, row, shape, where)
        return Program("f")
    raise CapabilityError(f"{where}{_unknown(shape)}")


def _is_layout(schedule: Schedule) -> bool:
    amplitude, detuning = schedule.channels["amplitude"], schedule.channels["detuning"]
    return _near(amplitude.times, F_OMEGA_TIMES) and _near(detuning.times, F_DELTA_TIMES)


def _check_knots(schedule: Schedule, row: int, shape: Shape, where: str) -> None:
    (o_lo, o_hi), (d_lo, d_hi) = F_RANGES["kings" if shape.family == "kings" else "nearest"]
    om = schedule.channels["amplitude"].values[row].detach().cpu().numpy()
    de = schedule.channels["detuning"].values[row].detach().cpu().numpy()
    if om[0] != 0.0 or om[-1] != 0.0:
        raise CapabilityError(f"{where}the gradient layout (class f) starts and ends at Ω = 0")
    inner = om[1:-1]
    if inner.min() < o_lo or inner.max() > o_hi:
        raise CapabilityError(
            f"{where}the gradient layout's Ω knots must be in [{o_lo:g}, {o_hi:g}] rad/µs "
            f"(the tested pulses'); got {inner.min():.4g} .. {inner.max():.4g}"
        )
    if de.min() < d_lo or de.max() > d_hi:
        raise CapabilityError(
            f"{where}the gradient layout's Δ knots must be in [{d_lo:g}, {d_hi:g}] rad/µs "
            f"(the tested pulses'); got {de.min():.4g} .. {de.max():.4g}"
        )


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


def allowed(shape: Shape, program: Program, single: bool, cuda: bool) -> str:
    """The cell's observables (ALL or DENSITY), or CapabilityError naming the limit."""
    cell = program.cell
    key = (shape.family, cell)
    label = f"{CLASS_NAMES[cell]} on {shape.name}"
    if shape.family == "kings" and cell in KINGS_ONLY_FIRST_PAIR and shape.spacing != 4.8:
        raise CapabilityError(f"{label}: kings run {CLASS_NAMES[cell]} only at (4.8 µm, Ω 3.4)")
    sizes = CELLS.get(key, {})
    if not sizes:
        raise CapabilityError(f"{label}: this class wasn't tested on {shape.family} registers")
    if shape.n not in sizes:
        raise CapabilityError(f"{label}: tested only at N {_listed(sizes)}; got N = {shape.n}")
    if not single:
        return sizes[shape.n]
    c64 = C64_CELLS.get(key, {})
    if shape.n not in c64:
        where = f"at N {_listed(c64)}" if c64 else "nowhere"
        raise CapabilityError(f"{label}: complex64 (precision='single') runs {where} for it")
    if not cuda:
        raise CapabilityError(
            f"{label}: complex64 (precision='single') runs only on CUDA, where it was tested"
        )
    return c64[shape.n]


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
    if caps is None or shape.n not in CELLS.get((shape.family, "c"), {}):
        return [f"class c wasn't tested on {shape.name}"]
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


def check_gradient(schedule: Schedule, program: Program) -> None:
    """A gradient run differentiates only class f's six knot values (contracts §B2 f)."""
    if program.kind != "f":
        raise CapabilityError(
            "gradients in space='blockade' are tested only on round 4's gradient layout "
            f"(class f), not on {CLASS_NAMES[program.cell]}; fix: detach the program's "
            "parameters, or use the class f layout"
        )
    channels = schedule.channels
    fixed: tuple[ChannelName, ...] = ("phase", "local_detuning")
    for name in fixed:
        if name in channels and channels[name].values.requires_grad:
            raise CapabilityError(
                f"gradients in space='blockade' are taken only with respect to the Ω and Δ "
                f"knots of class f, not the {name}"
            )
    knots: tuple[tuple[ChannelName, frozenset[int]], ...] = (
        ("amplitude", F_FREE_OMEGA),
        ("detuning", F_FREE_DELTA),
    )
    for name, free in knots:
        loose = {k for k, f in enumerate(channels[name].free) if f} - free
        if channels[name].values.requires_grad and loose:
            raise CapabilityError(
                f"gradients in space='blockade' are taken with respect to class f's six knot "
                f"values only; the {name}'s knot(s) {sorted(loose)} depend on parameters too"
            )


def requires_grad(schedule: Schedule) -> bool:
    return any(channel.values.requires_grad for channel in schedule.channels.values())


def any_requires_grad(values: Sequence[object]) -> bool:
    return any(isinstance(v, torch.Tensor) and v.requires_grad for v in values)
