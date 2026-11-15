"""`space="tensor"`'s cells (Stage 8.2, contracts B2, D64): the register, the programs and the
sizes its exits tested, as data. Nothing here runs or estimates anything.

- **The register:** `Register.chain(N, 4.8)`, every atom within 0.01 µm of its place after a
  translation (atom 0 to atom 0), on cosmiq-ref-1's C6.
- **Class A** is round 4 Q1's layout (blockade class f): Ω pwl with knots at 0, 0.5, 2, 3.5 and
  4 µs, 0 at both ends, and Δ pwl with knots at 0, 2 and 4 µs, φ = 0, T = 4 µs; six knot values
  θ = (Ω(0.5), Ω(2), Ω(3.5), Δ(0), Δ(2), Δ(4)). Its tested programs are `sweep` (blockade
  class a, written in this layout) and Q1's `r1`, `r2` and `r3`
  (`bench/stage6b-feasibility-5/refs4q1/q1_chain<N>_<pulse>.json` "theta0", the same at every
  N). Its envelope is the tested programs plus any θ inside class f's tested ranges
  (`_blockade_envelope.F_RANGES`, read-only).
- **Class B** is blockade class b: Ω = Ω_max, Δ = 0, T = 4 µs. Forward only.

A program is matched as a function of time (both channels are piecewise linear, so they agree
at every time exactly when they agree at every breakpoint of either), as `space="blockade"`
does; a gradient run must be written in class A's layout itself, with only its six knots free.
"""

import math
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import torch

from cosmiq.emulator import _blockade_envelope as envelope

SPACING = envelope.SPACING
"""µm: the only spacing tested."""
POSITION_TOLERANCE = envelope.POSITION_TOLERANCE
"""µm: how far (Euclidean) an atom may be from its place in the chain, after a translation."""
C6 = envelope.C6
"""rad·µm⁶/µs: cosmiq-ref-1's C6, the one every exit ran with."""
DT = envelope.DT
"""µs: the 20 ns cells."""
DURATION = envelope.DURATION
"""µs: classes A and B."""
OMEGA_MAX = envelope.OMEGA_MAX
DELTA_MAX = envelope.DELTA_MAX
VALUE_TOLERANCE = envelope.VALUE_TOLERANCE
"""rad/µs: how far a program's Ω or Δ may be from the class program's at any time."""
TIME_TOLERANCE = envelope.TIME_TOLERANCE
"""µs: how far a knot may be from class A's knot time."""
KNOT_TOLERANCE = 1e-9
"""rad/µs: how far a knot vector may be from a tested program's to be that program (B5)."""

BOND_DIM = 32
"""χ at N <= 12, as first tested."""
BOND_DIMS = (32, 64)
"""The bond dimensions a cell may run at (revision 2, D90/D95: 64 at N = 16)."""


def bond(n: int) -> int:
    """A cell's χ: 32 at N <= 12, 64 at N = 16 (revision 2, D95's retest: at χ = 32 the
    truncation guard tripped at N = 16-32 by about 0.03%; review/stage-8-2/retest-n16/)."""
    return BOND_DIM if n <= 12 else 64


def reach(n: int) -> int:
    """r_c = N - 1: the MPO holds every pair, so nothing is dropped (the lead's rule R1, 14 Nov:
    the probe found r_c = 8's dropped tail 6.8e-6 off the full space at N = 10 and 2.0e-4 at
    N = 16, against 1.1e-10 and 4.4e-9 with every pair)."""
    return n - 1


OMEGA_TIMES = envelope.F_OMEGA_TIMES
DELTA_TIMES = envelope.F_DELTA_TIMES
OMEGA_RANGE, DELTA_RANGE = envelope.F_RANGES["nearest"]
"""Class A's knot ranges, rad/µs: (low, high) for the three Ω knots and the three Δ knots."""

SWEEP = (OMEGA_MAX, OMEGA_MAX, OMEGA_MAX, -40.0, (DELTA_MAX - 40.0) / 2, DELTA_MAX)
"""Blockade class a's sweep in class A's layout: Ω ramps up over 0.5 µs, holds and ramps down
over the last 0.5 µs; Δ goes linearly from -40 to Δ_max (its Δ(4) is 0.097 rad/µs above the
envelope's 113, so it is a tested program, not an envelope point)."""
TESTED: Mapping[str, tuple[float, ...]] = {
    "sweep": SWEEP,
    "r1": (
        14.483587909014902,
        8.31785246688487,
        12.808104181423737,
        20.62886986184705,
        -46.48174516949423,
        95.53600513157863,
    ),
    "r2": (
        6.2127201606066995,
        10.708967449081852,
        13.220109566137163,
        -45.81918649217306,
        41.78729186946427,
        -8.162179770847843,
    ),
    "r3": (
        7.824499866494983,
        6.8917407948708265,
        6.445142848036797,
        81.4003739041157,
        80.80460237396352,
        -89.59489001081295,
    ),
}
"""Class A's tested programs, θ in rad/µs (round 4 Q1's "theta0", the same at N = 8-24)."""
CONSTANT = "constant"
"""Class B's one program."""
ENVELOPE = "envelope"
"""A cell's programs: the tested ones and any θ in the knot ranges."""

HELD_OUT_SEEDS = (828001, 828002)
"""The held-out draws h1 and h2 (contracts B5, N4): fixed before any run, used only in the
exits at N >= 28 (dropped under F1'' before any run)."""

Programs = frozenset[str] | str
"""A cell's programs: `ENVELOPE`, or the names of the tested programs it allows."""

FORWARD: Mapping[tuple[str, int], Programs] = {
    ("A", 8): ENVELOPE,
    ("A", 12): ENVELOPE,
    ("B", 12): frozenset({CONSTANT}),
    ("A", 16): ENVELOPE,
    ("B", 16): frozenset({CONSTANT}),
}
"""(class, N) -> the programs whose densities and correlations are claimed (contracts B2 under
F1'', revised by R1-R4), as the exits passed (notes/stage-8-2-build-report.md):
- N = 16 is a cell at χ = 64 (revision 2, D95: E2, E3 and E4 passed, records in
  review/stage-8-2/retest-n16/); at χ = 32 its guard had tripped;
- N = 20, 28 and 32 aren't cells: a χ = 32 run tripped the truncation guard at each (summed
  discarded weight above 1e-6: class B and r1 at 20, sweep at 28, r1 at 32), a miss fails the
  cell (R4 at 28 and 32), and their χ = 64 retest wasn't run (the cap);
- class B at N = 8 isn't a cell: E1 missed its 1e-6 rule (3.2458225981413236e-06)."""
GRADIENT: Mapping[int, Programs] = {8: ENVELOPE, 12: ENVELOPE, 16: ENVELOPE}
"""N -> class A's programs whose ∂(densities)/∂(6 knots) is claimed."""
SIZES = tuple(sorted({n for _, n in FORWARD}))
"""Every chain length a cell has (D67: no other length, in between or beyond)."""


def held_out(seed: int) -> tuple[float, ...]:
    """A held-out knot vector: one uniform draw from class A's ranges with
    `numpy.random.default_rng(seed)` (three Ω knots, then three Δ knots, in one call)."""
    rng = np.random.default_rng(seed)
    low = [OMEGA_RANGE[0]] * 3 + [DELTA_RANGE[0]] * 3
    high = [OMEGA_RANGE[1]] * 3 + [DELTA_RANGE[1]] * 3
    return tuple(float(x) for x in rng.uniform(low, high))


def tested_name(theta: tuple[float, ...]) -> str | None:
    """The tested program θ is, within `KNOT_TOLERANCE` on every knot, or None."""
    for name, knots in TESTED.items():
        if all(abs(a - b) <= KNOT_TOLERANCE for a, b in zip(theta, knots, strict=True)):
            return name
    return None


def in_envelope(theta: tuple[float, ...]) -> bool:
    """Whether θ's knots are all inside class A's ranges."""
    (o_lo, o_hi), (d_lo, d_hi) = OMEGA_RANGE, DELTA_RANGE
    return all(o_lo <= x <= o_hi for x in theta[:3]) and all(d_lo <= x <= d_hi for x in theta[3:])


def allows(programs: Programs, name: str | None, theta: tuple[float, ...] | None) -> bool:
    """Whether a cell with `programs` takes this program (its tested name, or None, and its
    knots; None for class B)."""
    if programs == ENVELOPE:
        return name is not None or (theta is not None and in_envelope(theta))
    return name is not None and name in programs


def listed(programs: Programs) -> str:
    """A cell's programs in words."""
    if programs == ENVELOPE:
        return (
            f"the tested programs and any knots in Ω [{OMEGA_RANGE[0]!r}, {OMEGA_RANGE[1]!r}], "
            f"Δ [{DELTA_RANGE[0]!r}, {DELTA_RANGE[1]!r}] rad/µs"
        )
    return ", ".join(sorted(programs))


def knots_layout(times: tuple[float, ...], layout: tuple[float, ...]) -> bool:
    """Whether a channel's knot times are class A's, within `TIME_TOLERANCE`."""
    return len(times) == len(layout) and all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=TIME_TOLERANCE)
        for a, b in zip(times, layout, strict=True)
    )


def drive(
    theta: tuple[float | torch.Tensor, ...] | None, n_cells: int = 200
) -> tuple[torch.Tensor, torch.Tensor]:
    """(Ω, Δ) at the midpoints of `n_cells` 20 ns cells, float64, for class A's knots θ (or
    class B, None): what `Schedule.sample(0.02)` gives for the same program, differentiable in
    θ (the exits' harness and the TeNPy check build their runs from it)."""
    t = np.asarray((np.arange(n_cells) + 0.5) * DT, dtype=np.float64)
    if theta is None:
        return torch.full((n_cells,), OMEGA_MAX, dtype=torch.float64), torch.zeros(
            n_cells, dtype=torch.float64
        )
    knots = torch.stack([torch.as_tensor(x, dtype=torch.float64) for x in theta])
    return _hats(t, OMEGA_TIMES)[:, 1:4] @ knots[:3], _hats(t, DELTA_TIMES) @ knots[3:]


def _hats(t: npt.NDArray[np.float64], times: tuple[float, ...]) -> torch.Tensor:
    """[len(t), len(times)]: the linear interpolation weights of each knot at the times t."""
    eye = np.eye(len(times))
    return torch.tensor(np.stack([np.interp(t, times, row) for row in eye], 1))
