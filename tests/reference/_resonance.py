"""The pair-resonance sign test (stage-1 re-check, P-M1): two atoms 8 µm apart under a weak
drive, and the |gg⟩ → |rr⟩ two-photon resonance.

Under cosmiq's -(Δ + c·δ)·n with c = 1 on both atoms, |gg⟩ has energy 0, |gr⟩ and |rg⟩
have -(Δ + δ), and |rr⟩ has V - 2(Δ + δ), with V = C6/r⁶ ≈ 20.68 rad/µs. So |rr⟩ is
resonant with |gg⟩ at Δ + δ = +V/2, and a weak Ω (4 rad/µs, a fifth of V) moves the pair
there in 2.5 µs: P_rr ≈ 0.995. At Δ + δ = -V/2, P_rr stays below 1e-3.

C6 > 0 is physics, not a convention, so this pins the signs of Δ and δ themselves. The
Ramsey test (_ramsey.py) can't: cos is even, so it sees only δ's sign relative to φ's, and
with V ≈ 0, negating φ, Δ and δ together changes no population. With δ's sign fixed here,
the Ramsey test fixes φ's. φ is 0 here (Braket wants a phase that starts at 0).

Every time and value is on cosmiq-ref-1's grids and inside its limits, so it exports as is.
"""

import copy
from typing import Any

from cosmiq._wire import ChannelData, ScheduleData
from cosmiq.devices import get

from ._schedules import channel, schedule

C6 = get("cosmiq-ref-1").species.c6
POSITIONS = ((-4.0, 0.0), (4.0, 0.0))
V = C6 / 8.0**6
"""rad/µs: the interaction at 8 µm, 20.676..."""
HALF_V = round(V / 2, 6)
"""rad/µs: the resonance, on the 1e-6 detuning grid."""
OMEGA = 4.0
"""rad/µs."""
RAMP = 0.1
"""µs: Ω ramps from and back to 0 (R8) at 40 rad/µs²."""
END = 2.5
"""µs."""
DEPTH = 3.0
"""rad/µs: -δ, when there is a local detuning."""


def pair(total: float, *, depth: float = DEPTH) -> ScheduleData:
    """The pair with Δ + δ = `total` (rad/µs): Δ = total + depth and δ = -depth on both
    atoms, or Δ = total and no local detuning when `depth` is 0."""
    channels = [
        channel("amplitude", [0.0, RAMP, END - RAMP, END], [0.0, OMEGA, OMEGA, 0.0]),
        channel("detuning", [0.0, END], [round(total + depth, 6)] * 2),
        channel("phase", [0.0, END], [0.0]),
    ]
    if depth:
        channels.append(channel("local_detuning", [0.0, END], [-depth, -depth]))
    return schedule(positions=POSITIONS, channels=channels, weights=[1.0, 1.0] if depth else None)


def negated(data: ScheduleData, *names: str) -> ScheduleData:
    """`data` with these channels' values negated (Δ, δ and φ by default: the joint flip the
    Ramsey test can't see). Untargeted, since δ > 0 breaks R18."""
    chosen = names or ("detuning", "local_detuning", "phase")
    channels = {
        name: ChannelData(c.name, c.kind, c.times, -c.values + 0.0, c.free) if name in chosen else c
        for name, c in data.channels.items()
    }
    return ScheduleData(
        data.positions, data.labels, channels, data.local_weights, None, data.batch_size
    )


def negated_braket(program: dict[str, Any]) -> dict[str, Any]:
    """A copy of a Braket AHS program (the IR dict) with φ, Δ and every local-detuning
    magnitude negated: the same joint flip, as a wrong exporter would write it."""
    program = copy.deepcopy(program)
    (drive,) = program["hamiltonian"]["drivingFields"]
    series = [drive["phase"]["time_series"], drive["detuning"]["time_series"]]
    series += [s["magnitude"]["time_series"] for s in program["hamiltonian"]["localDetuning"]]
    for item in series:
        item["values"] = [-v + 0.0 for v in item["values"]]
    return program
