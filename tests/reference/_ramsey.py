"""The Ramsey sign test (plan §3, audit M1): two atoms, one with c = 1 and one with c = 0.

1. a global π/2 pulse at φ = 0;
2. free evolution for T under the local detuning δ = -depth;
3. a π/2 pulse at phase φ.

With Δ = 0 and δ only during the free evolution, each pulse is an exact π/2 rotation, and

    P_r(atom i) = (1 + cos(c_i·δ·T_eff - φ)) / 2

where T_eff is the free time with each 4 ns δ ramp counted at half. Every time is on the
4 ns clock, so Pulser can take it.

What it checks: φ's sign against δ's. A wrong φ sign alone, or a wrong δ sign alone, changes
the answer (to cos(c_i·δ·T_eff + φ): one number, since cos is even, so it can't tell which
of the two is wrong). Both wrong together give the right answer back, and with V ≈ 0 so
does negating φ, Δ and δ together. The pair resonance (_resonance.py) pins δ's sign, and so,
with this test, φ's.
"""

import math

from cosmiq._wire import ScheduleData

from ._schedules import channel, schedule

RAMP = 0.004
"""µs."""
PULSE = 0.084
"""µs: a 4 ns ramp up, 76 ns flat, a 4 ns ramp down: area Ω·80 ns."""
OMEGA = math.pi / 2 / (PULSE - RAMP)
"""rad/µs (19.63...): the π/2 pulse's Rabi frequency."""
POSITIONS = ((-35.0, 0.0), (35.0, 0.0))
"""70 µm apart: the interaction is 5e-5 rad/µs, negligible here."""
WEIGHTS = (1.0, 0.0)


def ramsey(phi: float, depth: float, *, free_time: float = 0.6) -> ScheduleData:
    """The Ramsey schedule; `depth` >= 0 is -δ in rad/µs, `free_time` a multiple of 8 ns."""
    t1 = PULSE + free_time
    end = t1 + PULSE
    amplitude = channel(
        "amplitude",
        [0.0, RAMP, PULSE - RAMP, PULSE, t1, t1 + RAMP, end - RAMP, end],
        [0.0, OMEGA, OMEGA, 0.0, 0.0, OMEGA, OMEGA, 0.0],
    )
    local = channel(
        "local_detuning",
        [0.0, PULSE, PULSE + RAMP, t1 - RAMP, t1, end],
        [0.0, 0.0, -depth, -depth, 0.0, 0.0],
    )
    return schedule(
        positions=POSITIONS,
        channels=[
            amplitude,
            channel("detuning", [0.0, end], [0.0, 0.0]),
            channel("phase", [0.0, PULSE + free_time / 2, end], [0.0, phi]),
            local,
        ],
        weights=list(WEIGHTS),
        device=None,  # its 4 ns ramps break R10 and R13: a sign test, not a device program
    )


def expected(phi: float, depth: float, *, free_time: float = 0.6) -> list[float]:
    """P_r per atom, from the formula in the module docstring."""
    effective = free_time - RAMP
    return [(1 + math.cos(c * -depth * effective - phi)) / 2 for c in WEIGHTS]
