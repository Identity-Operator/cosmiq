"""An adiabatic sweep on cosmiq's neutral-atom emulator: three atoms in a row are carried
from all-ground to the ordered state r g r, the maximum independent set of the path 0-1-2.
Slow sweeps get there; fast ones don't."""

import cosmiq as cq
from cosmiq.emulator import projector
from cosmiq.units import MHz, us

# Three atoms 6.1 micrometres apart: neighbours blockade each other (their interaction,
# about 2 pi x 17 MHz, dwarfs the drive), atoms 0 and 2 barely interact.
register = cq.Register.chain(3, spacing=6.1)
OMEGA = 1.0 * MHz  # Rabi frequency while the sweep runs (rad/us)
DELTA_START, DELTA_END = -3.0 * MHz, 3.0 * MHz  # detuning: negative (all g best) to positive
RAMP = 0.3 * us  # Omega ramps up and down while the detuning holds


def sweep(duration):
    """Omega: 0 -> OMEGA -> 0; detuning: linear from DELTA_START to DELTA_END in between."""
    t = [0.0, RAMP, duration - RAMP, duration]
    return cq.program(
        register,
        lambda p: cq.GlobalDrive(
            amplitude=cq.pwl(t, [0.0, p["omega"], p["omega"], 0.0]),
            detuning=cq.pwl(t, [DELTA_START, DELTA_START, DELTA_END, DELTA_END]),
        ),
        {"omega": OMEGA},
    ).to_target("cosmiq-ref-1")  # checked against the device's limits now


emulator = cq.Emulator(gradient="none")
target_state = projector("101")  # atom 0 in r, atom 1 in g, atom 2 in r
for duration in [0.8, 1.0, 1.4, 2.0, 3.0, 4.0, 5.0]:
    result = emulator.run(sweep(duration)(), observables=[target_state])
    p = float(result.expectations["projector"][0])
    print(f"sweep {duration:.1f} us  P(rgr) = {p:.4f}")

# The slowest sweep, read as the device would: 200 shots with its calibrated noise.
shots = emulator.run(sweep(5.0)(), shots=200, noise="device", seed=7).shots[0]
words = ["".join("gr."[b] for b in row) for row in shots.labels.tolist()]  # "." = lost atom
counts = {w: words.count(w) for w in sorted(set(words), key=words.count, reverse=True)}
print(f"5.0 us sweep with device noise, top readouts: {list(counts.items())[:4]}")
print(f"Fraction rgr with device noise: {counts.get('rgr', 0) / 200:.3f}")
