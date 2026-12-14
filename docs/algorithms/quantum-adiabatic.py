# %% [markdown]
# # Quantum adiabatic algorithm
#
# Adiabatic quantum computing starts in the easy ground state of a simple Hamiltonian and changes
# the Hamiltonian slowly into one whose ground state is the answer; slow enough, the system stays
# in the ground state the whole way. On neutral atoms this is a laser sweep. This script sweeps
# three atoms in a row from all-ground to the ordered state r g r, the maximum independent set of
# the path 0-1-2, on cosmiq's emulator for several sweep durations, then reads the slowest sweep as
# the device would, with its noise.

# %%
"""An adiabatic sweep on cosmiq's neutral-atom emulator: three atoms in a row are carried
from all-ground to the ordered state r g r, the maximum independent set of the path 0-1-2.
Slow sweeps get there; fast ones don't."""

import cosmiq as cq
from cosmiq.emulator import projector
from cosmiq.units import MHz, us

# %% [markdown]
# - The register: three atoms close enough that neighbours blockade each other, while atoms 0 and 2
#   barely interact.
# - Why negative to positive: at negative detuning all-ground is the ground state; at positive
#   detuning the blockade makes r g r the ground state.

# %%
# Three atoms 6.1 micrometres apart: neighbours blockade each other (their interaction,
# about 2 pi x 17 MHz, dwarfs the drive), atoms 0 and 2 barely interact.
register = cq.Register.chain(3, spacing=6.1)
OMEGA = 1.0 * MHz  # Rabi frequency while the sweep runs (rad/us)
DELTA_START, DELTA_END = -3.0 * MHz, 3.0 * MHz  # detuning: negative (all g best) to positive
RAMP = 0.3 * us  # Omega ramps up and down while the detuning holds


# %% [markdown]
# ## The sweep as a program
#
# $\Omega$ ramps up and down while the detuning sweeps linearly between the two values.


# %%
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


# %% [markdown]
# ## Ideal runs over durations
#
# The probability of r g r at the end of each sweep, on the ideal emulator.

# %%
emulator = cq.Emulator(gradient="none")
target_state = projector("101")  # atom 0 in r, atom 1 in g, atom 2 in r
for duration in [0.8, 1.0, 1.4, 2.0, 3.0, 4.0, 5.0]:
    result = emulator.run(sweep(duration)(), observables=[target_state])
    p = float(result.expectations["projector"][0])
    print(f"sweep {duration:.1f} us  P(rgr) = {p:.4f}")

# %% [markdown]
# ## Read it like the device
#
# Shots of the slowest sweep with the device's calibrated noise, where "." marks a lost atom.

# %%
# The slowest sweep, read as the device would: 200 shots with its calibrated noise.
shots = emulator.run(sweep(5.0)(), shots=200, noise="device", seed=7).shots[0]
words = ["".join("gr."[b] for b in row) for row in shots.labels.tolist()]  # "." = lost atom
counts = {w: words.count(w) for w in sorted(set(words), key=words.count, reverse=True)}
print(f"5.0 us sweep with device noise, top readouts: {list(counts.items())[:4]}")
print(f"Fraction rgr with device noise: {counts.get('rgr', 0) / 200:.3f}")

# %% [markdown]
# ## The register and the sweep
#
# Left, the atoms with each one's blockade radius (dashed); right, the drive of the slowest sweep.

# %% tags=["docs-only", "remove-input"]
# The docs' figure, not part of the website's script: drawn from the page's own objects.
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

C6 = cq.devices.get("cosmiq-ref-1").species.c6  # rad·µm⁶/µs
R_BLOCKADE = (C6 / OMEGA) ** (1 / 6)  # µm: where the interaction C6/r⁶ equals the drive
drive = sweep(5.0)().to_data().channels  # rad/µs at µs breakpoints, linear in between
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
ax2.axhline(0.0, color="0.8", linewidth=0.8)
ax2.plot(drive["amplitude"].times, drive["amplitude"].values[0] / MHz, label="amplitude Ω")
ax2.plot(drive["detuning"].times, drive["detuning"].values[0] / MHz, label="detuning Δ")
ax2.set(xlabel="t (µs)", ylabel="Ω/2π, Δ/2π (MHz)", title="The sweep")
ax2.legend(frameon=False)
ax1.set(xlabel="x (µm)", ylabel="y (µm)", title="The register", aspect="equal")
for i, (x, y) in enumerate(register.positions):
    ax1.add_patch(Circle((x, y), R_BLOCKADE, fill=False, linestyle="--", edgecolor="0.5"))
    ax1.plot(x, y, "o", color="black")
    ax1.annotate(str(i), (x, y), textcoords="offset points", xytext=(0, 8), ha="center")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/quantum-adiabatic](https://identityoperator.com/en/quantum-algorithms/quantum-adiabatic)
