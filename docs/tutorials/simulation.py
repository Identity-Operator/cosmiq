# %% [markdown]
# # Quantum simulation
#
# An analog quantum simulator is a quantum system whose own Hamiltonian stands in for the one of
# interest. Here, cosmiq's neutral-atom emulator drives one, two and three atoms packed inside one
# blockade radius with the same resonant pulse: the blockade lets only one excitation in, shared by
# all the atoms, and its collective Rabi frequency grows as $\sqrt{N}$. The script prints the
# excitation curves, checks one point with the device's noise, and fits each curve's frequency
# against the $\sqrt{N}$ prediction.

# %%
"""Analog quantum simulation on cosmiq's neutral-atom emulator: the Rydberg blockade.
The same laser pulse drives one atom, then two and three atoms packed inside one blockade
radius. Only one excitation fits, shared by all of them, and it oscillates sqrt(N) times
faster: a many-body effect the atoms simulate simply by obeying their own Hamiltonian."""

import numpy as np

import cosmiq as cq
from cosmiq.emulator import correlation, density
from cosmiq.units import MHz, us

# %% [markdown]
# ## Three registers
#
# One atom, a pair 5 µm apart, and a triangle with 5 µm sides: every pair is well inside the
# blockade radius.

# %%
OMEGA = 1.0 * MHz  # Rabi frequency in rad/us (2 pi x 1 MHz): one atom flips in 0.5 us
RAMP = 0.056 * us  # 14 clock periods, just above the shortest segment the device allows
registers = {
    "1 atom": cq.Register.from_coordinates([[0.0, 0.0]]),
    "2 atoms": cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0]]),  # 5 um apart
    "3 atoms": cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0], [2.5, 4.33]]),  # triangle
}


# %% [markdown]
# ## A resonant pulse
#
# A square pulse at zero detuning with short ramps, checked against the device's limits.


# %%
def pulse(register, duration):
    """A resonant square pulse (zero detuning) with short linear ramps at both ends."""
    t = [0.0, RAMP, duration - RAMP, duration]
    return cq.program(
        register,
        lambda p: cq.GlobalDrive(
            amplitude=cq.pwl(t, [0.0, p["omega"], p["omega"], 0.0]),
            detuning=cq.constant(duration, 0.0),
        ),
        {"omega": OMEGA},
    ).to_target("cosmiq-ref-1")  # checked against the device's limits


# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.schedule(pulse(registers["2 atoms"], 0.40))

# %% [markdown]
# ## Populations and correlations
#
# For each register and pulse length, the number of atoms in the Rydberg state, and for the pair
# the probability that both are excited.

# %%
emulator = cq.Emulator(gradient="none")
durations = np.round(np.arange(0.2, 1.21, 0.04), 3)  # on the 4 ns clock
excitations = {name: [] for name in registers}
both_in_r = []  # the pair: probability that atoms 0 and 1 are both in r
for name, register in registers.items():
    for duration in durations:
        result = emulator.run(
            pulse(register, float(duration))(), observables=[density(), correlation()]
        )
        excitations[name].append(float(result.expectations["density"][0].sum()))  # atoms in r
        if name == "2 atoms":
            both_in_r.append(float(result.expectations["correlation"][0][0, 1]))

print("pulse (us)   atoms in r: 1 atom   2 atoms   3 atoms")
for i, duration in enumerate(durations):
    print(f"{duration:9.2f}   " + "   ".join(f"{excitations[k][i]:.4f}" for k in registers))
print(f"Largest probability that both atoms of the pair are in r = {max(both_in_r):.1e}")

# %% [markdown]
# ## The device noise
#
# The pair at its first peak, with the device's calibrated noise.

# %%
# The pair at its first peak, as the device would run it: with its calibrated noise.
noisy = emulator.run(
    pulse(registers["2 atoms"], 0.40)(), observables=[density()], noise="device", seed=7
)
print(
    "Atoms in r with device noise, pair, 0.40 us pulse = "
    f"{float(noisy.expectations['density'][0].sum()):.4f}"
)

# %% [markdown]
# ## Collective Rabi enhancement
#
# Each curve is fitted with a sine squared, and its frequency factor compared with $\sqrt{N}$.

# %%
# Fit each curve with sin^2(f * OMEGA * (duration - RAMP) / 2) (each ramp counts for half
# its length) and compare the speed-up f with sqrt(N), the prediction of a perfect blockade.
area = OMEGA * (durations - RAMP)
factors = np.arange(0.8, 2.2, 0.001)
for name in registers:
    misfit = [
        np.sum((np.sin(f * area / 2) ** 2 - np.array(excitations[name])) ** 2) for f in factors
    ]
    best = factors[int(np.argmin(misfit))]
    print(f"Speed-up, {name}, against sqrt(N) {np.sqrt(int(name[0])):.3f} = {best:.3f}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("simulation", "simulation-blockade")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/simulation](https://identityoperator.com/en/quantum-algorithms/simulation)
