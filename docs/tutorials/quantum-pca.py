# %% [markdown]
# # Quantum principal component analysis
#
# Quantum principal component analysis finds the principal components of data held as a density
# matrix $\rho$, by running phase estimation with $e^{2\pi i \rho \tau}$: the clock register reads
# out the eigenvalues, and the remaining qubit is left in the matching eigenvectors. This script
# loads four centred 2-D data points into a state on seven atoms, runs the phase estimation on
# cosmiq's neutral-atom emulator, ideal and with its noise model, and reads each eigenvalue
# together with its eigenvector.

# %%
"""Quantum PCA on cosmiq's neutral-atom emulator: seven atoms, ideal and noisy."""

import math

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import QFTGate, StatePreparation, UnitaryGate

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

# %% [markdown]
# ## The data and $\rho$
#
# The covariance of the data, normalised, is the density matrix $\rho$; $\tau$ is chosen so its two
# eigenvalues give exact clock readings.

# %%
X = np.array([[3.0, 3.0], [1.0, -1.0], [-3.0, -3.0], [-1.0, 1.0]])  # centred data
norm = np.sqrt(np.sum(X**2))
rho = X.T @ X / norm**2  # [[0.5, 0.4], [0.4, 0.5]]: eigenvalues 0.9 and 0.1
TAU, N_CLOCK = 0.625, 4  # phases 0.9 * 0.625 = 9/16 and 0.1 * 0.625 = 1/16
rx, rz = 2 * rho[0, 1], rho[0, 0] - rho[1, 1]
r = np.hypot(rx, rz)
sigma = np.array([[rz, rx], [rx, -rz]]) / r


# %% [markdown]
# ## The circuit
#
# State preparation, controlled powers of $U = e^{2\pi i \rho \tau}$, the inverse QFT on the clock,
# and the feature qubit read in the X basis.


# %%
def u_power(power):
    """U^power for U = exp(2 pi i rho TAU), written out for a 2x2 rho."""
    a = 2 * np.pi * TAU * power
    return UnitaryGate(
        np.exp(1j * a / 2) * (np.cos(a * r / 2) * np.eye(2) + 1j * np.sin(a * r / 2) * sigma)
    )


feature, index, clock = (
    QuantumRegister(1, "feature"),
    QuantumRegister(2, "index"),
    QuantumRegister(N_CLOCK, "clock"),
)
meas = ClassicalRegister(N_CLOCK + 1, "meas")  # meas[0] = feature, meas[1..4] = clock
qc = QuantumCircuit(feature, index, clock, meas)
qc.append(StatePreparation((X / norm).flatten()), [feature[0], index[0], index[1]])
qc.h(clock)
for j in range(N_CLOCK):
    qc.append(u_power(2**j).control(1), [clock[j], feature[0]])
qc.append(QFTGate(N_CLOCK).inverse(), clock)
qc.h(feature[0])  # read the feature qubit in the X basis
qc.measure(feature[0], meas[0])
qc.measure(clock, meas[1:])

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("quantum-pca")

# %% [markdown]
# ## The atoms
#
# The feature atom sits in the middle of a hexagon of the other six.

# %%
# The feature atom in the middle of a hexagon, the other six around it, 5 um apart.
ring = [[5.0 * math.cos(math.pi / 3 * k), 5.0 * math.sin(math.pi / 3 * k)] for k in range(6)]
register = cq.Register.from_coordinates(
    [[0.0, 0.0], ring[4], ring[5], ring[0], ring[1], ring[2], ring[3]]
)
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## Reading the result
#
# For each eigenvalue's clock reading, the share of shots with the feature qubit in $|+\rangle$ and
# in $|-\rangle$.

# %%
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=512).result()[0].data.meas.get_counts()
    label = "noisy" if noise else "ideal"
    for k, name in [("1001", "0.9"), ("0001", "0.1")]:
        plus = counts.get(k + "0", 0) / 512
        minus = counts.get(k + "1", 0) / 512
        print(
            f"{label}: clock {k} (eigenvalue {name}): feature + {plus:.3f}, feature - {minus:.3f}"
        )
    other = 1 - sum(counts.get(k + f, 0) for k in ["1001", "0001"] for f in "01") / 512
    print(f"{label}: all other outcomes: {other:.3f}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("quantum-pca", "qpca-cosmiq")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/quantum-pca](https://identityoperator.com/en/quantum-algorithms/quantum-pca)
