# %% [markdown]
# # Quantum kernel estimation
#
# Quantum kernel estimation encodes each data point into a quantum state with a fixed circuit, the
# feature map, and measures how much two such states overlap; the overlaps form a kernel matrix
# that any classical kernel method can use. This script builds the ZZ feature map on three atoms
# with `cosmiq.library.iqp` and computes the kernel of four points three ways on cosmiq's
# neutral-atom emulator: exactly, from shots, and from shots with the emulator's noise model.

# %%
"""A quantum kernel on cosmiq's neutral-atom emulator: the ZZ feature map on three atoms."""

import numpy as np

import cosmiq as cq
from cosmiq.library import iqp
from cosmiq.qiskit import SamplerV2

# %% [markdown]
# ## Atoms and feature map
#
# Every pair of atoms on the triangle is within CZ range, so the map's two-qubit terms need no
# SWAPs.

# %%
# Three atoms on a triangle with 5 micrometre sides: every pair is within CZ range,
# so the map's two-qubit terms need no SWAPs.
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0], [2.5, 4.33]])
feature_map = iqp.zz_map(register, reps=2)  # Qiskit's zz_feature_map, one feature per atom
print(f"Features per point: {feature_map.num_features}")
print(f"Native gates per feature map: {dict(feature_map.transpiled.count_ops())}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# - The exact kernel: `iqp.kernel` from the simulator's states.
# - Estimated from shots: the same call with `shots=`, the fraction of all-zero outcomes.

# %%
# Four data points with three features each
X = np.array(
    [
        [0.2, 0.4, 0.6],
        [0.3, 0.4, 0.6],
        [1.5, 0.2, 1.1],
        [1.9, 1.8, 0.3],
    ]
)

exact = iqp.kernel(X, feature_map=feature_map).numpy()  # from the simulator's states
ideal = iqp.kernel(X, feature_map=feature_map, shots=2000, seed=7).numpy()  # P(000), 2000 shots


# %% [markdown]
# ## On the noisy emulator
#
# The compute-uncompute circuit for each pair of points, sampled with the emulator's noise model.


# %%
def bound(x):
    """The compiled feature map with its parameters set to the point x."""
    return feature_map.transpiled.assign_parameters(
        dict(zip(feature_map.circuit.parameters, x, strict=True))
    )


# The same estimate on the noisy emulator: the compute-uncompute circuit
# U(x_j)^dagger U(x_i), and the fraction of shots where all three atoms read 0.
pairs = [(i, j) for i in range(4) for j in range(i, 4)]
circuits = []
for i, j in pairs:
    circuit = bound(X[i]).compose(bound(X[j]).inverse())
    circuit.measure_all()
    circuits.append(circuit)
noisy_sampler = SamplerV2(device="cosmiq-ref-1", register=register, noise=True, seed=7)
results = noisy_sampler.run(circuits, shots=2000).result()

# %% [markdown]
# ## Read the table

# %%
print("entry    exact  ideal 2000 shots  noisy 2000 shots")
for (i, j), result in zip(pairs, results, strict=True):
    noisy = result.data.meas.get_int_counts().get(0, 0) / 2000
    print(f"K[{i},{j}]   {exact[i, j]:.3f}  {ideal[i, j]:.3f}             {noisy:.3f}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("quantum-kernel", "quantum-kernel-cosmiq-noise")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/quantum-kernel](https://identityoperator.com/en/quantum-algorithms/quantum-kernel)
