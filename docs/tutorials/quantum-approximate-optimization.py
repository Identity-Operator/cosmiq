# %% [markdown]
# # Quantum approximate optimization (QAOA)
#
# The Quantum Approximate Optimization Algorithm looks for good solutions of combinatorial problems
# such as Max-Cut: it alternates a layer that marks each candidate with a phase according to its
# cost and a layer that mixes the candidates, and a classical optimiser tunes the angles. This
# script runs depth-1 QAOA for Max-Cut on a 4-node ring, with four atoms on a square, on cosmiq's
# neutral-atom emulator: it scans the whole $(\gamma, \beta)$ landscape in one call, then samples
# the best point, ideal and with noise.

# %%
"""QAOA for Max-Cut on a 4-node ring, on cosmiq's neutral-atom emulator: four atoms on a
square, so every edge of the graph is a pair of atoms in CZ range."""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

import cosmiq as cq
from cosmiq.qiskit import EstimatorV2, SamplerV2, target

edges = [(0, 1), (1, 2), (2, 3), (3, 0)]  # the ring 0-1-2-3-0
n = 4

# %% [markdown]
# ## The cut as an observable
#
# The cut size as a sum of Pauli terms: 1 for each edge whose ends differ.

# %%
# Cut size C(z) = sum over edges of (1 - Z_i Z_j)/2: 1 for each edge whose ends differ.
C = SparsePauliOp.from_sparse_list(
    [("", [], len(edges) / 2)] + [("ZZ", [i, j], -0.5) for i, j in edges], num_qubits=n
)

# %% [markdown]
# ## The depth-1 circuit

# %%
# Depth-1 QAOA: |+>^4, then exp(-i gamma C), then exp(-i beta sum X).
gamma, beta = Parameter("gamma"), Parameter("beta")
qc = QuantumCircuit(n)
qc.h(range(n))
for i, j in edges:
    qc.rzz(-gamma, i, j)  # exp(-i gamma (1 - ZZ)/2), up to a global phase
qc.rx(2 * beta, range(n))  # exp(-i beta X) on every qubit

# %% [markdown]
# ## Atoms shaped like the graph
#
# The ring's edges are the square's sides, all in CZ range; the graph has no diagonal edges.

# %%
# Atoms on the corners of a 5 micrometre square: the sides (the ring's edges) are in
# CZ range, the diagonals (7.1 micrometres) are not, and the graph needs none.
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]])
tgt = target("cosmiq-ref-1", register)
native = transpile(qc, target=tgt, optimization_level=2, seed_transpiler=7)
C_native = C.apply_layout(native.layout)

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## One call for the whole landscape
#
# The expected cut on a grid of angles, from a single estimator call.

# %%
# Scan the landscape: <C> on a 21 x 21 grid of (gamma, beta), in one estimator call.
gammas = np.linspace(0, np.pi / 2, 21)
betas = np.linspace(0, np.pi / 4, 21)
grid = np.array([[g, b] for g in gammas for b in betas])
order = [list(native.parameters).index(p) for p in (gamma, beta)]  # the circuit's order
values = np.zeros((len(grid), 2))
values[:, order] = grid
landscape = EstimatorV2(device="cosmiq-ref-1", register=register).run([(native, C_native, values)])
expected_cut = landscape.result()[0].data.evs
best = int(np.argmax(expected_cut))
g_best, b_best = grid[best]
print(f"Best grid point: gamma = {g_best:.4f}, beta = {b_best:.4f}")
print(f"Expected cut at the best point: {expected_cut[best]:.4f}")

# %% [markdown]
# ## Sample, ideal and noisy

# %%
# Sample the best circuit, ideal and with the emulator's noise model.
measured = native.copy()
measured.measure_all()
best_values = values[best]
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([(measured, best_values)], shots=2000).result()[0].data.meas.get_counts()
    label = "noisy" if noise else "ideal"
    cut_of = {z: sum(z[-1 - i] != z[-1 - j] for i, j in edges) for z in counts}  # z[-1] is qubit 0
    mean_cut = sum(cut_of[z] * k for z, k in counts.items()) / 2000
    p_max = sum(k for z, k in counts.items() if cut_of[z] == 4) / 2000
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:4]
    print(f"{label} emulator, top results: {top}")
    print(f"Average cut, {label}: {mean_cut:.3f}")
    print(f"P(maximum cut 4), {label}: {p_max:.3f}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("quantum-approximate-optimization", "qaoa-cosmiq-samples")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/quantum-approximate-optimization](https://identityoperator.com/en/quantum-algorithms/quantum-approximate-optimization)
