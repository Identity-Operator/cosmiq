# %% [markdown]
# # HHL algorithm
#
# The HHL algorithm (Harrow, Hassidim and Lloyd) prepares a quantum state proportional to the
# solution $x$ of a linear system $Ax = b$, by combining phase estimation, a rotation controlled on
# the eigenvalues, and post-selection on an ancilla. This script solves a 2 x 2 system with two
# clock qubits on four atoms, on cosmiq's neutral-atom emulator ideal and with its noise model, and
# compares the post-selected results with the exact values.

# %%
"""HHL on cosmiq's neutral-atom emulator: four atoms, ideal and noisy, with post-selection."""

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import QFTGate, RYGate

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

# %% [markdown]
# ## The circuit
#
# Phase estimation, a rotation of the ancilla by $C/\lambda$ for each eigenvalue, then phase
# estimation undone.

# %%
T, C = np.pi / 2, 1.0  # A = 1.5 I + 0.5 X, b = |0>; U = exp(i A T)
b, clock, anc = QuantumRegister(1, "b"), QuantumRegister(2, "clock"), QuantumRegister(1, "anc")
qpe = QuantumCircuit(b, clock)
qpe.h(clock)
for j in range(2):
    qpe.p(1.5 * T * 2**j, clock[j])
    qpe.crx(-T * 2**j, clock[j], b[0])
qpe.append(QFTGate(2).inverse(), clock)

out = ClassicalRegister(2, "out")
qc = QuantumCircuit(b, clock, anc, out)
qc.compose(qpe, inplace=True)
for k in [1, 2]:  # ancilla |1> amplitude C / lambda for clock value k = lambda
    qc.append(
        RYGate(2 * np.arcsin(C / k)).control(2, ctrl_state=k, annotated=False),
        [clock[0], clock[1], anc[0]],
    )
qc.compose(qpe.inverse(), inplace=True)
qc.measure(anc[0], out[1])  # out reads (anc, b)
qc.measure(b[0], out[0])

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("hhl")

# %% [markdown]
# ## The atoms

# %%
# Atom q is qubit q: b on top, the two clock atoms in the middle, the ancilla below.
# Each pair that shares a gate is 5 um apart; b and the ancilla never interact.
register = cq.Register.from_coordinates([[2.5, 4.33], [0.0, 0.0], [5.0, 0.0], [2.5, -4.33]])
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# - Post-selection: only shots where the ancilla reads 1 hold the solution.
# - Ideal and noisy: the same circuit on both emulators, printed next to the exact values.

# %%
print("Exact: P(anc = 1) = 0.625, P(x = 0 | anc = 1) = 0.900")
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=1024).result()[0].data.out.get_counts()
    label = "noisy" if noise else "ideal"
    kept = {key[1]: c for key, c in counts.items() if key[0] == "1"}  # keep anc = 1
    n_kept = sum(kept.values())
    print(f"{label} counts (anc b): {dict(sorted(counts.items()))}")
    print(
        f"{label}: P(anc = 1) = {n_kept / 1024:.3f}, "
        f"P(x = 0 | anc = 1) = {kept.get('0', 0) / n_kept:.3f}"
    )

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("hhl", "hhl-cosmiq")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/hhl](https://identityoperator.com/en/quantum-algorithms/hhl)
