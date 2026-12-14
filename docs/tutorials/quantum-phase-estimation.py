# %% [markdown]
# # Quantum phase estimation
#
# Quantum phase estimation reads out the phase of an eigenvalue of a unitary, given one of its
# eigenstates, with controlled powers of the unitary and an inverse quantum Fourier transform. This
# script estimates the phase of the T gate, exactly 1/8, with three counting qubits on four atoms,
# on cosmiq's neutral-atom emulator, ideal and with its noise model.

# %%
"""Phase estimation on cosmiq's neutral-atom emulator: the phase of the T gate is exactly 1/8."""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

# %% [markdown]
# - The unitary and its eigenstate: the T gate, with $|1\rangle$ as its eigenstate.
# - Controlled powers: counting qubit $q$ controls $T^{2^q}$.
# - Inverse QFT and the atoms: Qiskit's `QFTGate`, inverted, reads out the phase; the eigenstate
#   atom sits in the middle of a triangle of counting atoms.

# %%
t = 3  # counting qubits 0..2; qubit 3 holds the eigenstate |1>
qc = QuantumCircuit(t + 1, t)
qc.x(t)  # T|1> = exp(i*pi/4)|1>, so phi = 1/8
qc.h(range(t))
for q in range(t):
    qc.cp(np.pi / 4 * 2**q, q, t)  # controlled-T^(2^q)
qc.append(QFTGate(t).inverse(), range(t))
qc.measure(range(t), range(t))

# The eigenstate atom in the middle of a triangle of counting atoms (um).
register = cq.Register.from_coordinates([[0.0, 0.0], [8.0, 0.0], [4.0, 6.93], [4.0, 2.31]])
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("quantum-phase-estimation")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## Ideal and noisy

# %%
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=1024).result()[0].data.c.get_counts()
    best = max(counts, key=counts.get)
    label = "noisy" if noise else "ideal"
    print(
        f"{label}: most likely j = {best} -> phi = {int(best, 2)}/8 = {int(best, 2) / 8}; "
        f"P(001) = {counts.get('001', 0) / 1024:.3f}"
    )

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/quantum-phase-estimation](https://identityoperator.com/en/quantum-algorithms/quantum-phase-estimation)
