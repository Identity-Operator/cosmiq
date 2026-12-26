# %% [markdown]
# # Quantum Fourier transform
#
# The quantum Fourier transform maps computational basis states to the Fourier basis, writing a
# number into the relative phases of its qubits; its inverse reads the number back out. It is the
# core of phase estimation and of Shor's algorithm. This script writes $j = 11$ into the phases of
# four qubits, reads it back with the inverse QFT on four atoms, and runs it on cosmiq's
# neutral-atom emulator, ideal and with its noise model.

# %%
"""Reading a number out of phases with the inverse QFT, on cosmiq's neutral-atom emulator
(4 atoms)."""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

n = 4
N = 2**n
j = 11  # binary 1011

# %% [markdown]
# - Write $j$ into phases: Hadamards, then a phase on each qubit gives the Fourier state of $j$.
# - Inverse QFT: Qiskit's `QFTGate`, inverted, turns the phases back into the number.

# %%
# Fourier state of j: qubit q holds (|0> + exp(2 pi i j 2^q / N)|1>) / sqrt(2).
qc = QuantumCircuit(n)
qc.h(range(n))
for q in range(n):
    qc.p(2 * np.pi * j * 2**q / N, q)
qc.append(QFTGate(n).inverse(), range(n))  # phases -> the number j
qc.measure_all()

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("quantum-fourier-transform")

# %% [markdown]
# ## Atoms and compilation
#
# Five of the six pairs of atoms are within CZ range; the compiler routes around the sixth.

# %%
# Four atoms on a rhombus of 5 um triangles: five of the six pairs are in CZ range.
register = cq.Register.triangular(2, 2, spacing=5.0)
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)
print(f"Native gates: {dict(native.count_ops())}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## Ideal versus noisy

# %%
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=1024).result()[0].data.meas.get_counts()
    found = max(counts, key=counts.get)
    label = "noisy" if noise else "ideal"
    print(
        f"{label}: read back {found} = {int(found, 2)}; "
        f"P({j:04b}) = {counts.get(format(j, '04b'), 0) / 1024:.3f}"
    )

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/quantum-fourier-transform](https://identityoperator.com/en/quantum-algorithms/quantum-fourier-transform)
