# %% [markdown]
# # Bernstein-Vazirani algorithm
#
# The Bernstein-Vazirani algorithm finds a hidden bit string inside a black-box oracle with a
# single query, where a classical algorithm needs one query per bit. This script hides a 5-bit
# string, compiles the circuit to the native gates of a neutral-atom machine and runs it on
# cosmiq's emulator with its noise model. It reads the answer two ways: the most frequent result,
# and how often each qubit reads 1.

# %%
"""Bernstein-Vazirani on cosmiq's noisy neutral-atom emulator: a 5-bit secret, one query."""

import math

from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

HIDDEN = "10110"  # Qiskit bit order: qubit 4 ... qubit 0
n = len(HIDDEN)

# %% [markdown]
# ## The circuit
#
# The answer qubit is prepared in $|-\rangle$, and the oracle is one CNOT onto it for each 1 in the
# hidden string.

# %%
qc = QuantumCircuit(n + 1, n)
qc.x(n)
qc.h(range(n + 1))
for q, bit in enumerate(reversed(HIDDEN)):
    if bit == "1":
        qc.cx(q, n)  # oracle: y XOR s.x
qc.h(range(n))
qc.measure(range(n), range(n))

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("bernstein-vazirani")

# %% [markdown]
# ## A star of atoms
#
# Every CNOT targets the answer qubit, so its atom sits in the centre, within CZ range of all five
# input atoms.

# %%
# Five input atoms on a circle of radius 5 um around the answer atom (qubit 5):
# every input is 5 um from the answer atom, inside the CZ range.
ring = [[5 * math.cos(2 * math.pi * k / n), 5 * math.sin(2 * math.pi * k / n)] for k in range(n)]
register = cq.Register.from_coordinates([*ring, [0.0, 0.0]])

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## Compile and run with noise

# %%
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)
sampler = SamplerV2(device="cosmiq-ref-1", register=register, noise=True, seed=7)
counts = sampler.run([native], shots=1024).result()[0].data.c.get_counts()

# %% [markdown]
# ## Read the result two ways

# %%
found = max(counts, key=counts.get)
print(f"Most frequent result: {found} (secret {HIDDEN})")
print(f"Shots giving exactly the secret: {counts.get(HIDDEN, 0)} of 1024")
# Majority vote per bit: each qubit carries one bit of s, so errors are mostly single-bit
for q in range(n):
    ones = sum(c for bits, c in counts.items() if bits[n - 1 - q] == "1")
    print(f"qubit {q}: reads 1 in {ones / 1024:.3f} of shots (secret bit {HIDDEN[n - 1 - q]})")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.counts("bernstein-vazirani")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("bernstein-vazirani", "bv-cosmiq-bits")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/bernstein-vazirani](https://identityoperator.com/en/quantum-algorithms/bernstein-vazirani)
