# %% [markdown]
# # Quantum counting
#
# Quantum counting estimates how many items an oracle marks without finding them, by running phase
# estimation on the Grover operator: the phase it reads out encodes the number of solutions $M$.
# This script counts one marked item among $N = 4$ with three counting qubits, on five atoms of
# cosmiq's neutral-atom emulator, ideal and with its noise model.

# %%
"""Quantum counting on cosmiq's neutral-atom emulator: one marked item among N = 4."""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

n, t = 2, 3  # search qubits (N = 4), counting qubits
N = 2**n
MARKED = "10"  # bit 0 on the right

# %% [markdown]
# ## The Grover operator
#
# The oracle and the diffusion as one gate, with its sign fixed so it can be controlled.

# %%
g = QuantumCircuit(n, name="G")
g.x(0)  # oracle: phase -1 on |10> (qubit 1 = 1, qubit 0 = 0)
g.cz(0, 1)
g.x(0)
g.h(range(n))  # diffusion: H X CZ X H = -(2|psi><psi| - I) ...
g.x(range(n))
g.cz(0, 1)
g.x(range(n))
g.h(range(n))
g.global_phase = np.pi  # ... so fix the sign before controlling it
controlled_g = g.to_gate().control(1)

# %% [markdown]
# ## Phase estimation
#
# Counting qubit $k$ controls $2^k$ Grover steps, and the inverse QFT reads out the phase.

# %%
qc = QuantumCircuit(t + n, t)  # counting qubits 0..2, search qubits 3..4
qc.h(range(t + n))
qc.barrier()
for k in range(t):
    for _ in range(2**k):
        qc.append(controlled_g, [k, t, t + 1])
qc.barrier()
qc.append(QFTGate(t).inverse(), range(t))
qc.measure(range(t), range(t))

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("quantum-counting")

# %% [markdown]
# ## The atoms
#
# The two search atoms sit in the middle, where every counting atom can reach them.

# %%
# Search atoms (3, 4) in the middle, counting atoms around them (um).
register = cq.Register.from_coordinates(
    [[2.5, 4.33], [2.5, -4.33], [7.5, 4.33], [0.0, 0.0], [5.0, 0.0]]
)
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## From shots to a count
#
# Each outcome is turned into an estimate of $M$, and the shots are pooled by the value they round
# to.

# %%
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=1024).result()[0].data.c.get_counts()
    label = "noisy" if noise else "ideal"
    rounded = {}
    for bits, c in counts.items():
        m_est = round(N * np.sin(np.pi * int(bits, 2) / 2**t) ** 2)
        rounded[m_est] = rounded.get(m_est, 0) + c
    shares = ", ".join(f"M = {m}: {rounded[m] / 1024:.3f}" for m in sorted(rounded))
    print(f"{label}: share of shots whose estimate rounds to each M: {shares}")
    print(f"{label}: most common answer: M = {max(rounded, key=rounded.get)}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("quantum-counting", "qc-cosmiq")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/quantum-counting](https://identityoperator.com/en/quantum-algorithms/quantum-counting)
