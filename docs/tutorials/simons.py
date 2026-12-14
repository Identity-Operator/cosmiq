# %% [markdown]
# # Simon's algorithm
#
# Simon's algorithm finds the hidden period $s$ of a function that takes equal values on $x$ and
# $x \oplus s$. Each run gives a random $y$ with $y \cdot s = 0$, and a few such $y$ determine $s$.
# This script runs the circuit for three input and three output qubits on cosmiq's neutral-atom
# emulator, ideal and with its noise model, and solves for $s$ from the most common outcomes.

# %%
"""Simon's algorithm on cosmiq's neutral-atom emulator: 3 input atoms, 3 output atoms."""

from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

n = 3
HIDDEN = "011"  # s, bit 0 on the right


def dot(a, b):
    return sum(int(p) * int(q) for p, q in zip(a, b, strict=True)) % 2


def solve(rows):
    """The non-zero s with y . s = 0 for every y in rows (n = 3: try all 7)."""
    found = [
        format(s, "03b") for s in range(1, 2**n) if all(dot(y, format(s, "03b")) == 0 for y in rows)
    ]
    return found[0] if len(found) == 1 else None


# %% [markdown]
# - The circuit: Hadamards on the inputs, the oracle, Hadamards again; only the inputs are
#   measured.
# - The oracle: CNOTs copy $x$ into the outputs, then qubit 0 adds $s$, so $x$ and $x \oplus s$
#   give the same output.

# %%
qc = QuantumCircuit(2 * n, n)
qc.h(range(n))
qc.barrier()
for i in range(n):  # copy x into the output register
    qc.cx(i, n + i)
bits = HIDDEN[::-1]
j = bits.index("1")
for k in range(n):  # XOR s in when bit j of x is 1, so f(x) = f(x XOR s)
    if bits[k] == "1":
        qc.cx(j, n + k)
qc.barrier()
qc.h(range(n))
qc.measure(range(n), range(n))

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("simons")

# %% [markdown]
# ## The atoms
#
# Each copy CNOT acts on an input atom and the output atom right above it.

# %%
# Inputs on the bottom row, outputs on the top row, 5 um apart (um).
register = cq.Register.from_coordinates(
    [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [0.0, 5.0], [5.0, 5.0], [10.0, 5.0]]
)
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## Ideal and noisy

# %%
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=1024).result()[0].data.c.get_counts()
    label = "noisy" if noise else "ideal"
    good = sum(c for y, c in counts.items() if dot(y, HIDDEN) == 0) / 1024
    top = sorted(counts, key=counts.get, reverse=True)[:4]
    print(f"{label}: shots with y . s = 0: {good:.3f}")
    print(f"{label}: four most common y: {', '.join(top)}")
    print(f"{label}: secret solved from them: {solve(top)}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("simons", "simon-cosmiq")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/simons](https://identityoperator.com/en/quantum-algorithms/simons)
