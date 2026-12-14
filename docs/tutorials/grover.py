# %% [markdown]
# # Grover's search
#
# Grover's algorithm finds a marked item among $N$ possibilities with about $\frac{\pi}{4}\sqrt{N}$
# queries to an oracle, where a classical search needs about $N/2$ on average. This script runs a
# 3-qubit search for one marked item, compiled to the native gates of a neutral-atom machine (three
# atoms on a triangle), on cosmiq's emulator twice: ideal, then with its noise model.

# %%
"""Grover's search on cosmiq's neutral-atom emulator: 3 atoms, one marked item."""

import math

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import ZGate

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

MARKED = "110"  # Qiskit bit order: qubit 2, qubit 1, qubit 0
n = len(MARKED)


# %% [markdown]
# ## Build the circuit in Qiskit
#
# The oracle flips the sign of the marked state; the diffusion reflects every amplitude about the
# mean.


# %%
def oracle(qc: QuantumCircuit, marked: str) -> None:
    """Flip the sign of |marked>: X where the bit is 0, a multi-controlled Z, undo."""
    zeros = [q for q, bit in enumerate(reversed(marked)) if bit == "0"]
    if zeros:
        qc.x(zeros)
    qc.append(ZGate().control(n - 1), range(n))
    if zeros:
        qc.x(zeros)


def diffusion(qc: QuantumCircuit) -> None:
    """Reflect every amplitude about the mean: H, X, multi-controlled Z, X, H."""
    qc.h(range(n))
    qc.x(range(n))
    qc.append(ZGate().control(n - 1), range(n))
    qc.x(range(n))
    qc.h(range(n))


rounds = math.floor(math.pi / 4 * math.sqrt(2**n))  # 2 rounds for N = 8
qc = QuantumCircuit(n)
qc.h(range(n))
for _ in range(rounds):
    oracle(qc, MARKED)
    diffusion(qc)
qc.measure_all()

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("grover")

# %% [markdown]
# ## Place the atoms
#
# Every pair of atoms on the triangle is within CZ range, so the compiler needs no SWAPs.

# %%
# Three atoms on a triangle with 5 micrometre sides (coordinates in micrometres):
# every pair is close enough for a CZ gate, so no SWAPs are needed.
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0], [2.5, 4.33]])
print(f"Atoms: {len(register)}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## Compile to native gates
#
# The circuit becomes the machine's single-qubit rotations `r` and `rz` and the two-qubit `cz`.

# %%
# Compile to the machine's native gates (r, rz, cz), then sample 1024 shots,
# first on the ideal emulator, then with its noise model switched on.
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)
print(f"Native gates: {dict(native.count_ops())}")

# %% [markdown]
# - Run ideal, then noisy: 1024 shots on the perfect machine, then with the emulator's gate and
#   readout errors.
# - Read the result: the most frequent outcomes, and the share of shots that found the marked item.

# %%
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=1024).result()[0].data.meas.get_counts()
    label = "noisy" if noise else "ideal"
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
    print(f"{label} emulator, top results: {top}")
    print(f"P({MARKED}) on the {label} emulator: {counts.get(MARKED, 0) / 1024:.3f}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("grover", "grover-cosmiq-noise")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/grover](https://identityoperator.com/en/quantum-algorithms/grover)
