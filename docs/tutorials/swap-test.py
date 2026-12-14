# %% [markdown]
# # Swap test
#
# The swap test estimates the overlap $|\langle\psi|\phi\rangle|^2$ of two states from a single
# ancilla qubit: the ancilla reads 0 with probability
# $\tfrac{1}{2}(1 + |\langle\psi|\phi\rangle|^2)$. This script runs it for five angles between the
# two states on three atoms, on cosmiq's emulator ideal and with its noise model, and prints each
# estimate next to the exact overlap.

# %% [markdown]
# ## One swap test per angle
#
# The ancilla is qubit 0; only it is measured.

# %%
"""The swap test on cosmiq's neutral-atom emulator: noise makes states look less alike."""

import math

from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target


def swap_test(b: float) -> QuantumCircuit:
    """Ancilla on qubit 0, |psi> = |0> on qubit 1, |phi> = RY(b)|0> on qubit 2."""
    qc = QuantumCircuit(3, 1)
    qc.ry(b, 2)
    qc.h(0)
    qc.cswap(0, 1, 2)
    qc.h(0)
    qc.measure(0, 0)  # only the ancilla is read
    return qc


# %% [markdown]
# ## Compile for three atoms
#
# The controlled SWAP is a three-qubit gate, compiled here into the native `r`, `rz` and `cz`
# gates.

# %%
# Three atoms on a triangle with 5 micrometre sides: every pair can do a CZ.
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0], [2.5, 4.33]])
tgt = target("cosmiq-ref-1", register)
angles = [k * math.pi / 4 for k in range(5)]  # 0, pi/4, ..., pi
natives = [
    transpile(swap_test(b), target=tgt, optimization_level=2, seed_transpiler=7) for b in angles
]
print(f"Native gates per swap test: {dict(natives[2].count_ops())}")

# %% [markdown]
# - Five angles in one job: one sampler call returns one result per circuit.
# - From counts to overlap: `2 * P(0) - 1` is the overlap estimate.
# - Ideal versus noisy: the same circuits on the ideal emulator, then with noise.

# %%
shots = 2000
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    results = sampler.run(natives, shots=shots).result()  # one result per angle
    label = "noisy" if noise else "ideal"
    for k, (b, result) in enumerate(zip(angles, results, strict=True)):
        counts = result.data.c.get_counts()  # "c" is the circuit's classical register
        estimate = 2 * counts.get("0", 0) / shots - 1
        print(
            f"{label}, b = {k}pi/4: overlap estimate {estimate:.3f} "
            f"(exact {math.cos(b / 2) ** 2:.3f})"
        )

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("swap-test", "swap-test-cosmiq-noise")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/swap-test](https://identityoperator.com/en/quantum-algorithms/swap-test)
