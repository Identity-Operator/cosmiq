# %% [markdown]
# # Hadamard test
#
# The Hadamard test estimates $\langle\psi|U|\psi\rangle$ from one ancilla qubit that controls $U$
# between two Hadamard gates; an extra $S^\dagger$ gate gives the imaginary part. This script uses
# an eigenstate of the phase gate $P(\varphi)$, so the answer is $e^{i\varphi}$, and estimates its
# real and imaginary parts for nine angles on two atoms, on cosmiq's emulator ideal and with its
# noise model.

# %% [markdown]
# - An eigenstate and its phase: `qc.x(1)` prepares $|1\rangle$, and
#   $P(\varphi)|1\rangle = e^{i\varphi}|1\rangle$.
# - Real and imaginary tests: `sdg(0)` on the ancilla switches the test to the imaginary part.

# %%
"""The Hadamard test on cosmiq's neutral-atom emulator: reading a phase e^(i phi) from an
ancilla."""

import math

from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target


def hadamard_test(phi: float, part: str) -> QuantumCircuit:
    """<1|P(phi)|1> = e^(i phi): ancilla on qubit 0, the system |1> on qubit 1."""
    qc = QuantumCircuit(2, 1)
    qc.x(1)  # |psi> = |1>, an eigenstate of P(phi) with eigenvalue e^(i phi)
    qc.h(0)
    if part == "imag":
        qc.sdg(0)  # S-dagger: the test now reads the imaginary part
    qc.cp(phi, 0, 1)  # controlled-U with U = P(phi)
    qc.h(0)
    qc.measure(0, 0)
    return qc


# %% [markdown]
# ## Compile and run
#
# All 18 circuits are compiled once for the two atoms, before any run.

# %%
# Two atoms 5 micrometres apart (coordinates in micrometres).
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0]])
tgt = target("cosmiq-ref-1", register)
phis = [k * math.pi / 4 for k in range(9)]  # 0, pi/4, ..., 2 pi
jobs = [
    (k, part, hadamard_test(phi, part)) for k, phi in enumerate(phis) for part in ("real", "imag")
]
natives = [transpile(qc, target=tgt, optimization_level=2, seed_transpiler=7) for _, _, qc in jobs]
print(f"Native gates per test: {dict(natives[2].count_ops())}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)


# %% [markdown]
# - From counts to the complex number: `2 * p0 - 1` for each circuit; `signed()` prints $-0.000$ as
#   $+0.000$.
# - Read the table: each estimate is printed next to the exact $\cos\varphi$ and $\sin\varphi$.


# %%
def signed(x: float) -> str:
    return f"{round(x, 3) + 0.0:+.3f}"  # + 0.0 prints -0.0 as +0.000


shots = 2000
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    results = sampler.run(natives, shots=shots).result()
    label = "noisy" if noise else "ideal"
    estimates = {}
    for (k, part, _), result in zip(jobs, results, strict=True):
        p0 = result.data.c.get_counts().get("0", 0) / shots
        estimates[k, part] = 2 * p0 - 1
    for k, phi in enumerate(phis):
        print(
            f"{label}, phi = {k}pi/4: Re {signed(estimates[k, 'real'])} "
            f"(exact {signed(math.cos(phi))}), "
            f"Im {signed(estimates[k, 'imag'])} (exact {signed(math.sin(phi))})"
        )

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("hadamard-test", "hadamard-test-cosmiq-phase")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/hadamard-test](https://identityoperator.com/en/quantum-algorithms/hadamard-test)
