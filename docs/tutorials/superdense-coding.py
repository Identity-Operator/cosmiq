# %% [markdown]
# # Superdense coding
#
# Superdense coding sends two classical bits with a single qubit, provided sender and receiver
# already share an entangled pair: Alice encodes the bits with a Pauli gate on her half, and Bob
# reads both with one Bell measurement. This script sends all four messages on two atoms of
# cosmiq's neutral-atom emulator, ideal and with its noise model, and counts how many are decoded
# correctly.

# %%
"""Superdense coding on cosmiq's neutral-atom emulator: all four messages, ideal and noisy."""

from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

MESSAGES = ["00", "01", "10", "11"]  # Qiskit order: qubit 1 on the left, qubit 0 on the right


# %% [markdown]
# - One circuit per message: the Bell pair, Alice's encoding, Bob's decoding, then measurement.
# - Why the barriers: they mark the steps and stop the compiler merging them.


# %%
def superdense(message: str) -> QuantumCircuit:
    """Qubit 0 is Alice's half of the pair, qubit 1 is Bob's."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)  # the shared Bell pair (|00> + |11>)/sqrt(2)
    qc.barrier()  # made in advance; barriers also stop the compiler merging the steps
    if message[0] == "1":
        qc.x(0)  # X on Alice's qubit sets the left bit (qubit 1)...
    if message[1] == "1":
        qc.z(0)  # ...and Z sets the right bit (qubit 0)
    qc.barrier()
    # Alice sends qubit 0 to Bob, who now holds both and undoes the Bell pair.
    qc.cx(0, 1)
    qc.h(0)
    qc.measure_all()
    return qc


# %% [markdown]
# ## Two atoms, native gates

# %%
# Two atoms 5 micrometres apart (coordinates in micrometres): close enough for a CZ.
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0]])
tgt = target("cosmiq-ref-1", register)
natives = [
    transpile(superdense(m), target=tgt, optimization_level=2, seed_transpiler=7) for m in MESSAGES
]
print(f"Native gates for message 11: {dict(natives[3].count_ops())}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# - Four messages in one job: one sampler call returns one result per message.
# - Ideal versus noisy: the same four circuits on both emulators.

# %%
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    results = sampler.run(natives, shots=1024).result()  # one result per message
    label = "noisy" if noise else "ideal"
    right = 0
    for message, result in zip(MESSAGES, results, strict=True):
        counts = result.data.meas.get_counts()
        right += counts.get(message, 0)
        print(f"{label}: sent {message}, decoded {dict(sorted(counts.items()))}")
    print(f"Share decoded correctly, {label}: {right / (4 * 1024):.3f}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("superdense-coding", "superdense-coding-cosmiq-noise")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/superdense-coding](https://identityoperator.com/en/quantum-algorithms/superdense-coding)
