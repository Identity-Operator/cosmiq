"""Quantum teleportation on cosmiq's neutral-atom emulator, in deferred-measurement form."""

import math

from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

THETA = 2 * math.pi / 3  # |psi> = RY(THETA)|0> = 0.5|0> + 0.866|1>

qc = QuantumCircuit(3)  # qubit 0: |psi>, qubit 1: Alice's half, qubit 2: Bob's half
qc.ry(THETA, 0)  # the state to send
qc.h(1)
qc.cx(1, 2)  # the shared Bell pair (|00> + |11>)/sqrt(2) on qubits 1 and 2
qc.barrier()
qc.cx(0, 1)
qc.h(0)  # Alice's Bell-basis rotation
qc.barrier()
# The emulator measures only at the end, so Bob's corrections become controlled
# gates: X on Bob when qubit 1 is 1, then Z on Bob when qubit 0 is 1.
qc.cx(1, 2)
qc.cz(0, 2)
qc.barrier()
qc.ry(-THETA, 2)  # the check: undo the preparation, so a perfect copy gives 0
qc.measure_all()

# Three atoms on a triangle with 5 micrometre sides: every pair can do a CZ.
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0], [2.5, 4.33]])
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)
print(f"Native gates: {dict(native.count_ops())}")

for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=1024).result()[0].data.meas.get_counts()
    label = "noisy" if noise else "ideal"
    # Keys are "Bob Alice psi" (qubit 2 on the left); Bob's check is the first character.
    bob_zero = sum(count for bits, count in counts.items() if bits[0] == "0")
    print(f"{label} emulator counts: {dict(sorted(counts.items()))}")
    print(f"Share of shots where Bob's check reads 0, {label}: {bob_zero / 1024:.3f}")
