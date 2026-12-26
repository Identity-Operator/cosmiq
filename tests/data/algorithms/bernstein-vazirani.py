"""Bernstein-Vazirani on cosmiq's noisy neutral-atom emulator: a 5-bit secret, one query."""

import math

from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

HIDDEN = "10110"  # Qiskit bit order: qubit 4 ... qubit 0
n = len(HIDDEN)

qc = QuantumCircuit(n + 1, n)
qc.x(n)
qc.h(range(n + 1))
for q, bit in enumerate(reversed(HIDDEN)):
    if bit == "1":
        qc.cx(q, n)  # oracle: y XOR s.x
qc.h(range(n))
qc.measure(range(n), range(n))

# Five input atoms on a circle of radius 5 um around the answer atom (qubit 5):
# every input is 5 um from the answer atom, inside the CZ range.
ring = [[5 * math.cos(2 * math.pi * k / n), 5 * math.sin(2 * math.pi * k / n)] for k in range(n)]
register = cq.Register.from_coordinates([*ring, [0.0, 0.0]])

native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)
sampler = SamplerV2(device="cosmiq-ref-1", register=register, noise=True, seed=7)
counts = sampler.run([native], shots=1024).result()[0].data.c.get_counts()

found = max(counts, key=counts.get)
print(f"Most frequent result: {found} (secret {HIDDEN})")
print(f"Shots giving exactly the secret: {counts.get(HIDDEN, 0)} of 1024")
# Majority vote per bit: each qubit carries one bit of s, so errors are mostly single-bit
for q in range(n):
    ones = sum(c for bits, c in counts.items() if bits[n - 1 - q] == "1")
    print(f"qubit {q}: reads 1 in {ones / 1024:.3f} of shots (secret bit {HIDDEN[n - 1 - q]})")
