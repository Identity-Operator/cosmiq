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

# Fourier state of j: qubit q holds (|0> + exp(2 pi i j 2^q / N)|1>) / sqrt(2).
qc = QuantumCircuit(n)
qc.h(range(n))
for q in range(n):
    qc.p(2 * np.pi * j * 2**q / N, q)
qc.append(QFTGate(n).inverse(), range(n))  # phases -> the number j
qc.measure_all()

# Four atoms on a rhombus of 5 um triangles: five of the six pairs are in CZ range.
register = cq.Register.triangular(2, 2, spacing=5.0)
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)
print(f"Native gates: {dict(native.count_ops())}")

for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=1024).result()[0].data.meas.get_counts()
    found = max(counts, key=counts.get)
    label = "noisy" if noise else "ideal"
    print(
        f"{label}: read back {found} = {int(found, 2)}; "
        f"P({j:04b}) = {counts.get(format(j, '04b'), 0) / 1024:.3f}"
    )
