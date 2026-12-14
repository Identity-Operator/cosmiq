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


# Three atoms on a triangle with 5 micrometre sides: every pair can do a CZ.
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0], [2.5, 4.33]])
tgt = target("cosmiq-ref-1", register)
angles = [k * math.pi / 4 for k in range(5)]  # 0, pi/4, ..., pi
natives = [
    transpile(swap_test(b), target=tgt, optimization_level=2, seed_transpiler=7) for b in angles
]
print(f"Native gates per swap test: {dict(natives[2].count_ops())}")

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
