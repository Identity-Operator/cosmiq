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


# Two atoms 5 micrometres apart (coordinates in micrometres).
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0]])
tgt = target("cosmiq-ref-1", register)
phis = [k * math.pi / 4 for k in range(9)]  # 0, pi/4, ..., 2 pi
jobs = [
    (k, part, hadamard_test(phi, part)) for k, phi in enumerate(phis) for part in ("real", "imag")
]
natives = [transpile(qc, target=tgt, optimization_level=2, seed_transpiler=7) for _, _, qc in jobs]
print(f"Native gates per test: {dict(natives[2].count_ops())}")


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
