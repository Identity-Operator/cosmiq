"""Deutsch-Jozsa on cosmiq's noisy neutral-atom emulator: a constant and a balanced oracle."""

from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

n = 3  # input qubits 0-2; qubit 3 is the answer qubit


def deutsch_jozsa(oracle) -> QuantumCircuit:
    qc = QuantumCircuit(n + 1, n)
    qc.x(n)
    qc.h(range(n + 1))
    oracle(qc)  # one query
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc


def constant_1(qc):
    qc.x(n)  # f(x) = 1 for every x


def balanced_110(qc):
    qc.cx(1, n)  # f(x) = x1 XOR x2
    qc.cx(2, n)


# The answer atom sits in the middle of a triangle of input atoms (micrometres),
# 4.6 um from each, close enough for a CZ with every input qubit.
register = cq.Register.from_coordinates([[0.0, 0.0], [8.0, 0.0], [4.0, 6.93], [4.0, 2.31]])
dev_target = target("cosmiq-ref-1", register)
circuits = [deutsch_jozsa(constant_1), deutsch_jozsa(balanced_110)]
native = transpile(circuits, target=dev_target, optimization_level=2, seed_transpiler=7)

sampler = SamplerV2(device="cosmiq-ref-1", register=register, noise=True, seed=7)
results = sampler.run(native, shots=1024).result()

for name, result in zip(["constant f = 1", "balanced f = x1 XOR x2"], results, strict=True):
    counts = result.data.c.get_counts()
    p_zero = counts.get("000", 0) / 1024
    verdict = "constant" if p_zero > 0.5 else "balanced"  # ideal: exactly 1 or 0
    top = max(counts, key=counts.get)
    print(f"{name}: P(000) = {p_zero:.3f}, most frequent {top} -> f is {verdict}")
