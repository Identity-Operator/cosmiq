"""The noise-free exits against Qiskit (contracts 8.1a): A1 (states), A3 (the primitive contract),
A4 (counts, M2) and A11 (-ideal)."""

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

qiskit = pytest.importorskip("qiskit")
pytestmark = pytest.mark.qiskit

from qiskit import QuantumCircuit, transpile  # noqa: E402
from qiskit.circuit import ClassicalRegister, Parameter  # noqa: E402
from qiskit.circuit.random import random_circuit  # noqa: E402
from qiskit.primitives import StatevectorEstimator, StatevectorSampler  # noqa: E402
from qiskit.quantum_info import SparsePauliOp, Statevector  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq.digital import profile  # noqa: E402
from cosmiq.digital._simulate import evolve  # noqa: E402
from cosmiq.qiskit import EstimatorV2, SamplerV2, target  # noqa: E402
from cosmiq.qiskit._convert import prepare  # noqa: E402
from qiskit_tests._circuits import (  # noqa: E402
    PI,
    chain,
    clbit_ints,
    measured,
    noise_circuits,
    random_native,
    tvd,
)

REF = profile("cosmiq-ref-1")


def state(qc: Any, register: cq.Register) -> npt.NDArray[np.complex128]:
    compiled = prepare(qc, REF, register.positions, noise=False)
    (chunk,) = evolve(compiled, np.zeros((1, 0)), trajectories=1, seed=0, chunks=[(0, 1)])
    return np.asarray(chunk.psi[0].numpy())


def test_a1_ideal_states_for_every_size_from_1_to_16() -> None:
    worst, count = 1.0, 0
    for n in range(1, 17):
        rng = np.random.default_rng(1000 + n)
        register = chain(n)
        for _ in range(20):
            qc = random_native(n, 20, rng, register)
            ours = state(qc, register)
            theirs = Statevector(qc).data
            fidelity = abs(np.vdot(theirs, ours)) ** 2
            worst = min(worst, fidelity)
            count += 1
            assert fidelity >= 1 - 1e-10, (n, fidelity)
    assert count == 320
    print(f"A1: 320 circuits, worst fidelity {worst!r}")


def reference(qc: Any) -> dict[int, float]:
    """M2's reference: Qiskit's own probabilities, mapped through the circuit's measure map."""
    mapping = {}
    for instruction in qc.data:
        if instruction.operation.name == "measure":
            mapping[qc.find_bit(instruction.clbits[0]).index] = qc.find_bit(
                instruction.qubits[0]
            ).index
    probs = Statevector(qc.remove_final_measurements(inplace=False)).probabilities_dict()
    n = qc.num_qubits
    out: dict[int, float] = {}
    for bitstring, p in probs.items():
        key = 0
        for c, q in mapping.items():
            key |= int(bitstring[n - 1 - q]) << c
        out[key] = out.get(key, 0.0) + float(p)
    return out


def a4_circuits() -> list[tuple[str, Any]]:
    rng = np.random.default_rng(4040)
    reg = chain(5)
    out = []
    for i, order in enumerate(([4, 2, 0, 1, 3], [1, 0, 3, 2, 4], [3, 4, 1, 0, 2], [0, 1, 2, 3, 4])):
        out.append((f"permuted {i}", measured(random_native(5, 10, rng, reg), order)))
    for i in range(2):
        qc = random_native(5, 10, rng, reg)
        two = qc.copy()
        two.add_register(ClassicalRegister(2, "low"))
        two.add_register(ClassicalRegister(3, "high"))
        for c, q in enumerate([3, 0, 4, 1, 2]):
            two.measure(q, c)
        out.append((f"two registers {i}", two))
    partial = random_native(5, 10, rng, reg)
    partial.add_register(ClassicalRegister(4, "c"))
    partial.measure([4, 1, 2], [0, 1, 3])  # clbit 2 never written
    out.append(("partial", partial))
    for i in range(2):
        out.append((f"all {i}", measured(random_native(5, 12, rng, reg), [2, 3, 4, 0, 1])))
    out.append(("global pulses", noise_circuits()[5][1].copy()))
    tgt = target("cosmiq-ref-1", reg)
    for i, layout in enumerate(([4, 2, 0, 1, 3], [2, 4, 1, 3, 0])):
        qc = random_circuit(5, 6, max_operands=2, seed=4100 + i)
        qc.measure_all()
        out_t = transpile(
            qc, target=tgt, optimization_level=3, initial_layout=layout, seed_transpiler=i
        )
        assert out_t.layout.initial_index_layout() != list(range(5))
        out.append((f"level 3, layout {layout}", out_t))
    return out


def test_a4_counts_against_qiskit() -> None:
    circuits = a4_circuits()
    assert len(circuits) == 12
    sampler = SamplerV2(device="cosmiq-ref-1", register=chain(5), noise=False, seed=44)
    results = sampler.run([qc for _, qc in circuits], shots=200_000).result()
    worst = {}
    for (label, qc), result in zip(circuits, results, strict=True):
        worst[label] = tvd(clbit_ints(result.data, qc), reference(qc))
    print("A4 TVD:", {k: repr(v) for k, v in worst.items()})
    assert all(v <= 0.01 for v in worst.values()), worst


def test_a4_basis_states_give_their_bitstring_on_every_shot() -> None:
    rng = np.random.default_rng(4141)
    sampler = SamplerV2(device="cosmiq-ref-1", register=chain(5), noise=False, seed=45)
    circuits, expected = [], []
    for _ in range(20):
        ones = [q for q in range(5) if rng.random() < 0.5]
        order = [int(q) for q in rng.permutation(5)]
        qc = QuantumCircuit(5)
        for q in ones:
            qc.r(PI, 0.0, q)
        qc = measured(qc, order)
        circuits.append(qc)
        expected.append(sum(1 << c for c, q in enumerate(order) if q in ones))
    results = sampler.run(circuits, shots=500).result()
    for qc, result, want in zip(circuits, results, expected, strict=True):
        assert set(clbit_ints(result.data, qc).tolist()) == {want}


def a3_pubs() -> tuple[list[Any], list[Any]]:
    a, b = Parameter("a"), Parameter("b")
    qc = QuantumCircuit(3)
    qc.r(a, 0.3, 0)
    qc.rz(2 * b - 1, 1)
    qc.cz(0, 1)
    qc.r(PI / 2, a + b, 2)
    qc.cz(1, 2)
    fixed = random_native(3, 6, np.random.default_rng(303), chain(3))
    rng = np.random.default_rng(30)
    shapes = [(), (1,), (3,), (2, 3), (4, 1), (2, 1, 2), (5,), (1, 1)]
    samplers: list[Any] = []
    for i, shape in enumerate(shapes):
        values = rng.uniform(-3, 3, size=(*shape, 2))
        samplers.append((measured(qc, [2, 0, 1]), values, 10 + i))
    for i in range(7):
        samplers.append((measured(fixed), None, 20 + i))
    observables: list[Any] = [
        SparsePauliOp(["ZZI", "XIY"], [0.5, -0.25]),
        [SparsePauliOp("ZII"), SparsePauliOp("IXZ")],
        [[SparsePauliOp("YYY")], [SparsePauliOp(["III", "ZIZ"], [1.0, 2.0])]],
    ]
    # observables of shape (), (2,) and (2, 1), each with binding shapes it broadcasts with
    pairs = [(0, ()), (1, (1,)), (2, (3,)), (0, (2, 3)), (1, (4, 1)), (2, (2, 1, 2)), (0, (5,))]
    pairs.append((1, (1, 1)))
    estimators: list[Any] = []
    for k, shape in pairs:
        estimators.append((qc, observables[k], rng.uniform(-3, 3, size=(*shape, 2))))
    for i in range(7):
        estimators.append((fixed, observables[i % 3], None))
    return samplers, estimators


def test_a3_the_primitive_contract() -> None:
    samplers, estimators = a3_pubs()
    assert len(samplers) + len(estimators) == 30
    ours = SamplerV2(device="cosmiq-ref-1", register=chain(3), noise=False, seed=3)
    theirs = StatevectorSampler(seed=3)
    for pub, mine, ref in zip(
        samplers, ours.run(samplers).result(), theirs.run(samplers).result(), strict=True
    ):
        assert set(mine.data.keys()) == set(ref.data.keys()), pub
        for name in sorted(ref.data.keys()):
            got, want = getattr(mine.data, name), getattr(ref.data, name)
            assert got.shape == want.shape, pub
            assert (got.num_shots, got.num_bits) == (want.num_shots, want.num_bits), pub
        assert mine.data.shape == ref.data.shape
        assert mine.metadata["shots"] == ref.metadata["shots"]
    est = EstimatorV2(device="cosmiq-ref-1", register=chain(3), noise=False, seed=3)
    worst = 0.0
    for pub, mine, ref in zip(
        estimators,
        est.run(estimators).result(),
        StatevectorEstimator().run(estimators).result(),
        strict=True,
    ):
        assert mine.data.evs.shape == ref.data.evs.shape, pub
        assert mine.data.stds.shape == ref.data.stds.shape, pub
        assert np.all(mine.data.stds == 0.0)
        worst = max(worst, float(np.max(np.abs(mine.data.evs - ref.data.evs), initial=0.0)))
    print(f"A3: worst |evs - StatevectorEstimator| {worst!r}")
    assert worst <= 1e-10


def test_a11_ideal_noise_on_and_off_give_the_same_counts() -> None:
    for label, qc, register in noise_circuits()[:5]:
        counts = []
        for noise in (True, False):
            sampler = SamplerV2(
                device="cosmiq-ref-1-ideal", register=register, noise=noise, seed=11
            )
            result = sampler.run([qc], shots=3000).result()[0]
            counts.append(clbit_ints(result.data, qc))
        assert np.array_equal(counts[0], counts[1]), label
