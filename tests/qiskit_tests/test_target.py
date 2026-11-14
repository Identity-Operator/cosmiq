"""`cosmiq.qiskit.target`, and exit A2 (transpiling): 60 seeded standard-gate circuits on chain,
square and triangular registers at levels 0-3. A2 mostly tests Qiskit's transpiler; its legality
half (only Target-legal ops remain, and cosmiq's own check takes the result) tests ours (m3)."""

import math
from typing import Any

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
pytestmark = pytest.mark.qiskit

from qiskit import QuantumCircuit, transpile  # noqa: E402
from qiskit.circuit.random import random_circuit  # noqa: E402
from qiskit.quantum_info import Operator  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq._errors import CapabilityRefusal  # noqa: E402
from cosmiq.digital import profile  # noqa: E402
from cosmiq.qiskit import target  # noqa: E402
from cosmiq.qiskit._convert import prepare  # noqa: E402

REF = profile("cosmiq-ref-1")


def test_the_target_holds_the_native_gates() -> None:
    register = cq.Register.square(2, 5.0)  # sides 5 µm, diagonals 7.07 µm: out of range
    tgt = target("cosmiq-ref-1", register)
    assert set(tgt.operation_names) == {"r", "rz", "cz", "measure"}
    assert tgt.num_qubits == 4
    assert {q for (q,) in tgt.qargs_for_operation_name("r")} == {0, 1, 2, 3}
    assert {q for (q,) in tgt.qargs_for_operation_name("measure")} == {0, 1, 2, 3}
    d = register.distances()
    expected = {(a, b) for a in range(4) for b in range(4) if a != b and d[a, b] <= 6.0}
    assert set(tgt.qargs_for_operation_name("cz")) == expected
    assert len(expected) == 8
    assert "digital profile 1.0.0" in tgt.description


def test_a_register_with_no_pair_in_range_has_no_cz() -> None:
    tgt = target("cosmiq-ref-1-ideal", cq.Register.chain(2, 10.0))
    assert "cz" not in tgt.operation_names


def test_the_target_refuses_what_it_cant_run() -> None:
    with pytest.raises(CapabilityRefusal, match="DIGITAL_SIZE"):
        target("cosmiq-ref-1", cq.Register.chain(17, 5.0))
    with pytest.raises(CapabilityRefusal, match="DIGITAL_DEVICE"):
        target("cosmiq-ref-1-future", cq.Register.chain(2, 5.0))
    with pytest.raises(TypeError, match="cosmiq Register"):
        target("cosmiq-ref-1", [[0.0, 0.0]])  # type: ignore[arg-type]


def registers(k: int) -> dict[str, cq.Register]:
    """A chain, a square and a triangular register with at least k atoms, 5 µm apart."""
    side = math.isqrt(k - 1) + 1
    return {
        "chain": cq.Register.chain(k, 5.0),
        "square": cq.Register.square(side, 5.0),
        "triangular": cq.Register.triangular(2, (k + 1) // 2, 5.0),
    }


def standard(index: int) -> Any:
    """Circuit `index` of A2's 60: 2 to 8 qubits, depth 4 to 7, standard gates, seeded."""
    k = 2 + index % 7
    return random_circuit(k, 4 + index % 4, max_operands=2, seed=8100 + index)


def legal(tgt: Any, qc: Any) -> list[str]:
    """The instructions of qc that the target doesn't support."""
    bad = []
    for instruction in qc.data:
        qargs = tuple(qc.find_bit(q).index for q in instruction.qubits)
        if not tgt.instruction_supported(instruction.operation.name, qargs):
            bad.append(f"{instruction.operation.name}{qargs}")
    return bad


def test_a2_transpiling_to_the_target() -> None:
    passed, failures = 0, []
    for index in range(60):
        qc = standard(index)
        k = qc.num_qubits
        for shape, register in registers(k).items():
            tgt = target("cosmiq-ref-1", register)
            padded = QuantumCircuit(len(register)).compose(qc, qubits=range(k))
            reference = Operator(padded)
            for level in range(4):
                label = f"circuit {index} ({k} qubits) on {shape}, level {level}"
                out = transpile(qc, target=tgt, optimization_level=level, seed_transpiler=index)
                bad = legal(tgt, out)
                prepare(out, REF, register.positions, noise=False)  # cosmiq takes it
                same = Operator.from_circuit(out).equiv(reference)
                if bad or not same:
                    failures.append(f"{label}: illegal {bad}, equivalent {same}")
                else:
                    passed += 1
    assert failures == []
    assert passed == 720


def test_a2_circuits_span_two_to_eight_qubits() -> None:
    sizes = {standard(i).num_qubits for i in range(60)}
    assert sizes == set(range(2, 9))
    assert all(len(r) >= 8 for r in registers(8).values())
    assert np.all(registers(5)["square"].distances()[np.triu_indices(9, 1)] >= 5.0 - 1e-9)
