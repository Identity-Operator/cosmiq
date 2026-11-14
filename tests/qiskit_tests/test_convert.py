"""A Qiskit circuit into the digital IR, and exit A8 (refusals): every code of the contract's
table raised by its case, through the public primitives."""

import math
from typing import Any

import pytest

qiskit = pytest.importorskip("qiskit")
pytestmark = pytest.mark.qiskit

from qiskit.circuit import ClassicalRegister, Parameter, ParameterVector, QuantumCircuit  # noqa: E402
from qiskit.circuit.library import CZGate  # noqa: E402
from qiskit.primitives import StatevectorSampler  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq._errors import CapabilityRefusal  # noqa: E402
from cosmiq.digital._ir import Angle  # noqa: E402
from cosmiq.qiskit import EstimatorV2, SamplerV2  # noqa: E402
from cosmiq.qiskit._convert import convert  # noqa: E402

REG = cq.Register.chain(3, 5.0)


def refused(pub: Any, register: cq.Register = REG) -> str:
    """The single code a sampler run refuses `pub` (a circuit, or a pub) with."""
    sampler = SamplerV2(device="cosmiq-ref-1", register=register, noise=False, seed=1)
    with pytest.raises(CapabilityRefusal) as caught:
        sampler.run([pub])
    (code,) = caught.value.codes
    return code


def test_native_circuits_become_programs() -> None:
    a, b = Parameter("a"), Parameter("b")
    qc = QuantumCircuit(3, 2)
    qc.r(2 * a - 0.5, b, 0)
    qc.rz(0.25, 1)
    qc.barrier([0, 1])
    qc.cz(1, 2)
    qc.measure(2, 0)
    qc.measure(0, 1)
    program = convert(qc)
    assert program.num_qubits == 3
    assert program.parameters == ("a", "b")
    assert [(op.name, op.qubits) for op in program.ops] == [
        ("r", (0,)),
        ("rz", (1,)),
        ("barrier", (0, 1)),
        ("cz", (1, 2)),
    ]
    theta, phi = program.ops[0].angles
    assert (theta.coeffs, theta.const) == ((2.0, 0.0), -0.5)
    assert phi == Angle((0.0, 1.0), 0.0)
    assert program.ops[1].angles == (Angle((0.0, 0.0), 0.25),)
    assert program.measures == {0: 2, 1: 0}
    assert program.registers == (("c", (0, 1)),)


def test_affine_angles_through_a_parameter_vector() -> None:
    v = ParameterVector("v", 3)
    qc = QuantumCircuit(1)
    qc.rz(-(v[2] - 3 * v[0]) / 2 + 1, 0)
    qc.r(v[1] + 0.5, math.pi, 0)
    first, second = convert(qc).ops
    (lam,) = first.angles
    assert lam.coeffs == pytest.approx((1.5, 0.0, -0.5))
    assert lam.const == pytest.approx(1.0)
    assert second.angles == (Angle((0.0, 1.0, 0.0), 0.5), Angle((0.0, 0.0, 0.0), math.pi))


@pytest.mark.parametrize(
    "angle",
    [
        lambda t: t * t,
        lambda t: t.sin(),
        lambda t: 1 / t,
        lambda t: 1j * t,
        lambda t: t.exp() - t.exp() + t * Parameter("u"),
    ],
)
def test_a_non_affine_angle_is_refused(angle: object) -> None:
    t = Parameter("t")
    qc = QuantumCircuit(1)
    qc.rz(angle(t), 0)  # type: ignore[operator]
    with pytest.raises(CapabilityRefusal, match="DIGITAL_PARAM_EXPR"):
        convert(qc)


def test_a_clbit_written_twice_keeps_its_last_write_as_statevector_sampler() -> None:
    qc = QuantumCircuit(3, 2)
    qc.r(math.pi, 0.0, 0)  # qubit 0 is 1, qubits 1 and 2 are 0
    qc.measure(0, 0)
    qc.measure(1, 0)  # clbit 0's last write: qubit 1, so 0 (the first write would give 1)
    qc.measure(2, 1)
    assert convert(qc).measures == {0: 1, 1: 2}
    ours = SamplerV2(device="cosmiq-ref-1", register=REG, noise=False, seed=2)
    theirs = StatevectorSampler(seed=2)
    a = ours.run([qc], shots=64).result()[0].data.c.get_counts()
    b = theirs.run([qc], shots=64).result()[0].data.c.get_counts()
    assert a == b == {"00": 64}


def _gate_after_overwrite(qc: QuantumCircuit) -> None:
    """The audit's M1 circuit: clbit 0's overwrite must not make qubit 0 unread."""
    qc.r(math.pi / 2, math.pi / 2, 0)
    qc.measure(0, 0)
    qc.measure(1, 0)
    qc.r(-math.pi / 2, math.pi / 2, 0)
    qc.measure(0, 1)


def _measure_after_overwrite(qc: QuantumCircuit) -> None:
    qc.r(math.pi / 2, math.pi / 2, 0)
    qc.measure(0, 0)
    qc.measure(1, 0)
    qc.measure(0, 1)


def _flow(qc: QuantumCircuit) -> None:
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.r(1.0, 0.0, 1)


@pytest.mark.parametrize(
    ("build", "words"),
    [
        (lambda qc: (qc.measure(0, 0), qc.r(1.0, 0.0, 0)), "a gate after qubit 0's readout"),
        (lambda qc: (qc.measure(0, 0), qc.measure(0, 1)), "a second measurement"),
        (lambda qc: qc.reset(0), "a reset"),
        (_flow, "control flow"),
        (_gate_after_overwrite, "a gate after qubit 0's readout"),
        (_measure_after_overwrite, "a second measurement after qubit 0's readout"),
    ],
)
def test_mid_circuit_measurement_reset_and_control_flow_are_refused(
    build: object, words: str
) -> None:
    qc = QuantumCircuit(3, 2)
    build(qc)  # type: ignore[operator]
    with pytest.raises(CapabilityRefusal, match=words) as caught:
        convert(qc)
    assert caught.value.codes == ("DIGITAL_MIDCIRCUIT",)


def test_a_measured_qubit_may_still_take_a_barrier_and_others_gates() -> None:
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    qc.barrier()
    qc.r(1.0, 0.0, 1)
    qc.measure(1, 1)
    assert convert(qc).measures == {0: 0, 1: 1}


@pytest.mark.parametrize(
    "build",
    [
        lambda qc: qc.h(0),
        lambda qc: qc.cx(0, 1),
        lambda qc: qc.delay(10, 0),
        lambda qc: qc.append(CZGate(ctrl_state=0), [0, 1]),
        lambda qc: qc.rx(0.3, 0),
    ],
)
def test_non_native_instructions_are_refused(build: object) -> None:
    qc = QuantumCircuit(2)
    build(qc)  # type: ignore[operator]
    with pytest.raises(CapabilityRefusal, match="isn't a native instruction") as caught:
        convert(qc)
    assert caught.value.codes == ("DIGITAL_GATE",)


def test_a8_every_code_is_raised_by_its_case() -> None:
    raised = set()
    with pytest.raises(CapabilityRefusal) as caught:
        SamplerV2(device="cosmiq-ref-1", register=cq.Register.chain(17, 5.0), noise=False)
    raised |= set(caught.value.codes)
    mid = QuantumCircuit(3, 1)
    mid.measure(0, 0)
    mid.reset(0)
    raised.add(refused(mid))
    gate = QuantumCircuit(3)
    gate.h(0)
    raised.add(refused(gate))
    far = QuantumCircuit(3)
    far.cz(0, 2)  # 10 µm apart
    raised.add(refused(far))
    expr = QuantumCircuit(3)
    expr.rz(Parameter("t") ** 2, 0)
    raised.add(refused((expr, [0.5])))
    with pytest.raises(CapabilityRefusal) as caught:
        EstimatorV2(device="cosmiq-ref-1-future", register=REG)
    raised |= set(caught.value.codes)
    assert raised == {
        "DIGITAL_SIZE",
        "DIGITAL_MIDCIRCUIT",
        "DIGITAL_GATE",
        "DIGITAL_RANGE",
        "DIGITAL_PARAM_EXPR",
        "DIGITAL_DEVICE",
    }


def test_the_circuit_qubits_are_the_register_atoms() -> None:
    qc = QuantumCircuit(2, 2)
    qc.r(math.pi, 0.0, 1)
    qc.measure([0, 1], [0, 1])
    out = SamplerV2(device="cosmiq-ref-1", register=REG, noise=False, seed=3).run([qc], shots=8)
    assert out.result()[0].data.c.get_counts() == {"10": 8}
    with pytest.raises(CapabilityRefusal, match="DIGITAL_RANGE") as caught:
        SamplerV2(device="cosmiq-ref-1", register=REG, noise=False).run([QuantumCircuit(4)])
    assert "the circuit has 4 qubits, but the register has 3 atoms" in str(caught.value)
    two = QuantumCircuit(2, 2)
    two.add_register(ClassicalRegister(1, "d"))
    assert [name for name, _ in convert(two).registers] == ["c", "d"]
