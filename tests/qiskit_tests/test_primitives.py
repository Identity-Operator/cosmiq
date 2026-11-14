"""`SamplerV2` and `EstimatorV2`'s arguments, metadata and edges (the exits are in test_ideal.py
and test_noise.py)."""

import math
from typing import Any

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
pytestmark = pytest.mark.qiskit

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import ClassicalRegister, Parameter  # noqa: E402
from qiskit.primitives import StatevectorSampler  # noqa: E402
from qiskit.quantum_info import SparsePauliOp  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq._errors import CapabilityRefusal  # noqa: E402
from cosmiq.digital import profile  # noqa: E402
from cosmiq.digital._simulate import state_bytes  # noqa: E402
from cosmiq.qiskit import EstimatorV2, SamplerV2  # noqa: E402
from cosmiq.qiskit._convert import prepare  # noqa: E402
from cosmiq.qiskit._estimator import _terms  # noqa: E402
from qiskit_tests._circuits import chain, measured  # noqa: E402

REG = chain(2)


def bell() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.rz(math.pi, 0)
    qc.r(math.pi / 2, math.pi / 2, 0)  # H on 0
    qc.rz(math.pi, 1)
    qc.r(math.pi / 2, math.pi / 2, 1)
    qc.cz(0, 1)
    qc.rz(math.pi, 1)
    qc.r(math.pi / 2, math.pi / 2, 1)
    return qc


@pytest.mark.parametrize(
    ("kwargs", "error", "words"),
    [
        ({"register": [[0.0, 0.0]]}, TypeError, "cosmiq Register"),
        ({"noise": 1}, TypeError, "noise must be True or False"),
        ({"seed": -1}, ValueError, "seed must be an int >= 0"),
        ({"seed": True}, ValueError, "seed must be"),
        ({"max_memory": 0}, ValueError, "max_memory must be"),
        ({"trajectories": 0}, ValueError, "trajectories must be an int >= 1"),
        ({"default_shots": 0}, ValueError, "default_shots must be"),
    ],
)
def test_sampler_arguments(kwargs: dict[str, Any], error: type[Exception], words: str) -> None:
    with pytest.raises(error, match=words):
        SamplerV2(**{"device": "cosmiq-ref-1", "register": REG, **kwargs})


def test_estimator_arguments() -> None:
    with pytest.raises(ValueError, match="trajectories must be an int >= 2"):
        EstimatorV2(device="cosmiq-ref-1", register=REG, trajectories=1)
    with pytest.raises(CapabilityRefusal, match="DIGITAL_SIZE"):
        EstimatorV2(device="cosmiq-ref-1", register=chain(17))


def test_sampler_metadata_and_default_shots() -> None:
    sampler = SamplerV2(device="cosmiq-ref-1", register=REG)
    result = sampler.run([measured(bell())]).result()
    assert result.metadata == {"version": 2}
    meta = result[0].metadata
    assert meta["shots"] == 1024
    assert meta["trajectories"] == 1024  # noise on, None: one per shot
    assert meta["device"] == "cosmiq-ref-1"
    assert meta["profile_version"] == "1.0.0"
    assert meta["noise"] is True
    assert meta["chunks"] == 1
    assert isinstance(meta["seed"], int)  # seed=None: a fresh one, recorded
    counts = result[0].data.c.get_counts()
    assert counts.get("00", 0) + counts.get("11", 0) > 900  # a Bell pair, with a little noise
    capped = SamplerV2(device="cosmiq-ref-1", register=REG, trajectories=10, seed=1)
    assert capped.run([measured(bell())], shots=5).result()[0].metadata["trajectories"] == 5
    capped = SamplerV2(device="cosmiq-ref-1", register=REG, trajectories=3, seed=1)
    assert capped.run([measured(bell())], shots=5).result()[0].metadata["trajectories"] == 3


def test_counts_strings_decode_as_statevector_samplers_on_asymmetric_outcomes() -> None:
    """m1: X on qubit 0 of a 3-bit register reads "001"; two registers keep their own order."""
    one = QuantumCircuit(3, 3)
    one.r(math.pi, 0.0, 0)
    one.measure([0, 1, 2], [0, 1, 2])
    two = QuantumCircuit(3)
    two.add_register(ClassicalRegister(2, "low"))
    two.add_register(ClassicalRegister(1, "high"))
    two.r(math.pi, 0.0, 0)
    two.r(math.pi, 0.0, 2)
    two.measure(0, 0)  # low[0] = 1
    two.measure(1, 1)  # low[1] = 0
    two.measure(2, 2)  # high[0] = 1
    ours = SamplerV2(device="cosmiq-ref-1", register=chain(3), noise=False, seed=5)
    theirs = StatevectorSampler(seed=5)
    mine, ref = ours.run([one, two], shots=32).result(), theirs.run([one, two], shots=32).result()
    assert mine[0].data.c.get_counts() == ref[0].data.c.get_counts() == {"001": 32}
    assert mine[1].data.low.get_counts() == ref[1].data.low.get_counts() == {"01": 32}
    assert mine[1].data.high.get_counts() == ref[1].data.high.get_counts() == {"1": 32}


def test_sampler_parameter_shapes() -> None:
    a = Parameter("a")
    qc = QuantumCircuit(1, 1)
    qc.r(a, 0.0, 0)
    qc.measure(0, 0)
    values = np.array([[[0.0], [math.pi]], [[math.pi], [0.0]], [[0.0], [0.0]]])  # (3, 2, 1)
    sampler = SamplerV2(device="cosmiq-ref-1-ideal", register=chain(1), noise=False, seed=4)
    data = sampler.run([(qc, values, 16)]).result()[0].data
    assert data.c.shape == (3, 2)
    assert data.c.get_counts((0, 1)) == {"1": 16}
    assert data.c.get_counts((2, 0)) == {"0": 16}


def test_estimator_noise_free_and_noisy() -> None:
    obs = SparsePauliOp(["XX", "ZZ", "XI"], [1.0, 1.0, 1.0])
    exact = EstimatorV2(device="cosmiq-ref-1", register=REG, seed=1)
    result = exact.run([(bell(), obs)], precision=0.1).result()[0]
    assert float(result.data.evs) == pytest.approx(2.0, abs=1e-12)  # XX + ZZ + XI
    assert float(result.data.stds) == 0.0
    assert result.metadata["target_precision"] == 0.1  # recorded, not applied
    assert result.metadata["trajectories"] == 1
    single = exact.run([(bell(), [SparsePauliOp("XX"), SparsePauliOp("ZZ"), SparsePauliOp("XI")])])
    assert single.result()[0].data.evs == pytest.approx([1.0, 1.0, 0.0], abs=1e-12)
    noisy = EstimatorV2(device="cosmiq-ref-1", register=REG, noise=True, seed=2, trajectories=2000)
    out = noisy.run([(bell(), SparsePauliOp("ZZ"))]).result()[0]
    assert 0.0 < float(out.data.stds) < 0.05
    assert 0.8 < float(out.data.evs) < 1.0
    assert out.metadata["trajectories"] == 2000


def test_estimator_computes_only_the_pairs_it_needs() -> None:
    a = Parameter("a")
    qc = QuantumCircuit(1)
    qc.r(a, 0.0, 0)
    width = prepare(qc, profile("cosmiq-ref-1"), chain(1).positions, noise=False).width
    tiny = EstimatorV2(
        device="cosmiq-ref-1", register=chain(1), seed=1, max_memory=state_bytes(1, width)
    )
    pub = (qc, [SparsePauliOp("Z"), SparsePauliOp("Y")], [[0.0], [math.pi / 2]])
    result = tiny.run([pub]).result()[0]
    assert result.metadata["chunks"] == 2
    assert result.data.evs == pytest.approx([1.0, -1.0], abs=1e-12)  # Z at 0; Y after RX(π/2)
    assert result.data.evs.shape == (2,)


def test_estimator_takes_pauli_terms_only() -> None:
    assert _terms({"XZ": 0.5, "II": -1.0}) == [("XZ", 0.5), ("II", -1.0)]
    with pytest.raises(ValueError, match="isn't a Pauli string"):
        _terms({"0+": 1.0})


def test_the_register_is_checked() -> None:
    far = cq.Register.chain(2, 9.0)
    with pytest.raises(CapabilityRefusal, match="DIGITAL_RANGE"):
        EstimatorV2(device="cosmiq-ref-1", register=far).run([(bell(), SparsePauliOp("ZZ"))])
