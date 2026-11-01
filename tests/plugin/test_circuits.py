"""A circuits job on the box (Stage 4b; contracts §10): `cosmiq.remote.execute` rebuilds each
circuit from data and runs it with the local device's executor. The refusals a box makes on
its own (the local device's measurement rules, each block's device check without rounding,
its device and version), the Jacobian's columns, the reports and the result cap."""

import copy
import json
from typing import Any

import pytest

qml = pytest.importorskip("pennylane")
pytestmark = pytest.mark.pennylane

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
import torch  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq.devices import get  # noqa: E402
from cosmiq.formats import _canonical, _document, _ndarray  # noqa: E402
from cosmiq.pennylane import EmulatorDevice, RemoteDevice, RydbergEvolution  # noqa: E402
from cosmiq.remote import execute, local  # noqa: E402
from plugin.shared import NAMES, THETA, drive  # noqa: E402

F64 = torch.float64
R2 = cq.Register.chain(2, 7.0)


def block(theta: Any = THETA) -> Any:
    return RydbergEvolution(
        torch.tensor(theta, dtype=F64), register=R2, drive_fn=drive, names=NAMES, wires=[0, 1]
    )


def job_for(
    ops: list[Any],
    measurements: list[Any],
    *,
    wires: int = 2,
    trainable: list[int] | None = None,
    jacobian: bool = False,
    emulator: cq.Emulator | None = None,
    target: Any = "cosmiq-ref-1",
) -> dict[str, Any]:
    """A circuits job as the device writes it, for one tape (a deep copy, as plain JSON)."""
    dev = RemoteDevice(wires, session=local(emulator=emulator), target=target)
    built = dev._built(qml.tape.QuantumScript(ops, measurements), trainable)
    job = dev.session._circuits_job(
        [built.circuit],
        emulator=dev.emulator,
        spec=dev._sent_spec,
        jacobian=jacobian,
        frontend="pennylane/test",
    )
    return copy.deepcopy(json.loads(json.dumps(job)))


def error(answer: dict[str, Any]) -> tuple[str, str]:
    assert "error" in answer, answer
    return answer["error"]["code"], answer["error"]["message"]


def values(answer: dict[str, Any], circuit: int = 0) -> list[npt.NDArray[Any]]:
    found = answer["outputs"]["circuits"][circuit]["measurements"]
    return [_ndarray.decode(m) for m in found]


def jacobians(answer: dict[str, Any], circuit: int = 0) -> list[npt.NDArray[Any]]:
    found = answer["derivatives"]["circuits"][circuit]["measurements"]
    return [_ndarray.decode(m) for m in found]


# --- the result -------------------------------------------------------------------------------


def test_a_gates_only_result_has_no_reports() -> None:
    job = job_for([qml.RX(0.3, 0)], [qml.expval(qml.PauliZ(0)), qml.probs(wires=[1, 0])])
    answer = execute(job)
    assert answer["format"] == "cosmiq.result/1"
    assert answer["reports"] == []
    assert answer["box"]["capabilities_version"] is None
    assert answer["box"]["torch_device"] == "cpu"
    assert answer["derivatives"] is None
    assert answer["outputs"]["expectations"] == {}
    first, second = values(answer)
    assert first.shape == ()
    assert second.shape == (4,)
    assert float(first) == pytest.approx(np.cos(0.3), abs=1e-15)


def test_one_report_per_block_and_the_device_version() -> None:
    job = job_for([block(), qml.RX(0.2, 1), block((8.0, -3.0, 3.0))], [qml.expval(qml.PauliZ(0))])
    answer = execute(job)
    assert len(answer["reports"]) == 2
    assert answer["reports"][0]["device"].startswith("cosmiq-ref-1")
    assert answer["box"]["capabilities_version"] == get("cosmiq-ref-1").device.capabilities_version


def test_the_jacobians_columns() -> None:
    """Every parameter when `trainable` is null: the gate angles in op order, then each
    block's slots; P = 0 when none is trainable."""
    ops = [qml.RX(0.3, 0), block(), qml.Rot(0.1, 0.2, 0.3, 1)]
    measured = [qml.expval(qml.PauliZ(0)), qml.probs(wires=[1])]
    every = job_for(ops, measured, jacobian=True)
    every["payload"]["circuits"][0]["trainable"] = None
    answer = execute(every)
    slots = len(every["payload"]["circuits"][0]["ops"][1]["block"]["rows"][0])
    width = 4 + slots
    assert answer["derivatives"]["circuits"][0]["parameters"] == width
    first, second = jacobians(answer)
    assert first.shape == (width,)
    assert second.shape == (2, width)
    some = execute(job_for(ops, measured, jacobian=True, trainable=[1, 3]))
    columns = jacobians(some)[1]
    # [Rot's second angle, then the block's slots]; the full Jacobian has them at 2, then 4...
    np.testing.assert_allclose(columns[:, 0], second[:, 2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(columns[:, 1:], second[:, 4:], rtol=0, atol=1e-12)
    none = execute(job_for(ops, measured, jacobian=True, trainable=[]))
    assert none["derivatives"]["circuits"][0]["parameters"] == 0
    assert [j.shape for j in jacobians(none)] == [(0,), (2, 0)]
    np.testing.assert_array_equal(values(none)[1], values(answer)[1])


def test_an_emulator_without_gradients_and_a_jacobian() -> None:
    """The audit's M1: with gradient='none', a trainable gate before a block is refused, as
    the local device refuses it (it would come back 0, never right); after the last block, a
    gate's column is exact."""
    none = cq.Emulator(gradient="none")
    measured = [qml.expval(qml.PauliZ(0))]
    job = job_for([qml.RX(0.3, 0)], measured, jacobian=True, trainable=[0], emulator=none)
    answer = execute(job)
    assert float(jacobians(answer)[0][0]) == pytest.approx(-np.sin(0.3), abs=1e-14)
    before = job_for(
        [qml.RX(0.3, 0), block()], measured, jacobian=True, trainable=[0], emulator=none
    )
    code, message = error(execute(before))
    assert code == "invalid_job"
    assert "exact gradients through RydbergEvolution are not supported with an" in message
    after = [block(), qml.RX(0.3, 0)]
    answer = execute(job_for(after, measured, jacobian=True, trainable=[1], emulator=none))
    auto = execute(job_for(after, measured, jacobian=True, trainable=[1]))
    np.testing.assert_allclose(jacobians(answer)[0], jacobians(auto)[0], rtol=0, atol=1e-12)


def test_the_values_are_the_local_devices() -> None:
    ops = [qml.Hadamard(0), block(), qml.RY(0.4, 1)]
    measured = [qml.expval(qml.PauliX(0) @ qml.PauliZ(1)), qml.var(qml.Projector([1], 1))]
    answer = execute(job_for(ops, measured))
    tape = qml.tape.QuantumScript(ops, measured)
    mine = qml.execute([tape], EmulatorDevice(2), diff_method=None)[0]
    for x, y in zip(mine, values(answer), strict=True):
        assert np.array_equal(x, y)


def test_a_result_above_the_cap_is_refused() -> None:
    job = job_for([qml.Hadamard(0)], [qml.probs()], wires=20)
    code, message = error(execute(job))
    assert code == "too_large"
    assert "fewer circuits, measurements or trainable parameters" in message


# --- refusals ---------------------------------------------------------------------------------


def test_the_local_devices_measurement_rules_hold_on_the_box() -> None:
    job = job_for([qml.RX(0.3, 0)], [qml.expval(qml.PauliZ(0) + qml.PauliX(1))])
    job["payload"]["circuits"][0]["measurements"][0]["kind"] = "var"
    code, message = error(execute(job))
    assert code == "invalid_job"
    assert "var of a sum of observables is not supported on cosmiq.remote" in message
    probs = job_for([qml.RX(0.3, 0)], [qml.probs(op=qml.PauliZ(0) @ qml.PauliZ(1))])
    tree = probs["payload"]["circuits"][0]["measurements"][0]["observable"]
    probs["payload"]["circuits"][0]["measurements"][0]["observable"] = {"sum": [tree, tree]}
    assert "probs of a sum" in error(execute(probs))[1]


def test_each_block_is_checked_as_it_came() -> None:
    ops = [block(), qml.RX(0.2, 1)]
    measured = [qml.expval(qml.PauliZ(0))]
    loud = job_for(ops, measured)
    loud["payload"]["circuits"][0]["ops"][0]["block"]["rows"][0][0] = 100.0  # Ω, rad/µs
    answer = execute(loud)
    assert error(answer)[0] == "constraint"
    assert answer["error"]["details"]["rules"]
    version = job_for(ops, measured)
    document = version["payload"]["circuits"][0]["ops"][0]["block"]
    document["skeleton"]["device"]["capabilities_version"] = "1.0.0"
    document["digest"] = _canonical.sha256(document["skeleton"])
    code, message = error(execute(version))
    assert code == "unsupported_capabilities"
    assert "cosmiq-ref-1@1.0.0" in message
    digest = job_for(ops, measured)
    digest["payload"]["circuits"][0]["ops"][0]["block"]["digest"] = "sha256:" + "0" * 64
    code, message = error(execute(digest))
    assert code == "invalid_job"
    assert "digest" in message


def test_a_block_without_a_device_needs_a_spec() -> None:
    schedule = cq.Schedule.from_drive(
        R2, drive({k: torch.tensor(v, dtype=F64) for k, v in zip(NAMES, THETA, strict=True)})
    )
    data = schedule.to_data()
    unlabelled = job_for([block()], [qml.expval(qml.PauliZ(0))])
    unlabelled["payload"]["circuits"][0]["ops"][0]["block"] = json.loads(
        json.dumps(_document.document(data))
    )
    code, message = error(execute(unlabelled))
    assert code == "invalid_job"
    assert "has no device" in message
    unlabelled["spec"] = get("cosmiq-ref-1").model_dump(mode="json")
    answer = execute(unlabelled)  # with the spec, it runs unchecked, as locally (spec=)
    assert "error" not in answer, answer


def test_a_custom_spec_runs_its_blocks() -> None:
    spec = get("cosmiq-ref-1-ideal")
    job = job_for([qml.Hadamard(0), block()], [qml.expval(qml.PauliZ(0))], target=spec)
    assert job["spec"]["device"]["id"] == "cosmiq-ref-1-ideal"
    tape = qml.tape.QuantumScript([qml.Hadamard(0), block()], [qml.expval(qml.PauliZ(0))])
    mine = qml.execute([tape], EmulatorDevice(2, target=spec), diff_method=None)[0]
    assert float(values(execute(job))[0]) == float(mine)
