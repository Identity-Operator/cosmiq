"""The `circuits` payload of `cosmiq.job/1` (Stage 4b; contracts §10), without PennyLane: the
models' refusals, the observable tree's limits, the result's circuit fields, the job a session
writes, and how `execute` hands a circuits job on (refused on a box without PennyLane).

Running circuits needs PennyLane: tests/plugin/test_circuits.py and test_remote.py."""

import copy
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import FormatError
from cosmiq.emulator import Emulator
from cosmiq.formats import _jobs, _ndarray, dumps, loads, schema
from cosmiq.remote import execute, local
from cosmiq.remote._execute import CIRCUITS

from ._helpers import job as schedule_job
from ._problems import make

N = 2


def block_document() -> dict[str, Any]:
    """A one-row cosmiq.schedule/1 on 2 atoms."""
    with torch.no_grad():
        document: dict[str, Any] = schedule_job(schedule=make(N)())["payload"]["schedule"]
    assert len(document["rows"]) == 1
    return document


BLOCK = block_document()


def circuit(**changes: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "wires": N,
        "ops": [
            {"gate": "RX", "wires": [0], "params": [0.3]},
            {"gate": "Rot", "wires": [1], "params": [0.1, 0.2, 0.3]},
            {"gate": "GlobalPhase", "wires": [], "params": [0.5]},
            {"gate": "Identity", "wires": [0, 1], "params": []},
            {"block": copy.deepcopy(BLOCK), "wires": [0, 1], "dt": None},
        ],
        "measurements": [
            {
                "kind": "expval",
                "observable": {
                    "sum": [
                        {
                            "prod": [
                                {"name": "PauliZ", "wires": [0]},
                                {"name": "PauliX", "wires": [1]},
                            ]
                        },
                        {
                            "sprod": {
                                "scalar": -0.5,
                                "base": {"name": "Projector", "wires": [1], "basis_state": [1]},
                            }
                        },
                    ]
                },
            },
            {"kind": "var", "observable": {"name": "Identity", "wires": [0]}},
            {"kind": "probs", "wires": [1, 0]},
            {"kind": "probs", "observable": {"name": "PauliY", "wires": [0]}},
        ],
        "trainable": [0, 4, 5],
    }
    out.update(changes)
    return out


def circuits_job(*circuits: dict[str, Any], **changes: Any) -> dict[str, Any]:
    job = local()._circuits_job(
        list(circuits) or [circuit()],
        emulator=Emulator(precision="double"),
        spec=None,
        jacobian=True,
        frontend="pennylane/0.45.1",
    )
    job.update(changes)
    return job


def refused(job: dict[str, Any], text: str, kind: type[Exception] = FormatError) -> None:
    with pytest.raises(kind, match=text):
        _jobs.job(job)


def with_op(op: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return circuits_job(circuit(ops=[op], trainable=None, **changes))


def with_measurement(measurement: dict[str, Any]) -> dict[str, Any]:
    return circuits_job(circuit(measurements=[measurement]))


def expval(observable: Any) -> dict[str, Any]:
    return {"kind": "expval", "observable": observable}


# --- the job ----------------------------------------------------------------------------------


def test_a_session_writes_a_valid_circuits_job() -> None:
    job = circuits_job()
    assert job["payload"] == {"circuits": [circuit()]}
    assert job["client"]["frontend"] == "pennylane/0.45.1"
    assert job["gradient"] == {"kind": "jacobian"}
    assert job["session_id"] is None
    assert (job["groups"], job["observables"], job["shots"]) == ([], [], None)
    assert job["emulator"]["precision"] == "double"
    checked = _jobs.job(job)
    model = (checked.payload.circuits or [])[0]
    assert model.parameter_count() == 6
    assert isinstance(model.ops[4], _jobs.BlockModel)
    # Written back, the tagged unions pick their members from the models themselves.
    assert checked.model_dump(mode="json", exclude_none=True)["payload"]["circuits"][0]["ops"][4][
        "wires"
    ] == [0, 1]
    assert loads(dumps(job)) == job
    plain = local()._circuits_job(
        [circuit(trainable=None)],
        emulator=Emulator(),
        spec=None,
        jacobian=False,
        frontend="pennylane/0.45.1",
    )
    assert plain["gradient"] is None
    _jobs.job(plain)


def test_the_schema_has_the_circuits() -> None:
    payload = schema("job")["$defs"]["PayloadModel"]
    assert set(payload["properties"]) == {"schedule", "circuits", "digital"}  # 8.1b: digital
    assert "CircuitModel" in schema("job")["$defs"]
    assert "CircuitValues" in schema("result")["$defs"]


def test_gates_are_checked() -> None:
    cases = [
        ({"gate": "RX", "wires": [0], "params": [0.1, 0.2]}, "RX takes 1 parameter"),
        ({"gate": "Hadamard", "wires": [0, 1], "params": []}, "Hadamard acts on one wire"),
        ({"gate": "Identity", "wires": [1, 1], "params": []}, "Identity names a wire twice"),
        ({"gate": "RX", "wires": [N], "params": [0.1]}, "ops\\[0\\]: a wire is outside"),
        ({"gate": "RX", "wires": [0], "params": [float("nan")]}, "finite number"),
    ]
    for op, text in cases:
        refused(with_op(op), text)
    refused(with_op({"gate": "CNOT", "wires": [0, 1], "params": []}), "Input should be 'RX'")
    refused(
        with_op({"measure": 0, "wires": [0], "gate": "RX", "params": [0.1]}),
        "isn't a field this cosmiq",
        _jobs.UnsupportedFieldError,
    )


def test_blocks_are_checked() -> None:
    two_rows = copy.deepcopy(BLOCK)
    two_rows["rows"] = two_rows["rows"] * 2
    refused(with_op({"block": two_rows, "wires": [0, 1]}), "exactly 1 row, not 2")
    refused(with_op({"block": BLOCK, "wires": [1, 0]}), "a block acts on every wire, in order")
    three = circuits_job(
        circuit(wires=3, ops=[{"block": BLOCK, "wires": [0, 1, 2]}], trainable=None)
    )
    refused(three, "the block's register has 2 atoms for 3 wires")
    refused(with_op({"block": BLOCK, "wires": [0, 1], "dt": 0}), "greater than 0")


def test_observables_are_checked() -> None:
    cases = [
        (expval({"name": "PauliZ", "wires": [0, 1]}), "PauliZ acts on one wire"),
        (expval({"name": "Identity", "wires": [0, 0]}), "Identity names a wire twice"),
        (
            expval({"name": "Projector", "wires": [0, 1], "basis_state": [1]}),
            "one bit per wire",
        ),
        (
            expval({"name": "Projector", "wires": [0, 0], "basis_state": [1, 0]}),
            "Projector names a wire twice",
        ),
        (
            expval({"name": "Projector", "wires": [0], "basis_state": [True]}),
            "valid integer",
        ),
        ({"kind": "probs"}, "probs takes wires or an observable"),
        (
            {"kind": "probs", "wires": [0], "observable": {"name": "PauliZ", "wires": [0]}},
            "probs takes wires or an observable",
        ),
        ({"kind": "probs", "wires": [0, 0]}, "probs names a wire twice"),
        ({"kind": "probs", "wires": [N]}, "measurements\\[0\\]: a wire is outside"),
        (
            expval({"sprod": {"scalar": 2.0, "base": {"sum": [{"name": "PauliX", "wires": [N]}]}}}),
            "measurements\\[0\\]: a wire is outside",
        ),
        (expval({}), "Unable to extract tag"),
        (expval("PauliZ"), "Unable to extract tag"),
        (expval({"prod": []}), "at least 1 item"),
    ]
    for measurement, text in cases:
        refused(with_measurement(measurement), text)
    for unknown in (
        {"name": "Hermitian", "wires": [0]},
        {"tensor": [{"name": "PauliZ", "wires": [0]}]},
    ):
        refused(
            with_measurement(expval(unknown)), "a kind this cosmiq", _jobs.UnsupportedFieldError
        )
    refused(with_measurement({"kind": "state"}), "a kind this cosmiq", _jobs.UnsupportedFieldError)


def deep(depth: int) -> dict[str, Any]:
    tree: dict[str, Any] = {"name": "PauliZ", "wires": [0]}
    for k in range(depth - 1):
        tree = {"prod": [tree]} if k % 2 else {"sprod": {"scalar": 1.0, "base": tree}}
    return tree


def test_an_observable_tree_is_bounded_before_it_is_parsed() -> None:
    _jobs.job(with_measurement(expval(deep(_jobs.MAX_OBSERVABLE_DEPTH))))
    refused(
        with_measurement(expval(deep(_jobs.MAX_OBSERVABLE_DEPTH + 1))), "at most 16 levels deep"
    )
    wide = {"sum": [{"name": "PauliZ", "wires": [0]}] * (_jobs.MAX_OBSERVABLE_NODES - 1)}
    _jobs.job(with_measurement(expval(wide)))
    wide["sum"].append({"name": "PauliZ", "wires": [0]})
    refused(with_measurement(expval(wide)), "1024 nodes")
    # Shapes the models refuse are left to them.
    for odd in (
        {"payload": {"circuits": "x"}},
        {"payload": {"circuits": ["x", {"measurements": "x"}, {"measurements": ["x", {}]}]}},
        {"payload": {"circuits": [{"measurements": [expval({"sprod": "x", "sum": [3]})]}]}},
        {"payload": "x"},
    ):
        _jobs.observable_shape(odd)
    # Every child is walked: a node's sprod beside its sum, and its prod.
    hidden = {"sum": [deep(1)], "prod": [deep(1)], "sprod": {"scalar": 1.0, "base": deep(16)}}
    refused(with_measurement(expval(hidden)), "at most 16 levels deep")


def test_trainable_is_checked() -> None:
    _jobs.job(circuits_job(circuit(trainable=None)))
    _jobs.job(circuits_job(circuit(trainable=[])))
    refused(circuits_job(circuit(trainable=[4, 0])), "increasing, below 6")
    refused(circuits_job(circuit(trainable=[0, 0])), "increasing, below 6")
    refused(circuits_job(circuit(trainable=[6])), "increasing, below 6")


def test_a_circuits_job_is_analytic_and_noise_free(monkeypatch: pytest.MonkeyPatch) -> None:
    base = circuits_job()
    cases: list[tuple[dict[str, Any], str]] = [
        ({"groups": [{"start": 0, "stop": 1, "seed": None}]}, "has no groups"),
        ({"shots": 10}, "analytic mode: shots is null"),
        ({"observables": [{"kind": "density"}]}, "measures in its circuits"),
        ({"run": {"noise": "device", "trajectories": None, "dt": None}}, "noise-free"),
        ({"run": {"noise": None, "trajectories": None, "dt": 0.004}}, "noise-free"),
        ({"gradient": {"kind": "vjp", "cotangents": {}}}, "vjp isn't offered"),
    ]
    for change, text in cases:
        refused({**base, **change}, text)
    samples = copy.deepcopy(base)
    samples["emulator"]["samples_only"] = True
    refused(samples, "samples-only mode")
    refused(circuits_job(circuit(), circuit(), circuit(ops=[])) | {"payload": {}}, "one of the two")
    both = copy.deepcopy(base)
    both["payload"]["schedule"] = BLOCK
    refused(both, "one of the two")
    both["payload"]["schedule"] = None  # as the site: both keys is one too many, null or not
    refused(both, "one of the two")
    refused({**base, "payload": {"circuits": None}}, "one of the two")
    refused({**base, "payload": {"circuits": []}}, "at least 1 item")
    monkeypatch.setattr(_jobs, "MAX_BLOCKS", 1)
    refused(circuits_job(circuit(), circuit()), "at most 1 blocks over its circuits, not 2")


def test_a_measured_identity_names_its_wires() -> None:
    _jobs.job(with_measurement(expval({"sum": [{"name": "Identity", "wires": []}]})))
    for kind in ("expval", "var"):
        wireless = {"kind": kind, "observable": {"name": "Identity", "wires": []}}
        refused(with_measurement(wireless), "a measured Identity names its wires")
    probs = {"kind": "probs", "observable": {"name": "Identity", "wires": []}}
    refused(with_measurement(probs), "a measured Identity names its wires")


AFTER = {"gate": "RY", "wires": [0], "params": [0.2]}
"""A gate after the block: parameter 6 of `circuit()`'s ops plus it."""


def test_no_jacobian_through_a_block_without_the_emulators_gradient() -> None:
    """With emulator.gradient 'none' a block keeps no gradient: a trainable parameter in or
    before a block is refused (the local device refuses it too), one after the last isn't."""
    ops = [*circuit()["ops"], AFTER]
    plain = circuits_job(circuit(ops=ops, trainable=[6]))
    plain["emulator"]["gradient"] = "none"
    _jobs.job(plain)  # a gate angle after the last block
    text = "exact gradients through RydbergEvolution are not supported with an Emulator"
    for trainable in ([0], [5], [0, 6], None):
        job = circuits_job(circuit(ops=ops, trainable=trainable))
        job["emulator"]["gradient"] = "none"
        refused(job, text)
    answer = execute(job)
    assert code(answer) == "invalid_job"
    assert (
        "circuits[0]'s trainable parameter 0 is in or before a block" in answer["error"]["message"]
    )
    gates = circuits_job(circuit(ops=[ops[0]], trainable=[0]))
    gates["emulator"]["gradient"] = "none"
    _jobs.job(gates)
    no_jacobian = circuits_job(circuit(ops=ops, trainable=None))
    no_jacobian.update(gradient=None)
    no_jacobian["emulator"]["gradient"] = "none"
    _jobs.job(no_jacobian)


def test_a_schedules_result_has_a_report() -> None:
    from ._helpers import result as schedule_result

    answer = schedule_result()
    _jobs.result(answer)
    answer["reports"] = []
    with pytest.raises(FormatError, match="a schedule's result has a report per row group"):
        _jobs.result(answer)


def test_the_results_circuit_fields() -> None:
    one = _ndarray.encode(np.float64(0.25), "f8")
    assert one["shape"] == []  # a 0-d value keeps its shape
    assert _ndarray.decode(one).shape == ()
    result = {
        "format": "cosmiq.result/1",
        "job_digest": "sha256:" + "0" * 64,
        "box": {"cosmiq": "0.1.0.dev3", "torch": "2.5.1", "torch_device": "cpu"},
        "outputs": {"circuits": [{"measurements": [one]}]},
        "derivatives": {
            "kind": "jacobian",
            "circuits": [{"measurements": [_ndarray.encode(np.zeros(2), "f8")], "parameters": 2}],
        },
        "reports": [],
        "run_seconds": 0.1,
    }
    checked = _jobs.result(result)
    assert checked.outputs.circuits is not None
    assert isinstance(checked.derivatives, _jobs.JacobianValues)
    assert checked.derivatives.values == {}
    assert loads(dumps(result)) == result


# --- execute ----------------------------------------------------------------------------------


def code(answer: dict[str, Any]) -> str:
    return str(answer["error"]["code"])


def test_a_box_without_pennylane_refuses_circuits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, CIRCUITS, None)
    answer = execute(circuits_job())
    assert code(answer) == "unsupported_field"
    assert "needs PennyLane on the box" in answer["error"]["message"]
    assert answer["error"]["details"]["field"] == "payload.circuits"


def test_a_malformed_circuits_job_is_refused_before_anything_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, CIRCUITS, None)
    assert code(execute(circuits_job(circuit(trainable=[9])))) == "invalid_job"


def fake_runner(monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any]) -> list[Any]:
    calls: list[Any] = []
    module = types.ModuleType(CIRCUITS)

    def run(job: Any, digest: str) -> dict[str, Any]:
        calls.append((job, digest))
        return {**copy.deepcopy(answer), "job_digest": digest}

    module.run = run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, CIRCUITS, module)
    return calls


RESULT: dict[str, Any] = {
    "format": "cosmiq.result/1",
    "box": {"cosmiq": "0.1.0.dev3", "torch": "2.5.1", "torch_device": "cpu"},
    "outputs": {"circuits": [{"measurements": []}]},
    "derivatives": None,
    "reports": [],
}


def test_execute_hands_a_circuits_job_to_its_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_runner(monkeypatch, RESULT)
    job = circuits_job()
    session = local()
    answer = session._send(job)  # through local(): checked against the job's digest
    assert answer["outputs"] == RESULT["outputs"]
    assert answer["warnings"] == []
    assert answer["run_seconds"] >= 0
    ((checked, digest),) = calls
    assert isinstance(checked, _jobs.JobDocument)
    assert digest == answer["job_digest"]


def test_several_jobs_are_sent_before_any_is_waited_for(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_runner(monkeypatch, RESULT)
    session = local()
    started: list[bool] = []
    start = session._start

    def spy(job: dict[str, Any], *, wait: bool) -> Any:
        started.append(wait)
        return start(job, wait=wait)

    session._start = spy  # type: ignore[method-assign]
    answers = session._send_all([circuits_job(), circuits_job(circuit(trainable=None))])
    assert started == [False, False]
    assert [a["job_digest"] for a in answers] == [digest for _, digest in calls]
    assert len(session._send_all([circuits_job()])) == 1
    assert started[-1] is True


def test_a_circuits_result_above_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    huge = {**RESULT, "warnings_": "x" * (_jobs.MAX_RESULT_BYTES + 1)}
    fake_runner(monkeypatch, huge)
    answer = execute(circuits_job())
    assert code(answer) == "too_large"
    assert "fewer circuits, measurements or trainable parameters" in answer["error"]["message"]
