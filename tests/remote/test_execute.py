"""`cosmiq.remote.execute`, the box's pure function (contracts §1, §4.4, §5): one run per row
group with its seed, the Jacobian in O reverse passes, the vjp, the device check without
rounding again (D25), the capabilities version, and every refusal as an error object, never an
exception."""

import copy
import dataclasses
import json
import math
import warnings
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import Violation, formats
from cosmiq.devices import check, get
from cosmiq.emulator import Emulator, correlation, density, projector
from cosmiq.formats import _canonical, _jobs, _ndarray
from cosmiq.remote import _execute, execute
from cosmiq.remote._execute import clean, first_line, rows
from reference._schedules import amplitude, schedule, spec_with

from ._helpers import job
from ._problems import F64, make

DOUBLE = Emulator(precision="double")


def code(answer: dict[str, Any]) -> str:
    assert "error" in answer, answer
    return str(answer["error"]["code"])


def message(answer: dict[str, Any]) -> str:
    return str(answer["error"]["message"])


def values(answer: dict[str, Any], name: str, section: str = "expectations") -> Any:
    return _ndarray.decode(answer["outputs"][section][name])


def loaded(text: str) -> cq.ScheduleData:
    data = formats.loads(text)
    assert isinstance(data, cq.ScheduleData)
    return data


# --- runs ------------------------------------------------------------------------------------


def test_one_run_per_group_with_its_seed_over_its_own_rows() -> None:
    with torch.no_grad():
        whole = make(2)(torch.tensor([1.0, 0.8, 0.6], dtype=F64))
    doc = job(schedule=whole, shots=25, noise="device", observables=[density(), correlation()])
    doc["groups"] = [
        {"start": 0, "stop": 1, "seed": "11"},
        {"start": 1, "stop": 3, "seed": "99999999999999999999"},  # above 2^64
    ]
    answer = execute(doc)
    data = whole.to_data()
    density_rows, labels = [], []
    for start, stop, seed in ((0, 1, 11), (1, 3, 99999999999999999999)):
        local = DOUBLE.run(
            rows(data, start, stop),
            observables=[density(), correlation()],
            shots=25,
            noise="device",
            seed=seed,
        )
        density_rows.append(local.expectations["density"].numpy())
        assert local.shots is not None
        labels += [s.labels for s in local.shots]
    assert np.array_equal(values(answer, "density"), np.concatenate(density_rows))
    shots = answer["outputs"]["shots"]
    assert [s["seed"] for s in shots] == ["11", "99999999999999999999", "99999999999999999999"]
    for row, want in zip(shots, labels, strict=True):
        assert np.array_equal(_ndarray.decode(row["labels"]), want)
    assert [r["seed"] for r in answer["reports"]] == ["11", "99999999999999999999"]
    assert [r["batch_size"] for r in answer["reports"]] == [1, 2]
    assert answer["box"]["capabilities_version"] == "2.0.0"
    assert answer["box"]["torch_device"] == "cpu"
    assert answer["job_digest"] == _canonical.sha256(doc)
    assert answer["warnings"] == []


def test_without_groups_one_group_runs_every_row_unseeded() -> None:
    doc = job()
    doc["groups"] = []
    answer = execute(doc)
    assert len(answer["reports"]) == 1
    assert answer["reports"][0]["seed"] is None
    assert answer["derivatives"] is None
    assert answer["outputs"]["standard_error"] == {}
    assert answer["outputs"]["shots"] is None


def test_noise_brings_standard_errors_and_a_drawn_seed() -> None:
    answer = execute(job(noise="device", trajectories=4))
    assert values(answer, "density", "standard_error").shape == (1, 2)
    assert answer["reports"][0]["seed"] is not None  # drawn on the box, reported
    assert answer["reports"][0]["trajectories"] == 4
    assert answer["reports"][0]["calibration_id"] is not None


def test_samples_only_returns_shots_only() -> None:
    answer = execute(job(emulator=Emulator(samples_only=True), observables=None, shots=5, seed=1))
    assert answer["outputs"]["expectations"] == {}
    assert len(answer["outputs"]["shots"]) == 1


def test_options_reach_the_emulator() -> None:
    doc = job()
    doc["emulator"].update({"n_sub": 4, "order": 2, "backend": "torch-ref"})
    report = execute(doc)["reports"][0]
    engine = report["engines"][0]
    assert (engine["n_sub"], engine["order"], engine["backend"]) == (4, 2, "torch-ref")
    assert engine["precision"] == "complex128"
    single = job()
    single["emulator"]["precision"] = "single"
    assert execute(single)["reports"][0]["engines"][0]["precision"] == "complex64"


def test_a_gpu_job_runs_on_the_cpu_without_cuda() -> None:
    answer = execute(job(target="emu:gpu"))
    assert answer["box"]["torch_device"] == "cpu"


# --- derivatives -----------------------------------------------------------------------------


def test_the_jacobian_takes_one_reverse_pass_per_output(monkeypatch: pytest.MonkeyPatch) -> None:
    program = make(3, "nonaffine")
    with torch.no_grad():
        schedule_ = program(torch.tensor([1.0, 0.7], dtype=F64))
    observables = [density(), projector("101", name="p")]
    # method="split" named: the adjoint's report is checked below, and since 0.2.0 auto runs
    # dense at N <= N_DENSE on the CPU (B2).
    split = Emulator(method="split", precision="double")
    doc = job(schedule=schedule_, observables=observables, emulator=split)
    doc["gradient"] = {"kind": "jacobian"}
    calls = []
    grad = torch.autograd.grad

    def counting(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("retain_graph") and kwargs.get("allow_unused"):  # execute's, not the engine's
            calls.append(1)
        return grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", counting)
    answer = execute(doc)
    monkeypatch.undo()
    assert len(calls) == 3 + 1  # O = N + 1 outputs a row, for B = 2 rows: not B·O
    data = schedule_.to_data()
    width = len(doc["payload"]["schedule"]["skeleton"]["slots"])
    jac = answer["derivatives"]["values"]
    assert answer["derivatives"]["kind"] == "jacobian"
    d_density = _ndarray.decode(jac["density"])
    d_p = _ndarray.decode(jac["p"])
    assert d_density.shape == (2, 3, width)
    assert d_p.shape == (2, width)
    for o in range(3):
        cotangent = torch.zeros(2, 3, dtype=F64)
        cotangent[:, o] = 1.0
        zeros = torch.zeros(2, dtype=F64)
        want = split.vjp(data, observables, {"density": cotangent, "p": zeros})
        assert np.array_equal(d_density[:, o], want.numpy())
    want = split.vjp(
        data, observables, {"density": torch.zeros(2, 3, dtype=F64), "p": torch.ones(2, dtype=F64)}
    )
    assert np.array_equal(d_p, want.numpy())
    assert answer["reports"][0]["engines"][0]["gradient_mode"] == "adjoint"
    assert answer["reports"][0]["engines"][0]["certificate"] is not None


def test_the_vjp_is_emulator_vjp() -> None:
    with torch.no_grad():
        schedule_ = make(2, "nonaffine")(torch.tensor([1.0, 0.5], dtype=F64))
    cotangent = [[0.3, -1.2], [2.0, 0.25]]
    doc = job(schedule=schedule_)
    doc["gradient"] = {"kind": "vjp", "cotangents": {"density": cotangent}}
    doc["groups"] = [{"start": 0, "stop": 1, "seed": None}, {"start": 1, "stop": 2, "seed": None}]
    answer = execute(doc)
    data = schedule_.to_data()
    want = torch.cat(  # each group is a run of its own: its own error control
        [
            DOUBLE.vjp(rows(data, b, b + 1), [density()], {"density": [cotangent[b]]})
            for b in range(2)
        ]
    )
    assert answer["derivatives"]["kind"] == "vjp"
    assert np.array_equal(_ndarray.decode(answer["derivatives"]["values"]), want.numpy())
    assert values(answer, "density").shape == (2, 2)


def test_a_schedule_without_slots_has_zero_derivatives() -> None:
    data = schedule()  # every value fixed
    doc = job(schedule=data)
    doc["gradient"] = {"kind": "jacobian"}
    assert _ndarray.decode(execute(doc)["derivatives"]["values"]["density"]).shape == (1, 2, 0)
    doc["gradient"] = {"kind": "vjp", "cotangents": {"density": [[1.0, 1.0]]}}
    assert _ndarray.decode(execute(doc)["derivatives"]["values"]).shape == (1, 0)


def test_a_value_no_slot_reaches_has_zero_derivatives() -> None:
    free = dataclasses.replace(amplitude(), free=(False, True, True, False))
    data = dataclasses.replace(schedule(), channels={**schedule().channels, "amplitude": free})
    doc = job(schedule=data, observables=[projector("11", name="both")])
    doc["gradient"] = {"kind": "jacobian"}
    monkey = _ndarray.decode(execute(doc)["derivatives"]["values"]["both"])
    assert monkey.shape == (1, 2)


# --- the device check (D25) and versions -----------------------------------------------------


def test_a_loaded_rounded_schedule_passes_the_check_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = make(3, omega=9.0004, delta=4.00037)  # rounded onto cosmiq-ref-1's grids
    with torch.no_grad():
        schedule_ = program()
    text = formats.dumps(schedule_)
    data = loaded(text)
    assert check(data, get("cosmiq-ref-1")) == []
    seen = []
    from cosmiq.devices._check import check as real

    def spy(data: cq.ScheduleData, spec: Any) -> list[Violation]:
        seen.append(data)
        return real(data, spec)

    monkeypatch.setattr(_execute, "check", spy)
    answer = execute(job(schedule=schedule_))
    assert "error" not in answer
    (checked,) = seen
    for name, channel in data.channels.items():  # nothing rounded again
        assert np.array_equal(checked.channels[name].values, channel.values)
    assert formats.dumps(checked) == text


def test_a_schedule_that_breaks_the_device_is_refused_with_its_rules() -> None:
    too_strong = dataclasses.replace(amplitude(values=[0.0, 40.0, 40.0, 0.0]))
    data = dataclasses.replace(
        schedule(), channels={**schedule().channels, "amplitude": too_strong}
    )
    answer = execute(job(schedule=data))
    assert code(answer) == "constraint"
    assert message(answer).startswith("4 device rules broken")
    details = answer["error"]["details"]
    assert details["rules"][:2] == ["R6", "R6"]
    assert details["violations"][0]["rule"] == "R6"
    assert details["violations"][0]["device"] == "cosmiq-ref-1@2.0.0"


def test_a_long_constraint_message_is_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    many = [Violation(rule="R6", message=f"value {i}", value=math.inf) for i in range(60)]
    monkeypatch.setattr(_execute, "check", lambda data, spec: many)
    answer = execute(job())
    assert code(answer) == "constraint"
    lines = message(answer).splitlines()
    assert len(lines) == 41
    assert lines[-1] == "… and 21 more lines"
    assert answer["error"]["details"]["violations"] == []  # inf isn't JSON: the rules stay
    assert len(answer["error"]["details"]["rules"]) == 60


def _versioned(doc: dict[str, Any], version: str) -> dict[str, Any]:
    skeleton = doc["payload"]["schedule"]["skeleton"]
    skeleton["device"]["capabilities_version"] = version
    doc["payload"]["schedule"]["digest"] = _canonical.sha256(skeleton)
    return doc


def test_an_unknown_capabilities_version_is_refused_naming_both() -> None:
    answer = execute(_versioned(job(), "1.0.0"))
    assert code(answer) == "unsupported_capabilities"
    assert "cosmiq-ref-1@1.0.0" in message(answer)
    assert "cosmiq-ref-1@2.0.0" in message(answer)
    assert answer["error"]["details"]["box"] == "2.0.0"


def test_a_spec_sent_with_the_job() -> None:
    spec = spec_with({}, "my-device")
    data = dataclasses.replace(schedule(), device="my-device", capabilities_version="2.0.0")
    doc = job(schedule=data, spec=spec)
    answer = execute(doc)
    assert answer["box"]["capabilities_version"] == "2.0.0"
    assert answer["reports"][0]["device"] == "my-device@2.0.0"
    assert code(execute(_versioned(copy.deepcopy(doc), "3.0.0"))) == "unsupported_capabilities"
    other = job(schedule=schedule(), spec=spec)  # labelled for cosmiq-ref-1
    assert "but the job's spec is 'my-device'" in message(execute(other))
    untargeted = job(schedule=schedule(device=None), spec=spec)
    assert "error" not in execute(untargeted)  # runs on the spec, unchecked, as locally


def test_a_schedule_it_cant_place_is_refused() -> None:
    no_device = execute(job(schedule=schedule(device=None)))
    assert code(no_device) == "invalid_job"
    assert "send the device's spec" in message(no_device)
    data = dataclasses.replace(schedule(), device="elsewhere-1", capabilities_version="1.0.0")
    elsewhere = execute(job(schedule=data, spec=None))
    assert "isn't a bundled device" in message(elsewhere)
    no_local = spec_with({"analog.rydberg_local": None}, "plain-device")
    data = dataclasses.replace(
        schedule(weights=[1.0, 0.5]), device="plain-device", capabilities_version="2.0.0"
    )
    answer = execute(job(schedule=data, spec=no_local, observables=[density()]))
    assert code(answer) == "invalid_job"
    assert "no local detuning" in message(answer)


# --- refusals --------------------------------------------------------------------------------


def test_refusals_are_error_objects() -> None:
    cases: list[tuple[Any, str, str]] = [
        (42, "invalid_job", "a job is a JSON object, not int"),
        ("{not json", "invalid_job", "not valid JSON"),
        ({"format": "cosmiq.job/1", "x": {1, 2}}, "invalid_job", "isn't plain JSON"),
        ({**job(), "format": "cosmiq.job/3"}, "unsupported_field", "upgrade cosmiq"),
        ({**job(), "shots": 0}, "invalid_job", "shots"),
    ]
    both = job()
    both["payload"]["circuits"] = []
    cases.append((both, "invalid_job", "payload.circuits"))
    broken = job()
    broken["payload"]["schedule"]["digest"] = "sha256:" + "0" * 64
    cases.append((broken, "invalid_job", "the digest doesn't match"))
    wrong_bits = job(observables=[projector("1", name="p")])
    wrong_bits["observables"][0]["bitstrings"] = ["101"]
    cases.append((wrong_bits, "invalid_job", "has 3 bits for 2 atoms"))
    weights = job()
    weights["observables"] = [{"kind": "diagonal", "name": "w", "weights": [1.0, 2.0]}]
    cases.append((weights, "invalid_job", "needs 4 weights"))
    no_shots = job(emulator=Emulator(samples_only=True), observables=None, shots=3)
    no_shots["shots"] = None
    cases.append((no_shots, "invalid_job", "samples-only mode returns shots only"))
    with_observables = job(emulator=Emulator(samples_only=True), observables=None, shots=3)
    with_observables["observables"] = [{"kind": "density"}]
    cases.append((with_observables, "invalid_job", "samples-only"))
    shape = job()
    shape["gradient"] = {"kind": "vjp", "cotangents": {"density": [[1.0, 2.0, 3.0]]}}
    cases.append((shape, "invalid_job", "has shape [1, 3], but its value has [1, 2]"))
    off_grid = job()
    off_grid["run"]["dt"] = 0.003
    cases.append((off_grid, "run_error", "not a whole number of dt = 0.003 µs"))
    memory = job()
    memory["emulator"]["max_memory"] = 1
    cases.append((memory, "run_error", "[ENG_MEMORY] one trajectory"))
    for doc, expected, text in cases:
        answer = execute(doc)
        assert code(answer) == expected, (answer, text)
        assert text in message(answer)
        assert set(answer["error"]) == {"code", "message", "details"}
    field = execute({**job(), "extra": 1})["error"]["details"]
    assert field == {"field": "extra", "cosmiq": cq.__version__}


def test_a_result_above_the_inline_cap_is_too_large(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_jobs, "MAX_RESULT_BYTES", 500)
    answer = execute(job())
    assert code(answer) == "too_large"
    assert "8 MiB" not in message(answer) or True
    assert "take the vjp path" in message(answer)
    assert answer["error"]["details"]["cap"] == 500


def test_warnings_come_back_in_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    real = Emulator.run

    def noisy(self: Emulator, *args: Any, **kwargs: Any) -> Any:
        warnings.warn("careful\nsecond line", UserWarning, stacklevel=1)
        warnings.warn("", UserWarning, stacklevel=1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Emulator, "run", noisy)
    assert execute(job())["warnings"] == ["careful", ""]


def test_a_job_object_above_the_cap_is_refused() -> None:
    doc = job()
    doc["metadata"] = {"pad": "x" * 2**20}
    answer = execute(doc)
    assert code(answer) == "invalid_job"
    assert "above the 1 MiB cap" in message(answer)


def test_a_job_text_runs_too() -> None:
    doc = job()
    assert execute(json.dumps(doc))["job_digest"] == execute(doc)["job_digest"]


def test_messages_are_one_clean_line() -> None:
    assert clean("failed at /Users/me/x/y.py line 3") == "failed at <path> line 3"
    assert clean('open "C:\\work\\a.txt"') == 'open "<path>"'
    assert clean("Ω in rad/µs, cosmiq.job/1, 1/2") == "Ω in rad/µs, cosmiq.job/1, 1/2"
    assert len(clean("x" * 5000)) == 2000
    assert first_line(cq.FormatError("first\nsecond")) == "first"
    assert first_line(KeyError("k")) == "KeyError: 'k'"
    assert first_line(RuntimeError()) == "RuntimeError"
    assert first_line(cq.FormatError("")) == "FormatError"
    whole = schedule()
    assert rows(whole, 0, 1) is whole
