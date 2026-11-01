"""cosmiq.job/1 and cosmiq.result/1 (Stage 4 exit 1): round trips, the schemas, the refusals
(an unknown field, a newer version), the size caps checked before parsing, Shots carried
with pre, post and seeds, and a seeded fuzzer that never crashes the parser."""

import base64
import copy
import json
import math
import random
from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import FormatError, formats
from cosmiq.formats import _jobs, _ndarray
from cosmiq.formats._jobs import UnsupportedFieldError
from cosmiq.remote import execute
from cosmiq.results import Shots

from ._helpers import job, request, result


def test_a_job_round_trips() -> None:
    doc = job(shots=10, seed=12345678901234567)
    text = formats.dumps(doc)
    back = formats.loads(text)
    assert back == doc
    assert formats.dumps(back) == text
    assert json.loads(text)["groups"][0]["seed"] == "12345678901234567"  # a decimal string
    pretty = formats.dumps(doc, indent=2)
    assert json.loads(pretty) == json.loads(text)
    assert "\n  " in pretty


def test_a_result_round_trips() -> None:
    doc = result(shots=10, seed=3)
    text = formats.dumps(doc)
    back = formats.loads(text)
    assert isinstance(back, dict)
    assert back == json.loads(text)
    assert formats.dumps(back) == text
    assert back["format"] == "cosmiq.result/1"
    assert back["job_digest"].startswith("sha256:")


def test_shots_round_trip_with_pre_post_and_seeds() -> None:
    req = request(shots=12, seed=5, noise="device")
    doc = execute(req.job)
    from cosmiq.remote._decode import decode

    shots = decode(json.loads(formats.dumps(doc)), req).result.shots
    assert shots is not None
    from cosmiq.emulator import Emulator, density

    with torch.no_grad():
        local = Emulator(precision="double").run(
            _schedule(req), observables=[density()], shots=12, seed=5, noise="device"
        )
    assert local.shots is not None
    for got, want in zip(shots, local.shots, strict=True):
        assert isinstance(got, Shots)
        assert np.array_equal(got.labels, want.labels)
        assert got.pre is not None
        assert want.pre is not None
        assert np.array_equal(got.pre, want.pre)
        assert got.post is not None
        assert want.post is not None
        assert np.array_equal(got.post, want.post)
        assert got.seed == want.seed == 5
        assert got.device == want.device == "cosmiq-ref-1"
        assert got.conventions_version == want.conventions_version


def _schedule(req: Any) -> Any:
    from cosmiq.formats import _document
    from cosmiq.formats._models import ScheduleDocument

    return _document.from_document(ScheduleDocument.model_validate(req.job["payload"]["schedule"]))


# --- the schemas -----------------------------------------------------------------------------


def test_the_schemas() -> None:
    job_schema = formats.schema("job")
    assert job_schema["title"] == "JobDocument"
    assert job_schema["additionalProperties"] is False
    assert job_schema["$defs"]["EmulatorModel"]["additionalProperties"] is False
    assert formats.schema("result")["title"] == "ResultDocument"
    assert "additionalProperties" not in formats.schema("result")
    with pytest.raises(ValueError, match="'job' or 'result'"):
        formats.schema("shots")  # type: ignore[arg-type]


# --- refusals --------------------------------------------------------------------------------


def test_an_unknown_field_is_refused_naming_it() -> None:
    doc = job()
    doc["priority"] = 1
    with pytest.raises(UnsupportedFieldError, match="priority isn't a field") as caught:
        formats.loads(json.dumps(doc))
    assert caught.value.field == "priority"
    doc = job()
    doc["emulator"]["fused"] = True
    with pytest.raises(UnsupportedFieldError, match=r"emulator\.fused") as caught:
        formats.dumps(doc)
    assert caught.value.field == "emulator.fused"
    doc = job()
    doc["observables"].append({"kind": "magnetization"})
    with pytest.raises(UnsupportedFieldError, match="a kind this cosmiq") as caught:
        formats.dumps(doc)
    assert caught.value.field == "observables[1]"


def test_a_newer_version_asks_for_an_upgrade() -> None:
    doc = job()
    doc["format"] = "cosmiq.job/2"
    doc["client"]["cosmiq"] = "0.4.0"
    with pytest.raises(UnsupportedFieldError, match=r"upgrade cosmiq to ≥ 0\.4\.0"):
        formats.loads(json.dumps(doc))
    doc["client"] = "garbled"
    with pytest.raises(UnsupportedFieldError, match="≥ the version that wrote it"):
        formats.loads(json.dumps(doc))
    answer = result()
    answer["format"] = "cosmiq.result/7"
    answer["box"]["cosmiq"] = "0.9.1"
    with pytest.raises(FormatError, match=r"upgrade cosmiq to ≥ 0\.9\.1"):
        formats.loads(json.dumps(answer))
    for found in ("cosmiq.job/0", "cosmiq.job/x", "cosmiq.job/1.1"):
        doc = job()
        doc["format"] = found
        with pytest.raises(FormatError, match=r"not a cosmiq\.job/1 document") as caught:
            formats.loads(json.dumps(doc))
        assert not isinstance(caught.value, UnsupportedFieldError)


def test_a_result_ignores_unknown_fields() -> None:
    answer = result()
    answer["new_section"] = {"anything": [1, 2]}
    answer["box"]["gpu_name"] = "RTX 9090"
    answer["reports"][0]["future"] = True
    back = formats.loads(json.dumps(answer))
    assert isinstance(back, dict)
    assert back["new_section"] == {"anything": [1, 2]}


def test_job_rules() -> None:
    cases: list[tuple[dict[str, Any], str]] = []
    doc = job()
    doc["groups"] = [{"start": 0, "stop": 1, "seed": None}, {"start": 2, "stop": 3, "seed": None}]
    cases.append((doc, "contiguous"))
    doc = job()
    doc["groups"] = [{"start": 0, "stop": 0, "seed": None}]
    cases.append((doc, "greater than or equal to 1"))
    doc = job(schedule=None)
    doc["groups"] = [{"start": 0, "stop": 1, "seed": "7"}]
    doc["payload"]["schedule"]["rows"] = doc["payload"]["schedule"]["rows"] * 2
    cases.append((doc, "the groups cover rows 0-0, but the schedule has 2 rows"))
    doc = job()
    doc["shots"] = 10**6
    doc["payload"]["schedule"]["rows"] = doc["payload"]["schedule"]["rows"] * 11
    doc["groups"] = []
    cases.append((doc, "above the 10000000 shots"))
    doc = job()
    doc["observables"] = [{"kind": "density"}, {"kind": "density"}]
    cases.append((doc, "two observables have one name"))
    doc = job()
    doc["metadata"] = {"note": "x" * 5000}
    cases.append((doc, "metadata is 5011 bytes"))
    doc = job()
    doc["groups"][0]["seed"] = "-1"
    cases.append((doc, "groups\\[0\\].seed"))
    doc = job()
    doc["emulator"]["precision"] = "auto"
    cases.append((doc, "emulator.precision"))
    for doc, message in cases:
        with pytest.raises(FormatError, match=message):
            formats.dumps(doc)


def test_gradient_rules() -> None:
    cases: list[tuple[dict[str, Any], str]] = []
    doc = job(shots=5)
    doc["gradient"] = {"kind": "jacobian"}
    cases.append((doc, "a gradient is for expectation mode"))
    doc = job()
    doc["emulator"]["samples_only"] = True
    doc["gradient"] = {"kind": "jacobian"}
    cases.append((doc, "samples-only mode exposes no gradient"))
    doc = job()
    doc["emulator"]["gradient"] = "none"
    doc["gradient"] = {"kind": "jacobian"}
    cases.append((doc, "emulator.gradient is 'none'"))
    doc = job(observables=None)
    doc["gradient"] = {"kind": "jacobian"}
    cases.append((doc, "at least one observable"))
    doc = job()
    doc["gradient"] = {"kind": "vjp", "cotangents": {"other": [[1.0, 2.0]]}}
    cases.append((doc, "one entry per observable"))
    for bad, message in (
        ([[True, 1.0]], "numbers only"),
        ([[1.0], [1.0, 2.0]], "rectangular"),
        ([["1.0", 2.0]], "numbers only"),
        ([[[[[[[[[1.0]]]]]]]]], "nested more than 8"),
    ):
        doc = job()
        doc["gradient"] = {"kind": "vjp", "cotangents": {"density": bad}}
        cases.append((doc, message))
    for doc, message in cases:
        with pytest.raises(FormatError, match=message):
            formats.dumps(doc)
    fine = job()
    fine["gradient"] = {"kind": "vjp", "cotangents": {"density": [[1, 0.5]]}}
    assert formats.loads(formats.dumps(fine)) == fine


def test_dumps_refuses_what_isnt_a_job_or_a_result() -> None:
    with pytest.raises(TypeError, match=r"or a cosmiq\.job/1 or cosmiq\.result/1 document"):
        formats.dumps({"format": "cosmiq.schedule/1"})
    with pytest.raises(TypeError, match="can't write a int"):
        formats.dumps(42)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not a job or a result"):
        formats.dumps(job(), jacobian_wrt={"x": torch.zeros(1)})
    doc = job()
    doc["metadata"] = {"when": object()}
    with pytest.raises(FormatError, match="isn't plain JSON"):
        formats.dumps(doc)
    with pytest.raises(FormatError, match="metadata must be plain JSON"):
        _jobs.job({**job(), "metadata": {"x": math.inf}})
    with pytest.raises(FormatError, match=r"unknown format 'cosmiq\.shots/1'"):
        formats.loads('{"format": "cosmiq.shots/1"}')


def test_explain_names_the_document_for_a_whole_document_error() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as caught:
        _jobs.JobDocument.model_validate([])
    explained = str(_jobs.explain(caught.value, "cosmiq.job/1"))
    assert "not a valid cosmiq.job/1 document: the document:" in explained


# --- caps, checked before parsing ------------------------------------------------------------


def test_the_job_cap_is_checked_before_the_model_reads_it(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = job()
    doc["metadata"] = {"pad": "x" * (2**20)}
    text = json.dumps(doc)
    canonical = formats.dumps(job()).replace(
        '"metadata":{}', '"metadata":' + json.dumps(doc["metadata"])
    )

    def never(*args: Any) -> Any:
        raise AssertionError("parsed")

    monkeypatch.setattr(_jobs, "job", never)
    monkeypatch.setattr(formats, "_parse", never)  # refused before the JSON is parsed
    with pytest.raises(FormatError, match="above the 1048576-byte cap"):
        formats.loads(text)
    with pytest.raises(FormatError, match="above the 1048576-byte cap"):
        formats.loads(canonical)  # "format" sorts before "metadata": found first
    with pytest.raises(FormatError, match="above the 1048576-byte cap"):
        formats.dumps(doc)
    from cosmiq.remote import _execute

    monkeypatch.setattr(_execute, "parse_json", never)
    answer = execute(text)  # a box checks a job's text before it parses it
    assert answer["error"]["code"] == "invalid_job"
    assert "above the 1 MiB cap" in answer["error"]["message"]


def test_the_result_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = result()
    answer["warnings"] = ["x" * (8 * 2**20)]
    text = json.dumps(answer)

    def never(*args: Any) -> Any:
        raise AssertionError("parsed")

    monkeypatch.setattr(formats, "_parse", never)
    with pytest.raises(FormatError, match="above the 8388608-byte cap"):
        formats.loads(text)
    monkeypatch.undo()
    with pytest.raises(FormatError, match="above the 8388608-byte cap"):
        _jobs.check_size(8 * 2**20 + 1, "result")
    _jobs.check_size(8 * 2**20, "result")


# --- ndarrays --------------------------------------------------------------------------------


def test_ndarrays_round_trip_exactly() -> None:
    values = np.array([[0.1, -2.5e-300, math.nan], [math.inf, 1.0, 3.0]])
    encoded = _ndarray.encode(values, "f8")
    assert encoded["dtype"] == "f8"
    assert encoded["shape"] == [2, 3]
    assert base64.b64decode(encoded["b64"]) == values.astype("<f8").tobytes()
    back = _ndarray.decode(encoded)
    assert np.array_equal(back, values, equal_nan=True)
    back[0, 0] = 7.0  # writable
    labels = np.array([[0, 1, 2]], dtype=np.uint8)
    assert np.array_equal(_ndarray.decode(_ndarray.encode(labels, "u1")), labels)
    empty = _ndarray.encode(np.zeros((0, 4)), "f8")
    assert _ndarray.decode(empty).shape == (0, 4)


def test_a_broken_ndarray_is_refused() -> None:
    good = _ndarray.encode(np.zeros(3), "f8")
    with pytest.raises(FormatError, match="needs 24 bytes, its b64 holds 16"):
        _ndarray.decode({**good, "b64": base64.b64encode(bytes(16)).decode()})
    with pytest.raises(FormatError, match="isn't valid base64"):
        _ndarray.decode({**good, "b64": "not base64!"})
    answer = result()
    answer["outputs"]["expectations"]["density"]["shape"] = [5, 5]
    with pytest.raises(FormatError, match="needs 200 bytes"):
        formats.loads(json.dumps(answer))


def test_finite_or_none() -> None:
    assert _jobs.finite_or_none(None) is None
    assert _jobs.finite_or_none(math.nan) is None
    assert _jobs.finite_or_none(math.inf) is None
    assert _jobs.finite_or_none(2.5) == 2.5


# --- the fuzzer ------------------------------------------------------------------------------

_VALUES: list[Any] = [
    None,
    True,
    0,
    -1,
    2**60,
    10**400,
    -(10**400),
    [[10**400]],
    1.5,
    -0.0,
    "",
    "x",
    "cosmiq.job/1",
    [],
    {},
    [1, [2]],
    {"kind": "density"},
    "9" * 50,
]


def _mutate(doc: Any, rng: random.Random) -> Any:
    """One random structural change: a value replaced, a key dropped or added, a list cut."""
    if isinstance(doc, dict) and doc:
        key = rng.choice(sorted(doc))
        roll = rng.random()
        if roll < 0.2:
            doc.pop(key)
        elif roll < 0.3:
            doc[f"k{rng.randrange(100)}"] = rng.choice(_VALUES)
        elif roll < 0.6:
            doc[key] = copy.deepcopy(rng.choice(_VALUES))
        else:
            doc[key] = _mutate(doc[key], rng)
        return doc
    if isinstance(doc, list) and doc:
        index = rng.randrange(len(doc))
        roll = rng.random()
        if roll < 0.2:
            del doc[index]
        elif roll < 0.4:
            doc.append(copy.deepcopy(rng.choice(_VALUES)))
        else:
            doc[index] = _mutate(doc[index], rng)
        return doc
    return copy.deepcopy(rng.choice(_VALUES))


def _garble(text: str, rng: random.Random) -> str:
    """Character-level damage: a slice cut, a character swapped, a token inserted."""
    position = rng.randrange(len(text))
    roll = rng.random()
    if roll < 0.3:
        return text[:position] + text[position + rng.randrange(1, 20) :]
    if roll < 0.6:
        return text[:position] + rng.choice('{}[]",:0e-.ntfN\\') + text[position + 1 :]
    return (
        text[:position] + rng.choice(["NaN", "Infinity", '"a":1,', "[", "1e999"]) + text[position:]
    )


def _gradient_job(packed: bool) -> dict[str, Any]:
    doc = job(seed=2)
    values = np.array([[0.25, -1.0]])
    cotangent = _ndarray.encode(values, "f8") if packed else values.tolist()
    doc["gradient"] = {"kind": "vjp", "cotangents": {"density": cotangent}}
    return doc


@pytest.mark.parametrize("kind", ["job", "vjp", "packed vjp", "jacobian", "result"])
def test_fuzzed_documents_never_crash_the_parser(kind: str) -> None:
    rng = random.Random(20261101)  # noqa: S311 (a seeded fuzzer, not a secret)
    bases = {
        "job": lambda: job(shots=4, seed=2),
        "vjp": lambda: _gradient_job(False),
        "packed vjp": lambda: _gradient_job(True),
        "jacobian": lambda: {**job(), "gradient": {"kind": "jacobian"}},
        "result": lambda: result(shots=4, seed=2),
    }
    base = bases[kind]()
    for _ in range(400):
        doc = copy.deepcopy(base)
        for _ in range(rng.randrange(1, 4)):
            doc = _mutate(doc, rng)
        try:
            text = json.dumps(doc)
        except (TypeError, ValueError):  # pragma: no cover - every mutation is JSON
            continue
        if rng.random() < 0.3:
            text = _garble(text, rng)
        try:
            loaded = formats.loads(text)
        except FormatError:
            continue
        assert isinstance(loaded, dict)


def test_fuzzed_jobs_never_crash_execute() -> None:
    rng = random.Random(1101)  # noqa: S311 (a seeded fuzzer, not a secret)
    bases = [job(shots=3, seed=1), _gradient_job(False), _gradient_job(True)]
    codes = set()
    for index in range(180):
        doc = copy.deepcopy(bases[index % 3])
        for _ in range(rng.randrange(1, 3)):
            doc = _mutate(doc, rng)
        answer = execute(doc if rng.random() < 0.5 else _garble(json.dumps(doc), rng))
        assert isinstance(answer, dict)
        if "error" in answer:
            assert set(answer["error"]) == {"code", "message", "details"}
            assert "Traceback" not in answer["error"]["message"]
            codes.add(answer["error"]["code"])
        else:
            assert answer["format"] == "cosmiq.result/1"
    assert {"invalid_job", "unsupported_field"} <= codes


# --- after the 4a code audit -------------------------------------------------------------------


def test_sniff_reads_the_top_level_format_only() -> None:
    assert _jobs.sniff(formats.dumps(job())) == "job"
    assert _jobs.sniff(json.dumps(result())) == "result"
    assert _jobs.sniff('{"metadata": {"format": "cosmiq.job/1"}, "format": "x"}') is None
    assert _jobs.sniff('{"a": "\\"format\\"", "format" : "cosmiq.result/2"}') == "result"
    assert _jobs.sniff('{"format": ["cosmiq.job/1"]}') is None
    assert _jobs.sniff('{"format" "cosmiq.job/1"}') is None
    assert _jobs.sniff("[1, 2]") is None
    assert _jobs.sniff('{"rows": ' + "[" * 10 + "]" * 10 + "}") is None
    assert _jobs.sniff('{"a": [' + '"x",' * 200_000 + '"x"], "format": "cosmiq.job/1"}') is None


def test_cotangents_may_be_ndarrays() -> None:
    nested = job()
    nested["gradient"] = {"kind": "vjp", "cotangents": {"density": [[0.5, -1.25]]}}
    packed = job()
    values = np.array([[0.5, -1.25]])
    packed["gradient"] = {"kind": "vjp", "cotangents": {"density": _ndarray.encode(values, "f8")}}
    assert formats.loads(formats.dumps(packed)) == packed
    a, b = execute(nested), execute(packed)
    assert a["derivatives"]["values"] == b["derivatives"]["values"]
    for change, text in (
        ({"dtype": "u1"}, "dtype"),
        ({"b64": _ndarray.encode(np.array([[math.nan, 1.0]]), "f8")["b64"]}, "must be finite"),
        ({"extra": 1}, "isn't a field"),
    ):
        broken = job()
        broken["gradient"] = {
            "kind": "vjp",
            "cotangents": {"density": {**_ndarray.encode(values, "f8"), **change}},
        }
        with pytest.raises(FormatError, match=text):
            formats.dumps(broken)
        assert execute(broken)["error"]["code"] in ("invalid_job", "unsupported_field")


def test_numbers_past_float64_are_refused_as_invalid() -> None:
    for bad in ([[10**400, 0.0]], [[-(10**400), 0.0]]):
        doc = job()
        doc["gradient"] = {"kind": "vjp", "cotangents": {"density": bad}}
        with pytest.raises(FormatError, match="float64"):
            formats.loads(json.dumps(doc))
        assert execute(doc)["error"]["code"] == "invalid_job"
    text = json.dumps(job()).replace(
        '"gradient": null', '"gradient": {"kind": "vjp", "cotangents": {"density": [[1e400, 0]]}}'
    )
    with pytest.raises(FormatError, match="must be finite"):
        formats.loads(text)
    assert execute(text)["error"]["code"] == "invalid_job"
    doc = job()
    doc["metadata"] = {"big": [2**53 + 1]}
    with pytest.raises(FormatError, match="beyond ±2\\^53"):
        formats.dumps(doc)
    doc["metadata"] = {"big": [2**53, -(2**53), True]}
    assert formats.loads(formats.dumps(doc)) == doc
    deep: dict[str, Any] = {}
    inner = deep
    for _ in range(5000):
        inner["a"] = {}
        inner = inner["a"]
    doc["metadata"] = deep
    answer = execute(doc)
    assert answer["error"]["code"] == "invalid_job"
    assert "nested too deeply" in answer["error"]["message"]
