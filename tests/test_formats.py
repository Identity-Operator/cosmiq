"""The formats (plan §4.1, E5): cosmiq.schedule/1 and cosmiq.device/1 round-trip exactly,
the digest is stable and canonical, documents are strict, and the schemas match the models."""

import json
import math
import os
import re
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import Drive, FormatError, GlobalDrive, Register, Schedule, formats, pwc, pwl
from cosmiq._wire import ScheduleData
from cosmiq.devices import DeviceSpec, available, check, discretize, get
from cosmiq.emulator import NoiseModel
from cosmiq.formats import _canonical, _models
from reference._schedules import amplitude, batched, channel, detuning, schedule, with_channel

ROOT = Path(__file__).parent.parent


def same(a: ScheduleData, b: ScheduleData) -> bool:
    return (
        np.array_equal(a.positions, b.positions)
        and a.labels == b.labels
        and list(a.channels) == list(b.channels)
        and all(
            (c.name, c.kind, c.times, c.free)
            == (b.channels[n].name, b.channels[n].kind, b.channels[n].times, b.channels[n].free)
            and np.array_equal(c.values, b.channels[n].values)
            and c.values.dtype == np.float64
            for n, c in a.channels.items()
        )
        and (a.local_weights is None) == (b.local_weights is None)
        and (
            a.local_weights is None
            or b.local_weights is None
            or np.array_equal(a.local_weights, b.local_weights)
        )
        and a.device == b.device
        and a.batch_size == b.batch_size
    )


def _slots() -> ScheduleData:
    rows = [[0.0, 10.25, 3.0000000000000004, 0.0], [0.0, 1e-7, 15.707963267948966, 0.0]]
    data = batched(schedule(weights=[1.0, 0.123]), 2)
    return with_channel(data, replace(amplitude(values=rows), free=(False, True, True, False)))


def test_a_schedule_round_trips_exactly() -> None:
    for data in (schedule(), schedule(weights=[1.0, 0.5], device=None), _slots()):
        text = formats.dumps(data)
        back = formats.loads(text)
        assert isinstance(back, ScheduleData)
        assert same(back, data)
        assert formats.dumps(back) == text


def test_the_document_has_a_skeleton_slots_and_rows() -> None:
    doc = json.loads(formats.dumps(_slots()))
    assert doc["format"] == "cosmiq.schedule/1"
    skeleton = doc["skeleton"]
    assert skeleton["slots"] == ["amplitude.v[1]", "amplitude.v[2]"]
    assert skeleton["channels"][0]["values"] == [0, None, None, 0]
    assert skeleton["device"] == {"id": "cosmiq-ref-1", "capabilities_version": "2.0.0"}
    assert skeleton["conventions"] == "1"
    assert skeleton["register"] == {"positions": [[-3, 0], [3, 0]], "labels": ["q0", "q1"]}
    assert doc["rows"] == [[10.25, 3.0000000000000004], [1e-7, 15.707963267948966]]
    assert doc["jacobian"] is None
    assert doc["digest"] == formats.digest(_slots())


def test_an_unknown_device_has_no_version() -> None:
    doc = json.loads(formats.dumps(schedule(device="my-lab-qpu")))
    assert doc["skeleton"]["device"] == {"id": "my-lab-qpu", "capabilities_version": None}


def _with_device(text: str, device: dict[str, Any]) -> str:
    """The document `text` with another device section, and its digest made to match."""
    doc = json.loads(text)
    doc["skeleton"]["device"] = device
    doc["digest"] = _canonical.sha256(doc["skeleton"])
    return _canonical.encode(doc)


def test_a_document_keeps_its_capabilities_version() -> None:
    # N-8: loads used to keep only the id, so dumps rewrote the version and the digest.
    ours = formats.dumps(schedule())
    older = _with_device(ours, {"id": "cosmiq-ref-1", "capabilities_version": "1.0.0"})
    with pytest.warns(UserWarning, match=r"written for cosmiq-ref-1@1\.0\.0, but this cosmiq's "):
        back = formats.loads(older)
    assert isinstance(back, ScheduleData)
    assert back.capabilities_version == "1.0.0"
    assert formats.dumps(back) == older  # byte for byte, digest included
    assert formats.digest(back) == json.loads(older)["digest"]
    # A re-check against the limits in force is what loading an older document is for.
    assert check(back, get("cosmiq-ref-1")) == []
    # The local version, or a device that isn't bundled: kept, and nothing to warn about.
    for device in (
        {"id": "cosmiq-ref-1", "capabilities_version": "2.0.0"},
        {"id": "my-lab-qpu", "capabilities_version": "3.1.4"},
        {"id": "my-lab-qpu", "capabilities_version": None},
    ):
        text = _with_device(ours, device)
        loaded = formats.loads(text)
        assert isinstance(loaded, ScheduleData)
        assert loaded.capabilities_version == device["capabilities_version"]
        assert formats.dumps(loaded) == text
    # A bundled device without a version: which limits it was checked against is unknown.
    with pytest.raises(FormatError, match="'cosmiq-ref-1' without its capabilities_version"):
        formats.loads(_with_device(ours, {"id": "cosmiq-ref-1", "capabilities_version": None}))


def test_a_schedule_keeps_the_documents_capabilities_version() -> None:
    # L1: Schedule.from_data used to drop the version, so dumps wrote the local one, claiming
    # limits the schedule was never checked against.
    older = _with_device(
        formats.dumps(schedule()), {"id": "cosmiq-ref-1", "capabilities_version": "1.0.0"}
    )
    with pytest.warns(UserWarning, match="written for cosmiq-ref-1@1.0.0"):
        data = formats.loads(older)
    assert isinstance(data, ScheduleData)
    as_schedule = Schedule.from_data(data)
    assert as_schedule.capabilities_version == "1.0.0"
    assert as_schedule.to_data().capabilities_version == "1.0.0"
    assert formats.dumps(as_schedule) == older  # byte for byte
    # The emulator's document path (vjp) builds its schedule the same way.
    from cosmiq.emulator import _api

    leaves, _ = _api._leaf_slots(data)
    assert formats.dumps(leaves) == older
    # Discretising checks it against the limits in force, so it then carries their version;
    # a fresh schedule carries none, and dumps writes the bundled device's.
    rechecked, _ = discretize(as_schedule, get("cosmiq-ref-1"))
    assert rechecked.capabilities_version == "2.0.0"
    assert Schedule.from_data(schedule()).capabilities_version is None


def test_the_output_is_canonical() -> None:
    text = formats.dumps(_slots())
    assert text == _canonical.encode(json.loads(text))
    assert " " not in text.replace("cosmiq-ref-1", "")  # no insignificant whitespace
    assert '"rows":[[10.25,3.0000000000000004],[1e-7,15.707963267948966]]' in text
    pretty = formats.dumps(_slots(), indent=2)
    assert pretty.startswith('{\n  "digest": "sha256:')
    assert formats.dumps(formats.loads(pretty)) == text


def test_the_digest_is_stable_and_ignores_the_rows() -> None:
    assert formats.digest(schedule()) == (
        "sha256:7b348a204e97bc1de1147ada211a1e95abaae7812f36014bed0395303b963247"
    )


def test_a_digest_changes_with_the_skeleton_only() -> None:
    base = formats.digest(_slots())
    rows = [[0.0, 1.0, 2.0, 0.0], [0.0, 3.0, 4.0, 0.0]]
    other = _slots()
    moved = replace(amplitude(values=rows), free=other.channels["amplitude"].free)
    assert formats.digest(with_channel(other, moved)) == base
    assert formats.digest(with_channel(other, detuning(values=[[-9.0, 10.0]] * 2))) != base
    assert formats.digest(schedule(device=None)) != formats.digest(schedule())


def test_every_bundled_device_round_trips() -> None:
    for name in available():
        spec = get(name)
        text = formats.dumps(spec)
        back = formats.loads(text)
        assert back == spec
        assert json.loads(text)["spec_format"] == "cosmiq.device/1"
    with pytest.raises(TypeError, match="not a DeviceSpec"):
        formats.dumps(get("cosmiq-ref-1"), jacobian_wrt={})


def test_device_documents_are_strict() -> None:
    # E-m1: no number from a string, no integer from a bool or a float; a JSON integer still
    # counts as a float (the canonical encoding writes 5.0 as 5).
    doc = json.loads(formats.dumps(get("cosmiq-ref-1")))
    assert doc["timing"]["max_duration"] == 5
    assert isinstance(doc["timing"]["max_duration"], int)
    for path, value in [("half_width", "75"), ("max_atoms", True), ("max_atoms", 2.0)]:
        bad = json.loads(json.dumps(doc))
        bad["geometry"][path] = value
        with pytest.raises(FormatError, match=f"geometry.{path}"):
            formats.loads(json.dumps(bad))
    doc["geometry"]["half_width"] = 37
    spec = formats.loads(json.dumps(doc))
    assert isinstance(spec, DeviceSpec)
    assert spec.geometry.half_width == 37.0


def test_device_documents_round_trip_byte_for_byte() -> None:
    for name in available():
        text = formats.dumps(get(name))
        assert formats.dumps(formats.loads(text)) == text
        assert '"valid_from":"2026-10-31T00:00:00Z"' in text
        # DeviceSpec reads the same text directly too (the registry loads its files so).
        assert DeviceSpec.model_validate_json(text) == get(name)


def _device(change: Any) -> str:
    doc = json.loads(formats.dumps(get("cosmiq-ref-1")))
    change(doc["calibration"])
    return json.dumps(doc)


def test_the_calibration_dates_are_parsed_in_utc() -> None:
    spec = formats.loads(_device(lambda c: c.update(valid_from="2026-10-25T02:00:00+02:00")))
    assert isinstance(spec, DeviceSpec)
    assert spec.calibration.valid_from == datetime(2026, 10, 25, tzinfo=UTC)
    assert spec.calibration.valid_from.tzinfo is UTC
    until = formats.loads(_device(lambda c: c.update(valid_until="2026-11-01T00:00Z")))
    assert isinstance(until, DeviceSpec)
    assert until.calibration.valid_until == datetime(2026, 11, 1, tzinfo=UTC)
    assert '"valid_until":"2026-11-01T00:00:00Z"' in formats.dumps(until)


def test_calibration_units_may_spell_micro_with_mu() -> None:
    # cosmiq's own messages write µs and µm, so a spec may too: the micro sign or the Greek mu.
    def micro(c: dict[str, Any]) -> None:
        c["values"]["coherence.t1_rydberg"]["unit"] = "\u00b5s"
        c["values"]["thermal.position_sigma"]["unit"] = "\u03bcm"

    spec = formats.loads(_device(micro))
    assert isinstance(spec, DeviceSpec)
    assert spec.calibration.values["coherence.t1_rydberg"].unit == "\u00b5s"  # kept as written


def test_the_schema_lists_the_calibration_keys() -> None:
    values = formats.schema("device")["$defs"]["Calibration"]["properties"]["values"]
    assert values["propertyNames"]["enum"] == sorted(NoiseModel.KEYS)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(valid_from="2026-10-25T00:00:00"), "has no time zone; end it with Z"),
        (lambda c: c.update(valid_from="25/10/2026"), "'25/10/2026' is not an ISO 8601 date"),
        (lambda c: c.update(valid_from=1761350400), "an ISO 8601 date and time.*not int"),
        (lambda c: c.update(valid_until="2026-10-24T00:00:00Z"), "valid_until must be after"),
        (
            lambda c: c["values"].update(
                {"spam.false_postive": c["values"]["spam.false_positive"]}
            ),
            "unknown calibration key 'spam.false_postive'; did you mean 'spam.false_positive'",
        ),
        (
            lambda c: c["values"].update(nonsense={"value": 1.0, "unit": "x"}),
            "unknown calibration key 'nonsense'; see NoiseModel.KEYS",
        ),
        (
            lambda c: c["values"]["thermal.doppler_sigma"].update(unit="kHz"),
            "'thermal.doppler_sigma' is in 'kHz', but cosmiq reads it in 'rad/us'",
        ),
        (
            lambda c: c["values"]["spam.false_negative"].update(value=7.0),
            r"'spam.false_negative' is 7.0, outside \[0, 1\] probability",
        ),
        (
            lambda c: c["values"]["laser.waist"].update(value=0.0),
            r"'laser.waist' is 0.0, outside \(0, ∞\) um",
        ),
        (
            lambda c: c["values"]["laser.amplitude_sigma"].update(value=-0.1),
            r"'laser.amplitude_sigma' is -0.1, outside \[0, ∞\) relative",
        ),
    ],
)
def test_calibrations_use_known_keys_units_and_ranges(change: Any, message: str) -> None:
    # A typo in a key would otherwise mean "no noise of that kind", silently.
    with pytest.raises(FormatError, match=message):
        formats.loads(_device(change))


def _doc(data: ScheduleData | None = None) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(formats.dumps(data or _slots()))
    return result


def _redigest(doc: dict[str, Any]) -> str:
    doc["digest"] = _canonical.sha256(doc["skeleton"])
    return json.dumps(doc)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[1, 2]", "a JSON object"),
        ("{", "not valid JSON"),
        ('{"format": "cosmiq.schedule/1", "rows": [[NaN]]}', "NaN"),
        ('{"format": "cosmiq.schedule/1", "rows": [[Infinity]]}', "Infinity"),
        ('{"a": 1, "a": 2}', "appears twice"),
        ('{"format": "cosmiq.schedule/2"}', "unknown format 'cosmiq.schedule/2'"),
        ('{"spec_format": "cosmiq.device/1"}', "not a valid document"),
        ("[" * 100_000 + "]" * 100_000, "not valid JSON"),
    ],
)
def test_loads_rejects_bad_json(text: str, message: str) -> None:
    with pytest.raises(FormatError, match=re.escape(message)):
        formats.loads(text)


def test_loads_needs_a_string() -> None:
    with pytest.raises(FormatError, match="expected a JSON string"):
        formats.loads(b"{}")  # type: ignore[arg-type]


def test_loads_has_a_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(formats, "MAX_DOCUMENT_CHARS", 10)
    with pytest.raises(FormatError, match="longer than 10 characters"):
        formats.loads(formats.dumps(schedule()))


def _mutated(change: Any) -> str:
    doc = _doc()
    change(doc)
    return _redigest(doc)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["skeleton"].update(noise=1), "Extra inputs are not permitted"),
        (lambda d: d["skeleton"]["channels"][0].update(scale=2), "Extra inputs are not permitted"),
        (lambda d: d["skeleton"].update(conventions="2"), "conventions '2'"),
        (lambda d: d["skeleton"]["channels"].reverse(), "in the order"),
        (lambda d: d["skeleton"].update(local_weights=None), "local_weights is present"),
        (lambda d: d["skeleton"].update(slots=["amplitude.v[2]", "amplitude.v[1]"]), "slot table"),
        (lambda d: d["skeleton"]["register"]["labels"].pop(), "one label per position"),
        (lambda d: d["rows"][0].pop(), "every row must have 2 values"),
        (lambda d: d["rows"][0].__setitem__(0, "1.5"), "valid number"),
        (lambda d: d["skeleton"]["channels"][0]["times"].pop(), "must have shape (2, 3)"),
        (lambda d: d["skeleton"]["register"]["positions"][0].append(0.0), "at most 2 items"),
        # The structural checks a Schedule keeps (E-M1), with the digest recomputed.
        (lambda d: d["skeleton"]["register"].update(labels=["q0", "q0"]), "'q0' is used twice"),
        (
            lambda d: d["skeleton"]["register"].update(positions=[[0.0, 0.0], [0.0, 0.0]]),
            "atoms q0 and q1 are both at (0.0, 0.0) µm",
        ),
        (
            lambda d: d["skeleton"]["channels"][0].update(times=[0.0, 0.9, 0.1, 1.0]),
            "amplitude: [RT] breakpoint times must increase strictly",
        ),
        (
            lambda d: d["skeleton"]["channels"][0].update(times=[0.05, 0.1, 0.9, 1.0]),
            "amplitude: [RT] breakpoint times must start at 0",
        ),
        (
            lambda d: d["skeleton"]["channels"][1].update(times=[0.0, 2.0]),
            "[R15] every channel must end at the same time",
        ),
        (
            lambda d: d["skeleton"]["channels"][0].update(kind="pwc"),
            "[R16] the amplitude channel must be pwl, got 'pwc'",
        ),
    ],
)
def test_loads_rejects_bad_documents(change: Any, message: str) -> None:
    with pytest.raises(FormatError, match=re.escape(message)):
        formats.loads(_mutated(change))


def test_loads_leaves_device_rules_to_the_check() -> None:
    # Weights outside [0, 1] are a device rule (R18), not a structural one.
    doc = _doc(schedule(weights=[1.0, 0.5]))
    doc["skeleton"]["local_weights"] = [2.0, -1.0]
    data = formats.loads(_redigest(doc))
    assert isinstance(data, ScheduleData)
    assert {v.rule for v in check(data, get("cosmiq-ref-1"))} == {"R18"}


def test_unknown_envelope_fields_are_ignored() -> None:
    doc = _doc()
    doc["comment"] = "made by hand"
    doc["metadata"] = {"anything": [1, "two"]}
    back = formats.loads(json.dumps(doc))
    assert isinstance(back, ScheduleData)
    assert same(back, _slots())


def test_the_digest_must_match() -> None:
    doc = _doc()
    doc["skeleton"]["channels"][1]["values"][0] = -9.0
    with pytest.raises(FormatError, match="digest doesn't match"):
        formats.loads(json.dumps(doc))


def test_rows_times_slots_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    text = formats.dumps(_slots())
    monkeypatch.setattr("cosmiq.formats._document.MAX_ROW_VALUES", 3)
    with pytest.raises(FormatError, match="above the limit of 3"):
        formats.loads(text)


def test_a_row_is_capped_at_the_slot_limit() -> None:
    # E-m2: a huge row is refused while it's validated, not after a full copy of it.
    doc = _doc()
    doc["rows"][0] = [0.0] * (_models.MAX_SLOTS + 1)
    with pytest.raises(FormatError, match=f"at most {_models.MAX_SLOTS} items"):
        formats.loads(json.dumps(doc))
    rows = formats.schema("schedule")["properties"]["rows"]
    assert rows["items"]["maxItems"] == _models.MAX_SLOTS


def test_dumps_refuses_what_it_cant_write() -> None:
    with pytest.raises(TypeError, match="expected a Schedule or a DeviceSpec"):
        formats.dumps({"not": "a schedule"})
    with pytest.raises(TypeError, match="needs the Schedule"):
        formats.dumps(schedule(), jacobian_wrt={})
    with pytest.raises(TypeError, match="expected a Schedule"):
        formats.digest("schedule")  # type: ignore[arg-type]
    varying = batched(schedule(), 2)
    varying = with_channel(varying, detuning(values=[[-10.0, 10.0], [-9.0, 10.0]]))
    with pytest.raises(FormatError, match=re.escape("detuning.v[0] is fixed (not free) but")):
        formats.dumps(varying)
    with pytest.raises(FormatError, match="finite"):
        formats.dumps(with_channel(schedule(), amplitude(values=[0.0, math.nan, 1.0, 0.0])))
    with pytest.raises(FormatError, match=r"\[RF\] atom q0 has a non-finite position"):
        formats.dumps(schedule(positions=[[math.inf, 0.0], [6.0, 0.0]]))
    with pytest.raises(FormatError, match=r"\[RT\] breakpoint times must increase"):
        formats.dumps(with_channel(schedule(), amplitude(times=[0.0, 0.9, 0.1, 1.0])))
    with pytest.raises(FormatError, match="'q1' is used twice"):
        formats.digest(schedule(labels=["q1", "q1"]))
    too_long = with_channel(
        schedule(), channel("detuning", np.linspace(0, 1, 10_002).tolist(), [0.0] * 10_002)
    )
    with pytest.raises(FormatError, match="can't be written"):
        formats.dumps(too_long)


# --- the Jacobian ---------------------------------------------------------------------------


def _program(omega: torch.Tensor, delta: torch.Tensor) -> Schedule:
    drive = GlobalDrive(
        amplitude=pwl([0.0, 0.1, 0.9, 1.0], [0.0, omega, omega, 0.0]),
        detuning=pwl([0.0, 1.0], [delta[0], delta[1]]),
        phase=pwc([0.0, 1.0], [0.0]),
    )
    return Schedule.from_drive(Register([[-3.0, 0.0], [3.0, 0.0]]), Drive(drive))


def _params() -> dict[str, torch.Tensor]:
    return {
        "omega": torch.tensor(9.0, dtype=torch.float64, requires_grad=True),
        "delta": torch.tensor([-3.0, 4.0], dtype=torch.float64, requires_grad=True),
    }


def _jacobian(text: str) -> dict[str, Any]:
    section: dict[str, Any] = json.loads(text)["jacobian"]
    return section


def _dense(matrix: dict[str, list[Any]], shape: tuple[int, int]) -> np.ndarray[Any, Any]:
    out = np.zeros(shape)
    out[matrix["rows"], matrix["columns"]] = matrix["values"]
    return out


def test_a_pwl_of_raw_parameters_is_affine() -> None:
    p = _params()
    schedule_ = _program(2 * p["omega"] + 1.0, p["delta"] / 2.0 - p["delta"].mean() * 0)
    jac = _jacobian(formats.dumps(schedule_, jacobian_wrt=p, assume_affine=True))
    assert jac["parameters"] == ["omega", "delta[0]", "delta[1]"]
    assert jac["affine"] is True
    assert jac["per_row"] is None
    matrix = _dense(jac["matrix"], (4, 3))
    assert matrix.tolist() == [[2, 0, 0], [2, 0, 0], [0, 0.5, 0], [0, 0, 0.5]]
    rows = np.asarray(json.loads(formats.dumps(schedule_))["rows"][0])
    theta = np.asarray(jac["values"])
    assert np.allclose(np.asarray(jac["intercept"]) + matrix @ theta, rows, rtol=0, atol=1e-15)


def _affine_parts(jac: dict[str, Any], width: int) -> tuple[Any, Any, Any]:
    matrix = _dense(jac["matrix"], (width, len(jac["parameters"])))
    return np.asarray(jac["intercept"]), matrix, np.asarray(jac["values"])


def test_an_on_grid_discretised_schedule_is_affine_with_the_continuous_intercept() -> None:
    # Ω = 9 and Δ = (-3, 4) are on the device's grids: rounding moves no free slot.
    p = _params()
    rounded, _ = discretize(_program(p["omega"], p["delta"]), get("cosmiq-ref-1"))
    text = formats.dumps(rounded, jacobian_wrt=p, assume_affine=True)
    jac = _jacobian(text)
    assert jac["affine"] is True
    intercept, matrix, theta = _affine_parts(jac, 4)
    rows = np.asarray(json.loads(text)["rows"][0])
    assert np.array_equal(intercept + matrix @ theta, rows)  # s₀ + Jθ reproduces the rows
    # ... and at other parameters gives the continuous schedule, which the server discretises.
    other = torch.tensor([7.25, -1.5, 2.125], dtype=torch.float64)
    fresh = _program(other[0], other[1:]).to_data()
    expected = [*fresh.channels["amplitude"].values[0, 1:3], *fresh.channels["detuning"].values[0]]
    assert np.allclose(intercept + matrix @ other.numpy(), expected, rtol=0, atol=1e-15)


def test_a_slot_that_rounding_moved_drops_affine() -> None:
    p = _params()
    rounded, _ = discretize(_program(p["omega"] * 1.00001, p["delta"]), get("cosmiq-ref-1"))
    jac = _jacobian(formats.dumps(rounded, jacobian_wrt=p, assume_affine=True))
    assert jac["affine"] is False
    assert len(jac["per_row"]) == 1
    # Rounding a fixed value doesn't matter: it's the same at every θ.
    fixed = _program(p["omega"], p["delta"])
    shifted = replace(
        fixed.channels["amplitude"],
        values=torch.cat([fixed.channels["amplitude"].values[:, :3], torch.full((1, 1), 1e-4)], 1),
    )
    moved_fixed = replace(fixed, channels={**fixed.channels, "amplitude": shifted})
    rounded, _ = discretize(moved_fixed, get("cosmiq-ref-1"))
    assert _jacobian(formats.dumps(rounded, jacobian_wrt=p, assume_affine=True))["affine"] is True


@pytest.mark.parametrize(
    "make",
    [
        lambda p: _program(torch.sigmoid(p["omega"]), p["delta"]),
        lambda p: _program(p["omega"] * p["omega"], p["delta"]),
        lambda p: _program(1.0 / p["omega"], p["delta"]),
        lambda p: _program(torch.tensor(2.0, dtype=torch.float64) / p["omega"], p["delta"]),
        lambda p: _program(p["omega"], p["delta"] * p["delta"][0]),
    ],
    ids=["sigmoid", "square", "reciprocal", "quotient", "product"],
)
def test_nonlinear_maps_are_not_affine(make: Any) -> None:
    p = _params()
    jac = _jacobian(formats.dumps(make(p), jacobian_wrt=p, assume_affine=True))
    assert jac["affine"] is False
    assert jac["matrix"] is None
    assert len(jac["per_row"]) == 1


def test_a_batched_input_gives_one_jacobian_per_row() -> None:
    p = _params()
    x = torch.tensor([0.0, 1.0], dtype=torch.float64)
    jac = _jacobian(
        formats.dumps(_program(p["omega"] + x, p["delta"]), jacobian_wrt=p, assume_affine=True)
    )
    assert jac["affine"] is False  # the intercept differs between rows
    assert len(jac["per_row"]) == 2
    assert _dense(jac["per_row"][1], (4, 3))[0].tolist() == [1, 0, 0]


def test_a_nonlinear_branch_without_parameters_is_ignored() -> None:
    p = _params()
    x = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    jac = _jacobian(
        formats.dumps(
            _program(p["omega"] + torch.sin(x), p["delta"]), jacobian_wrt=p, assume_affine=True
        )
    )
    assert jac["affine"] is True


def test_intermediate_tensors_and_tensors_without_gradients() -> None:
    p = _params()
    hidden = torch.exp(p["omega"])  # not affine in omega, but affine in itself
    schedule_ = _program(hidden * 1.0, p["delta"])
    jac = _jacobian(
        formats.dumps(schedule_, jacobian_wrt={"h": hidden, "w": p["delta"]}, assume_affine=True)
    )
    assert jac["parameters"] == ["h", "w[0]", "w[1]"]
    assert jac["affine"] is True
    assert _dense(jac["matrix"], (4, 3))[:, 0].tolist() == [1, 1, 0, 0]
    frozen = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    with pytest.raises(FormatError, match=r"jacobian_wrt\['w'\] doesn't require grad"):
        formats.dumps(schedule_, jacobian_wrt={"h": hidden, "w": frozen})
    none = _jacobian(
        formats.dumps(
            _program(torch.tensor(9.0), torch.tensor([1.0, 2.0])),
            jacobian_wrt={},
            assume_affine=True,
        )
    )
    assert none["parameters"] == []
    assert none["affine"] is True


def test_jacobian_wrt_must_hold_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    p = _params()
    with pytest.raises(TypeError, match="must be a tensor"):
        formats.dumps(_program(p["omega"], p["delta"]), jacobian_wrt={"omega": 1.0})  # type: ignore[dict-item]
    monkeypatch.setattr("cosmiq.formats._jacobian.MAX_PARAMETERS", 2)
    with pytest.raises(FormatError, match="above the limit of 2"):
        formats.dumps(_program(p["omega"], p["delta"]), jacobian_wrt=p)


def test_the_jacobian_is_per_row_unless_affine_is_assumed() -> None:
    # E-M3: an affine graph at one θ doesn't make the map affine, so by default cosmiq
    # writes what it knows, the Jacobian at this θ.
    p = _params()
    schedule_ = _program(2 * p["omega"] + 1.0, p["delta"])
    jac = _jacobian(formats.dumps(schedule_, jacobian_wrt=p))
    assert jac["affine"] is False
    assert (jac["matrix"], jac["intercept"], jac["values"]) == (None, None, None)
    (only,) = jac["per_row"]
    assumed = _jacobian(formats.dumps(schedule_, jacobian_wrt=p, assume_affine=True))
    assert only == assumed["matrix"]
    with pytest.raises(TypeError, match="pass jacobian_wrt too"):
        formats.dumps(schedule_, assume_affine=True)
    with pytest.raises(TypeError, match="True or False, not str"):
        formats.dumps(schedule_, jacobian_wrt=p, assume_affine="yes")  # type: ignore[arg-type]


def test_plain_python_control_flow_is_invisible_to_the_graph_check() -> None:
    # min(w, cap) picks a tensor without a graph node: at w = 5 the slots look like w, so
    # with the promise (here a false one) J = 1 and s₀ = 0, which is wrong at w = 10.
    # Without assume_affine, the document makes no claim beyond this θ.
    w = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
    capped = min(w, torch.tensor(8.0, dtype=torch.float64))
    schedule_ = _program(capped, torch.tensor([1.0, 2.0], dtype=torch.float64))
    assert _jacobian(formats.dumps(schedule_, jacobian_wrt={"w": w}))["affine"] is False
    trusted = _jacobian(formats.dumps(schedule_, jacobian_wrt={"w": w}, assume_affine=True))
    assert trusted["affine"] is True
    intercept, matrix, _ = _affine_parts(trusted, 4)  # Ω's two slots, then Δ's two
    assert (intercept + matrix @ [10.0])[:2].tolist() == [10.0, 10.0]  # the real Ω: 8, 8


def test_a_document_with_a_jacobian_loads() -> None:
    p = _params()
    for schedule_ in (_program(p["omega"], p["delta"]), _program(p["omega"] ** 2, p["delta"])):
        for assume_affine in (False, True):
            text = formats.dumps(schedule_, jacobian_wrt=p, assume_affine=assume_affine)
            assert isinstance(formats.loads(text), ScheduleData)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda j: j.update(matrix=None), "needs matrix, intercept and values"),
        (lambda j: j.update(per_row=[j["matrix"]]), "one matrix, not per_row"),
        (lambda j: j["intercept"].pop(), "one value per slot"),
        (lambda j: j.update(affine=False), "per_row matrices only"),
        (lambda j: j.update(affine=False, matrix=None, per_row=[]), "one matrix per row"),
        (lambda j: j["matrix"]["values"].pop(), "as many rows, columns and values"),
        (lambda j: j["matrix"]["columns"].__setitem__(0, 7), "outside [n_slots x n_parameters]"),
        # E-m6: no entry twice, so a reader never has to guess (sum? last one wins?).
        (lambda j: j["parameters"].__setitem__(1, "omega"), "parameter is named twice"),
        (
            lambda j: [j["matrix"][key].append(j["matrix"][key][0]) for key in j["matrix"]],
            "one (slot, parameter) entry twice",
        ),
        (
            lambda j: j.update(
                affine=False,
                matrix=None,
                intercept=None,
                values=None,
                per_row=[{"rows": [0, 0], "columns": [1, 1], "values": [1.0, 2.0]}],
            ),
            "one (slot, parameter) entry twice",
        ),
    ],
)
def test_bad_jacobians_are_rejected(change: Any, message: str) -> None:
    p = _params()
    doc = json.loads(
        formats.dumps(_program(p["omega"], p["delta"]), jacobian_wrt=p, assume_affine=True)
    )
    change(doc["jacobian"])
    with pytest.raises(FormatError, match=re.escape(message)):
        formats.loads(json.dumps(doc))


# --- schemas ---------------------------------------------------------------------------------


def test_schema() -> None:
    assert formats.schema("schedule")["title"] == "ScheduleDocument"
    assert formats.schema("device")["title"] == "DeviceSpec"
    with pytest.raises(ValueError, match="kind must be"):
        formats.schema("shots")  # type: ignore[arg-type]
    skeleton = formats.schema("schedule")["$defs"]["Skeleton"]
    assert skeleton["additionalProperties"] is False
    assert "register" in skeleton["properties"]
    rows = formats.schema("schedule")["properties"]["rows"]
    assert rows["maxItems"] == _models.MAX_ROWS


def _locked(package: str) -> str | None:
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    match = re.search(rf'\[\[package\]\]\nname = "{package}"\nversion = "([^"]+)"', lock)
    return match.group(1) if match else None


@pytest.mark.skipif(
    _locked("pydantic") != version("pydantic"),
    reason="the schema text depends on pydantic's version: checked in the locked job only",
)
@pytest.mark.parametrize("kind", ["schedule", "device", "job", "result"])
def test_the_committed_schemas_match_the_models(kind: str) -> None:
    path = ROOT / "schemas" / f"{kind}-1.json"
    text = json.dumps(formats.schema(kind), indent=2, sort_keys=True, ensure_ascii=False) + "\n"  # type: ignore[arg-type]
    if os.environ.get("COSMIQ_UPDATE_SCHEMAS") == "1":  # pragma: no cover
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == text, (
        f"{path.name} is out of date: rerun with COSMIQ_UPDATE_SCHEMAS=1 and commit it"
    )


def test_device_spec_is_the_device_format() -> None:
    assert isinstance(formats.loads(formats.dumps(get("cosmiq-ref-1-ideal"))), DeviceSpec)


def test_the_canonical_encoder() -> None:
    assert _canonical.number(1e-6) == "0.000001"
    assert _canonical.number(1e-7) == "1e-7"
    assert _canonical.number(1e21) == "1e+21"
    assert _canonical.number(-0.0) == "0"
    assert _canonical.number(2.5) == "2.5"
    assert _canonical.encode({"b": [1, 2.0, None, True, False], "a": "é\n"}) == (
        '{"a":"é\\n","b":[1,2,null,true,false]}'
    )
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="not a JSON number"):
            _canonical.number(bad)
    with pytest.raises(TypeError, match="keys must be strings"):
        _canonical.encode({1: 2})
    with pytest.raises(TypeError, match="can't encode set"):
        _canonical.encode({1, 2})


# RFC 8785 Appendix B: IEEE 754 doubles by their bits, and their canonical text.
RFC8785_NUMBERS = [
    ("0000000000000000", "0"),
    ("8000000000000000", "0"),
    ("0000000000000001", "5e-324"),
    ("8000000000000001", "-5e-324"),
    ("7fefffffffffffff", "1.7976931348623157e+308"),
    ("ffefffffffffffff", "-1.7976931348623157e+308"),
    ("4340000000000000", "9007199254740992"),
    ("c340000000000000", "-9007199254740992"),
    ("4430000000000000", "295147905179352830000"),
    ("44b52d02c7e14af5", "9.999999999999997e+22"),
    ("44b52d02c7e14af6", "1e+23"),
    ("44b52d02c7e14af7", "1.0000000000000001e+23"),
    ("444b1ae4d6e2ef4e", "999999999999999700000"),
    ("444b1ae4d6e2ef4f", "999999999999999900000"),
    ("444b1ae4d6e2ef50", "1e+21"),
    ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"),
    ("3eb0c6f7a0b5ed8d", "0.000001"),
    ("41b3de4355555553", "333333333.3333332"),
    ("41b3de4355555554", "333333333.33333325"),
    ("41b3de4355555555", "333333333.3333333"),
    ("41b3de4355555556", "333333333.3333334"),
    ("41b3de4355555557", "333333333.33333343"),
    ("becbf647612f3696", "-0.0000033333333333333333"),
    ("43143ff3c1cb0959", "1424953923781206.2"),
]


@pytest.mark.parametrize(("bits", "text"), RFC8785_NUMBERS)
def test_numbers_are_rfc_8785s(bits: str, text: str) -> None:
    import struct

    (value,) = struct.unpack(">d", bytes.fromhex(bits))
    assert _canonical.number(value) == text


def test_keys_sort_by_utf16_code_units_as_rfc_8785_says() -> None:
    """RFC 8785 §3.2.3's example: U+1F600 (a surrogate pair, 0xD83D...) sorts before U+FB33,
    though its code point is higher."""
    document = {
        "€": "Euro Sign",
        "\r": "Carriage Return",
        "דּ": "Hebrew Letter Dalet With Dagesh",
        "1": "One",
        "\U0001f600": "Emoji: Grinning Face",
        "\u0080": "Control",
        "ö": "Latin Small Letter O With Diaeresis",
    }
    expected = ["\r", "1", "\u0080", "ö", "€", "\U0001f600", "דּ"]
    assert list(json.loads(_canonical.encode(document))) == expected
    assert _canonical.encode({"￿": 1, "\U0001f600": 2}) == '{"\U0001f600":2,"￿":1}'


def test_signed_documents_refuse_what_javascript_cant_hold() -> None:
    assert _canonical.encode({"n": 2**60}) == '{"n":1152921504606846976}'
    for bad in ({"n": 2**53 + 1}, [-(2**53) - 1], {"s": "\udc00"}, {"\udc00": 1}):
        with pytest.raises(ValueError):  # noqa: PT011 (an integer's, or UnicodeEncodeError)
            _canonical.encode(bad, signed=True)
    assert _canonical.encode({"n": 2**53}, signed=True) == '{"n":9007199254740992}'
    assert _canonical.sha256({"a": 1}, signed=True) == _canonical.sha256({"a": 1})
