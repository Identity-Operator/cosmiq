"""The bundled reference devices (plan §6, E10): they load, validate, and differ only where
intended."""

import json
import math
from datetime import UTC, datetime
from importlib import resources
from typing import Any

import pytest

from cosmiq.devices import DeviceSpec, available, get, strictest
from cosmiq.devices._registry import STRICT_ID, envelope

DISCLAIMER = (
    "a synthetic reference device built from published averages; it does not model any "
    "vendor's machine"
)
REF = "cosmiq-ref-1"


def _raw(name: str) -> dict[str, Any]:
    text = resources.files("cosmiq.devices").joinpath(f"data/{name}.json").read_text("utf-8")
    data: dict[str, Any] = json.loads(text)
    return data


def _leaves(tree: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_leaves(value, f"{path}."))
        else:
            out[path] = value
    return out


def test_the_three_reference_devices_are_bundled() -> None:
    assert available() == ["cosmiq-ref-1", "cosmiq-ref-1-future", "cosmiq-ref-1-ideal"]
    for name in available():
        spec = get(name)
        assert isinstance(spec, DeviceSpec)
        assert spec.device.id == name
        assert spec.ref == f"{name}@1.0.0"
        assert DISCLAIMER in spec.device.description
        assert spec.calibration.id.startswith(f"{name}/")
        assert spec.calibration.valid_from == datetime(2026, 10, 25, tzinfo=UTC)


def test_get_names_the_available_devices() -> None:
    with pytest.raises(KeyError, match="available: cosmiq-ref-1, cosmiq-ref-1-future"):
        get("aquila")
    assert get(REF) == get(REF)


def test_callers_get_their_own_copies() -> None:
    # m3: the dicts inside a frozen spec are still mutable, so nobody may share them.
    mine = get(REF)
    mine.provenance["species.c6"] = "changed"
    mine.calibration.values.clear()
    assert get(REF).provenance["species.c6"] != "changed"
    assert len(get(REF).calibration.values) == 18
    assert get(REF) is not get(REF)
    envelope = strictest()
    envelope.provenance.clear()
    assert strictest().provenance


def test_the_stored_limits_are_exact() -> None:
    spec = get(REF)
    amplitude = spec.analog.rydberg_global.amplitude
    detuning = spec.analog.rydberg_global.detuning
    local = spec.analog.rydberg_local
    assert local is not None
    assert amplitude.max == 15.707963267948966 == 2 * math.pi * 2.5
    assert detuning.max == 125.66370614359172 == 2 * math.pi * 20 == -detuning.min
    assert local.min == -125.66370614359172
    assert local.max == 0.0
    assert spec.species.c6 == 5420158.53
    assert spec.species.c6_source == "Pulser's table, n = 70, computed with ARC"
    assert (spec.geometry.half_width, spec.geometry.half_height) == (37.5, 37.5)
    assert spec.geometry.max_atoms == 100
    assert spec.geometry.min_spacing == 5.0
    assert spec.geometry.position_resolution == 0.05
    assert (spec.timing.clock_period, spec.timing.min_segment) == (0.004, 0.052)
    assert spec.timing.max_duration == 6.0
    assert (amplitude.slew_max, detuning.slew_max, local.slew_max) == (200.0, 2000.0, 1000.0)
    assert (amplitude.resolution, detuning.resolution, local.resolution) == (1e-3, 1e-6, 1e-6)
    assert spec.analog.rydberg_global.phase.resolution == 1e-6
    assert (spec.analog.rydberg_global.phase.min, spec.analog.rydberg_global.phase.max) == (
        -50.0,
        50.0,
    )
    assert local.max_sites == 100
    # R13 is a whole number of clock periods, so rounding never shortens it.
    assert spec.timing.min_segment / spec.timing.clock_period == pytest.approx(13)


def test_every_limit_records_its_provenance() -> None:
    for name in available():
        raw = _raw(name)
        limits = _leaves({key: raw[key] for key in ("geometry", "timing", "analog")})
        limits = {path: value for path, value in limits.items() if path != "geometry.dimensions"}
        provenance = raw["provenance"]
        assert set(limits) | {"species.c6", "calibration"} == set(provenance), name
        assert all(text.strip() for text in provenance.values())


def test_the_variants_differ_only_where_intended() -> None:
    ref, ideal, future = (
        _raw(n) for n in ("cosmiq-ref-1", "cosmiq-ref-1-ideal", "cosmiq-ref-1-future")
    )
    for variant in (ideal, future):
        for section in ("spec_format", "species", "geometry", "timing", "analog"):
            assert variant[section] == ref[section]
        assert {k: v for k, v in variant["provenance"].items() if k != "calibration"} == {
            k: v for k, v in ref["provenance"].items() if k != "calibration"
        }
    assert ideal["calibration"]["values"] == {}

    before, after = ref["calibration"]["values"], future["calibration"]["values"]
    assert set(before) == set(after)
    for key, entry in before.items():
        old, new = entry["value"], after[key]["value"]
        assert after[key]["unit"] == entry["unit"]
        if key == "coherence.t1_rydberg":
            assert new == 2 * old
        elif key.startswith("ramp."):
            assert 1 - new == pytest.approx((1 - old) / 2)
        elif key == "laser.waist":
            assert new == old
        else:
            assert new == old / 2, key


def test_every_calibration_value_has_a_unit_and_a_source() -> None:
    values = get(REF).calibration.values
    assert len(values) == 18
    for entry in values.values():
        assert entry.unit
        assert entry.source


def test_the_strict_envelope() -> None:
    env = strictest()
    ref = get(REF)
    assert env.device.id == STRICT_ID
    assert env == strictest()
    assert env is not strictest()
    # The bundled devices share their limits, so the envelope is cosmiq-ref-1's limits.
    for section in ("geometry", "timing", "analog", "species"):
        assert getattr(env, section) == getattr(ref, section)
    assert "cosmiq-ref-1@1.0.0" in env.device.description


def test_the_envelope_takes_every_limit_at_once() -> None:
    ref = get(REF)
    raw = ref.model_dump()
    raw["device"]["id"] = "wide"
    raw["geometry"].update(max_atoms=10, half_width=50.0, min_spacing=4.0, requires_layout=True)
    raw["timing"].update(clock_period=0.001, max_duration=4.0)
    raw["analog"]["rydberg_global"]["amplitude"].update(max=10.0, start_end_zero=False)
    raw["analog"]["rydberg_global"]["detuning"].update(min=-200.0, max=10.0)
    raw["analog"]["rydberg_global"]["phase"].update(min=-1.0)
    raw["analog"]["rydberg_local"].update(min=-1.0, max_sites=3)
    other = DeviceSpec.model_validate(raw)
    env = envelope([ref, other])
    assert env.geometry.max_atoms == 10
    assert env.geometry.half_width == 37.5
    assert env.geometry.min_spacing == 5.0
    assert env.geometry.requires_layout is True
    assert env.timing.clock_period == 0.004
    assert env.timing.max_duration == 4.0
    assert env.analog.rydberg_global.amplitude.max == 10.0
    assert env.analog.rydberg_global.amplitude.start_end_zero is True
    assert env.analog.rydberg_global.detuning.min == ref.analog.rydberg_global.detuning.min
    assert env.analog.rydberg_global.detuning.max == 10.0
    assert env.analog.rydberg_global.phase.min == -1.0
    assert env.analog.rydberg_local is not None
    assert env.analog.rydberg_local.min == -1.0
    assert env.analog.rydberg_local.max_sites == 3

    raw["analog"]["rydberg_local"] = None
    no_local = DeviceSpec.model_validate(raw)
    assert envelope([ref, no_local]).analog.rydberg_local is None
    with pytest.raises(ValueError, match="at least one device"):
        envelope([])
