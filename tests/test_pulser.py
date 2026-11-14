"""The Pulser export (audit M7, E6), without Pulser installed: the abstract-repr structure,
phase splits, sloped pieces as per-ns midpoint samples (Stage 8.6's finding), the DMM, and the
area and per-ns sample criteria. Pulser itself checks the same output in tests_upstream/."""

import json
import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from cosmiq import CapabilityError, FormatError
from cosmiq.devices import get
from cosmiq.export import to_pulser
from cosmiq.export._pulser import PULSER_C6
from cosmiq.units import MHz
from reference._schedules import (
    amplitude,
    batched,
    detuning,
    local,
    phase,
    schedule,
    spec_with,
    with_channel,
)


def _sequence(data: Any, **kwargs: Any) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(to_pulser(data, **kwargs))
    return result


def _samples(waveform: dict[str, Any]) -> list[float]:
    """Per-ns samples, as Pulser's waveforms produce them (pulser-core waveforms.py)."""
    kind = waveform["kind"]
    if kind == "composite":
        return [s for part in waveform["waveforms"] for s in _samples(part)]
    if kind == "constant":
        return [waveform["value"]] * waveform["duration"]
    assert kind == "custom"  # sloped pieces: one sample per ns
    return list(waveform["samples"])


def _pulses(sequence: dict[str, Any]) -> list[dict[str, Any]]:
    return [op for op in sequence["operations"] if op["op"] == "pulse"]


def test_the_sequence_structure() -> None:
    sequence = _sequence(schedule())
    assert sequence["version"] == "1"
    assert sequence["device"]["name"] == "cosmiq-ref-1"  # a device built from the target
    assert sequence["channels"] == {"rydberg_global": "rydberg_global"}
    assert sequence["variables"] == {}
    assert sequence["measurement"] is None
    assert sequence["register"] == [
        {"name": "q0", "x": -3.0, "y": 0.0},
        {"name": "q1", "x": 3.0, "y": 0.0},
    ]
    pulses = _pulses(sequence)
    assert [p["phase"] for p in pulses] == [0.0, 0.5]  # one pulse per phase segment
    assert all(p["protocol"] == "no-delay" and p["post_phase_shift"] == 0.0 for p in pulses)
    assert all(p["channel"] == "rydberg_global" for p in pulses)


def test_pwl_becomes_midpoint_samples_split_at_the_phase_edges() -> None:
    first, second = _pulses(_sequence(schedule()))
    up = first["amplitude"]["waveforms"]
    assert [piece["kind"] for piece in up] == ["custom", "constant"]
    assert up[0]["samples"] == pytest.approx([0.1 * k + 0.05 for k in range(100)], abs=1e-12)
    assert up[1] == {"kind": "constant", "duration": 400, "value": 10.0}
    down = second["amplitude"]["waveforms"][-1]
    assert down["samples"] == pytest.approx([9.95 - 0.1 * k for k in range(100)], abs=1e-12)
    # The detuning sweep from -10 to 10 is cut at the phase edge, 0.5 µs, where it's 0.
    for piece, start in ((first["detuning"], -10.0), (second["detuning"], 0.0)):
        assert piece["kind"] == "custom"
        assert piece["samples"] == pytest.approx([start + 0.02 * (k + 0.5) for k in range(500)])


def test_no_amplitude_sample_goes_negative() -> None:
    # Every sample is a convex combination of a piece's end values, so Ω >= 0 holds at every
    # nanosecond, ramps to and from 0 included; and none passes the plateau.
    steep = amplitude([0.0, 0.076, 0.924, 1.0], [0.0, 15.079, 15.079, 0.0])
    for data in (schedule(), with_channel(schedule(), steep)):
        for edges in ((0.0, 0.5, 1.0), (0.0, 0.004, 0.996, 1.0), (0.0, 0.101, 0.899, 1.0)):
            phases = [0.1 * k for k in range(len(edges) - 1)]
            pulses = _pulses(_sequence(with_channel(data, phase(edges, phases))))
            samples = np.concatenate([_samples(p["amplitude"]) for p in pulses])
            peak = float(np.max(data.channels["amplitude"].values))
            assert samples.min() >= 0.0
            assert samples.max() <= peak
    dmm = _sequence(schedule(weights=[1.0, 0.25]))["operations"][-1]["waveform"]
    assert max(_samples(dmm)) <= 0.0  # and δ stays <= 0


def test_a_one_nanosecond_piece_keeps_its_area() -> None:
    data = with_channel(schedule(), phase([0.0, 0.101, 1.0], [0.0, 0.5]))
    first, second = _pulses(_sequence(data))
    assert first["amplitude"]["waveforms"][-1] == {"kind": "constant", "duration": 1, "value": 10.0}
    data = with_channel(schedule(), phase([0.0, 0.099, 1.0], [0.0, 0.5]))
    first, second = _pulses(_sequence(data))
    assert second["amplitude"]["waveforms"][0] == {"kind": "constant", "duration": 1, "value": 9.95}


def test_the_local_detuning_maps_to_a_dmm() -> None:
    sequence = _sequence(schedule(weights=[1.0, 0.25]))
    config = sequence["operations"][0]
    assert config == {
        "op": "config_detuning_map",
        "detuning_map": {
            "traps": [{"weight": 1.0, "x": -3.0, "y": 0.0}, {"weight": 0.25, "x": 3.0, "y": 0.0}]
        },
        "dmm_id": "dmm_0",
    }
    dmm = sequence["operations"][-1]
    assert dmm["op"] == "add_dmm_detuning"
    assert dmm["dmm_name"] == "dmm_0"
    assert dmm["protocol"] == "no-delay"
    assert len(_samples(dmm["waveform"])) == 1000
    assert max(_samples(dmm["waveform"])) <= 0  # δ <= 0 maps directly (plan §3)


def _pwl(times: list[float], values: list[float], t: np.ndarray[Any, Any]) -> Any:
    return np.interp(t, np.asarray(times) * 1000, values)


@pytest.mark.parametrize("edges", [(0.0, 0.5, 1.0), (0.0, 0.333, 0.6, 1.0), (0.0, 0.101, 1.0)])
def test_areas_match_and_samples_are_the_midpoints(edges: tuple[float, ...]) -> None:
    times = [0.0, 0.1, 0.9, 1.0]
    values = [0.0, 10.0, 10.0, 0.0]
    phases = [0.1 * k for k in range(len(edges) - 1)]
    data = with_channel(schedule(), phase(edges, phases))
    samples = np.concatenate([_samples(p["amplitude"]) for p in _pulses(_sequence(data))])
    assert len(samples) == 1000  # durations exact on the grid
    ns = np.arange(1001)
    exact = _pwl(times, values, ns)
    for a, b in zip([0, 100, 900], [100, 900, 1000], strict=True):
        area = (b - a) * (exact[a] + exact[b]) / 2  # each segment is linear
        assert math.isclose(samples[a:b].sum(), area, rel_tol=1e-12)
    midpoints = _pwl(times, values, ns[:-1] + 0.5)
    assert np.abs(samples - midpoints).max() <= 1e-12  # each sample is its ns's midpoint


def test_the_batch_row() -> None:
    rows = batched(schedule(), 2)
    rows = with_channel(rows, amplitude(values=[[0.0, 1.0, 1.0, 0.0], [0.0, 2.0, 2.0, 0.0]]))
    first = _pulses(_sequence(rows, batch_index=1))[0]
    assert first["amplitude"]["waveforms"][1]["value"] == 2.0


def test_the_device_carries_the_targets_c6_and_limits() -> None:
    # N-2: not MockDevice, whose limits are none and whose C6 is fixed, but the target's.
    device = _sequence(schedule())["device"]
    ref = get("cosmiq-ref-1")
    assert ref.species.c6 == PULSER_C6  # Pulser's level 70: the export's only C6
    assert (device["rydberg_level"], device["is_virtual"], device["dimensions"]) == (70, True, 2)
    assert (device["min_atom_distance"], device["max_atom_num"]) == (4.8, 120)
    assert device["max_radial_distance"] is None  # Pulser's is a disc, cosmiq's a rectangle
    assert device["max_sequence_duration"] == 5000
    (channel,) = device["channels"]
    assert channel["id"] == "rydberg_global"
    assert channel["max_amp"] == 2.4 * MHz
    assert channel["max_abs_detuning"] == 18 * MHz
    assert (channel["clock_period"], channel["min_duration"], channel["max_duration"]) == (
        4,
        52,
        5000,
    )
    assert "dmm_objects" not in device  # no local detuning, no DMM
    (dmm,) = _sequence(schedule(weights=[1.0, 0.25]))["device"]["dmm_objects"]
    assert (dmm["id"], dmm["bottom_detuning"], dmm["max_amp"]) == ("dmm_0", -18 * MHz, 0)
    # A custom device: its own name and limits (an asymmetric Δ range as Pulser's |Δ| bound).
    lab = spec_with(
        {
            "analog.rydberg_global.detuning.min": -300.0,
            "timing.clock_period": 0.001,
            "timing.min_segment": 0.01,
            "geometry.min_spacing": 6.0,
        },
        device_id="lab",
    )
    custom = _sequence(schedule(device=None), spec=lab)["device"]
    assert (custom["name"], custom["min_atom_distance"]) == ("lab", 6.0)
    assert custom["channels"][0]["max_abs_detuning"] == 300.0
    assert (custom["channels"][0]["clock_period"], custom["channels"][0]["min_duration"]) == (1, 10)
    assert _sequence(replace(schedule(), device="lab"), spec=lab)["device"] == custom


def test_the_device_must_be_known_and_representable() -> None:
    with pytest.raises(FormatError, match="has no device, so the C6 and limits"):
        to_pulser(schedule(device=None))
    with pytest.raises(FormatError, match="'my-lab-qpu', which isn't a bundled device"):
        to_pulser(schedule(device="my-lab-qpu"))
    with pytest.raises(FormatError, match="targets 'cosmiq-ref-1', but spec= is 'lab'"):
        to_pulser(schedule(), spec=spec_with({}, device_id="lab"))
    with pytest.raises(TypeError, match="spec must be a DeviceSpec or None, not str"):
        to_pulser(schedule(), spec="cosmiq-ref-1")  # type: ignore[arg-type]
    # Pulser takes C6 from its Rydberg level only: another C6 is refused, never replaced.
    other = spec_with({"species.c6": 862690.0}, device_id="lab")
    with pytest.raises(CapabilityError, match=r"C6 = 862690.0 .* Pulser derives C6 from its"):
        to_pulser(schedule(device=None), spec=other)
    odd = spec_with({"timing.clock_period": 0.0025, "timing.min_segment": 0.05}, device_id="lab")
    with pytest.raises(CapabilityError, match=r"whole nanoseconds, but lab@2\.0\.0's clock period"):
        to_pulser(schedule(device=None), spec=odd)
    flat = spec_with({"analog.rydberg_local": None}, device_id="lab")
    assert to_pulser(schedule(device=None), spec=flat)
    with pytest.raises(CapabilityError, match="no local detuning map"):
        to_pulser(schedule(weights=[1.0, 0.0], device=None), spec=flat)


def test_what_pulser_cant_take() -> None:
    with pytest.raises(CapabilityError, match=r"whole nanoseconds.*amplitude time 1"):
        to_pulser(with_channel(schedule(), amplitude(times=[0.0, 0.1005, 0.9, 1.0])))
    with pytest.raises(CapabilityError, match="weights in"):
        to_pulser(schedule(weights=[1.5, 0.0]))
    with pytest.raises(CapabilityError, match="δ <= 0"):
        to_pulser(with_channel(schedule(weights=[1.0, 0.0]), local(values=[0.0, 1.0, 1.0, 0.0])))
    assert to_pulser(with_channel(schedule(), detuning(times=[0.0, 1.0])))
