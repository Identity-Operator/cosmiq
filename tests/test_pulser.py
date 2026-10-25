"""The Pulser export (audit M7, E6), without Pulser installed: the abstract-repr structure,
phase splits, ramps, the DMM, and the area and per-ns sample criteria computed with Pulser's
documented ramp sampling. Pulser itself checks the same output in tests_upstream/."""

import json
import math
from typing import Any

import numpy as np
import pytest

from cosmiq import CapabilityError
from cosmiq.export import to_pulser
from reference._schedules import amplitude, batched, detuning, local, phase, schedule, with_channel


def _sequence(data: Any, **kwargs: Any) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(to_pulser(data, **kwargs))
    return result


def _samples(waveform: dict[str, Any]) -> list[float]:
    """Per-ns samples, as Pulser's waveforms produce them (pulser-core waveforms.py)."""
    kind = waveform["kind"]
    if kind == "composite":
        return [s for part in waveform["waveforms"] for s in _samples(part)]
    duration = waveform["duration"]
    if kind == "constant":
        return [waveform["value"]] * duration
    start, stop = waveform["start"], waveform["stop"]
    slope = (stop - start) / (duration - 1)
    return [start + k * slope for k in range(duration)]


def _pulses(sequence: dict[str, Any]) -> list[dict[str, Any]]:
    return [op for op in sequence["operations"] if op["op"] == "pulse"]


def test_the_sequence_structure() -> None:
    sequence = _sequence(schedule())
    assert sequence["version"] == "1"
    assert sequence["device"] == "MockDevice"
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


def test_pwl_becomes_ramps_split_at_the_phase_edges() -> None:
    first, second = _pulses(_sequence(schedule()))
    assert first["amplitude"] == {
        "kind": "composite",
        "waveforms": [
            {"kind": "ramp", "duration": 100, "start": 0.0, "stop": 10.0},
            {"kind": "constant", "duration": 400, "value": 10.0},
        ],
    }
    assert second["amplitude"]["waveforms"][-1] == {
        "kind": "ramp",
        "duration": 100,
        "start": 10.0,
        "stop": 0.0,
    }
    # The detuning ramp from -10 to 10 is cut at the phase edge, 0.5 µs, where it's 0.
    # Interpolated, so equal up to rounding (it differs by ~1e-16 on some platforms).
    for ramp, (start, stop) in (
        (first["detuning"], (-10.0, 0.0)),
        (second["detuning"], (0.0, 10.0)),
    ):
        assert (ramp["kind"], ramp["duration"]) == ("ramp", 500)
        assert (ramp["start"], ramp["stop"]) == pytest.approx((start, stop), abs=1e-12)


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
def test_areas_match_and_samples_stay_within_a_slope(edges: tuple[float, ...]) -> None:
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
    slope = 10.0 / 100  # per ns
    assert np.abs(samples - midpoints).max() <= slope * 1.0 + 1e-12


def test_the_batch_row() -> None:
    rows = batched(schedule(), 2)
    rows = with_channel(rows, amplitude(values=[[0.0, 1.0, 1.0, 0.0], [0.0, 2.0, 2.0, 0.0]]))
    first = _pulses(_sequence(rows, batch_index=1))[0]
    assert first["amplitude"]["waveforms"][1]["value"] == 2.0


def test_what_pulser_cant_take() -> None:
    with pytest.raises(CapabilityError, match=r"whole nanoseconds.*amplitude time 1"):
        to_pulser(with_channel(schedule(), amplitude(times=[0.0, 0.1005, 0.9, 1.0])))
    with pytest.raises(CapabilityError, match="weights in"):
        to_pulser(schedule(weights=[1.5, 0.0]))
    with pytest.raises(CapabilityError, match="δ <= 0"):
        to_pulser(with_channel(schedule(weights=[1.0, 0.0]), local(values=[0.0, 1.0, 1.0, 0.0])))
    assert to_pulser(with_channel(schedule(), detuning(times=[0.0, 1.0])))
