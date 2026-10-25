"""E6 with Pulser's own code: our export validates against Pulser's abstract-repr schema,
Sequence.from_abstract_repr rebuilds it on MockDevice, and Pulser's samples match ours:
per-segment areas to 1e-12 relative, per-ns samples within |slope|·1 ns, durations exact.
Plus the Pulser side of E8: Pulser's per-atom detuning is Δ + c·δ, our term, unchanged."""

import math
from typing import Any

import numpy as np
import pytest
from tests.reference._ramsey import ramsey
from tests.reference._schedules import amplitude, detuning, phase, schedule, with_channel

from cosmiq._wire import ScheduleData
from cosmiq.export import to_pulser

pytest.importorskip("pulser")

import itertools

from pulser import Sequence
from pulser.json.abstract_repr.validation import validate_abstract_repr
from pulser.sampler import sample


def _cases() -> dict[str, ScheduleData]:
    base = with_channel(schedule(), detuning([0.0, 0.3, 1.0], [-10.0, 4.0, 10.0]))
    return {
        "global": base,
        "phase splits": with_channel(
            base, phase([0.0, 0.252, 0.6, 0.8, 1.0], [0.0, 1.0, 2.5, 6.0])
        ),
        "one-ns pieces": with_channel(base, phase([0.0, 0.101, 0.899, 1.0], [0.0, 0.5, 1.0])),
        "local": schedule(weights=[1.0, 0.25]),
        "ramsey": ramsey(0.7, 2.0),
        "slow ramps": with_channel(
            base, amplitude([0.0, 0.252, 0.748, 1.0], [0.0, 15.707, 15.707, 0.0])
        ),
    }


CASES = _cases()


def _rebuild(data: ScheduleData) -> Any:
    text = to_pulser(data)
    validate_abstract_repr(text, "sequence")
    sequence = Sequence.from_abstract_repr(text)
    assert sequence.device.name == "MockDevice"
    assert sequence.device.interaction_coeff == 5420158.53  # our C6 exactly
    return sample(sequence)


def _ours(times: tuple[float, ...], values: Any, at_ns: Any) -> Any:
    """Our PWL at times in ns (the knots are whole ns: the schedule is on the 4 ns grid)."""
    return np.interp(at_ns, np.round(np.asarray(times) * 1000), values)


@pytest.mark.parametrize("name", list(CASES))
def test_pulser_validates_and_rebuilds_our_export(name: str) -> None:
    data = CASES[name]
    samples = _rebuild(data)
    end = round(data.duration * 1000)
    assert samples.max_duration == end  # durations exact on the grid
    rydberg = samples.channel_samples["rydberg_global"]
    ns = np.arange(end + 1, dtype=np.float64)
    for channel, got in (("amplitude", rydberg.amp), ("detuning", rydberg.det)):
        ours = data.channels[channel]
        got = np.asarray(got, dtype=np.float64)
        assert len(got) == end
        exact = _ours(ours.times, ours.values[0], ns)
        knots = [round(t * 1000) for t in ours.times]
        for a, b in itertools.pairwise(knots):
            area = (b - a) * (exact[a] + exact[b]) / 2
            assert math.isclose(got[a:b].sum(), area, rel_tol=1e-12, abs_tol=1e-12), (channel, a)
        middle = _ours(ours.times, ours.values[0], ns[:-1] + 0.5)
        slopes = np.abs(np.diff(ours.values[0]) / np.diff(np.asarray(ours.times) * 1000))
        assert np.abs(got - middle).max() <= slopes.max() * 1.0 + 1e-12
    # The phase is constant per pulse; Pulser keeps it modulo 2π.
    edges = data.channels["phase"].times
    phases = data.channels["phase"].values[0]
    expected_phase = np.repeat(phases, np.diff(np.round(np.asarray(edges) * 1000)).astype(int))
    assert np.allclose(
        np.asarray(rydberg.phase, dtype=np.float64), np.mod(expected_phase, 2 * math.pi)
    )


def _steepest(data: ScheduleData, name: Any) -> float:
    """The largest |slope| of a PWL channel, per ns."""
    channel = data.channels[name]
    return float(np.max(np.abs(np.diff(channel.values[0]) / np.diff(channel.times)))) / 1000


@pytest.mark.parametrize("name", ["local", "ramsey"])
def test_pulsers_detuning_per_atom_is_our_term(name: str) -> None:
    data = CASES[name]
    nested = _rebuild(data).to_nested_dict(all_local=True)["Local"]["ground-rydberg"]
    end = round(data.duration * 1000)
    midpoints = np.arange(end, dtype=np.float64) + 0.5
    global_ = _ours(data.channels["detuning"].times, data.channels["detuning"].values[0], midpoints)
    local = _ours(
        data.channels["local_detuning"].times, data.channels["local_detuning"].values[0], midpoints
    )
    assert data.local_weights is not None
    for label, weight in zip(data.labels, data.local_weights, strict=True):
        got = np.asarray(nested[label]["det"], dtype=np.float64)
        ours = global_ + weight * local  # -(Δ + c·δ) n, with δ <= 0 (plan §3)
        slope = _steepest(data, "detuning") + weight * _steepest(data, "local_detuning")
        assert np.abs(got - ours).max() <= slope * 1.0 + 1e-9, label
        assert got.min() <= 0  # the DMM only ever lowers it
