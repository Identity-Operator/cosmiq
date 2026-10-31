"""E6 with Pulser's own code: our export validates against Pulser's abstract-repr schema,
Sequence.from_abstract_repr rebuilds it on the device built from the schedule's target (its
C6 and limits, N-2), and Pulser's samples match ours: per-segment areas to 1e-12 relative,
per-ns samples within |slope|·1 ns, durations exact. Plus the Pulser side of E8: Pulser's
per-atom detuning is Δ + c·δ, our term, unchanged; and Pulser's Hamiltonian is ours, its
interaction included, on a custom device."""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.reference._ramsey import ramsey
from tests.reference._schedules import amplitude, detuning, phase, schedule, spec_with, with_channel

from cosmiq import CapabilityError
from cosmiq._wire import ScheduleData
from cosmiq.devices import DeviceSpec, get
from cosmiq.export import to_pulser

pytest.importorskip("pulser")

import itertools

from pulser import Sequence
from pulser.devices.interaction_coefficients import c6_dict
from pulser.json.abstract_repr.validation import validate_abstract_repr
from pulser.sampler import sample

REF = get("cosmiq-ref-1")
ONE_NS = spec_with({"timing.clock_period": 0.001, "timing.min_segment": 0.001}, device_id="one-ns")
"""A device with a 1 ns clock: the only kind where a phase edge leaves a 1 ns piece."""
SIGN_TEST = spec_with({"analog.rydberg_global.amplitude.max": 20.0}, device_id="sign-test")
"""Room for the Ramsey test's π/2 pulses (19.6 rad/µs): a sign test, not a device program."""


def _cases() -> dict[str, tuple[ScheduleData, DeviceSpec]]:
    base = with_channel(schedule(), detuning([0.0, 0.3, 1.0], [-10.0, 4.0, 10.0]))
    one_ns = replace(base, device="one-ns")
    return {
        "global": (base, REF),
        "phase splits": (
            with_channel(base, phase([0.0, 0.252, 0.6, 0.8, 1.0], [0.0, 1.0, 2.5, 6.0])),
            REF,
        ),
        "one-ns pieces": (
            with_channel(one_ns, phase([0.0, 0.101, 0.899, 1.0], [0.0, 0.5, 1.0])),
            ONE_NS,
        ),
        "local": (schedule(weights=[1.0, 0.25]), REF),
        "ramsey": (ramsey(0.7, 2.0), SIGN_TEST),
        "slow ramps": (
            with_channel(base, amplitude([0.0, 0.252, 0.748, 1.0], [0.0, 15.079, 15.079, 0.0])),
            REF,
        ),
    }


CASES = _cases()


def _sequence(data: ScheduleData, spec: DeviceSpec) -> Any:
    text = to_pulser(data, spec=spec)
    validate_abstract_repr(text, "sequence")
    sequence = Sequence.from_abstract_repr(text)
    assert sequence.device.name == spec.device.id
    assert sequence.device.interaction_coeff == spec.species.c6  # the target's C6 exactly
    return sequence


def _rebuild(data: ScheduleData, spec: DeviceSpec) -> Any:
    return sample(_sequence(data, spec))


def _ours(times: tuple[float, ...], values: Any, at_ns: Any) -> Any:
    """Our PWL at times in ns (the knots are whole ns: the schedule is on the 4 ns grid)."""
    return np.interp(at_ns, np.round(np.asarray(times) * 1000), values)


@pytest.mark.parametrize("name", list(CASES))
def test_pulser_validates_and_rebuilds_our_export(name: str) -> None:
    data, spec = CASES[name]
    samples = _rebuild(data, spec)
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
    data, spec = CASES[name]
    nested = _rebuild(data, spec).to_nested_dict(all_local=True)["Local"]["ground-rydberg"]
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


# --- N-2: the interaction is the target's -------------------------------------------------------

RG = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)  # |r⟩⟨g|, Pulser's order [r, g]
N_R = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)


def _on(single: Any, i: int, n: int) -> Any:
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, single if k == i else np.eye(2))
    return out


def _hamiltonian(omega: float, phi: float, delta: float, positions: Any, c6: float) -> Any:
    """H/ħ from cosmiq's conventions: Σ Ω/2 (e^{iφ}|r⟩⟨g| + h.c.) - Σ Δ n + Σ C6/r⁶ n n."""
    n = len(positions)
    h = np.zeros((2**n, 2**n), dtype=complex)
    for i in range(n):
        rg = _on(RG, i, n)
        h += omega / 2 * (np.exp(1j * phi) * rg + np.exp(-1j * phi) * rg.conj().T)
        h -= delta * _on(N_R, i, n)
    for i, j in itertools.combinations(range(n), 2):
        h += c6 / math.dist(positions[i], positions[j]) ** 6 * _on(N_R, i, n) @ _on(N_R, j, n)
    return h


def test_pulsers_hamiltonian_is_ours_on_a_custom_device() -> None:
    # A device of our own (not bundled, its own limits): Pulser rebuilds it with that C6 and
    # those limits, and its Hamiltonian, interaction included, is ours element by element.
    from pulser_simulation import QutipEmulator

    lab = spec_with(
        {"geometry.min_spacing": 5.5, "analog.rydberg_global.amplitude.max": 12.0},
        device_id="lab",
    )
    held = detuning([0.0, 1.0], [-5.0, -5.0])  # constant, so Pulser's samples are ours exactly
    # Distances 6, 8 and 10 µm: Pulser rounds a distance to 1e-6 µm, so a whole one is exact.
    triangle = schedule(positions=[[-6.0, 0.0], [0.0, 0.0], [0.0, 8.0]], device="lab")
    data = with_channel(triangle, held)
    sequence = _sequence(data, lab)
    assert sequence.device.min_atom_distance == 5.5
    assert sequence.device.channels["rydberg_global"].max_amp == 12.0
    simulation = QutipEmulator.from_sequence(sequence)
    omega = data.channels["amplitude"]
    delta = data.channels["detuning"]
    edges = data.channels["phase"]
    for k in (100, 333, 499, 500, 777, 899):  # on Ω's plateau, both sides of the phase edge
        t = k / 1000
        expected = _hamiltonian(
            float(np.interp(t, omega.times, omega.values[0])),
            float(edges.values[0][np.searchsorted(edges.times, t, side="right") - 1]),
            float(np.interp(t, delta.times, delta.values[0])),
            data.positions,
            lab.species.c6,
        )
        got = simulation.get_hamiltonian(k, noiseless=True).full()
        assert np.abs(got - expected).max() <= 1e-9 * np.abs(expected).max()


def test_a_c6_pulser_cant_take_is_refused_not_replaced() -> None:
    # The audit's case: C6 = 862690 rad·µm⁶/µs. MockDevice used to stand in, so Pulser ran an
    # interaction 6.28x too strong. Pulser's devices take C6 only from their Rydberg level,
    # and no level in Pulser's own table has this one, so the export must refuse it.
    custom = spec_with({"species.c6": 862690.0}, device_id="lab")
    assert 862690.0 not in c6_dict.values()
    with pytest.raises(CapabilityError, match="Pulser derives C6 from its Rydberg level"):
        to_pulser(schedule(device="lab"), spec=custom)
    assert c6_dict[70] == REF.species.c6  # the level the export uses, for the bundled C6
