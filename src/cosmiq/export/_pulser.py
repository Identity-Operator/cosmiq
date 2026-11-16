"""Export to Pulser's abstract representation (WP8, agent B; notes: stage-1-audit M7).

The device is a Pulser virtual device built from the schedule's target (N-2): named after it,
with its C6 (as Pulser's Rydberg level 70, whose C6 is cosmiq-ref-1's exactly), its atom
count and spacing, its Ω and |Δ| maxima, clock, minimum segment and duration, and a DMM down
to its δ minimum. Pulser takes C6 only from its Rydberg level, so a target with any other C6
is refused (CapabilityError) rather than exported with Pulser's. Pulser's field of view is a
disc and its |Δ| limit symmetric, so those two aren't carried exactly: check the schedule
against its cosmiq device first (a program's forward, or cosmiq.devices.discretize, does).

PWL channels become CompositeWaveforms, split at every phase breakpoint into pulses: a flat
piece is a ConstantWaveform, and a sloped one a CustomWaveform of the PWL's per-ns midpoint
samples. The local detuning maps directly to a DMM (define_detuning_map /
config_detuning_map / add_dmm_detuning). Times become integer ns; positions are absolute, as
Pulser reads them. Returns the JSON string that pulser's validate_abstract_repr and
Sequence.from_abstract_repr accept.

How the samples compare. Pulser plays one sample per ns, and the sample for nanosecond k of a
sloped piece is the PWL at k + 1/2 ns, cosmiq's own cell midpoint, so each segment's area is
exact and nothing is shifted against cosmiq's cells. Pulser's RampWaveform isn't used: it
samples d ns at k = 0 ... d - 1 from start to stop, which reaches `stop` 1 ns early and took up
to 87% of Stage 8.6's X2 budget (docs/export.md). The samples are convex combinations of the
piece's end values, so a non-negative Ω stays non-negative. A 1 ns piece (where a phase edge
falls next to a breakpoint, on a device with a 1 ns clock) becomes a constant at the piece's
mean, its midpoint value too.

Pulser itself is never imported: the output is plain JSON.
"""

import json
import math
from typing import Any

import numpy as np

from cosmiq._errors import CapabilityError, FormatError
from cosmiq._schedule import Schedule
from cosmiq._wire import Floats, ScheduleData
from cosmiq.devices._spec import DeviceSpec
from cosmiq.export._common import Series, row

_NS_TOL = 1e-6
"""ns: how far a time may be from a whole nanosecond."""
_CHANNEL = "rydberg_global"
_DMM = "dmm_0"
PULSER_LEVEL = 70
PULSER_C6 = 5420158.53
"""Pulser's C6 for Rydberg level 70, rad·µm⁶/µs (its table, computed with ARC; NOTICE): the
only C6 this export can give Pulser's device, since Pulser derives C6 from the level."""


def _nanoseconds(series: Series, name: str) -> list[int]:
    ns = series.times * 1000.0
    whole = np.round(ns)
    off = np.abs(ns - whole) > _NS_TOL
    if off.any():
        k = int(np.flatnonzero(off)[0])
        raise CapabilityError(
            f"Pulser needs whole nanoseconds, but {name} time {k} is {series.times[k]!r} µs: "
            f"discretise the schedule first (cosmiq.devices.discretize)"
        )
    return [int(t) for t in whole]


def _waveform(times: list[int], values: Floats, start: int, stop: int) -> dict[str, Any]:
    """The PWL through (times, values) on [start, stop] ns, as Pulser waveforms: constants,
    and the per-ns midpoint samples of each sloped piece (module docstring)."""
    points = [start, *(t for t in times if start < t < stop), stop]
    levels = np.interp(points, times, values).tolist()
    pieces: list[dict[str, Any]] = []
    for a, b, first, last in zip(points[:-1], points[1:], levels[:-1], levels[1:], strict=True):
        duration = b - a
        if first == last or duration == 1:
            pieces.append({"kind": "constant", "duration": duration, "value": (first + last) / 2})
        else:
            middle = (np.arange(duration) + 0.5) / duration  # each nanosecond's midpoint
            samples = first * (1.0 - middle) + last * middle
            pieces.append({"kind": "custom", "samples": samples.tolist()})
    if len(pieces) == 1:
        return pieces[0]
    return {"kind": "composite", "waveforms": pieces}


def to_pulser(
    schedule: Schedule | ScheduleData, *, batch_index: int = 0, spec: DeviceSpec | None = None
) -> str:
    r"""One batch row as a Pulser sequence (Pulser has no batch axis), on a Pulser device
    built from the schedule's target: `spec`, or else the schedule's device when it's a
    bundled one (module docstring).

    Raises CapabilityError when Pulser can't represent the target or the schedule (a :math:`C_6`
    other than Pulser's level-70 value, a clock off whole nanoseconds, a local detuning the device
    lacks, :math:`\delta > 0`, weights outside :math:`[0, 1]`); FormatError for a malformed
    schedule, a batch_index outside it, an untargeted schedule without `spec`, a device that isn't
    bundled without `spec`, or a `spec` for another device than the schedule's; and TypeError for an
    argument of the wrong type."""
    if spec is not None and not isinstance(spec, DeviceSpec):
        raise TypeError(f"spec must be a DeviceSpec or None, not {type(spec).__name__}")
    one = row(schedule, batch_index, "Pulser")
    target = _target(one.data, spec)
    device = _device(target, local=one.local is not None)
    amplitude = _nanoseconds(one.amplitude, "amplitude")
    detuning = _nanoseconds(one.detuning, "detuning")
    edges = _nanoseconds(one.phase, "phase")
    operations: list[dict[str, Any]] = []
    if one.local is not None and one.weights is not None:
        if (one.weights < 0).any() or (one.weights > 1).any():
            raise CapabilityError("Pulser's detuning map needs weights in [0, 1] (R18)")
        if (one.local.values > 0).any():
            raise CapabilityError("Pulser's DMM needs a local detuning δ <= 0 (R18)")
        traps = [
            {"weight": float(w), "x": float(x), "y": float(y)}
            for w, (x, y) in zip(one.weights, one.positions, strict=True)
        ]
        operations.append(
            {"op": "config_detuning_map", "detuning_map": {"traps": traps}, "dmm_id": _DMM}
        )
    for k, phase in enumerate(one.phase.values.tolist()):
        start, stop = edges[k], edges[k + 1]
        operations.append(
            {
                "op": "pulse",
                "channel": _CHANNEL,
                "protocol": "no-delay",
                "amplitude": _waveform(amplitude, one.amplitude.values, start, stop),
                "detuning": _waveform(detuning, one.detuning.values, start, stop),
                "phase": float(phase),
                "post_phase_shift": 0.0,
            }
        )
    if one.local is not None:
        local = _nanoseconds(one.local, "local_detuning")
        operations.append(
            {
                "op": "add_dmm_detuning",
                "waveform": _waveform(local, one.local.values, 0, local[-1]),
                "dmm_name": _DMM,
                "protocol": "no-delay",
            }
        )
    sequence = {
        "version": "1",
        "name": "cosmiq-export",
        "register": [
            {"name": label, "x": float(x), "y": float(y)}
            for label, (x, y) in zip(one.labels, one.positions, strict=True)
        ],
        "channels": {_CHANNEL: _CHANNEL},
        "variables": {},
        "operations": operations,
        "measurement": None,
        "device": device,
    }
    return json.dumps(sequence, allow_nan=False)


def _target(data: ScheduleData, spec: DeviceSpec | None) -> DeviceSpec:
    """The device the export is for: `spec`, or the schedule's bundled device."""
    if spec is not None:
        if data.device is not None and data.device != spec.device.id:
            raise FormatError(
                f"this schedule targets {data.device!r}, but spec= is {spec.device.id!r}; fix: "
                f"drop spec=, or discretise the schedule for {spec.device.id!r}"
            )
        return spec
    if data.device is None:
        raise FormatError(
            "this schedule has no device, so the C6 and limits to give Pulser are unknown; "
            "fix: target it (a program's forward after to_target, or "
            "cosmiq.devices.discretize), or pass spec="
        )
    from cosmiq.devices._registry import available, cached

    if data.device not in available():
        raise FormatError(
            f"this schedule targets {data.device!r}, which isn't a bundled device; fix: pass "
            f"its DeviceSpec as spec="
        )
    return cached(data.device)


def _whole_ns(value: float, what: str, spec: DeviceSpec) -> int:
    ns = value * 1000.0
    if abs(ns - round(ns)) > _NS_TOL:
        raise CapabilityError(
            f"Pulser's device takes whole nanoseconds, but {spec.ref}'s {what} is {value!r} µs"
        )
    return round(ns)


def _device(spec: DeviceSpec, *, local: bool) -> dict[str, Any]:
    """Pulser's virtual device for `spec`, as its abstract representation (what Pulser's own
    VirtualDevice.to_abstract_repr writes, without the pulser_version it can't know)."""
    if spec.species.c6 != PULSER_C6:
        raise CapabilityError(
            f"{spec.ref} has C6 = {spec.species.c6!r} rad·µm⁶/µs, but Pulser derives C6 from "
            f"its Rydberg level and this export uses level {PULSER_LEVEL} ({PULSER_C6!r}): "
            f"Pulser would run a different interaction; fix: simulate it with "
            f"cosmiq.emulator, or target a device whose C6 is {PULSER_C6!r}"
        )
    timing = spec.timing
    clock = _whole_ns(timing.clock_period, "clock period", spec)
    shortest = _whole_ns(timing.min_segment, "minimum segment", spec)
    longest = math.floor(timing.max_duration * 1000.0 + _NS_TOL)
    drive = spec.analog.rydberg_global
    timed = {
        "min_retarget_interval": None,
        "fixed_retarget_t": None,
        "max_targets": None,
        "clock_period": clock,
        "min_duration": shortest,
        "max_duration": longest,
        "mod_bandwidth": None,
        "eom_config": None,
    }
    device: dict[str, Any] = {
        "name": spec.device.id,
        "dimensions": 2,
        "rydberg_level": PULSER_LEVEL,
        "min_atom_distance": spec.geometry.min_spacing,
        "max_atom_num": spec.geometry.max_atoms,
        "max_radial_distance": None,
        "supports_slm_mask": False,
        "max_layout_filling": 0.5,
        "reusable_channels": False,
        "version": "1",
        "max_sequence_duration": longest,
        "channels": [
            {
                "id": _CHANNEL,
                "basis": "ground-rydberg",
                "addressing": "Global",
                "max_abs_detuning": max(-drive.detuning.min, drive.detuning.max),
                "max_amp": drive.amplitude.max,
                **timed,
            }
        ],
        "interaction_coeff_xy": None,
        "is_virtual": True,
    }
    if local:
        limits = spec.analog.rydberg_local
        if limits is None:
            raise CapabilityError(f"{spec.ref} has no local detuning map (R18)")
        device["dmm_objects"] = [
            {
                "id": _DMM,
                "basis": "ground-rydberg",
                "addressing": "Global",
                "max_abs_detuning": None,
                "max_amp": 0,
                **timed,
                "bottom_detuning": limits.min,
            }
        ]
    return device
