"""Export to Pulser's abstract representation (WP8, agent B; notes: stage-1-audit M7).

Device "MockDevice" (Rydberg level 70, our C6 exactly, no clashing limits). PWL channels
become CompositeWaveforms of RampWaveforms; pulses split at every phase breakpoint; the
local detuning maps directly to a DMM (define_detuning_map / config_detuning_map /
add_dmm_detuning). Times become integer ns on the 4 ns grid; positions are translated if
needed. Returns the JSON string that pulser's validate_abstract_repr and
Sequence.from_abstract_repr accept.

How the samples compare. Pulser samples a ramp of d ns at k = 0 ... d - 1 as
start + k·(stop - start)/(d - 1), so each segment's area, d·(start + stop)/2, is exactly
the PWL's, while a per-ns sample can differ from the PWL at that nanosecond's midpoint by
up to |slope|·1 ns. A 1 ns piece (where a phase edge falls next to a breakpoint) becomes a
constant at the piece's mean, which keeps its area exact too. MockDevice has no field of
view, so positions need no translation. Device limits are not carried: check the schedule
against a cosmiq device first.

Pulser itself is never imported: the output is plain JSON.
"""

import json
from typing import Any

import numpy as np

from cosmiq._errors import CapabilityError
from cosmiq._schedule import Schedule
from cosmiq._wire import Floats, ScheduleData
from cosmiq.export._common import Series, row

_NS_TOL = 1e-6
"""ns: how far a time may be from a whole nanosecond."""
_CHANNEL = "rydberg_global"
_DMM = "dmm_0"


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
    """The PWL through (times, values) on [start, stop] ns, as Pulser waveforms."""
    points = [start, *(t for t in times if start < t < stop), stop]
    levels = np.interp(points, times, values).tolist()
    pieces: list[dict[str, Any]] = []
    for a, b, first, last in zip(points[:-1], points[1:], levels[:-1], levels[1:], strict=True):
        duration = b - a
        if first == last or duration == 1:
            pieces.append({"kind": "constant", "duration": duration, "value": (first + last) / 2})
        else:
            pieces.append({"kind": "ramp", "duration": duration, "start": first, "stop": last})
    if len(pieces) == 1:
        return pieces[0]
    return {"kind": "composite", "waveforms": pieces}


def to_pulser(schedule: Schedule | ScheduleData, *, batch_index: int = 0) -> str:
    """One batch row as a Pulser sequence (Pulser has no batch axis). Raises FormatError
    for a malformed schedule or a batch_index outside it, and TypeError for an argument of
    the wrong type."""
    one = row(schedule, batch_index, "Pulser")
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
        "device": "MockDevice",
    }
    return json.dumps(sequence, allow_nan=False)
