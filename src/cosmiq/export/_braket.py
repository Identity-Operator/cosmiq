"""Export to Braket's analog (AHS) IR, and shots to Braket's bit layout (WP8, agent B;
notes: stage-1-plan §3, stage-1-audit M1, M8).

SI units (s, m, rad/s). Local detuning, by default, by the exact rewrite
Δ' = Δ + δ, h' = 1 - c, Δ_local' = -δ >= 0, re-checked against the global limits on the
union of the time grids; `local_detuning="direct"` passes δ through (for simulators that
accept either sign). `localDetuning` is [] when there is none.

Why the rewrite: Braket's shift term is -Δ_local(t)·Σ h_k n_k with Δ_local >= 0 on QuEra
hardware, while cosmiq's is -c_i·δ(t)·n_i with δ <= 0. Same operator, opposite sign. The
rewrite gives every atom the same total detuning: -(Δ + δ) n - (1 - c)(-δ) n = -(Δ + cδ) n.

SI values are rounded to 15 significant digits after scaling, which only removes the noise
of the unit conversion (0.248 µs is written 2.48e-07 s, not 2.4800000000000003e-07).
"""

from dataclasses import replace
from typing import Any, Literal

import numpy as np

from cosmiq._errors import CapabilityError, ConstraintError, FormatError
from cosmiq._schedule import Schedule
from cosmiq._wire import ChannelData, ChannelName, Floats, ScheduleData
from cosmiq.devices._check import TIME_TOL, check
from cosmiq.devices._spec import DeviceSpec
from cosmiq.export._common import Row, row
from cosmiq.results import GROUND, LOST, RYDBERG, Shots

_US = 1e-6
"""Seconds per µs, metres per µm."""
_PER_US = 1e6
"""rad/s per rad/µs."""


def _si(values: Floats, scale: float) -> list[float]:
    return [float(f"{v * scale:.15g}") for v in values.tolist()]


def _series(times: Floats, values: Floats, scale: float | None) -> dict[str, list[float]]:
    return {
        "times": _si(times, _US),
        "values": [float(v) for v in values] if scale is None else _si(values, scale),
    }


def _field(times: Floats, values: Floats, scale: float | None, pattern: Any) -> dict[str, Any]:
    return {"pattern": pattern, "time_series": _series(times, values, scale)}


def _union(a: Floats, b: Floats) -> Floats:
    """Both grids together, sorted, with times closer than TIME_TOL merged."""
    merged = np.sort(np.concatenate([a, b]))
    keep = np.concatenate([[True], np.diff(merged) > TIME_TOL])
    union: Floats = merged[keep]
    return union


def to_braket_ahs(
    schedule: Schedule | ScheduleData,
    *,
    batch_index: int = 0,
    local_detuning: Literal["rewrite", "direct"] = "rewrite",
    spec: DeviceSpec | None = None,
) -> dict[str, Any]:
    """A dict that braket.ir.ahs.Program.parse_obj accepts. Raises ConstraintError when the
    rewrite leaves the global detuning limits of `spec`. Without `spec`, the schedule's
    device is used when it's a bundled one (cosmiq.devices.get); an untargeted schedule, or
    one for a device that isn't bundled, isn't re-checked: pass its spec. A schedule
    targeted at one device isn't exported against another's spec (its label names the
    device it was checked for, N-14).

    Raises FormatError for a malformed schedule, a batch_index outside it, or a `spec` for
    another device than the schedule's; and TypeError for an argument of the wrong type."""
    if local_detuning not in ("rewrite", "direct"):
        raise ValueError(f"local_detuning must be 'rewrite' or 'direct', not {local_detuning!r}")
    if spec is not None and not isinstance(spec, DeviceSpec):
        raise TypeError(f"spec must be a DeviceSpec or None, not {type(spec).__name__}")
    one = row(schedule, batch_index, "Braket's AHS")
    if spec is not None and one.data.device not in (None, spec.device.id):
        raise FormatError(
            f"this schedule targets {one.data.device!r}, but spec= is {spec.device.id!r}; fix: "
            f"drop spec=, or discretise the schedule for {spec.device.id!r}"
        )
    phase_values = np.append(one.phase.values, one.phase.values[-1])
    detuning_times, detuning_values = one.detuning.times, one.detuning.values
    shifts: list[dict[str, Any]] = []
    if one.local is not None and one.weights is not None:
        if local_detuning == "rewrite":
            detuning_times = _union(one.detuning.times, one.local.times)
            detuning_values = np.interp(
                detuning_times, one.detuning.times, one.detuning.values
            ) + np.interp(detuning_times, one.local.times, one.local.values)
            _recheck(one, detuning_times, detuning_values, spec)
            magnitude = -one.local.values + 0.0
            pattern = [float(1.0 - w) for w in one.weights]
        else:
            magnitude = one.local.values
            pattern = [float(w) for w in one.weights]
        shifts.append({"magnitude": _field(one.local.times, magnitude, _PER_US, pattern)})
    return {
        "braketSchemaHeader": {"name": "braket.ir.ahs.program", "version": "1"},
        "setup": {
            "ahs_register": {
                "sites": [_si(point, _US) for point in one.positions],
                "filling": [1] * len(one.labels),
            }
        },
        "hamiltonian": {
            "drivingFields": [
                {
                    "amplitude": _field(
                        one.amplitude.times, one.amplitude.values, _PER_US, "uniform"
                    ),
                    "phase": _field(one.phase.times, phase_values, None, "uniform"),
                    "detuning": _field(detuning_times, detuning_values, _PER_US, "uniform"),
                }
            ],
            "localDetuning": shifts,
        },
    }


def _recheck(one: Row, times: Floats, values: Floats, spec: DeviceSpec | None) -> None:
    """Δ' against the device's global detuning limits: range (R9), slew (R10) and the
    minimum segment (R13) on the union grid. Not the value grid (R11): Δ' at the other
    grid's breakpoints is an interpolation, which the hardware discretises itself."""
    if spec is None:
        from cosmiq.devices._registry import available, cached

        device = one.data.device
        if device is None or device not in available():
            return
        spec = cached(device)

    def fixed(name: ChannelName, kind: Literal["pwl", "pwc"], t: Floats, v: Floats) -> ChannelData:
        return ChannelData(name, kind, tuple(t.tolist()), v[None, :], (False,) * len(v))

    channels: dict[ChannelName, ChannelData] = {
        "amplitude": fixed("amplitude", "pwl", one.amplitude.times, one.amplitude.values),
        "detuning": fixed("detuning", "pwl", times, values),
        "phase": fixed("phase", "pwc", one.phase.times, one.phase.values),
    }
    rewritten = ScheduleData(one.positions, one.labels, channels, None, spec.device.id, 1)
    found = [
        v
        for v in check(rewritten, spec)
        if v.channel == "detuning" and v.rule in ("R9", "R10", "R13")
    ]
    if found:
        prefix = "after Braket's local-detuning rewrite (Δ' = Δ + δ): "
        fix = "keep Δ + δ inside the global limits, or export with local_detuning='direct'"
        raise ConstraintError([replace(v, message=prefix + v.message, fix=fix) for v in found])


def shots_to_braket_bits(
    shots: Shots, *, loss: Literal["error", "fold"] = "error"
) -> dict[str, Any]:
    """{"pre_sequence": [[...]], "post_sequence": [[...]]} with Braket's meaning (post 1 =
    ground). An atom lost mid-sequence can't be represented, so loss="error" (the default,
    D11) raises CapabilityError; "fold" writes it as Rydberg. Empty sites map exactly.

    When the shots carry their `pre` and `post` images, those are written as they are;
    otherwise every site counts as filled, and post comes from the labels."""
    if loss not in ("error", "fold"):
        raise ValueError(f"loss must be 'error' or 'fold', not {loss!r}")
    labels = shots.labels
    pre = shots.pre if shots.pre is not None else np.ones_like(labels)
    lost = (labels == LOST) & (pre == 1)
    if loss == "error" and lost.any():
        shot, atom = (int(i[0]) for i in np.nonzero(lost))
        count = int(lost.sum())
        were = "1 atom was" if count == 1 else f"{count} atoms were"
        raise CapabilityError(
            f"{were} lost during the sequence (first: shot {shot}, atom {atom}); Braket's "
            f"bits read a lost atom as Rydberg, so they can't show it. Pass loss='fold' to "
            f"write lost atoms as Rydberg, as the hardware would (D11)"
        )
    if shots.post is not None:
        post = shots.post
    else:
        post = ((labels == GROUND) & (pre == 1)).astype(np.uint8)
    return {"pre_sequence": pre.tolist(), "post_sequence": post.tolist()}


def braket_bits_to_shots(bits: dict[str, Any]) -> Shots:
    """The inverse, for round trips: pre 1 and post 1 is ground, pre 1 and post 0 Rydberg,
    and an empty site (pre 0) gets label 0. Loss can't be recovered (Braket can't show it)."""
    pre = np.asarray(bits["pre_sequence"], dtype=np.uint8)
    post = np.asarray(bits["post_sequence"], dtype=np.uint8)
    labels = np.where((pre == 1) & (post == 0), RYDBERG, GROUND).astype(np.uint8)
    return Shots(labels, pre=pre, post=post)
