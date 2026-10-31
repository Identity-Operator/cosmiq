"""The device check (WP6, agent B): every rule in the plan's §6 table, as one pure function
on the torch-free ScheduleData, so the client and a GPU box at lease time run the same
code (D25). numpy only; no torch import in this module.

Fast path: one fused pass of numpy reductions answers "is anything broken?". Only when it
is does the detailed pass run, building a Violation for each failure; so a passing schedule
costs the same with `rounded_from` and `strict` as without.

Comparisons with the stored limits are exact, with three exceptions that only absorb
floating-point noise far below any device's resolution: times within `TIME_TOL`, positions
within `POSITION_TOL`, and slew rates within a relative `SLEW_RTOL`. A value is on a grid
when it is within `GRID_TOL` grid steps of a grid point.

Messages show frequencies (values and limits) with `cosmiq.units.format_frequency`, and
every other number in the same three-decimal style; where three decimals hide the
difference that matters (a value just past a limit, a value off a grid), the exact value
follows. Grid steps are written plainly in their unit: "grid of 0.001 rad/µs".
"""

import functools
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from cosmiq._errors import CapabilityError, FormatError, Violation
from cosmiq._wire import CHANNEL_ORDER, ChannelData, ChannelName, Floats, ScheduleData
from cosmiq.devices._spec import DeviceSpec, Geometry, LocalDetuningLimits, Timing
from cosmiq.units import _distinct_digits, format_frequency
from cosmiq.units import _number as _mhz_number

if TYPE_CHECKING:
    from cosmiq._schedule import Schedule

TIME_TOL = 1e-9
"""µs: two times closer than this are equal."""
POSITION_TOL = 1e-9
"""µm: two distances closer than this are equal."""
SLEW_RTOL = 1e-9
"""A slew rate passes up to slew_max * (1 + SLEW_RTOL)."""
GRID_TOL = 1e-6
"""A value within this many grid steps of a grid point is on the grid."""

_REQUIRED: tuple[ChannelName, ...] = ("amplitude", "detuning", "phase")
_SYMBOL = {"amplitude": "Ω", "detuning": "Δ", "phase": "φ", "local_detuning": "δ"}
_UNIT = {"amplitude": "rad/µs", "detuning": "rad/µs", "phase": "rad", "local_detuning": "rad/µs"}
_KIND = {"amplitude": "pwl", "detuning": "pwl", "phase": "pwc", "local_detuning": "pwl"}
_GRID_RULES = frozenset({"R4", "R11", "R12"})
_GRID_FIELDS = frozenset({"analog.rydberg_local.weight_resolution"})
_TWO_PI = 2 * math.pi

Bools = npt.NDArray[np.bool_]
Probe = Callable[[ScheduleData], float]
"""Measures a finding's quantity again on other data (the data before discretisation)."""


def check(
    data: "Schedule | ScheduleData",
    spec: DeviceSpec,
    *,
    strict: bool = False,
    rounded_from: "Schedule | ScheduleData | None" = None,
) -> list[Violation]:
    """All violations of `spec` (and, with strict=True, of the strict envelope). A Schedule
    is checked as its `to_data()`. Pass the pre-discretisation schedule as `rounded_from` so
    violations caused by rounding are marked. Never raises for a rule; raises FormatError
    for malformed data or data labelled for another device (`data.device` is not None and
    isn't `spec`'s id: N-14), TypeError for an argument of the wrong type, and
    CapabilityError when the device can't run the schedule at all (R5 trap layouts, or a
    local detuning on a device without one). A label with another capabilities version is
    fine: checking a document against the limits in force is what a re-check is for.

    The strict envelope is checked for every range, slew, spacing and duration rule, but
    not for the grids (R4, R11, R12, the weight grid): a schedule is discretised for its
    target, and the grids of two devices needn't nest."""
    data, before = _arguments(data, spec, rounded_from, "data")
    return _run(data, spec, strict, before, static=True)


def check_values(
    data: ScheduleData,
    spec: DeviceSpec,
    *,
    strict: bool = False,
    rounded_from: ScheduleData | None = None,
) -> list[Violation]:
    """`check` without the static rules, which read only the skeleton: the register (R1-R5,
    RD, RF on positions), the times (RT, R12-R15, RF on times) and the local weights (R18 on
    weights). It runs every rule that reads values (RF, R6-R11, R16, R18 on δ, and the slew
    R10).

    Not exported: it passes schedules the static rules would reject. It's for a caller
    that ran `check` on the same skeleton and cached the result (the program's forward)."""
    return _run(data, spec, strict, rounded_from, static=False)


def _envelopes(
    spec: DeviceSpec, strict: bool, same: Callable[[DeviceSpec, DeviceSpec], bool]
) -> list[tuple[DeviceSpec, str, bool]]:
    """(spec, envelope name, check the grids) for the target and, when strict, the envelope
    (unless `same` says its limits are the target's)."""
    targets = [(spec, "target", True)]
    if strict:
        from cosmiq.devices._registry import cached_strictest

        envelope = cached_strictest()
        if not same(spec, envelope):
            targets.append((envelope, "strict", False))
    return targets


def _run(
    data: ScheduleData,
    spec: DeviceSpec,
    strict: bool,
    rounded_from: ScheduleData | None,
    *,
    static: bool,
) -> list[Violation]:
    validate_structure(data)
    _same_device(data, spec)
    if rounded_from is not None:
        validate_structure(rounded_from)
        _same_structure(data, rounded_from)
    targets = _envelopes(spec, strict, _same_limits)
    for target, _, _ in targets:
        if static:
            _require_no_layout(target)
        if data.local_weights is not None and target.analog.rydberg_local is None:
            raise CapabilityError(f"{target.ref} has no local detuning map (R18)")
    if all(_passes(data, target, static, grids) for target, _, grids in targets):
        return []
    violations: list[Violation] = []
    for target, envelope_name, grids in targets:
        fixes = _fix_spec(target, spec)
        found = _check_one(data, target, envelope_name, rounded_from, static, grids, fixes)
        seen = {_key(v) for v in violations}
        violations += [v for v in found if _key(v) not in seen]
    return violations


def check_register(
    positions_and_labels: "Schedule | ScheduleData",
    spec: DeviceSpec,
    *,
    strict: bool = False,
    rounded_from: "Schedule | ScheduleData | None" = None,
) -> list[Violation]:
    """The register rules alone (R1-R4, RD, RF; R5 raises CapabilityError), for to_target
    before any drive is known. Only `positions`, `labels` and `device` are read (of a
    Schedule, its `to_data()`). With strict=True, the strict envelope's register rules too
    (but not its position grid, R4). Pass the positions before rounding
    (`devices._discretize.round_register`) as `rounded_from`, so violations that only the
    rounding caused are marked. Raises TypeError for an argument of the wrong type, and
    FormatError for a register labelled for another device, as `check` does."""
    positions_and_labels, rounded_from = _arguments(
        positions_and_labels, spec, rounded_from, "positions_and_labels"
    )
    positions = _positions(positions_and_labels)
    _same_device(positions_and_labels, spec)
    labels = positions_and_labels.labels
    before: Floats | None = None
    if rounded_from is not None:
        before = _positions(rounded_from)
        if before.shape != positions.shape:
            raise FormatError("rounded_from must have the same atoms as the checked register")
    targets = _envelopes(spec, strict, lambda a, b: a.geometry == b.geometry)
    violations: list[Violation] = []
    for target, envelope_name, grids in targets:
        _require_no_layout(target)
        fixes = _fix_spec(target, spec)
        findings = list(_register_rules(positions, labels, target, grids, fixes))
        if rounded_from is not None and before is not None:
            earlier = _register_rules(before, rounded_from.labels, target, grids, fixes)
            _mark(findings, earlier, rounded_from)
        seen = {_key(v) for v in violations}
        found = _finalize(findings, target, envelope_name, batch_size=1)
        violations += [v for v in found if _key(v) not in seen]
    return violations


# --- structure -----------------------------------------------------------------------------


def _arguments(
    data: "Schedule | ScheduleData",
    spec: DeviceSpec,
    rounded_from: "Schedule | ScheduleData | None",
    name: str,
) -> tuple[ScheduleData, ScheduleData | None]:
    """The data and rounded_from as ScheduleData (a Schedule through `to_data()`), after
    checking the argument types."""
    if not isinstance(spec, DeviceSpec):
        raise TypeError(f"spec must be a DeviceSpec, not {type(spec).__name__}")
    before = None if rounded_from is None else _as_data(rounded_from, "rounded_from")
    return _as_data(data, name), before


def _as_data(value: "Schedule | ScheduleData", name: str) -> ScheduleData:
    if isinstance(value, ScheduleData):
        return value
    # Imported here, not at the top: this module stays importable without torch (D25), and
    # a Schedule only exists once cosmiq._schedule (and torch) is loaded anyway.
    from cosmiq._schedule import Schedule

    if isinstance(value, Schedule):
        return value.to_data()
    raise TypeError(f"{name} must be a Schedule or a ScheduleData, not {type(value).__name__}")


def _positions(data: ScheduleData) -> Floats:
    positions = np.asarray(data.positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[0] < 1:
        raise FormatError(f"positions must be [N, 2] with N >= 1, not {positions.shape}")
    if positions.shape[0] != len(data.labels):
        raise FormatError(f"{positions.shape[0]} positions but {len(data.labels)} labels")
    return positions


def validate_structure(data: ScheduleData) -> None:
    """Raises FormatError unless `data` has the shapes ScheduleData promises."""
    _positions(data)
    if data.batch_size < 1:
        raise FormatError(f"batch_size must be at least 1, not {data.batch_size}")
    missing = [name for name in _REQUIRED if name not in data.channels]
    if missing:
        raise FormatError(f"missing channels: {', '.join(missing)}")
    for key, channel in data.channels.items():
        if key not in CHANNEL_ORDER or channel.name != key:
            raise FormatError(f"channel {key!r} is not one of {CHANNEL_ORDER} or misnamed")
        _validate_channel(channel, data.batch_size)
    has_local = "local_detuning" in data.channels
    if has_local != (data.local_weights is not None):
        raise FormatError("local_detuning is present exactly when local_weights is not None")
    if data.local_weights is not None:
        weights = np.asarray(data.local_weights, dtype=np.float64)
        if weights.shape != (len(data.labels),):
            raise FormatError(f"local_weights must be [{len(data.labels)}], not {weights.shape}")


def _validate_channel(channel: ChannelData, batch_size: int) -> None:
    values = np.asarray(channel.values)
    name = channel.name
    if values.ndim != 2 or values.shape[0] != batch_size or values.shape[1] < 1:
        raise FormatError(f"{name}: values must be [{batch_size}, K >= 1], not {values.shape}")
    count = values.shape[1]
    if channel.kind == "pwl":
        expected = count
    elif channel.kind == "pwc":
        expected = count + 1
    else:
        raise FormatError(f"{name}: kind must be 'pwl' or 'pwc', not {channel.kind!r}")
    if len(channel.times) != expected or expected < 2:
        raise FormatError(
            f"{name}: a {channel.kind} channel with {count} values needs {expected} times "
            f"(at least 2), not {len(channel.times)}"
        )
    if len(channel.free) != count:
        raise FormatError(f"{name}: free has {len(channel.free)} entries for {count} values")


def _same_structure(data: ScheduleData, other: ScheduleData) -> None:
    same = (
        np.shape(data.positions) == np.shape(other.positions)
        and data.batch_size == other.batch_size
        and list(data.channels) == list(other.channels)
        and all(
            (c.kind, len(c.times)) == (other.channels[n].kind, len(other.channels[n].times))
            for n, c in data.channels.items()
        )
    )
    if not same:
        raise FormatError("rounded_from must have the same structure as the checked data")


def _same_device(data: ScheduleData, spec: DeviceSpec) -> None:
    """A schedule labelled for one device isn't checked against another's limits: its label
    would then claim a check that never ran (N-14)."""
    if data.device is not None and data.device != spec.device.id:
        raise FormatError(
            f"this schedule is labelled for {data.device!r}, but spec is {spec.device.id!r}; "
            f"fix: check it against that device's spec, or discretise it for "
            f"{spec.device.id!r} (cosmiq.devices.discretize)"
        )


def _require_no_layout(spec: DeviceSpec) -> None:
    if spec.geometry.requires_layout:
        raise CapabilityError(
            f"{spec.ref} requires a trap layout (R5), and cosmiq doesn't support layouts yet"
        )


def _same_limits(spec: DeviceSpec, other: DeviceSpec) -> bool:
    return (spec.geometry, spec.timing, spec.analog) == (other.geometry, other.timing, other.analog)


def _fix_spec(limits: DeviceSpec, target: DeviceSpec) -> DeviceSpec:
    """What fix lines are computed from: `limits` (the strict envelope's) and `target`'s at
    once, on the target's grids and clock, since a schedule is rounded onto those (M1). The
    target itself when it is the one checked. Not validated: its minimum segment needn't be
    a whole number of the target's clock periods, and fix lines round it up."""
    if limits is target:
        return target
    g, tg = limits.geometry, target.geometry
    geometry = tg.model_copy(
        update={
            "max_atoms": min(g.max_atoms, tg.max_atoms),
            "half_width": min(g.half_width, tg.half_width),
            "half_height": min(g.half_height, tg.half_height),
            "min_spacing": max(g.min_spacing, tg.min_spacing),
        }
    )
    timing = target.timing.model_copy(
        update={
            "min_segment": max(limits.timing.min_segment, target.timing.min_segment),
            "max_duration": min(limits.timing.max_duration, target.timing.max_duration),
        }
    )
    d, td = limits.analog.rydberg_global, target.analog.rydberg_global
    drive = td.model_copy(
        update={
            "amplitude": td.amplitude.model_copy(
                update={
                    "max": min(d.amplitude.max, td.amplitude.max),
                    "slew_max": min(d.amplitude.slew_max, td.amplitude.slew_max),
                }
            ),
            "detuning": td.detuning.model_copy(
                update={
                    "min": max(d.detuning.min, td.detuning.min),
                    "max": min(d.detuning.max, td.detuning.max),
                    "slew_max": min(d.detuning.slew_max, td.detuning.slew_max),
                }
            ),
            "phase": td.phase.model_copy(
                update={
                    "min": max(d.phase.min, td.phase.min),
                    "max": min(d.phase.max, td.phase.max),
                }
            ),
        }
    )
    local, tl = limits.analog.rydberg_local, target.analog.rydberg_local
    if local is not None and tl is not None:
        tl = tl.model_copy(
            update={
                "min": max(local.min, tl.min),
                "max": min(local.max, tl.max),
                "slew_max": min(local.slew_max, tl.slew_max),
                "max_sites": min(local.max_sites, tl.max_sites),
                "min_spacing": max(local.min_spacing, tl.min_spacing),
            }
        )
    analog = target.analog.model_copy(update={"rydberg_global": drive, "rydberg_local": tl})
    return target.model_copy(update={"geometry": geometry, "timing": timing, "analog": analog})


# --- the fast pass -------------------------------------------------------------------------


def _off_grid(values: Floats, step: float) -> bool:
    ticks = values / step
    return bool(np.abs(ticks - np.rint(ticks)).max(initial=0.0) > GRID_TOL)


def _bounds_table(spec: DeviceSpec) -> dict[ChannelName, tuple[float, float, float, float | None]]:
    """(low, high, resolution, slew) of each channel's values on this device."""
    drive = spec.analog.rydberg_global
    a, d, p = drive.amplitude, drive.detuning, drive.phase
    table: dict[ChannelName, tuple[float, float, float, float | None]] = {
        "amplitude": (0.0, a.max, a.resolution, a.slew_max),
        "detuning": (d.min, d.max, d.resolution, d.slew_max),
        "phase": (p.min, p.max, p.resolution, None),
    }
    local = spec.analog.rydberg_local
    if local is not None:
        table["local_detuning"] = (local.min, local.max, local.resolution, local.slew_max)
    return table


def _segments(times: Floats) -> tuple[Floats, Bools]:
    """Clean times (non-finite set to 0) and the segments a slew can be measured on."""
    finite = np.isfinite(times)
    clean = np.where(finite, times, 0.0)
    return clean, finite[:-1] & finite[1:] & (np.diff(clean) > 0)


@dataclass(frozen=True)
class _Layout:
    """Everything the fast pass needs that depends only on the skeleton and the limits: the
    channels' values side by side in one [B, S] row, with a limit per entry."""

    kinds_ok: bool
    times_ok: bool
    """The static time rules (RT, R12-R15, RF on times) all pass."""
    lows: Floats
    highs: Floats
    steps: Floats
    zero: npt.NDArray[np.intp]
    """Entries that must be 0 (Ω's first and last)."""
    durations: Floats
    """[S - 1]: segment durations, 1 where no slew is measured."""
    slews: Floats
    """[S - 1]: the largest allowed |slope|, inf where no slew is measured."""


Bound = tuple[float, float, float, float | None]
Skeleton = tuple[tuple[str, str, tuple[float, ...]], ...]


@functools.lru_cache(maxsize=128)
def _layout(
    skeleton: Skeleton,
    bounds: tuple[Bound, ...],
    start_end_zero: bool,
    timing: tuple[float, ...],
    grids: bool,
) -> _Layout:
    clock, min_segment, max_duration = timing
    lows: list[Floats] = []
    highs: list[Floats] = []
    steps: list[Floats] = []
    durations: list[Floats] = []
    slews: list[Floats] = []
    zero: list[int] = []
    kinds_ok = times_ok = True
    offset = 0
    for (name, kind, raw_times), (low, high, step, slew) in zip(skeleton, bounds, strict=True):
        times = np.asarray(raw_times, dtype=np.float64)
        count = len(times) if kind == "pwl" else len(times) - 1
        kinds_ok = kinds_ok and kind == _KIND[name]
        times_ok = times_ok and _times_pass(times, clock, min_segment, grids)
        lows.append(np.full(count, low))
        highs.append(np.full(count, high))
        steps.append(np.full(count, step))
        if offset:  # the gap between two channels is no segment
            durations.append(np.ones(1))
            slews.append(np.full(1, math.inf))
        clean, segments = _segments(times)
        measured = segments if (slew is not None and kind == "pwl") else np.zeros_like(segments)
        durations.append(np.where(measured, np.diff(clean), 1.0)[: count - 1])
        slews.append(np.where(measured, (slew or 0.0) * (1 + SLEW_RTOL), math.inf)[: count - 1])
        if name == "amplitude" and start_end_zero:
            zero += [offset, offset + count - 1]
        offset += count
    ends = [times[-1] for _, _, times in skeleton]
    times_ok = times_ok and max(ends) - min(ends) <= TIME_TOL
    times_ok = times_ok and max(ends) <= max_duration + TIME_TOL
    return _Layout(
        kinds_ok=kinds_ok,
        times_ok=times_ok,
        lows=np.concatenate(lows),
        highs=np.concatenate(highs),
        steps=np.concatenate(steps),
        zero=np.asarray(zero, dtype=np.intp),
        durations=np.concatenate(durations),
        slews=np.concatenate(slews),
    )


def _passes(data: ScheduleData, spec: DeviceSpec, static: bool, grids: bool = True) -> bool:
    """True exactly when the detailed pass would find nothing (tests hold it to that).
    `grids=False` leaves out the grid rules, as for the strict envelope."""
    table = _bounds_table(spec)
    names = [name for name in CHANNEL_ORDER if name in data.channels]
    channels = [data.channels[name] for name in names]
    timing = spec.timing
    layout = _layout(
        tuple((c.name, c.kind, c.times) for c in channels),
        tuple(table[name] for name in names),
        spec.analog.rydberg_global.amplitude.start_end_zero,
        (timing.clock_period, timing.min_segment, timing.max_duration),
        grids,
    )
    if not layout.kinds_ok:
        return False
    values = np.concatenate([np.asarray(c.values, dtype=np.float64) for c in channels], axis=1)
    if not np.isfinite(values).all():
        return False
    if (values < layout.lows).any() or (values > layout.highs).any():
        return False
    ticks = values / layout.steps
    if grids and np.abs(ticks - np.rint(ticks)).max() > GRID_TOL:
        return False
    if values[:, layout.zero].any():
        return False
    if (np.abs(np.diff(values, axis=1)) / layout.durations > layout.slews).any():
        return False
    if not static:
        return True
    if not layout.times_ok:
        return False
    positions = _positions(data)
    raw = positions.tobytes()
    if not _register_passes(raw, positions.shape, spec.geometry, grids):
        return False
    local = spec.analog.rydberg_local
    if data.local_weights is not None and local is not None:
        weights = np.asarray(data.local_weights, dtype=np.float64).tobytes()
        return _weights_pass(raw, weights, local, grids)
    return True


def _times_pass(times: Floats, clock: float, min_segment: float, grids: bool) -> bool:
    if not np.isfinite(times).all() or times[0] != 0.0:
        return False
    if grids and _off_grid(times, clock):
        return False
    return bool(np.min(np.diff(times)) >= min_segment - TIME_TOL)


def _close_pairs(points: Floats, minimum: float) -> tuple[npt.NDArray[np.intp], Floats]:
    """Index pairs [2, P] (i < j) of `points` closer than `minimum`, and their distances."""
    dx = points[:, 0, None] - points[None, :, 0]
    dy = points[:, 1, None] - points[None, :, 1]
    squared = dx * dx + dy * dy
    close = squared < (minimum - POSITION_TOL) ** 2
    # The diagonal (each point with itself) is always "close": anything more is a pair.
    if int(close.sum()) == len(points):
        return np.zeros((2, 0), dtype=np.intp), np.zeros(0)
    first, second = np.nonzero(np.triu(close, k=1))
    return np.stack([first, second]), np.sqrt(squared[first, second])


@functools.lru_cache(maxsize=128)
def _register_passes(raw: bytes, shape: tuple[int, ...], geometry: Geometry, grids: bool) -> bool:
    positions = np.frombuffer(raw).reshape(shape)
    if shape[1] != 2 or not np.isfinite(positions).all() or shape[0] > geometry.max_atoms:
        return False
    half = np.array([geometry.half_width, geometry.half_height]) + POSITION_TOL
    if (np.abs(positions) > half).any():
        return False
    if grids and _off_grid(positions, geometry.position_resolution):
        return False
    pairs, _ = _close_pairs(positions, geometry.min_spacing)
    return bool(pairs.shape[1] == 0)


@functools.lru_cache(maxsize=128)
def _weights_pass(
    raw_positions: bytes, raw_weights: bytes, local: LocalDetuningLimits, grids: bool
) -> bool:
    weights = np.frombuffer(raw_weights)
    if not np.isfinite(weights).all() or np.min(weights) < 0 or np.max(weights) > 1:
        return False
    if grids and _off_grid(weights, local.weight_resolution):
        return False
    addressed = weights > 0
    if addressed.sum() > local.max_sites:
        return False
    positions = np.frombuffer(raw_positions).reshape(len(weights), 2)
    pairs, _ = _close_pairs(positions[addressed], local.min_spacing)
    return bool(pairs.shape[1] == 0)


# --- findings ------------------------------------------------------------------------------


@dataclass
class _Finding:
    rule: str
    text: str
    fix: str
    field: str | None = None
    channel: ChannelName | None = None
    index: int | None = None
    atoms: tuple[int, ...] = ()
    batch_index: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    value: float | None = None
    limit: float | None = None
    unit: str | None = None
    probe: Probe | None = None
    caused_by_rounding: bool = False
    rounding_fix: str | None = None
    """The fix when discretisation caused it (N-11): put the values on the grid first."""

    def key(self) -> tuple[object, ...]:
        return (self.rule, self.field, self.channel, self.index, self.atoms, self.batch_index)


def _key(v: Violation) -> tuple[object, ...]:
    return (v.rule, v.field, v.channel, v.index, v.atoms, v.batch_index)


def _check_one(
    data: ScheduleData,
    spec: DeviceSpec,
    envelope: str,
    pre: ScheduleData | None,
    static: bool,
    grids: bool,
    fixes: DeviceSpec | None = None,
) -> list[Violation]:
    """`spec`'s violations; their fix lines are computed from `fixes` (`_fix_spec`), or from
    `spec` itself."""
    fixes = spec if fixes is None else fixes
    findings = list(_all_rules(data, spec, static, grids, fixes))
    if pre is not None:
        _mark(findings, _all_rules(pre, spec, static, grids, fixes), pre)
    return _finalize(findings, spec, envelope, batch_size=data.batch_size)


def _mark(findings: list[_Finding], earlier: Iterator[_Finding], pre: ScheduleData) -> None:
    """Mark the findings that only discretisation caused, and note the earlier values. Their
    fix becomes the rounding fix, where the rule has one: the limit itself was met before."""
    before = {f.key() for f in earlier if not _is_grid(f)}
    for finding in findings:
        finding.caused_by_rounding = not _is_grid(finding) and finding.key() not in before
        if finding.caused_by_rounding and finding.rounding_fix is not None:
            finding.fix = finding.rounding_fix
        if finding.probe is not None and finding.unit is not None:
            old = finding.probe(pre)
            if old != finding.value:
                finding.text += f" (it was {_shown(old, finding.unit)} before discretisation)"


def _is_grid(finding: _Finding) -> bool:
    return finding.rule in _GRID_RULES or finding.field in _GRID_FIELDS


def _finalize(
    findings: list[_Finding], spec: DeviceSpec, envelope: str, *, batch_size: int
) -> list[Violation]:
    """Findings to Violations; a value rule broken identically in every batch row (B > 1)
    becomes one violation with batch_index None."""
    groups: dict[tuple[object, ...], list[_Finding]] = {}
    for finding in findings:
        groups.setdefault(finding.key()[:-1], []).append(finding)
    out: list[Violation] = []
    for group in groups.values():
        first = group[0]
        uniform = (
            batch_size > 1
            and first.batch_index is not None
            and len(group) == batch_size
            and len({(f.value, f.caused_by_rounding, f.text) for f in group}) == 1
        )
        if uniform:
            every = replace(first, batch_index=None)
            out.append(_violation(every, spec, envelope, " (every batch row)"))
            continue
        for finding in group:
            where = ""
            if batch_size > 1 and finding.batch_index is not None:
                where = f" (batch row {finding.batch_index})"
            out.append(_violation(finding, spec, envelope, where))
    return out


def _violation(finding: _Finding, spec: DeviceSpec, envelope: str, where: str) -> Violation:
    prefix = "strict envelope: " if envelope == "strict" else ""
    caused = " (caused by discretisation)" if finding.caused_by_rounding else ""
    return Violation(
        rule=finding.rule,
        message=f"{prefix}{finding.text}{where}{caused}",
        device=spec.ref,
        field=finding.field,
        channel=finding.channel,
        t_start=finding.t_start,
        t_end=finding.t_end,
        atoms=finding.atoms,
        index=finding.index,
        batch_index=finding.batch_index,
        value=finding.value,
        limit=finding.limit,
        unit=finding.unit,
        caused_by_rounding=finding.caused_by_rounding,
        envelope="strict" if envelope == "strict" else "target",
        fix=finding.fix,
    )


def _all_rules(
    data: ScheduleData, spec: DeviceSpec, static: bool, grids: bool, fixes: DeviceSpec
) -> Iterator[_Finding]:
    local = spec.analog.rydberg_local
    limits = _limits(spec, local, fixes)
    positions = _positions(data)
    if static:
        yield from _register_rules(positions, data.labels, spec, grids, fixes)
    for name in CHANNEL_ORDER:
        if name in data.channels:
            channel = data.channels[name]
            yield from _channel_rules(channel, limits[name], spec, static, grids, fixes)
    if static:
        yield from _duration_rules(data, spec, fixes)
        if data.local_weights is not None and local is not None:
            weights = np.asarray(data.local_weights, dtype=np.float64)
            yield from _local_rules(positions, weights, data.labels, local, grids, fixes)


# --- formatting ----------------------------------------------------------------------------


def _number(x: float) -> str:
    """cosmiq.units.format_frequency's number style: three decimals, scientific notation
    below 0.01 and from 1e7 up."""
    if x == 0 or not math.isfinite(x) or 1e-2 <= abs(x) < 1e7:
        return f"{x:.3f}"
    return f"{x:.3e}"


def _quantity(value: float, unit: str, versus: float | None = None) -> str:
    """`value` in its unit; a frequency (or a slew) also in MHz, with the MHz digits that
    tell it apart from `versus` (the limit it's shown with: cosmiq.units.format_frequency)."""
    value = float(value) + 0.0  # -0.0 prints as 0
    if unit == "rad/µs":
        return format_frequency(value, versus=versus)
    if unit == "rad/µs²":
        sign = "-" if value < 0 else ""
        mhz = value / _TWO_PI
        digits = _distinct_digits(mhz, None if versus is None else float(versus) / _TWO_PI)
        return f"{_number(value)} rad/µs² ({sign}2π·{_mhz_number(abs(mhz), digits)} MHz/µs)"
    return f"{_number(value)} {unit}".rstrip()


def _step(step: float, unit: str) -> str:
    """A grid step, plainly in the unit it applies to ("0.001 rad/µs"): no MHz, since a
    resolution isn't a frequency anyone tunes to."""
    return f"{step:.10g} {unit}".rstrip()


def _shown(value: float, unit: str) -> str:
    """`_quantity`, followed by the exact value when three decimals hide it."""
    text = _quantity(value, unit)
    if abs(float(_number(value)) - value) > 1e-12 * max(1.0, abs(value)):  # not just noise
        text += f" (exactly {float(value)!r})"
    return text


def _versus(value: float, limit: float, unit: str) -> tuple[str, str]:
    """A value and the limit it broke, exact where they would print the same (and with the
    MHz digits that tell them apart)."""
    a, b = _quantity(value, unit, limit), _quantity(limit, unit, value)
    if _number(float(value) + 0.0) == _number(float(limit) + 0.0):
        return f"{a} (exactly {float(value)!r})", f"{b} (exactly {float(limit)!r})"
    return a, b


def _whole(step: float) -> int | None:
    """n when `step` is 1/n for a whole n (0.004 µs, 0.001 rad/µs), else None."""
    inverse = 1.0 / step
    whole = round(inverse)
    return whole if whole >= 1 and abs(inverse - whole) <= 1e-9 * inverse else None


def _tick(k: int, step: float) -> float:
    """Grid point k, as the nearest float to the decimal grid value: on a 1/n grid k / n,
    exactly as discretize rounds (0.248, not 0.24800000000000003); on another, k·step with
    its float noise rounded off at 15 significant digits (-6.09e-05, not
    -6.0899999999999996e-05), still within GRID_TOL of the grid."""
    whole = _whole(step)
    return k / whole if whole is not None else float(f"{k * step:.15g}")


def grid_inside(limit: float, step: float, *, upper: bool) -> float:
    """The grid value nearest `limit` on its allowed side, computed as discretize rounds, so
    the float itself never crosses the limit (15.079644… on the 0.001 grid is 15.079)."""
    whole = _whole(step)
    ticks = limit * whole if whole is not None else limit / step
    k = math.floor(ticks + 1e-9) if upper else math.ceil(ticks - 1e-9)
    if upper and _tick(k, step) > limit:
        k -= 1
    if not upper and _tick(k, step) < limit:
        k += 1
    return _tick(k, step)


def _exact(value: float) -> str:
    """`value` with three decimals, or as many more as it takes to read back as the same
    float: a number a fix line prints is the number to type."""
    value = float(value) + 0.0
    texts = (f"{value:.{digits}f}" for digits in range(3, 18))
    return next((text for text in texts if float(text) == value), repr(value))


def _at_least(value: float) -> str:
    """`value` rounded up, to three decimals or as many more as it takes to stay at least
    `value`: a margin a fix line asks for."""
    texts = (f"{math.ceil(value * 10**d) / 10**d:.{d}f}" for d in range(3, 18))
    return next((text for text in texts if float(text) >= value), repr(float(value)))


def _inside(value: float, limit: float, unit: str, step: float, *, upper: bool) -> str:
    """A grid value inside a limit, as a fix line prints it: exactly (typed in, it is on the
    grid and inside the limit), and a frequency in MHz too, rounded toward the inside with
    the digits that make `x * MHz` round onto the same grid value, as discretize rounds it
    (2π·17.99999991 MHz for 113.097335 rad/µs)."""
    shown = f"{_exact(value)} {unit}".rstrip()
    if unit != "rad/µs":
        return shown
    mhz = value / _TWO_PI

    def typed(digits: int) -> float:
        scale = 10.0**digits
        return (math.floor(mhz * scale) if upper else math.ceil(mhz * scale)) / scale

    def plays_the_value(digits: int) -> bool:
        played = typed(digits) * _TWO_PI
        kept = played <= limit if upper else played >= limit
        return kept and abs(played - value) <= step / 4

    digits = next((d for d in range(3, 13) if plays_the_value(d)), 12)
    sign = "-" if value < 0 else ""
    return f"{shown} ({sign}2π·{abs(typed(digits)):.{digits}f} MHz)"


def _window(kind: str, times: Floats, index: int) -> tuple[float, float]:
    if kind == "pwc":
        return float(times[index]), float(times[index + 1])
    return float(times[index]), float(times[index])


def _at(t0: float, t1: float) -> str:
    if t0 == t1:
        return f"t = {_number(t0)} µs"
    return f"t = {_number(t0)} … {_number(t1)} µs"


# --- probes: the same quantity, measured on the data before discretisation ------------------


def _coordinate_probe(atom: int, axis: int) -> Probe:
    def probe(data: ScheduleData) -> float:
        return abs(float(_positions(data)[atom, axis]))

    return probe


def _distance_probe(i: int, j: int) -> Probe:
    def probe(data: ScheduleData) -> float:
        positions = _positions(data)
        return float(np.linalg.norm(positions[i] - positions[j]))

    return probe


def _segment_probe(name: ChannelName, k: int) -> Probe:
    def probe(data: ScheduleData) -> float:
        times = data.channels[name].times
        return float(times[k + 1] - times[k])

    return probe


def _value_probe(name: ChannelName, b: int, k: int) -> Probe:
    def probe(data: ScheduleData) -> float:
        return float(np.asarray(data.channels[name].values)[b, k])

    return probe


def _slope_probe(name: ChannelName, b: int, k: int) -> Probe:
    def probe(data: ScheduleData) -> float:
        channel = data.channels[name]
        values = np.asarray(channel.values, dtype=np.float64)
        change = abs(values[b, k + 1] - values[b, k])
        return float(change / (channel.times[k + 1] - channel.times[k]))

    return probe


def _end_probe(data: ScheduleData) -> float:
    return max(float(channel.times[-1]) for channel in data.channels.values())


# --- the register (R1-R4, RD, RF) -------------------------------------------------------------


def _register_rules(
    positions: Floats,
    labels: tuple[str, ...],
    spec: DeviceSpec,
    grids: bool = True,
    fixes: DeviceSpec | None = None,
) -> Iterator[_Finding]:
    geometry = spec.geometry
    named = (spec if fixes is None else fixes).geometry  # the limits fix lines name
    count, dims = positions.shape
    if dims != 2:
        yield _Finding(
            "RD",
            f"positions have {dims} coordinates, but atoms sit in a plane",
            "give each atom [x, y] in µm",
            value=float(dims),
            limit=2.0,
            unit="dimensions",
        )
        return
    finite = np.isfinite(positions).all(axis=1)
    for i in np.flatnonzero(~finite):
        yield _Finding(
            "RF",
            f"atom {labels[i]} has a non-finite position {positions[i].tolist()}",
            "every coordinate must be a finite number of µm",
            atoms=(int(i),),
        )
    if count > geometry.max_atoms:
        yield _Finding(
            "R1",
            f"{count} atoms, more than the {geometry.max_atoms} this device holds",
            f"use at most {named.max_atoms} atoms, or target a larger device",
            field="geometry.max_atoms",
            value=float(count),
            limit=float(geometry.max_atoms),
            unit="atoms",
        )
    width, height = geometry.half_width, geometry.half_height
    step, played = geometry.position_resolution, named.position_resolution
    halves = (named.half_width, named.half_height)
    inside = [_exact(grid_inside(half, played, upper=True)) for half in halves]
    window = f"|x| <= {inside[0]} µm and |y| <= {inside[1]} µm"
    for axis, (name, half) in enumerate((("half_width", width), ("half_height", height))):
        coordinate = "xy"[axis]
        outside = finite & (np.abs(positions[:, axis]) > half + POSITION_TOL)
        for i in np.flatnonzero(outside):
            value = float(positions[i, axis])
            shown, limit = _versus(abs(value), half, "µm")
            sign = "-" if value < 0 else ""
            yield _Finding(
                "R2",
                f"atom {labels[i]} is at {coordinate} = {sign}{shown}, outside the field "
                f"of view |{coordinate}| <= {limit}",
                f"move it inside {window} (positions are absolute, from the beam axis)",
                field=f"geometry.{name}",
                atoms=(int(i),),
                value=abs(value),
                limit=half,
                unit="µm",
                probe=_coordinate_probe(int(i), axis),
            )
    yield from _spacing(
        positions,
        labels,
        finite,
        geometry.min_spacing,
        (named.min_spacing, played),
        rule="R3",
        field="geometry.min_spacing",
    )
    ticks = np.where(finite[:, None], positions, 0.0) / step
    on_grid = (np.abs(ticks - np.rint(ticks)) <= GRID_TOL).all(axis=1) | (not grids)
    for i in np.flatnonzero(finite & ~on_grid):
        x, y = (float(v) for v in positions[i])
        yield _Finding(
            "R4",
            f"atom {labels[i]} at ({x!r}, {y!r}) µm is off the {_step(step, 'µm')} position grid",
            "discretise first (cosmiq.devices.discretize)",
            field="geometry.position_resolution",
            atoms=(int(i),),
            limit=step,
            unit="µm",
        )


def _spacing(
    positions: Floats,
    labels: tuple[str, ...],
    include: Bools,
    minimum: float,
    fix_with: tuple[float, float],
    *,
    rule: str,
    field: str,
    channel: ChannelName | None = None,
) -> Iterator[_Finding]:
    """`minimum` is the limit checked; `fix_with` the (minimum, position grid) fix lines use."""
    index = np.flatnonzero(include)
    pairs, distances = _close_pairs(positions[index], minimum)
    what = "addressed atoms" if channel else "atoms"
    least, grid = fix_with
    apart = _exact(grid_inside(least, grid, upper=False))  # on the grid, not below (m1)
    rounded = spacing_fix(least, grid, "brought them closer")
    for (a, b), distance in zip(pairs.T.tolist(), distances.tolist(), strict=True):
        i, j = int(index[a]), int(index[b])
        shown, limit = _versus(distance, minimum, "µm")
        yield _Finding(
            rule,
            f"{what} {labels[i]} and {labels[j]} are {shown} apart, closer than {limit}",
            f"space them at least {apart} µm apart",
            field=field,
            channel=channel,
            atoms=(i, j),
            value=distance,
            limit=minimum,
            unit="µm",
            probe=_distance_probe(i, j),
            rounding_fix=rounded,
        )


def spacing_fix(minimum: float, grid: float, what: str) -> str:
    """The fix for atoms that rounding onto the position grid `what` ("brought them closer")
    (N-11): the grid value at least `minimum`, and that plus √2 grid steps as a margin, since
    rounding moves each coordinate by at most half a step, so a distance by at most √2."""
    apart = grid_inside(minimum, grid, upper=False)
    return (
        f"rounding onto the {_step(grid, 'µm')} position grid {what}: put the positions on "
        f"that grid first, at least {_exact(apart)} µm apart, or space them at least "
        f"{_at_least(apart + math.sqrt(2) * grid)} µm apart before rounding (rounding moves "
        f"a distance by at most √2 grid steps)"
    )


# --- channel limits -----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Bound:
    rule: str
    field: str | None
    limit: float
    upper: bool
    """True for a maximum, False for a minimum."""
    fix: str


@dataclass(frozen=True)
class _Limits:
    bounds: tuple[_Bound, ...]
    resolution_field: str
    resolution: float
    slew_field: str | None = None
    slew: float | None = None
    fix_slew: float | None = None
    """The slew fix lines spread a change for: `slew`, or within the target's too (strict)."""


_REWRITE = (
    "the local detuning is never positive (δ <= 0). Where δ >= 0 throughout, the rewrite "
    "Δ' = Δ + δ, weights c' = 1 - c and δ' = -δ keeps every atom's detuning Δ + c·δ (what "
    "cosmiq.export.to_braket_ahs does); it is valid when Δ + δ stays within Δ's limits (R9, "
    "R10, and R13 on the union of both channels' breakpoints) and the new weights fit the "
    "local map (its site count and spacing)"
)
"""R18's fix for δ > 0 on a device whose δ maximum is 0 (N-12, m2): shifting every atom up
with Δ alone would change the detuning of the atoms with c < 1."""


def _range(
    rule: str,
    name: ChannelName,
    path: str,
    limits: tuple[float, float],
    shown: tuple[float, float, float],
    where: str,
) -> tuple[_Bound, ...]:
    """A min-max rule checking `limits`; its fix names `shown`'s (low, high, step)."""
    symbol, unit = _SYMBOL[name], _UNIT[name]
    low, high, step = shown
    low_in = _inside(grid_inside(low, step, upper=False), low, unit, step, upper=False)
    high_in = _inside(grid_inside(high, step, upper=True), high, unit, step, upper=True)
    fix = f"keep {symbol} within [{low_in}, {high_in}], the {where}"
    return (
        _Bound(rule, f"{path}.min", limits[0], upper=False, fix=fix),
        _Bound(rule, f"{path}.max", limits[1], upper=True, fix=fix),
    )


def _limits(
    spec: DeviceSpec, local: LocalDetuningLimits | None, fixes: DeviceSpec
) -> dict[ChannelName, _Limits]:
    """Each channel's bounds (`spec`'s) and fix lines (on `fixes`' limits and grids)."""
    drive, shown = spec.analog.rydberg_global, fixes.analog.rydberg_global
    amp, det, phase = drive.amplitude, drive.detuning, drive.phase
    path = "analog.rydberg_global"
    strict = fixes is not spec  # fix lines on the target's grid, inside both limits (M1)
    where = (
        "target's grid values closest to both its limits and the strict envelope's"
        if strict
        else "grid values closest to the limits"
    )
    one = (
        "target's grid value closest to both its limit and the strict envelope's"
        if strict
        else "grid value closest to the limit"
    )
    a = shown.amplitude
    amp_in = grid_inside(a.max, a.resolution, upper=True)
    amp_shown = _inside(amp_in, a.max, "rad/µs", a.resolution, upper=True)
    largest = (
        "the largest value on the target's Ω grid inside both its limit and the strict envelope's"
        if strict
        else "the largest value on the device's Ω grid inside the limit"
    )
    d, ph = shown.detuning, shown.phase
    limits: dict[ChannelName, _Limits] = {
        "amplitude": _Limits(
            bounds=(
                _Bound("R7", None, 0.0, upper=False, fix="Ω is never negative: make it >= 0"),
                _Bound(
                    "R6",
                    f"{path}.amplitude.max",
                    amp.max,
                    upper=True,
                    fix=f"keep Ω at most {amp_shown}, {largest}",
                ),
            ),
            resolution_field=f"{path}.amplitude.resolution",
            resolution=amp.resolution,
            slew_field=f"{path}.amplitude.slew_max",
            slew=amp.slew_max,
            fix_slew=a.slew_max,
        ),
        "detuning": _Limits(
            bounds=_range(
                "R9",
                "detuning",
                f"{path}.detuning",
                (det.min, det.max),
                (d.min, d.max, d.resolution),
                where,
            ),
            resolution_field=f"{path}.detuning.resolution",
            resolution=det.resolution,
            slew_field=f"{path}.detuning.slew_max",
            slew=det.slew_max,
            fix_slew=d.slew_max,
        ),
        "phase": _Limits(
            bounds=_range(
                "R17",
                "phase",
                f"{path}.phase",
                (phase.min, phase.max),
                (ph.min, ph.max, ph.resolution),
                where,
            ),
            resolution_field=f"{path}.phase.resolution",
            resolution=phase.resolution,
        ),
    }
    if local is not None:
        site = fixes.analog.rydberg_local or local
        step = site.resolution
        low_in = _inside(
            grid_inside(site.min, step, upper=False), site.min, "rad/µs", step, upper=False
        )
        high_in = _inside(
            grid_inside(site.max, step, upper=True), site.max, "rad/µs", step, upper=True
        )
        limits["local_detuning"] = _Limits(
            bounds=(
                _Bound(
                    "R18",
                    "analog.rydberg_local.min",
                    local.min,
                    upper=False,
                    fix=f"keep δ at least {low_in}, the {one}",
                ),
                _Bound(
                    "R18",
                    "analog.rydberg_local.max",
                    local.max,
                    upper=True,
                    fix=_REWRITE if site.max == 0.0 else f"keep δ at most {high_in}, the {one}",
                ),
            ),
            resolution_field="analog.rydberg_local.resolution",
            resolution=local.resolution,
            slew_field="analog.rydberg_local.slew_max",
            slew=local.slew_max,
            fix_slew=site.slew_max,
        )
    return limits


# --- channels (RF, RT, R6-R13, R16-R18) --------------------------------------------------------


def _channel_rules(
    channel: ChannelData,
    limits: _Limits,
    spec: DeviceSpec,
    static: bool,
    grids: bool,
    fixes: DeviceSpec,
) -> Iterator[_Finding]:
    name = channel.name
    times = np.asarray(channel.times, dtype=np.float64)
    values = np.asarray(channel.values, dtype=np.float64)
    finite_times = np.isfinite(times)
    if static:
        for k in np.flatnonzero(~finite_times):
            yield _Finding(
                "RF",
                f"{name}: time {k} is {times[k]}, not a finite number",
                "breakpoint times must be finite µs",
                channel=name,
                index=int(k),
            )
    finite = np.isfinite(values)
    for b, k in zip(*np.nonzero(~finite), strict=True):
        yield _Finding(
            "RF",
            f"{_SYMBOL[name]} value {k} is {values[b, k]}, not a finite number",
            "every value must be finite (look for a division by zero or a log of 0)",
            channel=name,
            index=int(k),
            batch_index=int(b),
        )
    expected = _KIND[name]
    if channel.kind != expected:
        yield _Finding(
            "R16",
            f"{_SYMBOL[name]} is {channel.kind}, but this channel must be {expected}",
            "use pwl, constant or sampled for Ω, Δ and δ, and pwc (or a constant) for φ",
            channel=name,
        )
    if static and finite_times.all():
        yield from _time_rules(name, times, spec, grids, fixes)
    yield from _value_rules(channel, times, values, finite, limits, spec, grids)
    if channel.kind == expected == "pwl" and limits.slew is not None:
        clean_times, segments = _segments(times)
        clean = np.where(finite, values, 0.0)
        yield from _slew_rules(channel, clean_times, clean, finite, segments, limits, fixes.timing)


def _time_rules(
    name: ChannelName, times: Floats, spec: DeviceSpec, grids: bool, fixes: DeviceSpec
) -> Iterator[_Finding]:
    durations = np.diff(times)
    clock, shortest = spec.timing.clock_period, spec.timing.min_segment
    # Fix lines are on the played clock (the target's, in strict mode: M1), whole periods
    # covering the minimum. Rounding onto the clock moves each time by at most half a period,
    # so a segment shrinks by at most one period: that margin keeps the minimum (N-11).
    played = fixes.timing.clock_period
    periods = math.ceil(fixes.timing.min_segment / played - 1e-9)
    minimum = f"{_exact(_tick(periods, played))} µs ({periods} clock periods)"
    margin = f"{_exact(_tick(periods + 1, played))} µs"
    on_clock = (
        f"put the breakpoints on the clock first, at least {minimum} apart, or keep them at "
        f"least {margin} apart before rounding (rounding moves a time by at most half a clock "
        f"period)"
    )
    if times[0] != 0.0:
        yield _Finding(
            "RT",
            f"{name}: the first time is {_shown(times[0], 'µs')}, not 0",
            "start every channel at t = 0",
            channel=name,
            index=0,
            t_start=float(times[0]),
            t_end=float(times[0]),
        )
    for k in map(int, np.flatnonzero(durations <= 0)):
        yield _Finding(
            "RT",
            f"{name}: time {k + 1} ({_shown(times[k + 1], 'µs')}) is not after time {k} "
            f"({_shown(times[k], 'µs')})",
            f"breakpoint times must increase strictly, at least {minimum} apart for R13; keep "
            f"times off the {_step(played, 'µs')} clock at least {margin} apart, since rounding "
            f"onto the clock moves each by up to half a period",
            channel=name,
            index=int(k + 1),
            t_start=float(times[k]),
            t_end=float(times[k + 1]),
            rounding_fix=f"rounding onto the {_step(played, 'µs')} clock made them meet: "
            f"{on_clock}",
        )
    ticks = times / clock
    for k in map(int, np.flatnonzero((np.abs(ticks - np.rint(ticks)) > GRID_TOL) & grids)):
        yield _Finding(
            "R12",
            f"{name}: time {k} ({_shown(times[k], 'µs')}) is off the {_step(clock, 'µs')} clock",
            "discretise first (cosmiq.devices.discretize), or put breakpoints on the clock",
            field="timing.clock_period",
            channel=name,
            index=int(k),
            t_start=float(times[k]),
            t_end=float(times[k]),
            limit=clock,
            unit="µs",
        )
    for k in map(int, np.flatnonzero((durations > 0) & (durations < shortest - TIME_TOL))):
        shown, limit = _versus(float(durations[k]), shortest, "µs")
        yield _Finding(
            "R13",
            f"{name}: segment {k} lasts {shown}, shorter than the minimum {limit}",
            f"make every segment at least {minimum}",
            field="timing.min_segment",
            channel=name,
            index=int(k),
            t_start=float(times[k]),
            t_end=float(times[k + 1]),
            value=float(durations[k]),
            limit=shortest,
            unit="µs",
            probe=_segment_probe(name, int(k)),
            rounding_fix=f"rounding onto the {_step(played, 'µs')} clock shortened it: {on_clock}",
        )


def _value_rules(
    channel: ChannelData,
    times: Floats,
    values: Floats,
    finite: Bools,
    limits: _Limits,
    spec: DeviceSpec,
    grids: bool,
) -> Iterator[_Finding]:
    name = channel.name
    unit = _UNIT[name]
    symbol = _SYMBOL[name]
    for bound in limits.bounds:
        broken = finite & ((values > bound.limit) if bound.upper else (values < bound.limit))
        side = "above the maximum" if bound.upper else "below the minimum"
        for b, k in zip(*np.nonzero(broken), strict=True):
            t0, t1 = _window(channel.kind, times, int(k))
            shown, limit = _versus(float(values[b, k]), bound.limit, unit)
            yield _Finding(
                bound.rule,
                f"{symbol} = {shown} at {_at(t0, t1)} is {side} {limit}",
                bound.fix,
                field=bound.field,
                channel=name,
                index=int(k),
                batch_index=int(b),
                t_start=t0,
                t_end=t1,
                value=float(values[b, k]),
                limit=bound.limit,
                unit=unit,
                probe=_value_probe(name, int(b), int(k)),
            )
    if name == "amplitude" and spec.analog.rydberg_global.amplitude.start_end_zero:
        for k, word in ((0, "start"), (values.shape[1] - 1, "end")):
            t0, t1 = _window(channel.kind, times, k)
            for b in np.flatnonzero(finite[:, k] & (values[:, k] != 0.0)):
                yield _Finding(
                    "R8",
                    f"Ω is {_shown(float(values[b, k]), unit)} at the {word} ({_at(t0, t1)}), "
                    f"not 0",
                    "ramp Ω up from 0 at the start and back down to 0 at the end",
                    field="analog.rydberg_global.amplitude.start_end_zero",
                    channel=name,
                    index=k,
                    batch_index=int(b),
                    t_start=t0,
                    t_end=t1,
                    value=float(values[b, k]),
                    limit=0.0,
                    unit=unit,
                    probe=_value_probe(name, int(b), k),
                )
    step = limits.resolution
    ticks = np.where(finite, values, 0.0) / step
    off = (np.abs(ticks - np.rint(ticks)) > GRID_TOL) & grids
    for b, k in zip(*np.nonzero(off), strict=True):
        t0, t1 = _window(channel.kind, times, int(k))
        yield _Finding(
            "R11",
            f"{symbol} = {_shown(float(values[b, k]), unit)} at {_at(t0, t1)} is off the "
            f"grid of {_step(step, unit)}",
            "discretise first (cosmiq.devices.discretize)",
            field=limits.resolution_field,
            channel=name,
            index=int(k),
            batch_index=int(b),
            t_start=t0,
            t_end=t1,
            value=float(values[b, k]),
            limit=step,
            unit=unit,
        )


def _slew_rules(
    channel: ChannelData,
    times: Floats,
    values: Floats,
    finite: Bools,
    segments: Bools,
    limits: _Limits,
    timing: Timing,
) -> Iterator[_Finding]:
    name = channel.name
    limit = float(limits.slew or 0.0)
    durations = np.where(segments, np.diff(times), 1.0)
    change = np.abs(np.diff(values, axis=1))
    slopes = change / durations
    usable = segments[None, :] & finite[:, :-1] & finite[:, 1:]
    for b, k in zip(*np.nonzero(usable & (slopes > limit * (1 + SLEW_RTOL))), strict=True):
        periods = _spread(float(change[b, k]), float(limits.fix_slew or limit), timing)
        spread = f"{_exact(_tick(periods, timing.clock_period))} µs ({periods} clock periods)"
        shown, maximum = _versus(float(slopes[b, k]), limit, "rad/µs²")
        yield _Finding(
            "R10",
            f"{_SYMBOL[name]} changes by {_quantity(float(change[b, k]), _UNIT[name])} in "
            f"{_quantity(float(durations[k]), 'µs')} ({_at(float(times[k]), float(times[k + 1]))})"
            f": a slew of {shown}, above the maximum {maximum}",
            f"spread this change over at least {spread}, or make it smaller",
            field=limits.slew_field,
            channel=name,
            index=int(k),
            batch_index=int(b),
            t_start=float(times[k]),
            t_end=float(times[k + 1]),
            value=float(slopes[b, k]),
            limit=limit,
            unit="rad/µs²",
            probe=_slope_probe(name, int(b), int(k)),
        )


def _spread(change: float, slew: float, timing: Timing) -> int:
    """The clock periods a change needs to stay within `slew`: whole periods, rounded up, and
    at least the minimum segment (N-10). Within 1e-9 of a whole number counts as it, which
    SLEW_RTOL absorbs."""
    clock = timing.clock_period
    periods = math.ceil(change / slew / clock - 1e-9)
    return max(periods, math.ceil(timing.min_segment / clock - 1e-9))


# --- duration (R14, R15) -----------------------------------------------------------------------


def _duration_rules(data: ScheduleData, spec: DeviceSpec, fixes: DeviceSpec) -> Iterator[_Finding]:
    ends = {
        name: float(channel.times[-1])
        for name, channel in data.channels.items()
        if math.isfinite(channel.times[-1])
    }
    if not ends:
        return
    end = max(ends.values())
    longest = spec.timing.max_duration
    fitting = grid_inside(fixes.timing.max_duration, fixes.timing.clock_period, upper=True)
    if end > longest + TIME_TOL:
        shown, limit = _versus(end, longest, "µs")
        yield _Finding(
            "R14",
            f"the schedule lasts {shown}, longer than the maximum {limit}",
            f"shorten it to at most {_exact(fitting)} µs",
            field="timing.max_duration",
            t_start=0.0,
            t_end=end,
            value=end,
            limit=longest,
            unit="µs",
            probe=_end_probe,
        )
    for name in CHANNEL_ORDER:
        if name in ends and ends[name] < end - TIME_TOL:
            shown, limit = _versus(ends[name], end, "µs")
            yield _Finding(
                "R15",
                f"{name} ends at {shown}, before the schedule's end at {limit}",
                "end every channel together: extend the short ones with cosmiq.pad_to",
                channel=name,
                index=len(data.channels[name].times) - 1,
                t_start=ends[name],
                t_end=end,
                value=ends[name],
                limit=end,
                unit="µs",
            )


# --- the local detuning map (R18) --------------------------------------------------------------


def _local_rules(
    positions: Floats,
    weights: Floats,
    labels: tuple[str, ...],
    local: LocalDetuningLimits,
    grids: bool,
    fixes: DeviceSpec,
) -> Iterator[_Finding]:
    site = fixes.analog.rydberg_local or local  # the limits fix lines name
    finite = np.isfinite(weights)
    for i in np.flatnonzero(~finite):
        yield _Finding(
            "RF",
            f"the local weight of atom {labels[i]} is {weights[i]}, not a finite number",
            "every local weight must be a finite number in [0, 1]",
            channel="local_detuning",
            atoms=(int(i),),
        )
    for bound, broken in ((0.0, finite & (weights < 0)), (1.0, finite & (weights > 1))):
        for i in np.flatnonzero(broken):
            yield _Finding(
                "R18",
                f"the local weight of atom {labels[i]} is {_shown(float(weights[i]), '')}, "
                f"outside [0, 1]",
                "local weights are in [0, 1]",
                field="analog.rydberg_local",
                channel="local_detuning",
                atoms=(int(i),),
                value=float(weights[i]),
                limit=bound,
                unit="1",
            )
    step = local.weight_resolution
    ticks = np.where(finite, weights, 0.0) / step
    for i in np.flatnonzero(finite & (np.abs(ticks - np.rint(ticks)) > GRID_TOL) & grids):
        yield _Finding(
            "R18",
            f"the local weight of atom {labels[i]} ({float(weights[i])!r}) is off the grid of "
            f"{_step(step, '')}",
            "discretise first (cosmiq.devices.discretize)",
            field="analog.rydberg_local.weight_resolution",
            channel="local_detuning",
            atoms=(int(i),),
            value=float(weights[i]),
            limit=step,
            unit="1",
        )
    addressed = finite & (weights > 0)
    count = int(addressed.sum())
    if count > local.max_sites:
        yield _Finding(
            "R18",
            f"{count} atoms have a non-zero local weight, more than the local detuning can "
            f"address ({local.max_sites})",
            f"give at most {site.max_sites} of them a non-zero weight",
            field="analog.rydberg_local.max_sites",
            channel="local_detuning",
            value=float(count),
            limit=float(local.max_sites),
            unit="sites",
        )
    if positions.shape[1] == 2:
        yield from _spacing(
            positions,
            labels,
            addressed & np.isfinite(positions).all(axis=1),
            local.min_spacing,
            (site.min_spacing, fixes.geometry.position_resolution),
            rule="R18",
            field="analog.rydberg_local.min_spacing",
            channel="local_detuning",
        )
