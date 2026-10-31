"""The structural rules every schedule keeps, on plain numbers: RD, RF, RT, R15, R16, the
labels and distinct atoms (plan §6). No torch, so Register, the waveforms,
Schedule.from_data, formats.loads and the exporters all run the same code, and a document or
a hand-built ScheduleData keeps the invariants a Schedule does. Raises FormatError.

Device limits (counts, ranges, grids, weights in [0, 1]) are cosmiq.devices.check's job.
"""

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from cosmiq._errors import FormatError
from cosmiq._wire import CHANNEL_ORDER, ChannelData, ChannelName, Floats, ScheduleData

KINDS: dict[ChannelName, Literal["pwl", "pwc"]] = {
    "amplitude": "pwl",
    "detuning": "pwl",
    "phase": "pwc",
    "local_detuning": "pwl",
}
"""Each channel's waveform class (R16)."""

END_TOLERANCE = 1e-9
"""µs: channel ends this close are float noise, not physics (R15)."""


def register(positions: object, labels: Sequence[str] | None) -> tuple[Floats, tuple[str, ...]]:
    """RD, RF, labels and distinct atoms: the positions as an [N, 2] float64 array (N >= 1)
    and N labels ("q0", "q1", ... when `labels` is None)."""
    try:
        array = np.array(positions, dtype=np.float64)
    except (TypeError, ValueError, RuntimeError) as error:
        raise FormatError(
            f"[RD] positions must be a list of (x, y) pairs of numbers, in µm ({error})"
        ) from None
    if array.size == 0:
        raise FormatError("a register needs at least one atom")
    if array.ndim != 2 or array.shape[1] != 2:
        raise FormatError(
            f"[RD] positions must be (x, y) pairs, shape [N, 2]; got shape {array.shape}"
        )
    names = check_labels(labels, len(array))
    finite = np.isfinite(array).all(axis=1)
    if not finite.all():
        i = int(np.flatnonzero(~finite)[0])
        raise FormatError(f"[RF] atom {names[i]} has a non-finite position {point(array[i])}")
    _check_distinct(array, names)
    return array, names


def default_labels(n: int) -> tuple[str, ...]:
    return tuple(f"q{i}" for i in range(n))


def check_labels(labels: Sequence[str] | None, n: int) -> tuple[str, ...]:
    """N non-empty, distinct strings that UTF-8 can encode (documents and digests are UTF-8;
    a lone surrogate such as "\\ud800" isn't text)."""
    if labels is None:
        return default_labels(n)
    if isinstance(labels, str):
        raise FormatError("labels must be a sequence of strings, not one string")
    names = tuple(labels)
    if len(names) != n:
        raise FormatError(f"{len(names)} labels for {n} atoms")
    for name in names:
        if not isinstance(name, str) or not name:
            raise FormatError(f"labels must be non-empty strings, got {name!r}")
        try:
            name.encode("utf-8")
        except UnicodeEncodeError:
            raise FormatError(
                f"the label {name!r} isn't valid text (UTF-8 can't encode it: a lone surrogate?)"
            ) from None
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise FormatError(f"the label {name!r} is used twice")
        seen.add(name)
    return names


def _check_distinct(array: Floats, names: tuple[str, ...]) -> None:
    order = np.lexsort((array[:, 1], array[:, 0]))
    ordered = array[order]
    same = np.flatnonzero((ordered[1:] == ordered[:-1]).all(axis=1))
    if same.size:
        first, second = sorted((int(order[same[0]]), int(order[same[0] + 1])))
        raise FormatError(
            f"atoms {names[first]} and {names[second]} are both at {point(array[first])} µm"
        )


def point(xy: Floats) -> str:
    return f"({float(xy[0])!r}, {float(xy[1])!r})"


def check_times(times: Sequence[float], kind: str, where: str = "") -> tuple[float, ...]:
    """RT for one channel: at least two fixed, finite times, from 0, strictly increasing.
    Returns them as a tuple of floats."""
    prefix = f"{where}: " if where else ""
    what = "breakpoint times" if kind == "pwl" else "segment edges"
    out: list[float] = []
    for k, t in enumerate(times):
        if isinstance(t, bool) or not isinstance(t, numbers.Real):
            raise FormatError(
                f"{prefix}[RT] {what} are fixed numbers of µs, got {type(t).__name__} at t[{k}]"
            )
        out.append(float(t))
        if not math.isfinite(out[-1]):
            raise FormatError(f"{prefix}[RF] t[{k}] is {out[-1]}")
    if len(out) < 2:
        raise FormatError(f"{prefix}[RT] a {kind} waveform needs at least two {what}")
    if out[0] != 0.0:
        raise FormatError(f"{prefix}[RT] {what} must start at 0, got {out[0]} µs")
    for k in range(1, len(out)):
        if not out[k] > out[k - 1]:
            raise FormatError(
                f"{prefix}[RT] {what} must increase strictly: t[{k - 1}] = {out[k - 1]} µs, "
                f"t[{k}] = {out[k]} µs"
            )
    return tuple(out)


def common_end(ends: Mapping[ChannelName, float]) -> float:
    """R15: the channels' common end time. Ends within END_TOLERANCE of each other are float
    noise (39 * 0.1 is 3.9000000000000004), not physics; they meet at the one written most
    briefly."""
    if max(ends.values()) - min(ends.values()) > END_TOLERANCE:
        listed = ", ".join(f"{name} at {end!r} µs" for name, end in ends.items())
        latest = max(ends.values())
        raise FormatError(
            f"[R15] every channel must end at the same time; they end: {listed}. Fix: extend "
            f"the shorter ones with cq.pad_to(waveform, {latest!r})"
        )
    return min(ends.values(), key=lambda end: len(repr(end)))


def validate(data: ScheduleData) -> ScheduleData:
    """Every structural rule on `data` (RD, RF, RT, R15, R16, labels, distinct atoms and the
    shapes). Returns a clean copy: float64 arrays, float times with the channel ends made
    exactly equal, and tuples of bools."""
    if not isinstance(data, ScheduleData):
        raise FormatError(f"expected ScheduleData, got {type(data).__name__}")
    positions, labels = register(data.positions, data.labels)
    batch = data.batch_size
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise FormatError(f"the batch size must be a whole number >= 1, got {batch!r}")
    expected = {"amplitude", "detuning", "phase"}
    if data.local_weights is not None:
        expected.add("local_detuning")
    if set(data.channels) != expected:
        raise FormatError(
            f"a schedule with{'' if data.local_weights is not None else 'out'} local "
            f"weights has the channels {sorted(expected)}, got {sorted(data.channels)}"
        )
    channels = {
        name: _channel(name, data.channels[name], batch)
        for name in CHANNEL_ORDER
        if name in data.channels
    }
    end = common_end({name: c.times[-1] for name, c in channels.items()})
    for name, channel in channels.items():
        if channel.times[-1] != end:
            times = check_times((*channel.times[:-1], end), channel.kind, name)
            channels[name] = ChannelData(name, channel.kind, times, channel.values, channel.free)
    weights = None
    if data.local_weights is not None:
        weights = _weights(data.local_weights, len(labels))
    return ScheduleData(
        positions, labels, channels, weights, data.device, batch, data.capabilities_version
    )


def _channel(name: ChannelName, data: ChannelData, batch: int) -> ChannelData:
    if not isinstance(data, ChannelData) or data.name != name:
        raise FormatError(f"the {name} channel is malformed")
    if data.kind != KINDS[name]:
        raise FormatError(f"[R16] the {name} channel must be {KINDS[name]}, got {data.kind!r}")
    times = check_times(data.times, data.kind, name)
    count = len(times) if data.kind == "pwl" else len(times) - 1
    try:
        values = np.array(data.values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise FormatError(f"{name} values are not numbers ({error})") from None
    if values.shape != (batch, count):
        raise FormatError(
            f"{name} values must have shape {(batch, count)} (batch, values), got {values.shape}"
        )
    free = tuple(data.free)
    if len(free) != count or not all(isinstance(f, bool) for f in free):
        raise FormatError(f"{name} needs {count} booleans in `free`, got {free!r}")
    finite = np.isfinite(values)
    if not finite.all():
        b, k = (int(i) for i in np.argwhere(~finite)[0])
        raise FormatError(
            f"[RF] {name} value {k} (batch row {b}) is {values[b, k]}, not a finite number"
        )
    return ChannelData(name, data.kind, times, values, free)


def _weights(weights: object, atoms: int) -> Floats:
    try:
        array = np.array(weights, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise FormatError(f"local weights are not numbers ({error})") from None
    if array.shape != (atoms,):
        raise FormatError(f"local weights must have shape ({atoms},), got {array.shape}")
    if not np.isfinite(array).all():
        raise FormatError("[RF] local weights must be finite")
    return array
