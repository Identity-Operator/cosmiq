"""ScheduleData fixtures, built directly (no Schedule, Register or waveform code needed)."""

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from cosmiq._wire import ChannelData, ChannelName, ScheduleData
from cosmiq.devices import DeviceSpec, get

Row = Sequence[float]


def channel(
    name: ChannelName,
    times: Sequence[float],
    values: Row | Sequence[Row],
    *,
    kind: Literal["pwl", "pwc"] | None = None,
    free: Sequence[bool] | None = None,
) -> ChannelData:
    """values: one row, or [B][K] rows. kind defaults to pwc for phase, pwl otherwise."""
    array = np.atleast_2d(np.asarray(values, dtype=np.float64))
    chosen = kind or ("pwc" if name == "phase" else "pwl")
    flags = tuple(free) if free is not None else (False,) * array.shape[1]
    return ChannelData(name, chosen, tuple(float(t) for t in times), array, flags)


def amplitude(times: Sequence[float] = (0.0, 0.1, 0.9, 1.0), values: Any = None) -> ChannelData:
    return channel("amplitude", times, values if values is not None else [0.0, 10.0, 10.0, 0.0])


def detuning(times: Sequence[float] = (0.0, 1.0), values: Any = None) -> ChannelData:
    return channel("detuning", times, values if values is not None else [-10.0, 10.0])


def phase(edges: Sequence[float] = (0.0, 0.5, 1.0), values: Any = None) -> ChannelData:
    return channel("phase", edges, values if values is not None else [0.0, 0.5])


def local(times: Sequence[float] = (0.0, 0.2, 0.8, 1.0), values: Any = None) -> ChannelData:
    return channel(
        "local_detuning", times, values if values is not None else [0.0, -5.0, -5.0, 0.0]
    )


def schedule(
    *,
    positions: Any = ((-3.0, 0.0), (3.0, 0.0)),
    labels: Sequence[str] | None = None,
    channels: Sequence[ChannelData] | None = None,
    weights: Sequence[float] | None = None,
    device: str | None = "cosmiq-ref-1",
) -> ScheduleData:
    """A schedule that passes cosmiq-ref-1, unless told otherwise. Pass `weights` to add the
    default local detuning (or include a local_detuning channel in `channels`)."""
    points = np.asarray(positions, dtype=np.float64)
    names = tuple(labels) if labels is not None else tuple(f"q{i}" for i in range(len(points)))
    chosen = list(channels) if channels is not None else [amplitude(), detuning(), phase()]
    by_name = {c.name: c for c in chosen}
    if weights is not None and "local_detuning" not in by_name:
        by_name["local_detuning"] = local()
    batch = {c.values.shape[0] for c in by_name.values()}
    size = max(batch)
    return ScheduleData(
        positions=points,
        labels=names,
        channels=by_name,
        local_weights=np.asarray(weights, dtype=np.float64) if weights is not None else None,
        device=device,
        batch_size=size,
    )


def with_channel(data: ScheduleData, replacement: ChannelData) -> ScheduleData:
    """`data` with one channel replaced; the batch size becomes the largest channel's."""
    channels = dict(data.channels)
    channels[replacement.name] = replacement
    size = max(c.values.shape[0] for c in channels.values())
    return ScheduleData(
        data.positions, data.labels, channels, data.local_weights, data.device, size
    )


def batched(data: ScheduleData, size: int) -> ScheduleData:
    """Every single-row channel repeated to `size` rows."""
    channels = {
        name: ChannelData(c.name, c.kind, c.times, np.repeat(c.values, size, axis=0), c.free)
        if c.values.shape[0] == 1
        else c
        for name, c in data.channels.items()
    }
    return ScheduleData(
        data.positions, data.labels, channels, data.local_weights, data.device, size
    )


def spec_with(changes: dict[str, Any], device_id: str = "test-device") -> DeviceSpec:
    """cosmiq-ref-1 with some fields changed, by dotted path: {"geometry.max_atoms": 1}."""
    raw = get("cosmiq-ref-1").model_dump()
    raw["device"]["id"] = device_id
    for path, value in changes.items():
        node = raw
        *parents, leaf = path.split(".")
        for part in parents:
            node = node[part]
        node[leaf] = value
    return DeviceSpec.model_validate(raw)
