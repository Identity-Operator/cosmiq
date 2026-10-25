"""What both exporters need: one batch row of a schedule, with its structure checked."""

from dataclasses import dataclass

import numpy as np

from cosmiq._errors import CapabilityError, FormatError
from cosmiq._schedule import Schedule
from cosmiq._wire import ChannelName, Floats, ScheduleData
from cosmiq.devices._check import TIME_TOL, validate_structure


@dataclass(frozen=True)
class Series:
    times: Floats
    """µs; K points (pwl) or K + 1 edges (pwc)."""
    values: Floats
    """K values of the chosen batch row."""


@dataclass(frozen=True)
class Row:
    """One batch row, every channel ending at exactly `end`."""

    data: ScheduleData
    positions: Floats
    labels: tuple[str, ...]
    end: float
    amplitude: Series
    detuning: Series
    phase: Series
    local: Series | None
    weights: Floats | None


_KINDS: dict[ChannelName, str] = {
    "amplitude": "pwl",
    "detuning": "pwl",
    "phase": "pwc",
    "local_detuning": "pwl",
}


def row(schedule: Schedule | ScheduleData, batch_index: int, target: str) -> Row:
    """The batch row `batch_index`, checked for what every exporter needs (R16, R15, RF)."""
    data = schedule.to_data() if isinstance(schedule, Schedule) else schedule
    validate_structure(data)
    if not 0 <= batch_index < data.batch_size:
        raise IndexError(f"batch_index {batch_index} is outside 0..{data.batch_size - 1}")
    series: dict[ChannelName, Series] = {}
    for name, channel in data.channels.items():
        if channel.kind != _KINDS[name]:
            raise CapabilityError(
                f"{target} needs {name} as {_KINDS[name]}, not {channel.kind} (R16)"
            )
        times = np.asarray(channel.times, dtype=np.float64)
        values = np.asarray(channel.values, dtype=np.float64)[batch_index]
        if not (np.isfinite(times).all() and np.isfinite(values).all()):
            raise FormatError(f"{name}: every time and value must be finite (RF)")
        series[name] = Series(times, values)
    end = float(series["amplitude"].times[-1])
    for name, item in series.items():
        if abs(item.times[-1] - end) > TIME_TOL:
            raise FormatError(f"{name} ends at {item.times[-1]:.10g} µs, not {end:.10g} µs (R15)")
        item.times[-1] = end
    positions = np.asarray(data.positions, dtype=np.float64)
    if positions.shape[1] != 2 or not np.isfinite(positions).all():
        raise FormatError("positions must be finite [x, y] pairs (RD, RF)")
    weights = None
    if data.local_weights is not None:
        weights = np.asarray(data.local_weights, dtype=np.float64)
        if not np.isfinite(weights).all():
            raise FormatError("local weights must be finite (RF)")
    return Row(
        data=data,
        positions=positions,
        labels=data.labels,
        end=end,
        amplitude=series["amplitude"],
        detuning=series["detuning"],
        phase=series["phase"],
        local=series.get("local_detuning"),
        weights=weights,
    )
