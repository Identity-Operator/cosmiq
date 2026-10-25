"""What both exporters need: one batch row of a schedule, with its structure checked."""

import numbers
from dataclasses import dataclass

import numpy as np

from cosmiq._errors import FormatError
from cosmiq._schedule import Schedule
from cosmiq._structure import validate
from cosmiq._wire import Floats, ScheduleData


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


def row(schedule: Schedule | ScheduleData, batch_index: int, target: str) -> Row:
    """The batch row `batch_index`, after the structural checks (cosmiq._structure: RD, RF,
    RT, R15, R16, labels, distinct atoms). Raises TypeError for a wrong argument type, and
    FormatError for a malformed schedule or a batch_index outside it."""
    if isinstance(schedule, Schedule):
        data = schedule.to_data()
    elif isinstance(schedule, ScheduleData):
        data = schedule
    else:
        raise TypeError(
            f"{target} exports a Schedule or a ScheduleData, not {type(schedule).__name__}"
        )
    if isinstance(batch_index, bool) or not isinstance(batch_index, numbers.Integral):
        raise TypeError(f"batch_index must be an int, not {type(batch_index).__name__}")
    clean = validate(data)
    if not 0 <= batch_index < clean.batch_size:
        raise FormatError(
            f"batch_index {batch_index} is outside 0..{clean.batch_size - 1}, the schedule's "
            f"batch rows"
        )
    series = {
        name: Series(np.asarray(channel.times, dtype=np.float64), channel.values[batch_index])
        for name, channel in clean.channels.items()
    }
    return Row(
        data=clean,
        positions=clean.positions,
        labels=clean.labels,
        end=clean.duration,
        amplitude=series["amplitude"],
        detuning=series["detuning"],
        phase=series["phase"],
        local=series.get("local_detuning"),
        weights=clean.local_weights,
    )
