"""The plain, torch-free form of a schedule, public as `cosmiq.ScheduleData` and
`cosmiq.ChannelData`: what the device check, the formats and the exporters work on, and
what a GPU box re-checks at lease time (D25).

`Schedule.to_data()` produces it (detached numpy copies), `formats.loads` returns it, and
`Schedule.from_data()` turns it back into tensors. The shapes are in the docstrings below;
cosmiq._structure checks them.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

ChannelName = Literal["amplitude", "detuning", "phase", "local_detuning"]
CHANNEL_ORDER: tuple[ChannelName, ...] = ("amplitude", "detuning", "phase", "local_detuning")
"""The fixed order of channels, which also orders slots on the wire."""

Floats = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class ChannelData:
    """One channel of a schedule.

    - `kind="pwl"`: `times` has K breakpoints, `values` is [B, K], linear in between.
    - `kind="pwc"`: `times` has K + 1 segment edges, `values` is [B, K], constant per segment.
    - `free[k]` is True where value k depends on parameters or inputs (a slot on the wire),
      False where it's a fixed number.
    """

    name: ChannelName
    kind: Literal["pwl", "pwc"]
    times: tuple[float, ...]
    values: Floats
    free: tuple[bool, ...]


@dataclass(frozen=True, eq=False)
class ScheduleData:
    """A schedule as numbers: µm, µs, rad/µs, rad. Compares by identity (its fields are arrays).

    `channels` always has "amplitude", "detuning" and "phase"; "local_detuning" is present
    exactly when `local_weights` is not None.
    """

    positions: Floats  # [N, 2], µm, absolute (beam axis at the origin)
    labels: tuple[str, ...]  # N atom labels, in register order
    channels: dict[ChannelName, ChannelData]
    local_weights: Floats | None  # [N] in [0, 1], or None
    device: str | None  # the target device id, or None for an untargeted schedule
    batch_size: int  # B >= 1
    capabilities_version: str | None = None
    """The device's capabilities version the schedule was checked against, as a document
    recorded it (`formats.loads` keeps it, so a round trip keeps the digest); None when it
    isn't known, and `formats.dumps` then writes the bundled device's own version."""

    @property
    def duration(self) -> float:
        """The schedule's end time in µs (every channel ends there, R15)."""
        return max(channel.times[-1] for channel in self.channels.values())
