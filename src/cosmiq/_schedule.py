"""Schedule: a program evaluated to concrete, differentiable numbers (WP5, agent A), and
Samples: those numbers on a time grid, for the emulator and the exporters (WP4, agent A).

Values are float64 tensors shaped [B, K] per channel, B >= 1 always. `to_data()` gives the
torch-free ScheduleData (cosmiq._wire) that the device check, formats and exporters use.
"""

import dataclasses
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._drives import Drive, GlobalDrive
from cosmiq._errors import FormatError
from cosmiq._register import Register
from cosmiq._waveforms import Waveform, check_times, finite, pwc
from cosmiq._wire import CHANNEL_ORDER, ChannelData, ChannelName, ScheduleData
from cosmiq.units import format_frequency

KINDS: dict[ChannelName, Literal["pwl", "pwc"]] = {
    "amplitude": "pwl",
    "detuning": "pwl",
    "phase": "pwc",
    "local_detuning": "pwl",
}
"""Each channel's waveform class (R16)."""

DT_TOLERANCE = 1e-9
"""µs: how far a duration may be from a whole number of sampling steps."""

_SHOWN_ATOMS = 20
_SHOWN_ROWS = 3
_SHOWN_POINTS = 30


@dataclass(frozen=True, eq=False)
class Channel:
    """One channel. pwl: K `times`; pwc: K + 1 edges. `values` is float64 [B, K]."""

    name: ChannelName
    kind: Literal["pwl", "pwc"]
    times: tuple[float, ...]
    values: torch.Tensor
    free: tuple[bool, ...]


@dataclass(frozen=True, eq=False)
class Schedule:
    """A program evaluated to numbers. The "amplitude", "detuning" and "phase" channels are
    always present; "local_detuning" is there exactly when `local_weights` is not None.

    `channels` is a read-only mapping. The exporters and formats trust a schedule that a
    targeted forward() returned, and don't check it again: use `with_values` for new values,
    and don't change its tensors in place.

    Schedules compare by identity: their values are tensors, which have no single truth
    value. Compare `to_data()` arrays, or channel values with `torch.equal`."""

    register: Register
    channels: Mapping[ChannelName, Channel]
    local_weights: tuple[float, ...] | None
    device: str | None
    batch_size: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "channels", MappingProxyType(dict(self.channels)))

    @classmethod
    def from_drive(
        cls, register: Register, drive: Drive | GlobalDrive, *, device: str | None = None
    ) -> "Schedule":
        """Evaluate a Drive: float64, a common batch size, structural checks (R15 channels end
        together, R16, RF). Raises FormatError; device limits are not checked here.

        A GlobalDrive is accepted too. A phase given as one value becomes one PWC segment
        over the whole schedule. Channels with batch size 1 broadcast to the others'. Ends
        that differ only by float noise (at most 1e-9 µs) are made exactly equal."""
        if isinstance(drive, GlobalDrive):
            drive = Drive(drive)
        if not isinstance(register, Register):
            raise FormatError(f"a schedule needs a Register, got {type(register).__name__}")
        if not isinstance(drive, Drive):
            raise FormatError(f"a schedule needs a Drive, got {type(drive).__name__}")
        driven = drive.global_drive
        local = drive.local_detuning
        waveforms: dict[ChannelName, Waveform] = {
            "amplitude": driven.amplitude,
            "detuning": driven.detuning,
        }
        if isinstance(driven.phase, Waveform):
            waveforms["phase"] = driven.phase
        if local is not None:
            waveforms["local_detuning"] = local.detuning
            if len(local.weights) != len(register):
                raise FormatError(
                    f"the local detuning has {len(local.weights)} weights for "
                    f"{len(register)} atoms; give one weight per atom"
                )
        duration = _common_end({name: w.times[-1] for name, w in waveforms.items()})
        for name, waveform in waveforms.items():
            if waveform.times[-1] != duration:
                times = (*waveform.times[:-1], duration)
                waveforms[name] = Waveform(waveform.kind, times, waveform.values)
        if not isinstance(driven.phase, Waveform):
            waveforms["phase"] = pwc([0.0, duration], [driven.phase])
        tensor_device = _common_device(waveforms.values())
        channels: dict[ChannelName, Channel] = {}
        for name in CHANNEL_ORDER:
            if name in waveforms:
                waveform = waveforms[name]
                try:
                    values = waveform.tensor(device=tensor_device)
                except FormatError as error:
                    raise FormatError(f"{name}: {error}") from None
                channels[name] = Channel(name, waveform.kind, waveform.times, values, waveform.free)
        batch = _broadcast(channels)
        weights = None if local is None else tuple(local.weights)
        return cls(register, channels, weights, device, batch)

    @property
    def duration(self) -> float:
        """The end time in µs, shared by every channel (R15)."""
        return self.channels["amplitude"].times[-1]

    def to_data(self) -> ScheduleData:
        """Detached numpy copies, for the check, formats and exporters."""
        channels = {
            name: ChannelData(
                name=name,
                kind=channel.kind,
                times=channel.times,
                values=channel.values.detach().cpu().numpy().astype(np.float64, copy=True),
                free=channel.free,
            )
            for name, channel in self.channels.items()
        }
        weights = self.local_weights
        return ScheduleData(
            positions=np.array(self.register.positions, dtype=np.float64),
            labels=self.register.labels,
            channels=channels,
            local_weights=None if weights is None else np.array(weights, dtype=np.float64),
            device=self.device,
            batch_size=self.batch_size,
        )

    @classmethod
    def from_data(cls, data: ScheduleData) -> "Schedule":
        """Back to tensors (no gradients), e.g. after formats.loads.

        Runs the same structural checks as `from_drive` (RD, RF, RT, R15, R16, shapes) and
        raises FormatError, so every Schedule keeps the same invariants."""
        if not isinstance(data, ScheduleData):
            raise FormatError(f"expected ScheduleData, got {type(data).__name__}")
        register = Register(data.positions, data.labels)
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
            name: _channel_from_data(name, data.channels[name], batch)
            for name in CHANNEL_ORDER
            if name in data.channels
        }
        end = _common_end({name: c.times[-1] for name, c in channels.items()})
        for name, channel in channels.items():
            if channel.times[-1] != end:
                times = check_times((*channel.times[:-1], end), channel.kind, name)
                channels[name] = dataclasses.replace(channel, times=times)
        weights = None
        if data.local_weights is not None:
            weights = _weights_from_data(data.local_weights, len(register))
        return cls(register, channels, weights, data.device, batch)

    def with_values(self, values: dict[ChannelName, torch.Tensor]) -> "Schedule":
        """The same schedule with new channel values (used by discretize, which must keep
        the autograd graph: it passes straight-through-rounded tensors).

        Each tensor must have its channel's shape [B, K]; it is cast to float64 (keeping the
        graph) and checked for finiteness (RF)."""
        channels = dict(self.channels)
        for name, value in values.items():
            if name not in channels:
                raise FormatError(f"this schedule has no {name!r} channel")
            old = channels[name]
            shape = tuple(old.values.shape)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                got = tuple(value.shape) if isinstance(value, torch.Tensor) else type(value)
                raise FormatError(f"new {name} values must be a tensor of shape {shape}, got {got}")
            value = value.to(torch.float64)
            _check_finite(value, name)
            channels[name] = dataclasses.replace(old, values=value)
        return dataclasses.replace(self, channels=channels)

    def sample(self, dt: float | None = None, rule: Literal["midpoint"] = "midpoint") -> "Samples":
        """See `sample`."""
        return sample(self, dt, rule)

    def __str__(self) -> str:
        """A readable table: the register, then each channel's breakpoints (t, value), in
        rad/µs and MHz."""
        n = len(self.register)
        target = f" for {self.device}" if self.device else ""
        lines = [
            f"Schedule{target}: {n} atom{'s' if n != 1 else ''}, {self.duration:g} µs, "
            f"batch size {self.batch_size}",
            "register (µm):",
        ]
        width = max(len(label) for label in self.register.labels)
        positions = self.register.positions
        for i, label in enumerate(self.register.labels[:_SHOWN_ATOMS]):
            x, y = positions[i]
            lines.append(f"  {label:<{width}}  ({x:.3f}, {y:.3f})")
        if n > _SHOWN_ATOMS:
            lines.append(f"  … and {n - _SHOWN_ATOMS} more atoms")
        for channel in self.channels.values():
            lines.extend(self._describe(channel))
        if any(any(c.free) for c in self.channels.values()):
            lines.append("* depends on parameters or inputs")
        return "\n".join(lines)

    def _describe(self, channel: Channel) -> list[str]:
        unit = "rad" if channel.name == "phase" else "rad/µs"
        head = f"{channel.name} ({channel.kind}, {unit})"
        if channel.name == "local_detuning" and self.local_weights is not None:
            head += f", weights {', '.join(f'{c:g}' for c in self.local_weights)}"
        rows = min(self.batch_size, _SHOWN_ROWS)
        if self.batch_size > 1:
            more = f" of {self.batch_size}" if rows < self.batch_size else ""
            head += f", batch rows 0-{rows - 1}{more}"
        values = channel.values.detach().cpu().numpy()
        k_count = len(channel.free)
        keep = list(range(k_count))
        if k_count > _SHOWN_POINTS:
            keep = [*range(_SHOWN_POINTS - 5), -1, *range(k_count - 5, k_count)]
        lines = [head + ":"]
        for k in keep:
            if k < 0:
                lines.append(f"    … {k_count - _SHOWN_POINTS} more")
                continue
            if channel.kind == "pwl":
                when = f"t = {channel.times[k]:.4f}"
            else:
                when = f"[{channel.times[k]:.4f}, {channel.times[k + 1]:.4f})"
            cells = [_cell(channel.name, float(values[b, k])) for b in range(rows)]
            mark = "*" if channel.free[k] else " "
            lines.append(f"  {mark} {when}  " + "  |  ".join(cells))
        return lines


@dataclass(frozen=True, eq=False)
class Samples:
    """A schedule on a uniform grid of step `dt` (µs). `t` holds the n_t segment midpoints;
    each channel is [B, n_t]; PWL channels are sampled at the midpoints, PWC exactly."""

    dt: float
    t: torch.Tensor
    amplitude: torch.Tensor
    detuning: torch.Tensor
    phase: torch.Tensor
    local_detuning: torch.Tensor | None
    local_weights: torch.Tensor | None


def sample(
    schedule: Schedule, dt: float | None = None, rule: Literal["midpoint"] = "midpoint"
) -> Samples:
    """Raises FormatError unless the duration is a whole number of `dt` (within 1e-9 µs).

    `dt=None` means the clock period of the schedule's device, a bundled device looked up by
    id; an untargeted schedule needs an explicit `dt`.

    Cell j covers [j·dt, (j + 1)·dt) and is represented by its midpoint t_j = (j + ½)·dt.
    A PWL channel is evaluated there by linear interpolation, which is its exact average over
    the cell when the breakpoints are on the grid. A PWC channel takes the value of the
    segment that contains t_j: exactly the segment's value, never a blend. Differentiable
    in the channel values."""
    if rule != "midpoint":
        raise FormatError(f"unknown sampling rule {rule!r}; the rule is 'midpoint'")
    step = _clock_period(schedule) if dt is None else finite(dt, "dt")
    if not step > 0:
        raise FormatError(f"dt must be positive, got {step}")
    duration = schedule.duration
    count = round(duration / step)
    if count < 1 or abs(count * step - duration) > DT_TOLERANCE:
        raise FormatError(
            f"the duration {duration} µs is not a whole number of dt = {step} µs; choose a dt "
            "that divides it (the device clock period always does after targeting)"
        )
    device = schedule.channels["amplitude"].values.device
    midpoints = (np.arange(count, dtype=np.float64) + 0.5) * step
    local = schedule.channels.get("local_detuning")
    weights = schedule.local_weights
    return Samples(
        dt=step,
        t=torch.tensor(midpoints, dtype=torch.float64, device=device),
        amplitude=_sample_channel(schedule.channels["amplitude"], midpoints),
        detuning=_sample_channel(schedule.channels["detuning"], midpoints),
        phase=_sample_channel(schedule.channels["phase"], midpoints),
        local_detuning=None if local is None else _sample_channel(local, midpoints),
        local_weights=(
            None if weights is None else torch.tensor(weights, dtype=torch.float64, device=device)
        ),
    )


def _clock_period(schedule: Schedule) -> float:
    if schedule.device is None:
        raise FormatError("this schedule has no device, so no clock to sample on: pass dt= (µs)")
    from cosmiq import devices  # devices imports this module, so not at the top

    try:
        spec = devices.get(schedule.device)
    except KeyError:
        raise FormatError(
            f"{schedule.device!r} isn't a bundled device, so its clock is unknown here: "
            "pass dt= (µs)"
        ) from None
    return spec.timing.clock_period


def _sample_channel(channel: Channel, midpoints: npt.NDArray[np.float64]) -> torch.Tensor:
    times = np.asarray(channel.times, dtype=np.float64)
    device = channel.values.device
    segment = np.clip(np.searchsorted(times, midpoints, side="right") - 1, 0, len(times) - 2)
    index = torch.as_tensor(segment, device=device)
    if channel.kind == "pwc":
        return channel.values[:, index]
    weight = (midpoints - times[segment]) / (times[segment + 1] - times[segment])
    start = channel.values[:, index]
    end = channel.values[:, index + 1]
    return start + (end - start) * torch.as_tensor(weight, dtype=torch.float64, device=device)


def _common_end(ends: dict[ChannelName, float]) -> float:
    """R15: the channels' common end time. Ends within DT_TOLERANCE of each other are float
    noise (39 * 0.1 is 3.9000000000000004), not physics; they meet at the one written most
    briefly. Raises FormatError otherwise."""
    if max(ends.values()) - min(ends.values()) > DT_TOLERANCE:
        listed = ", ".join(f"{name} at {end!r} µs" for name, end in ends.items())
        latest = max(ends.values())
        raise FormatError(
            f"[R15] every channel must end at the same time; they end: {listed}. Fix: extend "
            f"the shorter ones with cq.pad_to(waveform, {latest!r})"
        )
    return min(ends.values(), key=lambda end: len(repr(end)))


def _common_device(waveforms: Iterable[Waveform]) -> torch.device:
    for waveform in waveforms:
        for value in waveform.values:
            if isinstance(value, torch.Tensor):
                return value.device
    return torch.device("cpu")


def _broadcast(channels: dict[ChannelName, Channel]) -> int:
    sizes = {name: int(c.values.shape[0]) for name, c in channels.items()}
    batch = max(sizes.values())
    if any(size not in (1, batch) for size in sizes.values()):
        listed = ", ".join(f"{name} {size}" for name, size in sizes.items())
        raise FormatError(
            f"channels have different batch sizes ({listed}); each must be {batch} or 1"
        )
    for name, channel in list(channels.items()):
        if sizes[name] != batch:
            expanded = channel.values.expand(batch, -1).contiguous()
            channels[name] = dataclasses.replace(channel, values=expanded)
    return batch


def _check_finite(values: torch.Tensor, name: str) -> None:
    finite_mask = torch.isfinite(values.detach())
    if not bool(finite_mask.all()):
        b, k = (int(i) for i in (~finite_mask).nonzero()[0])
        raise FormatError(
            f"[RF] {name} value {k} (batch row {b}) is {float(values[b, k].detach())}"
        )


def _channel_from_data(name: ChannelName, data: ChannelData, batch: int) -> Channel:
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
    tensor = torch.tensor(values, dtype=torch.float64)
    _check_finite(tensor, name)
    return Channel(name, data.kind, times, tensor, free)


def _weights_from_data(weights: object, atoms: int) -> tuple[float, ...]:
    try:
        array = np.array(weights, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise FormatError(f"local weights are not numbers ({error})") from None
    if array.shape != (atoms,):
        raise FormatError(f"local weights must have shape ({atoms},), got {array.shape}")
    if not np.isfinite(array).all():
        raise FormatError("[RF] local weights must be finite")
    return tuple(float(c) for c in array)


def _cell(name: ChannelName, value: float) -> str:
    if name == "phase":
        return f"{value:.6g} rad"
    return format_frequency(value)
