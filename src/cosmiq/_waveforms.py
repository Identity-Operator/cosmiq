"""Waveforms: a channel's value over time (WP4, agent A).

Times are fixed Python floats (µs, starting at 0, strictly increasing: RT). Values may be
floats, 0-dimensional tensors, or 1-D tensors of length B (a batch); tensors may require
grad. Built with pwl, pwc, constant, sampled, and extended with pad_to.

Float values are checked for finiteness (RF) when the waveform is built; tensor values when
they are stacked by `Waveform.tensor()`, once per channel, which `Schedule.from_drive` does
on every evaluation.
"""

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from cosmiq._errors import FormatError

Value = float | torch.Tensor
"""A breakpoint value: a float, a 0-d tensor, or a [B] tensor."""


@dataclass(frozen=True)
class Waveform:
    """`kind="pwl"`: values at the K `times`, linear in between.
    `kind="pwc"`: `times` are K + 1 segment edges, one value per segment."""

    kind: Literal["pwl", "pwc"]
    times: tuple[float, ...]
    values: tuple[Value, ...]

    def __post_init__(self) -> None:
        """Structural checks: RT, RF on floats, shapes. Raises FormatError."""
        if self.kind not in ("pwl", "pwc"):
            raise FormatError(f"a waveform's kind is 'pwl' or 'pwc', not {self.kind!r}")
        times = check_times(self.times, self.kind)
        values = tuple(check_value(v, f"value {k}") for k, v in enumerate(self.values))
        expected = len(times) if self.kind == "pwl" else len(times) - 1
        if len(values) != expected:
            what = "breakpoint times" if self.kind == "pwl" else "segment edges"
            raise FormatError(
                f"a {self.kind} waveform with {len(times)} {what} needs {expected} values, "
                f"got {len(values)}"
            )
        _batch_size(values)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "values", values)

    @property
    def duration(self) -> float:
        return self.times[-1]

    @property
    def free(self) -> tuple[bool, ...]:
        """True for each value that is a tensor (depends on parameters or inputs)."""
        return tuple(isinstance(v, torch.Tensor) for v in self.values)

    def tensor(
        self, *, dtype: torch.dtype = torch.float64, device: torch.device | None = None
    ) -> torch.Tensor:
        """The values as one [B, K] tensor, B >= 1, differentiable. Floats broadcast; tensors
        of different batch sizes raise FormatError."""
        batch = _batch_size(self.values)
        if device is None:
            device = next(
                (v.device for v in self.values if isinstance(v, torch.Tensor)), torch.device("cpu")
            )
        if not any(self.free):
            return torch.tensor([self.values], dtype=dtype, device=device)
        columns = []
        for v in self.values:
            if isinstance(v, torch.Tensor):
                column = v.to(dtype=dtype, device=device)
                columns.append(column.expand(batch) if column.dim() == 0 else column)
            else:
                columns.append(torch.full((batch,), v, dtype=dtype, device=device))
        out = torch.stack(columns, dim=1)
        finite = torch.isfinite(out.detach())
        if not bool(finite.all()):
            b, k = (int(i) for i in (~finite).nonzero()[0])
            raise FormatError(f"[RF] value {k} (batch row {b}) is {float(out[b, k].detach())}")
        return out


def pwl(times: Sequence[float], values: Sequence[Value] | torch.Tensor) -> Waveform:
    """Piecewise-linear through (times[k], values[k]). Raises FormatError on RT/RF/shape.

    `values` may also be one tensor: [K] (K scalars) or [B, K] (K batched values)."""
    return Waveform("pwl", tuple(times), _as_values(values))


def pwc(edges: Sequence[float], values: Sequence[Value] | torch.Tensor) -> Waveform:
    """Piecewise-constant: values[k] on [edges[k], edges[k + 1]). `values` may also be one
    tensor, as for `pwl`."""
    return Waveform("pwc", tuple(edges), _as_values(values))


def constant(duration: float, value: Value) -> Waveform:
    """pwl([0, duration], [value, value])."""
    return pwl([0.0, duration], [value, value])


def sampled(dt: float, samples: Sequence[Value] | torch.Tensor) -> Waveform:
    """Piecewise-linear through samples at t_k = k * dt (so it counts as PWL for R16).

    `samples` may be a [K] tensor, or [B, K] for a batch."""
    step = finite(dt, "dt")
    if not step > 0:
        raise FormatError(f"dt must be positive, got {step}")
    values = _as_values(samples)
    return pwl([k * step for k in range(len(values))], values)


def pad_to(waveform: Waveform, t: float, value: Value | None = None) -> Waveform:
    """Extend to end at `t`: pwl appends (t, value or the last value); pwc extends the last
    segment, or adds one when `value` is given. The explicit fix for R15.

    `t` equal to the current end returns the waveform unchanged when no `value` is given."""
    if not isinstance(waveform, Waveform):
        raise FormatError(f"pad_to needs a Waveform, got {type(waveform).__name__}")
    end = finite(t, "t")
    if end == waveform.duration and value is None:
        return waveform
    if end <= waveform.duration:
        raise FormatError(
            f"pad_to({end}) can't shorten or re-end a waveform that ends at "
            f"{waveform.duration} µs; pass a later time"
        )
    times = (*waveform.times, end)
    if waveform.kind == "pwl":
        last = waveform.values[-1] if value is None else value
        return Waveform("pwl", times, (*waveform.values, last))
    if value is None:
        return Waveform("pwc", (*waveform.times[:-1], end), waveform.values)
    return Waveform("pwc", times, (*waveform.values, value))


def check_times(times: Sequence[float], kind: str, where: str = "") -> tuple[float, ...]:
    """RT for one channel: at least two fixed, finite times, from 0, strictly increasing.
    Shared with Schedule.from_data. Returns them as a tuple of floats."""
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


def check_value(value: object, where: str) -> Value:
    """A float (finite: RF) or a 0-d / [B] real tensor. Returns numbers as `float`."""
    if isinstance(value, torch.Tensor):
        if value.is_complex() or value.dtype == torch.bool:
            raise FormatError(f"{where} must be a real tensor, got dtype {value.dtype}")
        if value.dim() > 1 or (value.dim() == 1 and len(value) == 0):
            raise FormatError(
                f"{where} must be a 0-d tensor or a [B] batch with B >= 1, got shape "
                f"{tuple(value.shape)} (flatten extra batch dimensions)"
            )
        return value
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise FormatError(f"{where} must be a number or a tensor, got {type(value).__name__}")
    return finite(value, where)


def finite(value: object, what: str) -> float:
    """A real number (not a bool), finite (RF), as a float. Raises FormatError."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise FormatError(f"{what} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise FormatError(f"[RF] {what} is {out}")
    return out


def _batch_size(values: Sequence[Value]) -> int:
    sizes = {len(v) for v in values if isinstance(v, torch.Tensor) and v.dim() == 1}
    if len(sizes) > 1:
        raise FormatError(f"tensor values have different batch sizes: {sorted(sizes)}")
    return sizes.pop() if sizes else 1


def _as_values(values: Sequence[Value] | torch.Tensor) -> tuple[Value, ...]:
    if isinstance(values, torch.Tensor):
        if values.dim() == 1:
            return tuple(values.unbind(0))
        if values.dim() == 2:
            return tuple(values.unbind(1))
        raise FormatError(
            f"a tensor of values must be [K] or [B, K], got shape {tuple(values.shape)}"
        )
    return tuple(values)
