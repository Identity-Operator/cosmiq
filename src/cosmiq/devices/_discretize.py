"""Discretisation (WP6, agent B): times onto the clock, values onto their resolutions,
positions onto the position grid. A reported step, never a silent one (plan §4.6).

Value rounding is straight-through, v + (round(v / r) * r - v).detach(), so gradients pass.
Times and positions are fixed numbers, so they're rounded once (and cached: a program's
skeleton doesn't change between evaluations).

A grid step whose reciprocal is a whole number (0.004 µs, 0.001 rad/µs, 0.05 µm, ...) is
applied as round(x * n) / n, which lands exactly on the nearest float to the decimal grid
value: 37.5 stays 37.5, and 0.248 µs is 0.248, not 0.24800000000000003.

Ties go to the even grid point, judged on the binary product x·n (or x / r), not on the
decimal x: 1.0005 rounds to 1.000 on the 0.001 grid (1.0005 · 1000 is exactly 1000.5 in
binary, a tie), but 2.0005 rounds to 2.001 (2.0005 · 1000 is 2000.5000000000002). torch,
numpy and Python round alike, so the result is the same whichever path rounds it.

The report keeps its roundings as arrays and builds the `Rounding` objects only when they
are read, so a forward pass doesn't pay for a report nobody looks at.
"""

import dataclasses
import functools
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import CapabilityError, ConstraintError, FormatError, Violation
from cosmiq._register import Register
from cosmiq._schedule import Channel, Schedule
from cosmiq._wire import CHANNEL_ORDER, ChannelName, Floats
from cosmiq.devices._check import check, spacing_fix
from cosmiq.devices._registry import cached
from cosmiq.devices._spec import DeviceSpec

_SHOWN = 20
Kind = Literal["time", "value", "position"]


@dataclass(frozen=True)
class Rounding:
    kind: Literal["time", "value", "position"]
    where: str
    """"amplitude.t[2]", "detuning.v[1]", "atom 3.x", ..."""
    before: float
    after: float


@dataclass(frozen=True)
class _Grid:
    """What a rounding is checked against, for exact=True."""

    rule: str
    field: str
    step: float
    unit: str


@dataclass(frozen=True)
class _Group:
    """Some roundings of one kind, as arrays. Names are made only when they're read."""

    kind: Kind
    grid: _Grid
    channel: ChannelName | None
    template: str
    """Formatted with k (the entry) and b (the batch row)."""
    entries: npt.NDArray[np.intp]
    """The entry of each rounding (positions: 2 * atom + axis)."""
    rows: npt.NDArray[np.intp] | None
    before: Floats
    after: Floats

    def indices(self) -> list[int]:
        """The breakpoint index, or the atom for positions and weights."""
        entries: list[int] = self.entries.tolist()
        return [k // 2 for k in entries] if self.kind == "position" else entries

    def batch_rows(self) -> list[int | None]:
        return [None] * len(self.entries) if self.rows is None else self.rows.tolist()

    def names(self) -> list[str]:
        entries: list[int] = self.entries.tolist()
        if self.kind == "position":
            return [f"atom {k // 2}.{'xy'[k % 2]}" for k in entries]
        rows = self.batch_rows()
        return [self.template.format(k=k, b=b) for k, b in zip(entries, rows, strict=True)]

    def roundings(self) -> list[Rounding]:
        return [
            Rounding(self.kind, name, b, a)
            for name, b, a in zip(
                self.names(), self.before.tolist(), self.after.tolist(), strict=True
            )
        ]


class DiscretizationReport:
    """Every rounding `discretize` made. Immutable; compares by its roundings."""

    __slots__ = ("_groups", "_roundings")

    def __init__(self, roundings: Iterable[Rounding] = ()) -> None:
        self._groups: tuple[_Group, ...] = ()
        self._roundings: tuple[Rounding, ...] | None = tuple(roundings)

    @classmethod
    def _deferred(cls, groups: tuple[_Group, ...]) -> "DiscretizationReport":
        report = cls()
        report._groups = groups
        report._roundings = None
        return report

    @property
    def roundings(self) -> tuple[Rounding, ...]:
        if self._roundings is None:
            self._roundings = tuple(r for group in self._groups for r in group.roundings())
        return self._roundings

    @property
    def max_shift(self) -> dict[str, float]:
        """The largest |after - before| per kind."""
        shifts = {"time": 0.0, "value": 0.0, "position": 0.0}
        for item in self.roundings:
            shifts[item.kind] = max(shifts[item.kind], abs(item.after - item.before))
        return shifts

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DiscretizationReport):
            return NotImplemented
        return self.roundings == other.roundings

    def __hash__(self) -> int:
        return hash(self.roundings)

    def __repr__(self) -> str:
        return f"DiscretizationReport(roundings={self.roundings!r})"

    def __str__(self) -> str:
        roundings = self.roundings
        if not roundings:
            return "discretisation: nothing rounded"
        largest = ", ".join(f"{kind} {shift:.6g}" for kind, shift in self.max_shift.items())
        lines = [f"discretisation: {len(roundings)} roundings (largest: {largest})"]
        lines += [f"  {r.where}: {r.before!r} -> {r.after!r}" for r in roundings[:_SHOWN]]
        if len(roundings) > _SHOWN:
            lines.append(f"  ... and {len(roundings) - _SHOWN} more")
        return "\n".join(lines)


def _whole_reciprocal(step: float) -> float | None:
    inverse = 1.0 / step
    whole = round(inverse)
    if whole >= 1 and abs(inverse - whole) <= 1e-9 * inverse:
        return float(whole)
    return None


def round_to(x: float, step: float) -> float:
    """`x` on the grid of `step`, ties to even on the binary product (module docstring)."""
    scale = _whole_reciprocal(step)
    if scale is not None:
        return round(x * scale) / scale
    return round(x / step) * step


def _round_array(values: Floats, step: float) -> Floats:
    """`round_to` for every entry (np.rint breaks ties to even too)."""
    scale = _whole_reciprocal(step)
    if scale is not None:
        out: Floats = np.rint(values * scale) / scale
        return out
    stepped: Floats = np.rint(values / step) * step
    return stepped


class _StraightThrough(torch.autograd.Function):
    """Forward: `rounded`. Backward: the gradient passes to `values` unchanged. The backward
    node keeps `moved`, the entries the rounding changed: formats reads it to decide
    whether a Jacobian is affine (a moved free value isn't)."""

    generate_vmap_rule = True

    @staticmethod
    def forward(values: torch.Tensor, rounded: torch.Tensor) -> torch.Tensor:
        return rounded.clone()

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[torch.Tensor, torch.Tensor], output: Any) -> None:
        values, rounded = inputs
        ctx.moved = rounded != values.detach()

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad, None


def round_tensor(values: torch.Tensor, step: float) -> torch.Tensor:
    """Straight-through rounding: the forward value is on the grid, the gradient is 1."""
    plain = values.detach()
    scale = _whole_reciprocal(step)
    if scale is not None:
        rounded = torch.round(plain * scale) / scale
    else:
        rounded = torch.round(plain / step) * step
    result: torch.Tensor = _StraightThrough.apply(values, rounded)  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
    return result


@functools.lru_cache(maxsize=512)
def _round_tuple(values: tuple[float, ...], step: float) -> tuple[float, ...]:
    rounded: tuple[float, ...] = tuple(
        _round_array(np.asarray(values, dtype=np.float64), step).tolist()
    )
    return rounded


@functools.lru_cache(maxsize=128)
def _round_register(register: Register, step: float) -> tuple[Register | None, Floats, Floats]:
    """The rounded register (None if nothing moved: the cache may hold an equal register,
    and callers keep their own object), and the positions before and after. Raises
    _Coincident when rounding makes two atoms coincide."""
    before = register.positions
    after = _round_array(before, step)
    if np.array_equal(before, after):
        return None, before, after
    _, first, counts = np.unique(after, axis=0, return_index=True, return_counts=True)
    if (counts > 1).any():
        labels = register.labels
        clashes = [
            tuple(int(j) for j in np.flatnonzero((after == after[i]).all(axis=1)))
            for i in first[counts > 1]
        ]
        raise _Coincident(clashes, [", ".join(labels[j] for j in atoms) for atoms in clashes])
    return Register(after.tolist(), register.labels), before, after


class _Coincident(Exception):  # noqa: N818 (internal signal, turned into a ConstraintError)
    def __init__(self, clashes: list[tuple[int, ...]], names: list[str]) -> None:
        super().__init__(names)
        self.clashes = clashes
        self.names = names


def _value_grid(name: ChannelName, spec: DeviceSpec) -> _Grid:
    drive = spec.analog.rydberg_global
    if name == "local_detuning":
        local = spec.analog.rydberg_local
        if local is None:
            raise CapabilityError(f"{spec.ref} has no local detuning map (R18)")
        return _Grid("R11", "analog.rydberg_local.resolution", local.resolution, "rad/µs")
    path = f"analog.rydberg_global.{name}.resolution"
    if name == "phase":
        return _Grid("R11", path, drive.phase.resolution, "rad")
    step = drive.amplitude.resolution if name == "amplitude" else drive.detuning.resolution
    return _Grid("R11", path, step, "rad/µs")


def _changes(
    kind: Kind,
    grid: _Grid,
    channel: ChannelName | None,
    before: Floats,
    after: Floats,
    template: str,
) -> _Group | None:
    """The entries that moved, as a group (None when nothing did)."""
    moved = before != after
    if not moved.any():
        return None
    if before.ndim == 1:
        entries = np.flatnonzero(moved)
        return _Group(kind, grid, channel, template, entries, None, before[entries], after[entries])
    rows, entries = np.nonzero(moved)
    return _Group(
        kind, grid, channel, template, entries, rows, before[rows, entries], after[rows, entries]
    )


def _rounded_register(register: Register, spec: DeviceSpec) -> tuple[Register, _Group | None]:
    grid = _Grid("R4", "geometry.position_resolution", spec.geometry.position_resolution, "µm")
    try:
        rounded, before, after = _round_register(register, grid.step)
    except _Coincident as clash:
        raise ConstraintError(
            [
                _coincident(atoms, names, grid, spec)
                for atoms, names in zip(clash.clashes, clash.names, strict=True)
            ]
        ) from None
    if rounded is None:
        return register, None
    return rounded, _changes("position", grid, None, before.reshape(-1), after.reshape(-1), "")


def round_register(register: Register, spec: DeviceSpec) -> tuple[Register, tuple[Rounding, ...]]:
    """The register on the spec's position grid, exactly as `discretize` rounds it, and its
    roundings ("atom 3.x"). The same object when nothing moves. Raises ConstraintError (R3)
    when rounding makes two atoms coincide. For to_target, which rounds the register before
    checking it (R3 is checked after position rounding, plan §6)."""
    rounded, moved = _rounded_register(register, spec)
    return rounded, () if moved is None else tuple(moved.roundings())


def discretize(
    schedule: Schedule, spec: DeviceSpec | str, *, exact: bool = False
) -> tuple[Schedule, DiscretizationReport]:
    """The schedule on `spec`'s grids, checked against it: the result targets `spec` (its
    `device` and `capabilities_version` are the spec's) only after `cosmiq.devices.check`
    found nothing, so a device label always means a check passed (N-14). Otherwise it raises
    ConstraintError with every violation, those that only rounding caused marked
    `caused_by_rounding` (with the fix to put the values on the grid first). `exact=True`
    raises ConstraintError on any non-zero rounding, before the check.

    `spec` is a DeviceSpec or a bundled device's id ("cosmiq-ref-1"); an id that isn't
    bundled raises FormatError naming the ones that are, and anything else TypeError.
    Rounding that makes two atoms coincide raises ConstraintError (R3), since no register
    can hold them."""
    if not isinstance(schedule, Schedule):
        raise TypeError(f"discretize needs a Schedule, not {type(schedule).__name__}")
    spec = _spec(spec)
    result, report = round_schedule(schedule, spec, exact=exact)
    violations = check(result.to_data(), spec, rounded_from=schedule.to_data())
    if violations:
        raise ConstraintError(violations)
    return result, report


def round_schedule(
    schedule: Schedule, spec: DeviceSpec, *, exact: bool = False
) -> tuple[Schedule, DiscretizationReport]:
    """`discretize` without the check: the rounded schedule, labelled for `spec` (its id and
    capabilities version). Only for a caller that checks the result itself before anyone
    sees it (a program's forward, which checks the static rules once per skeleton)."""
    groups: list[_Group | None] = []
    clock = _Grid("R12", "timing.clock_period", spec.timing.clock_period, "µs")
    batched = schedule.batch_size > 1
    channels: dict[ChannelName, Channel] = {}
    for name in CHANNEL_ORDER:
        if name not in schedule.channels:
            continue
        channel = schedule.channels[name]
        times = _round_tuple(channel.times, clock.step)
        if times != channel.times:
            old = np.asarray(channel.times, dtype=np.float64)
            new = np.asarray(times, dtype=np.float64)
            groups.append(_changes("time", clock, name, old, new, f"{name}.t[{{k}}]"))
        grid = _value_grid(name, spec)
        values = round_tensor(channel.values, grid.step)
        where = f"{name}.v[{{k}}]" + (" (row {b})" if batched else "")
        before = channel.values.detach().cpu().numpy()
        after = values.detach().cpu().numpy()
        groups.append(_changes("value", grid, name, before, after, where))
        channels[name] = dataclasses.replace(channel, times=times, values=values)

    register, moved = _rounded_register(schedule.register, spec)
    groups.append(moved)

    weights = schedule.local_weights
    local = spec.analog.rydberg_local
    if weights is not None and local is not None:
        grid = _Grid("R18", "analog.rydberg_local.weight_resolution", local.weight_resolution, "1")
        rounded = _round_tuple(weights, grid.step)
        if rounded != weights:
            old = np.asarray(weights, dtype=np.float64)
            new = np.asarray(rounded, dtype=np.float64)
            groups.append(_changes("value", grid, None, old, new, "local_weights[{k}]"))
        weights = rounded

    found = tuple(g for g in groups if g is not None)
    if exact and found:
        raise ConstraintError([v for group in found for v in _exact_violations(group, spec)])
    result = dataclasses.replace(
        schedule,
        register=register,
        channels=channels,
        local_weights=weights,
        device=spec.device.id,
        capabilities_version=spec.device.capabilities_version,
    )
    return result, DiscretizationReport._deferred(found)


def _spec(spec: object) -> DeviceSpec:
    if isinstance(spec, DeviceSpec):
        return spec
    if isinstance(spec, str):
        try:
            return cached(spec)
        except KeyError as error:  # the registry's documented error; here it's bad input
            raise FormatError(f"{error.args[0]}; or pass a DeviceSpec") from None
    raise TypeError(
        f"spec must be a DeviceSpec or a bundled device's id, not {type(spec).__name__}"
    )


def _coincident(atoms: tuple[int, ...], names: str, grid: _Grid, spec: DeviceSpec) -> Violation:
    return Violation(
        rule="R3",
        message=f"atoms {names} land on the same point after rounding to the "
        f"{grid.step:.10g} µm position grid",
        device=spec.ref,
        field="geometry.min_spacing",
        atoms=atoms,
        value=0.0,
        limit=spec.geometry.min_spacing,
        unit="µm",
        caused_by_rounding=True,
        fix=spacing_fix(spec.geometry.min_spacing, grid.step, "made them meet"),
    )


def _exact_violations(group: _Group, spec: DeviceSpec) -> list[Violation]:
    grid = group.grid
    by_atom = group.kind == "position" or group.channel is None
    out = []
    rows = group.batch_rows()
    for rounding, index, row in zip(group.roundings(), group.indices(), rows, strict=True):
        out.append(
            Violation(
                rule=grid.rule,
                message=f"{rounding.where} = {rounding.before!r} is off the {grid.step:.10g} "
                f"{grid.unit} grid (it rounds to {rounding.after!r}), and exact=True forbids "
                f"rounding",
                device=spec.ref,
                field=grid.field,
                channel=group.channel,
                atoms=(index,) if by_atom else (),
                index=None if by_atom else index,
                batch_index=row,
                value=rounding.before,
                limit=grid.step,
                unit=grid.unit,
                fix=f"use {rounding.after!r}, or call discretize without exact=True",
            )
        )
    return out
