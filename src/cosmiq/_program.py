"""AnalogProgram: a neutral-atom program as a PyTorch module (WP5, agent A).

    class Sweep(cq.AnalogProgram):
        def __init__(self):
            super().__init__(cq.Register.chain(6, spacing=6.1))
            self.omega = torch.nn.Parameter(torch.tensor(9.0, dtype=torch.float64))
        def drive(self, x=None):
            ...return cq.GlobalDrive(...)

    program = Sweep().to_target("cosmiq-ref-1")
    schedule = program()          # forward(): Schedule, discretised and checked

forward() = drive(*inputs) → Schedule.from_drive → (if targeted) devices.discretize →
devices.check → ConstraintError if any violation, else the discretised Schedule.
"""

import dataclasses
import inspect
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any, Literal, Self, TypeVar, cast, overload

import pydantic
import torch
from torch.utils.hooks import RemovableHandle

from cosmiq import devices
from cosmiq._drives import Drive, GlobalDrive
from cosmiq._errors import CapabilityError, ConstraintError, FormatError, Violation
from cosmiq._register import Register
from cosmiq._schedule import Channel, Schedule
from cosmiq._waveforms import finite
from cosmiq._wire import ChannelName, ScheduleData
from cosmiq.devices import _check as _device_check
from cosmiq.devices import _discretize as _device_discretize
from cosmiq.devices._spec import DeviceSpec

UNKNOWN_WITHOUT_AUTOGRAD = "unknown (evaluated without autograd)"
"""`Violation.parameters` when the bad value carries no autograd graph: under no_grad or
inference_mode, with frozen parameters, or under functional_call with plain tensors."""

UNKNOWN_SOURCE = "unknown (not a parameter or input of this program)"
"""`Violation.parameters` when the value has a graph, but none of the program's parameters
or tensor inputs moves it (a captured tensor, or a zero gradient)."""

_Candidates = list[tuple[str, torch.Tensor]]
_Static = tuple[DeviceSpec, Hashable]


class AnalogProgram(torch.nn.Module):
    """Subclass it and implement `drive`. Parameters are ordinary nn.Parameters."""

    def __init__(self, register: Register) -> None:
        super().__init__()
        if not isinstance(register, Register):
            raise FormatError(f"a program needs a cq.Register, got {type(register).__name__}")
        self._register = register
        self._spec: DeviceSpec | None = None
        self._strict = False
        self._report: devices.DiscretizationReport | None = None
        self._static: _Static | None = None  # the skeleton whose static rules passed

    @property
    def register(self) -> Register:
        return self._register

    @property
    def target(self) -> DeviceSpec | None:
        """The device the program is targeted at, or None. (Not a torch.device: the
        parameters' torch device is where `program.to(...)` put them.)"""
        return self._spec

    @property
    def report(self) -> devices.DiscretizationReport | None:
        """Every rounding behind the last schedule a targeted evaluation returned (a forward,
        or to_target's trial run); None before the first one."""
        return self._report

    def drive(self, *inputs: Any) -> Drive | GlobalDrive:
        """Plain Python, run on every forward, so breakpoints work inside it."""
        raise NotImplementedError("subclasses implement drive()")

    def forward(self, *inputs: Any) -> Schedule:
        """drive(*inputs), evaluated into a Schedule; when targeted, discretised and checked
        (ConstraintError, naming the parameters behind each bad value)."""
        return self._evaluate(inputs, self._spec, self._strict)

    def to_target(self, device: str | DeviceSpec, *, strict: bool = False) -> Self:
        """Bind a device and check what's fixed now: the register (R1-R3, R5) and, when
        drive() takes no inputs, a trial forward. Resolves `bounded(..., "device")` limits.
        Raises ConstraintError or CapabilityError, and FormatError for a device id that
        isn't bundled (naming the ones that are). Returns self.

        The register is checked as the device will see it: rounded onto its position grid
        first, so an off-grid position is fine when its rounded place is (R3 is checked after
        rounding; atoms that rounding brings together raise R3). On any error the program is
        left as it was (its target, and its Bounded values)."""
        if isinstance(device, str):
            try:
                spec = devices.get(device)
            except KeyError as error:  # devices.get's documented error; here it's bad input
                raise FormatError(f"{error.args[0]}; or pass a DeviceSpec") from None
        elif isinstance(device, DeviceSpec):
            spec = device
        else:
            raise FormatError(
                f"to_target needs a device id or a DeviceSpec, got {type(device).__name__}"
            )
        if spec.geometry.requires_layout:
            raise CapabilityError(
                f"[R5] {spec.ref} needs the atoms placed on a trap layout, which cosmiq "
                "doesn't support yet; choose a device without requires_layout"
            )
        rounded, _ = _device_discretize.round_register(self._register, spec)
        violations = devices.check_register(
            _atoms(rounded, spec),
            spec,
            strict=strict,
            rounded_from=_atoms(self._register, spec),
        )
        if violations:
            raise ConstraintError(list(violations))
        limits = [m for m in self.modules() if isinstance(m, Bounded)]
        saved = [m.state() for m in limits]
        try:
            for module in limits:
                module.resolve(spec)
            if not self._takes_inputs():
                self._evaluate((), spec, strict)
        except Exception:
            for module, state in zip(limits, saved, strict=True):
                module.restore(state)
            raise
        self._spec = spec
        self._strict = strict
        return self

    def extra_repr(self) -> str:
        target = "None" if self._spec is None else repr(self._spec.ref)
        return f"atoms={len(self._register)}, target={target}, strict={self._strict}"

    def _evaluate(self, inputs: tuple[Any, ...], spec: DeviceSpec | None, strict: bool) -> Schedule:
        drive = self.drive(*inputs)
        if isinstance(drive, GlobalDrive):
            drive = Drive(drive)
        elif not isinstance(drive, Drive):
            raise FormatError(
                f"drive() must return a cq.Drive or a cq.GlobalDrive, got {type(drive).__name__}"
            )
        target = None if spec is None else spec.device.id
        schedule = Schedule.from_drive(self._register, drive, device=target)
        if spec is None:
            return schedule
        discretized, report = devices.discretize(schedule, spec)
        # The static rules (register, times, weights) depend only on the skeleton: check them
        # once per skeleton, and only the values after that.
        skeleton = _skeleton(discretized, strict)
        static = self._static
        same = static is not None and static[0] is spec and static[1] == skeleton
        run = _device_check.check_values if same else devices.check
        violations = run(
            discretized.to_data(), spec, strict=strict, rounded_from=schedule.to_data()
        )
        if violations:
            raise ConstraintError(self._name_sources(violations, schedule, discretized, inputs))
        self._static = (spec, skeleton)
        self._report = report
        return discretized

    def _drive_parameters(self) -> list[inspect.Parameter] | None:
        """drive()'s parameters after self, or None when Python can't tell."""
        return _signature(self.drive)

    def _takes_inputs(self) -> bool:
        parameters = self._drive_parameters()
        if parameters is None:
            return True
        return any(
            p.kind is p.VAR_POSITIONAL or (p.default is p.empty and p.kind is not p.VAR_KEYWORD)
            for p in parameters
        )

    def _input_names(self, count: int) -> list[str]:
        parameters = self._drive_parameters() or []
        positional = [
            p.name for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        rest = next((p.name for p in parameters if p.kind is p.VAR_POSITIONAL), "inputs")
        return [
            positional[i] if i < len(positional) else f"{rest}[{i - len(positional)}]"
            for i in range(count)
        ]

    def _name_sources(
        self,
        violations: Sequence[Violation],
        schedule: Schedule,
        checked: Schedule,
        inputs: tuple[Any, ...],
    ) -> list[Violation]:
        """Fill `Violation.parameters` for value rules: the error path only (plan §4.6, m11).
        `schedule` carries the graph; `checked` is the discretised schedule the violations
        were found in. A rule on a segment (R10's slew) depends on the values at both of its
        ends, and names the sources of either. One autograd.grad call per distinct
        (channel, index, batch row)."""
        candidates: _Candidates = [
            (name, p) for name, p in self.named_parameters() if p.requires_grad
        ]
        candidates += [
            (name, x)
            for name, x in zip(self._input_names(len(inputs)), inputs, strict=True)
            if isinstance(x, torch.Tensor) and x.requires_grad
        ]
        found: dict[tuple[str, int, int | None], tuple[str, ...]] = {}
        named = []
        for violation in violations:
            located = _free_values(schedule, checked, violation)
            if located is None:
                named.append(violation)
                continue
            channel, indices = located
            sources: list[str] = []
            for index in indices:
                key = (channel.name, index, violation.batch_index)
                if key not in found:
                    found[key] = _sources(channel, index, violation.batch_index, candidates)
                sources += [name for name in found[key] if name not in sources]
            known = [name for name in sources if not name.startswith("unknown")]
            parameters = tuple(known) if known else (sources[0],)
            named.append(dataclasses.replace(violation, parameters=parameters))
        return named


def program(
    register: Register,
    drive_fn: Callable[..., Drive | GlobalDrive],
    parameters: Mapping[str, float | torch.Tensor] | None = None,
) -> AnalogProgram:
    """The functional form: `drive_fn(params, *inputs)`, where `params` is the program's
    nn.ParameterDict built from `parameters` (floats become float64 nn.Parameters).

    The dict is registered as `params`, so parameters are named "params.<key>" in
    `named_parameters()`, in violations and for functional_call. An nn.Parameter passed in
    is used as is; another tensor becomes a new nn.Parameter with its values."""
    if not callable(drive_fn):
        raise FormatError(f"drive_fn must be callable, got {type(drive_fn).__name__}")
    return _FunctionProgram(register, drive_fn, parameters or {})


class _FunctionProgram(AnalogProgram):
    def __init__(
        self,
        register: Register,
        drive_fn: Callable[..., Drive | GlobalDrive],
        parameters: Mapping[str, float | torch.Tensor],
    ) -> None:
        super().__init__(register)
        self._drive_fn = drive_fn
        self.params = torch.nn.ParameterDict(
            {name: _as_parameter(name, value) for name, value in parameters.items()}
        )

    def drive(self, *inputs: Any) -> Drive | GlobalDrive:
        return self._drive_fn(self.params, *inputs)

    def _drive_parameters(self) -> list[inspect.Parameter] | None:
        parameters = _signature(self._drive_fn)
        if parameters and parameters[0].kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return parameters[1:]  # the first one receives `params`
        return parameters


_State = tuple[float | None, float | None, bool, torch.Tensor]
Mode = Literal["sigmoid", "clamp"]
_MODES = ("sigmoid", "clamp")
_Module = TypeVar("_Module", bound=torch.nn.Module)


class Bounded(torch.nn.Module):
    """A value kept inside [low, high]. Call it to get the value: `self.omega()`.

    The trainable parameter is `raw`, and `mode` says how it maps to the value:

    - **"sigmoid"** (the default): value = low + (high - low)·sigmoid(raw). With only one
      limit, a softplus keeps the value on its side: low + softplus(raw), or
      high - softplus(raw). Every raw is inside, so any optimiser works unchanged, but the
      limits are only approached: the gradient vanishes there. `init` must lie strictly
      inside the limits.
    - **"clamp"**: raw *is* the value, and the limits are closed: `init` may sit on one.
      After each optimiser step, project it back inside with `cq.project_(program)`, or let
      `cq.project_(program, after=optimizer)` do it after every `optimizer.step()`. A value
      left outside raises FormatError when it's called. Use it when the optimum may lie on
      a limit, full Ω for example. With an optimum at cosmiq-ref-1's Ω maximum (15.707
      rad/µs), Adam (lr 0.25) reached it exactly in clamp mode, at step 32 of 60, while the
      sigmoid was still 0.051 rad/µs short at step 60 (tests/test_program.py).

    A "device" limit is read from the target's spec at `field` when the program is
    targeted, and moved onto the device's grid (see `resolve`); until then calling the value
    raises FormatError. Retargeting keeps the current value, if the new limits allow it. The
    limits and the mode are saved in `state_dict` with `raw`."""

    def __init__(
        self,
        init: float,
        *,
        low: float | Literal["device"] | None = None,
        high: float | Literal["device"] | None = None,
        field: str | None = None,
        mode: Mode = "sigmoid",
    ) -> None:
        super().__init__()
        if mode not in _MODES:
            raise FormatError(f"mode must be 'sigmoid' or 'clamp', got {mode!r}")
        self.mode: Mode = mode
        self._init = finite(init, "init")
        self._low_arg = _limit_arg(low, "low")
        self._high_arg = _limit_arg(high, "high")
        if self._low_arg is None and self._high_arg is None:
            raise FormatError("bounded() needs low=, high= or both")
        from_device = "device" in (self._low_arg, self._high_arg)
        if from_device and not (isinstance(field, str) and field):
            raise FormatError(
                "a 'device' limit needs field=, the device-spec path to read it from, "
                "e.g. field='analog.rydberg_global.amplitude.max'"
            )
        if not from_device and field is not None:
            raise FormatError("field= is only used with a 'device' limit")
        self.field = field
        self.low = _numeric(self._low_arg)
        self.high = _numeric(self._high_arg)
        if self.low is not None and self.high is not None and not self.low < self.high:
            raise FormatError(f"low ({self.low}) must be below high ({self.high})")
        self.raw = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        self._resolved = not from_device
        if self._resolved:
            raw = self._raw_for(self._init, self.low, self.high)
            if raw is None:
                where = "inside" if mode == "clamp" else "strictly inside"
                raise FormatError(
                    f"init = {self._init} must lie {where} the limits ({self.low}, {self.high})"
                )
            self._set_raw(raw)

    def forward(self) -> torch.Tensor:
        if not self._resolved:
            raise FormatError(
                f"this bounded value reads a limit from the device ({self.field!r}), known "
                "only once the program is targeted: call program.to_target(device) first"
            )
        if self.mode == "clamp":
            return self._clamped()
        softplus = torch.logaddexp(self.raw, torch.zeros_like(self.raw))
        if self.low is None:
            return -(softplus - cast(float, self.high))
        if self.high is None:
            return self.low + softplus
        return self.low + (self.high - self.low) * torch.sigmoid(self.raw)

    def resolve(self, spec: DeviceSpec) -> None:
        """Replace "device" limits with the spec's value at `field`
        (e.g. "analog.rydberg_global.amplitude.max"). Called by to_target.

        The limit is moved onto the device's grid, the multiples of its section's
        `resolution`: a maximum to the largest grid value inside it, a minimum to the smallest.
        So rounding a value inside the limits can't push it outside them (15.707963… with
        resolution 1e-3 becomes 15.707). `field` may also name a section with `min` and `max`
        (for example "analog.rydberg_global.detuning"), which is how both limits come from
        the device."""
        if "device" not in (self._low_arg, self._high_arg):
            return
        path = cast(str, self.field)
        target = _spec_field(spec, path)
        if isinstance(target, pydantic.BaseModel):
            section, low_path, high_path = path, f"{path}.min", f"{path}.max"
        elif self._low_arg == "device" and self._high_arg == "device":
            raise FormatError(
                f"{path!r} is one number, but both limits are 'device': name the section that "
                "holds min and max instead, e.g. 'analog.rydberg_global.detuning'"
            )
        else:
            section, low_path, high_path = path.rpartition(".")[0], path, path
        low, high = self._low_arg, self._high_arg
        if low == "device":
            low = _number(spec, _spec_field(spec, low_path), low_path)
        if high == "device":
            high = _number(spec, _spec_field(spec, high_path), high_path)
        step = _resolution(spec, section, path)
        if self._low_arg == "device":
            low = _grid_inside(cast(float, low), step, upper=False)
        if self._high_arg == "device":
            high = _grid_inside(cast(float, high), step, upper=True)
        value = float(self.forward().detach()) if self._resolved else self._init
        raw = self._raw_for(value, low, high)
        if raw is None:
            raise CapabilityError(
                f"the bounded value {value} is outside the limits ({low}, {high}) "
                f"that {spec.ref} sets at {path!r}"
            )
        self.low, self.high = low, high
        self._set_raw(raw)
        self._resolved = True

    def state(self) -> _State:
        """Everything resolve() changes, for to_target to put back on failure."""
        return (self.low, self.high, self._resolved, self.raw.detach().clone())

    def restore(self, state: _State) -> None:
        self.low, self.high, self._resolved, raw = state
        with torch.no_grad():
            self.raw.copy_(raw)

    def get_extra_state(self) -> Any:
        """The resolved limits travel in state_dict, so a checkpoint loaded before
        to_target keeps its trained value (resolve then keeps it, as on retargeting). So does
        the mode, which says what `raw` means."""
        return {"low": self.low, "high": self.high, "resolved": self._resolved, "mode": self.mode}

    def set_extra_state(self, state: Any) -> None:
        mode = state.get("mode", "sigmoid")  # checkpoints from before clamp mode
        if mode != self.mode:
            raise FormatError(
                f"this checkpoint holds a {mode}-mode bounded value, and this one is "
                f"{self.mode}-mode, so its raw parameter means something else; fix: build it "
                f"with mode={mode!r}"
            )
        self.low, self.high, self._resolved = state["low"], state["high"], state["resolved"]

    def extra_repr(self) -> str:
        low = "'device'" if self._low_arg == "device" and not self._resolved else self.low
        high = "'device'" if self._high_arg == "device" and not self._resolved else self.high
        field = "" if self.field is None else f", field={self.field!r}"
        mode = "" if self.mode == "sigmoid" else f", mode={self.mode!r}"
        return f"low={low}, high={high}{field}{mode}"

    def project_(self) -> None:
        """Clamp mode: put the value back inside its known limits, in place. A no-op in
        sigmoid mode, where every raw is inside."""
        if self.mode == "clamp" and (self.low is not None or self.high is not None):
            with torch.no_grad():
                self.raw.clamp_(min=self.low, max=self.high)

    def _clamped(self) -> torch.Tensor:
        raw = self.raw
        inside = torch.ones_like(raw, dtype=torch.bool)
        if self.low is not None:
            inside &= raw.detach() >= self.low
        if self.high is not None:
            inside &= raw.detach() <= self.high
        if not bool(inside.all()):
            value = raw.detach()[~inside].flatten()[0]
            raise FormatError(
                f"this clamp-mode bounded value is {float(value)}, outside its limits "
                f"({self.low}, {self.high}): an optimiser step moved it there; fix: "
                "cq.project_(program) after each step, or cq.project_(program, after=optimizer)"
            )
        return raw.clone()

    def _raw_for(self, value: float, low: float | None, high: float | None) -> float | None:
        """The raw parameter that maps to `value`, or None when the value is outside (on a
        limit counts as inside in clamp mode only)."""
        if self.mode == "clamp":
            above = low is None or value >= low
            below = high is None or value <= high
            return value if above and below else None
        return _raw_for(value, low, high)

    def _set_raw(self, raw: float) -> None:
        with torch.no_grad():
            self.raw.fill_(raw)


def bounded(
    init: float,
    *,
    low: float | Literal["device"] | None = None,
    high: float | Literal["device"] | None = None,
    field: str | None = None,
    mode: Mode = "sigmoid",
) -> Bounded:
    """A Bounded value: `self.omega = cq.bounded(1.5 * MHz, low=0.0, high="device",
    field="analog.rydberg_global.amplitude.max")`, then `self.omega()` in drive().
    `mode="clamp"` stores the value itself, for an optimum on a limit (see `Bounded`)."""
    return Bounded(init, low=low, high=high, field=field, mode=mode)


@overload
def project_(module: torch.nn.Module, *, after: None = None) -> None: ...
@overload
def project_(module: torch.nn.Module, *, after: torch.optim.Optimizer) -> RemovableHandle: ...
def project_(
    module: torch.nn.Module, *, after: torch.optim.Optimizer | None = None
) -> RemovableHandle | None:
    """Put every clamp-mode `bounded` value in `module` back inside its limits, in place and
    under no_grad: the projection of projected gradient descent. Call it after each step of
    an optimiser that isn't torch's (autograd's, PennyLane's).

    With `after=optimizer`, it also projects after every `optimizer.step()` from now on, by a
    step post-hook (`Optimizer.register_step_post_hook`), and returns the hook's handle:
    `handle.remove()` stops it.

        optimizer = torch.optim.Adam(program.parameters(), lr=0.05)
        cq.project_(program, after=optimizer)

    Sigmoid-mode values are left alone: they can't leave their limits."""
    if not isinstance(module, torch.nn.Module):
        raise TypeError(f"project_ needs a torch module (a program), not {type(module).__name__}")
    if after is not None and not isinstance(after, torch.optim.Optimizer):
        raise TypeError(f"after= is a torch optimiser, not {type(after).__name__}")
    _project(module)
    if after is None:
        return None

    def hook(optimizer: torch.optim.Optimizer, args: Any, kwargs: Any) -> None:
        _project(module)

    return after.register_step_post_hook(hook)


def _project(module: torch.nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, Bounded):
            child.project_()


def _skeleton(schedule: Schedule, strict: bool) -> Hashable:
    """What the static rules depend on: the register, each channel's kind and times, the
    local weights, and strict. Values are left out."""
    channels = tuple((name, c.kind, c.times) for name, c in schedule.channels.items())
    return (schedule.register, channels, schedule.local_weights, strict)


def _signature(fn: Callable[..., Any]) -> list[inspect.Parameter] | None:
    try:
        return list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return None


def _free_values(
    schedule: Schedule, checked: Schedule, violation: Violation
) -> tuple[Channel, tuple[int, ...]] | None:
    """The free values (tensors) a value rule depends on, with their channel in `schedule`,
    or None when there are none. A violation that already names its parameters is left
    alone."""
    index = violation.index
    if violation.parameters or violation.channel is None or index is None:
        return None
    name = cast(ChannelName, violation.channel)
    channel = schedule.channels.get(name)
    if channel is None or not 0 <= index < len(channel.free):
        return None
    free = tuple(k for k in _endpoints(checked.channels[name], violation) if channel.free[k])
    return (channel, free) if free else None


def _endpoints(channel: Channel, violation: Violation) -> tuple[int, ...]:
    """The value indices a violation reads. A window over a PWL segment (t_start < t_end, as
    R10 reports) reads the breakpoints at both ends; anything else reads `index`."""
    index = cast(int, violation.index)
    t0, t1 = violation.t_start, violation.t_end
    if channel.kind != "pwl" or t0 is None or t1 is None or not t0 < t1:
        return (index,)
    ends = tuple(k for k, t in enumerate(channel.times) if t in (t0, t1))
    return ends or (index,)


def _atoms(register: Register, spec: DeviceSpec) -> ScheduleData:
    """A register alone, as check_register reads it."""
    return ScheduleData(
        positions=register.positions,
        labels=register.labels,
        channels={},
        local_weights=None,
        device=spec.device.id,
        batch_size=1,
    )


def _sources(
    channel: Channel, index: int, batch_index: int | None, candidates: _Candidates
) -> tuple[str, ...]:
    column = channel.values[:, index]
    in_range = batch_index is not None and 0 <= batch_index < len(column)
    value = column[cast(int, batch_index)] if in_range else column.sum()
    if not value.requires_grad:
        return (UNKNOWN_WITHOUT_AUTOGRAD,)
    if not candidates:
        return (UNKNOWN_SOURCE,)
    grads = torch.autograd.grad(
        value, [t for _, t in candidates], retain_graph=True, allow_unused=True
    )
    names = tuple(
        name
        for (name, _), grad in zip(candidates, grads, strict=True)
        if grad is not None and bool((grad != 0).any())
    )
    return names or (UNKNOWN_SOURCE,)


def _as_parameter(name: str, value: float | torch.Tensor) -> torch.nn.Parameter:
    if isinstance(value, torch.nn.Parameter):
        return value
    if isinstance(value, torch.Tensor):
        if not value.is_floating_point():
            raise FormatError(f"parameter {name!r} must be a floating-point tensor")
        return torch.nn.Parameter(value.detach().clone())
    return torch.nn.Parameter(
        torch.tensor(finite(value, f"parameter {name!r}"), dtype=torch.float64)
    )


def _numeric(limit: float | Literal["device"] | None) -> float | None:
    return limit if isinstance(limit, float) else None


def _limit_arg(limit: object, name: str) -> float | Literal["device"] | None:
    if limit is None or limit == "device":
        return limit
    return finite(limit, name)


def _spec_field(spec: DeviceSpec, path: str) -> object:
    node: object = spec
    walked: list[str] = []
    for part in path.split("."):
        if not isinstance(node, pydantic.BaseModel) or part not in type(node).model_fields:
            raise FormatError(f"a device spec has no field {path!r}")
        node = getattr(node, part)
        walked.append(part)
        if node is None:
            raise CapabilityError(f"{spec.ref} has no {'.'.join(walked)}, so no {path!r}")
    return node


def _number(spec: DeviceSpec, value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FormatError(f"{spec.ref}'s {path!r} is not a number")
    return float(value)


def _resolution(spec: DeviceSpec, section: str, path: str) -> float:
    where = f"{section}.resolution"
    try:
        step = _spec_field(spec, where)
    except FormatError:
        raise FormatError(
            f"{path!r} has no resolution beside it in a device spec, so a bounded value has no "
            "grid to stay on; bound a drive value (amplitude, detuning, phase, local detuning)"
        ) from None
    return _number(spec, step, where)


def _grid_inside(limit: float, step: float, *, upper: bool) -> float:
    """The grid value nearest `limit` on its allowed side. On a 1/n grid it is computed as
    k / n, exactly as discretize rounds, so the float itself never crosses the limit."""
    inverse = 1.0 / step
    whole = round(inverse)
    exact = whole >= 1 and abs(inverse - whole) <= 1e-9 * inverse

    def at(k: int) -> float:
        return k / whole if exact else k * step

    ticks = limit * whole if exact else limit / step
    k = math.floor(ticks + 1e-9) if upper else math.ceil(ticks - 1e-9)
    if upper and at(k) > limit:
        k -= 1
    if not upper and at(k) < limit:
        k += 1
    return at(k)


def _raw_for(value: float, low: float | None, high: float | None) -> float | None:
    """The raw parameter that maps to `value`, or None when the value is outside."""
    if low is not None and high is not None:
        p = (value - low) / (high - low) if low < high else -1.0
        return math.log(p) - math.log1p(-p) if 0.0 < p < 1.0 else None
    if low is not None:
        return _inverse_softplus(value - low) if value > low else None
    gap = cast(float, high) - value
    return _inverse_softplus(gap) if gap > 0 else None


def _inverse_softplus(y: float) -> float:
    # log(exp(y) - 1), written so it neither overflows for large y nor loses small ones.
    return y + math.log(-math.expm1(-y))
