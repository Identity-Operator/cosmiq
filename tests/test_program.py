"""AnalogProgram, program() and Bounded, on the real device pipeline.

Every targeted test runs the real cosmiq.devices: cosmiq-ref-1, or a test-only spec that
the real check enforces. `Calls` only records what the program calls; it changes nothing.
One test fakes the check, for violation shapes the real check never produces.
"""

import importlib
import inspect
import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from torch.autograd.gradcheck import gradcheck

import cosmiq as cq
from cosmiq import CapabilityError, ConstraintError, FormatError, Violation, devices
from cosmiq._program import UNKNOWN_SOURCE, UNKNOWN_WITHOUT_AUTOGRAD
from cosmiq.devices import DeviceSpec, DiscretizationReport, _check, _discretize
from cosmiq.devices._check import grid_inside
from cosmiq.units import MHz

F64 = torch.float64
REF = "cosmiq-ref-1"
T = [0.0, 0.248, 2.752, 3.0]
PAIR = cq.Register.chain(2, spacing=6.0)
OMEGA_MAX = 2 * math.pi * 2.4  # cosmiq-ref-1's (D44)
OMEGA_GRID_MAX = 15.079  # the largest multiple of the 1e-3 resolution inside OMEGA_MAX
DELTA_GRID = 113.097335  # 2π·18 MHz, inside, on the 1e-6 grid
AMPLITUDE_MAX = "analog.rydberg_global.amplitude.max"


def make_spec(
    device_id: str = "test-dev",
    *,
    amplitude_max: float = OMEGA_MAX,
    requires_layout: bool = False,
    local: bool = False,
    min_spacing: float = 4.8,
) -> DeviceSpec:
    """cosmiq-ref-1's limits, with the changes a test needs."""
    rydberg_local = {
        "min": -2 * math.pi * 18,
        "resolution": 1e-6,
        "slew_max": 1000.0,
        "weight_resolution": 0.01,
        "max_sites": 120,
        "min_spacing": 4.8,
    }
    return DeviceSpec.model_validate(
        {
            "device": {
                "id": device_id,
                "kind": "virtual",
                "capabilities_version": "1.0.0",
                "description": "test only",
            },
            "species": {"atom": "Rb87", "rydberg_state": "70S", "c6": 5420158.53, "c6_source": "t"},
            "geometry": {
                "max_atoms": 120,
                "half_width": 37.5,
                "half_height": 37.5,
                "min_spacing": min_spacing,
                "position_resolution": 0.05,
                "requires_layout": requires_layout,
            },
            "timing": {"clock_period": 0.004, "min_segment": 0.052, "max_duration": 5.0},
            "analog": {
                "rydberg_global": {
                    "amplitude": {"max": amplitude_max, "resolution": 1e-3, "slew_max": 200.0},
                    "detuning": {
                        "min": -2 * math.pi * 18,
                        "max": 2 * math.pi * 18,
                        "resolution": 1e-6,
                        "slew_max": 2000.0,
                    },
                    "phase": {"min": -50.0, "max": 50.0, "resolution": 1e-6},
                },
                "rydberg_local": rydberg_local if local else None,
            },
            "calibration": {"id": "test", "valid_from": "2026-10-25T00:00:00Z"},
        }
    )


class Calls:
    """Records the device functions the program calls, and passes every call on."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.made: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        for module, name in (
            (devices, "check"),
            (_check, "check_values"),
            (devices, "check_register"),
            (_discretize, "round_register"),
        ):
            monkeypatch.setattr(module, name, self._recording(name, getattr(module, name)))

    def _recording(self, name: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            self.made.append((name, args, kwargs))
            return real(*args, **kwargs)

        return call

    @property
    def checks(self) -> list[str]:
        return [name for name, _, _ in self.made if name in ("check", "check_values")]

    def named(self, name: str) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
        return [(args, kwargs) for made, args, kwargs in self.made if made == name]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    return Calls(monkeypatch)


class Sweep(cq.AnalogProgram):
    """The quickstart's program on two atoms; drive() takes no inputs."""

    def __init__(self, omega: float = 1.5 * MHz, register: cq.Register = PAIR) -> None:
        super().__init__(register=register)
        self.omega = torch.nn.Parameter(torch.tensor(omega, dtype=F64))
        self.delta = torch.nn.Parameter(torch.tensor([-3.0, 3.0], dtype=F64) * MHz)
        self.ramp = 0.248

    def drive(self) -> cq.GlobalDrive:
        t = [0.0, self.ramp, 3.0 - self.ramp, 3.0]
        return cq.GlobalDrive(
            amplitude=cq.pwl(t, [0.0, self.omega, self.omega, 0.0]),
            detuning=cq.pwl(t, [self.delta[0], self.delta[0], self.delta[1], self.delta[1]]),
        )


class Encoded(cq.AnalogProgram):
    """drive(x): the amplitude encodes a batch of data x."""

    def __init__(self) -> None:
        super().__init__(PAIR)
        self.omega = torch.nn.Parameter(torch.tensor(1.0 * MHz, dtype=F64))
        self.offset = torch.nn.Parameter(torch.tensor(0.5, dtype=F64))

    def drive(self, x: torch.Tensor) -> cq.Drive:
        amplitude = cq.pwl(T, [0.0, self.omega * x, self.omega + self.offset, 0.0])
        return cq.Drive(cq.GlobalDrive(amplitude, cq.constant(3.0, -5.0)))


class Local(cq.AnalogProgram):
    """A local detuning with trainable depth δ and fixed weights."""

    def __init__(self, depth: float = -1.0) -> None:
        super().__init__(PAIR)
        self.depth = torch.nn.Parameter(torch.tensor(depth, dtype=F64))
        self.weights = [1.0, 0.0]

    def drive(self) -> cq.Drive:
        driven = cq.GlobalDrive(cq.pwl(T, [0.0, 1.0, 1.0, 0.0]), cq.constant(3.0, 0.0))
        return cq.Drive(driven, cq.LocalDetuning(self.weights, cq.constant(3.0, self.depth)))


def functional_call(
    module: torch.nn.Module, parameters: dict[str, torch.Tensor], args: tuple[Any, ...]
) -> Any:
    # torch.func's own stubs differ between torch 2.2 and the latest; keep mypy out of it.
    return importlib.import_module("torch.func").functional_call(module, parameters, args)


def rules_of(error: pytest.ExceptionInfo[ConstraintError]) -> list[tuple[str, int | None]]:
    return [(v.rule, v.index) for v in error.value.violations]


# The program as a module


def test_a_program_holds_its_register_and_starts_untargeted() -> None:
    program = Sweep()
    assert program.register is PAIR
    assert program.target is None
    assert program.report is None
    assert dict(program.named_parameters()).keys() == {"omega", "delta"}
    assert repr(program) == "Sweep(atoms=2, target=None, strict=False)"


def test_a_program_needs_a_register() -> None:
    with pytest.raises(FormatError, match=r"needs a cq\.Register, got list"):
        cq.AnalogProgram([(0.0, 0.0)])  # type: ignore[arg-type]


def test_drive_is_for_subclasses() -> None:
    with pytest.raises(NotImplementedError, match="subclasses implement drive"):
        cq.AnalogProgram(PAIR)()


def test_forward_untargeted_runs_the_structural_checks_only(calls: Calls) -> None:
    schedule = Sweep(omega=100.0)()
    assert isinstance(schedule, cq.Schedule)
    assert schedule.device is None
    assert float(schedule.channels["amplitude"].values[0, 1].detach()) == 100.0
    assert calls.made == []


def test_drive_may_return_a_drive_and_must_return_one_of_the_two() -> None:
    assert Encoded()(torch.tensor([1.0, 2.0], dtype=F64)).batch_size == 2

    class Wrong(cq.AnalogProgram):
        def drive(self) -> Any:
            return cq.constant(1.0, 0.0)

    with pytest.raises(
        FormatError, match=r"must return a cq\.Drive or a cq\.GlobalDrive, got Wave"
    ):
        Wrong(PAIR)()


def test_gradients_flow_to_parameters_and_inputs() -> None:
    program = Encoded()
    x = torch.tensor([1.0, 2.0, 3.0], dtype=F64, requires_grad=True)
    torch.autograd.backward(program(x).channels["amplitude"].values.sum())
    assert program.omega.grad is not None
    assert float(program.omega.grad) == pytest.approx(1.0 + 2.0 + 3.0 + 3.0)
    assert program.offset.grad is not None
    assert float(program.offset.grad) == 3.0
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.full((3,), 1.0 * MHz, dtype=F64))


def test_gradcheck_through_functional_call() -> None:
    program = Encoded()

    def amplitude(omega: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        schedule: cq.Schedule = functional_call(program, {"omega": omega}, (x,))
        return schedule.sample(0.004).amplitude

    omega = torch.tensor(3.0, dtype=F64, requires_grad=True)
    x = torch.tensor([0.5, -1.0], dtype=F64, requires_grad=True)
    assert gradcheck(amplitude, (omega, x))


def test_it_composes_in_sequential_and_calls_forward_hooks() -> None:
    double = torch.nn.Linear(1, 1, bias=False, dtype=F64)
    model = torch.nn.Sequential(double, torch.nn.Flatten(0), Encoded())
    seen: list[cq.Schedule] = []
    model[2].register_forward_hook(lambda module, args, out: seen.append(out))
    schedule = model(torch.ones(4, 1, dtype=F64))
    assert schedule.batch_size == 4
    assert seen == [schedule]
    torch.autograd.backward(schedule.channels["amplitude"].values.sum())
    assert double.weight.grad is not None


# to_target


def test_to_target_binds_the_device_and_checks_the_rounded_register(calls: Calls) -> None:
    register = cq.Register.from_coordinates([[0.0, 0.0], [6.01, 0.0]])
    program = Sweep(register=register)
    assert program.to_target(REF) is program
    assert program.target == devices.get(REF)
    assert repr(program) == "Sweep(atoms=2, target='cosmiq-ref-1@2.0.0', strict=False)"
    ((atoms, _spec), options) = calls.named("check_register")[0]
    np.testing.assert_array_equal(atoms.positions, [[0.0, 0.0], [6.0, 0.0]])
    np.testing.assert_array_equal(options["rounded_from"].positions, register.positions)
    assert options["strict"] is False
    assert atoms.labels == register.labels
    assert atoms.device == REF


@pytest.mark.parametrize(
    "register",
    [
        cq.Register.triangular(2, 2, spacing=6.0),
        cq.Register.triangular(3, 4, spacing=5.5),
        cq.Register.from_coordinates([[0.0, 0.0], [6.01, 0.0]]),
        cq.Register.from_coordinates([[-30.0, 0.0], [37.52, 0.0]]),
    ],
)
def test_off_grid_registers_target_once_rounded(register: cq.Register) -> None:
    schedule = Sweep(register=register).to_target(REF)()
    ticks = schedule.register.positions / 0.05
    np.testing.assert_allclose(ticks, np.round(ticks), atol=1e-9)
    np.testing.assert_allclose(schedule.register.positions, register.positions, atol=0.025)


TRIANGULAR = [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (5, 5), (6, 6), (7, 7)]


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("shape", TRIANGULAR, ids=str)
def test_triangular_lattices_at_exactly_5_um_target(shape: tuple[int, int], center: bool) -> None:
    # N-13 (C21): the √3/2 row pitch is off the 0.05 µm grid, so rounding brings some pairs
    # to 4.974 µm. Under the old 5 µm minimum 12 of these 16 failed R3; D44's 4.8 µm passes
    # them all.
    rows, columns = shape
    register = cq.Register.triangular(rows, columns, spacing=5.0, center=center)
    schedule = Sweep(register=register).to_target(REF)()
    distances = schedule.register.distances()
    assert float(np.min(distances[~np.eye(len(register), dtype=bool)])) >= 4.8


def test_rounding_brings_most_5_um_triangular_lattices_below_5_um() -> None:
    # So the test above reaches the case N-13 found: 12 of the 16 lattices come out closer
    # than 5 µm (4.974 µm), the other 4 at 5 µm.
    spec = devices.get(REF)
    closest = []
    for (rows, columns), center in itertools.product(TRIANGULAR, (True, False)):
        register = cq.Register.triangular(rows, columns, spacing=5.0, center=center)
        rounded, _ = _discretize.round_register(register, spec)
        distances = rounded.distances()
        closest.append(float(np.min(distances[~np.eye(len(register), dtype=bool)])))
    assert sum(d < 5.0 for d in closest) == 12
    assert min(closest) == pytest.approx(4.974, abs=1e-3)


@pytest.mark.parametrize(
    ("positions", "rule"),
    [
        ([[0.0, 0.0], [3.0, 0.0]], "R3"),
        ([[0.0, 0.0], [37.53, 0.0]], "R2"),
        ([[0.0, 0.0], [0.0, -40.0]], "R2"),
    ],
)
def test_register_violations_raise_at_once(
    calls: Calls, positions: list[list[float]], rule: str
) -> None:
    program = Sweep(register=cq.Register.from_coordinates(positions))
    with pytest.raises(ConstraintError) as raised:
        program.to_target(REF)
    assert {v.rule for v in raised.value.violations} == {rule}
    assert program.target is None
    assert calls.checks == []


def test_register_rounding_that_breaks_a_rule_is_marked() -> None:
    # 4.8021 µm apart; rounded onto the 0.05 µm grid ((0.05, 0.05) and (3.4, 3.4)) they are
    # 4.738 µm apart.
    register = cq.Register.from_coordinates([[0.026, 0.026], [3.4216, 3.4216]])
    assert register.distances()[0, 1] >= 4.8
    with pytest.raises(ConstraintError) as raised:
        Sweep(register=register).to_target(REF)
    (violation,) = raised.value.violations
    assert violation.rule == "R3"
    assert violation.caused_by_rounding


def test_atoms_that_rounding_brings_together_raise_r3() -> None:
    register = cq.Register.from_coordinates([[0.0, 0.0], [0.02, 0.0]])
    with pytest.raises(ConstraintError) as raised:
        Sweep(register=register).to_target(make_spec(min_spacing=0.01))
    assert {v.rule for v in raised.value.violations} == {"R3"}


def test_to_target_takes_a_spec_and_nothing_else() -> None:
    spec = make_spec("other")
    assert Sweep().to_target(spec).target is spec
    with pytest.raises(FormatError, match="needs a device id or a DeviceSpec, got int"):
        Sweep().to_target(3)  # type: ignore[arg-type]
    with pytest.raises(
        FormatError, match="no bundled device 'no-such-device'; available: cosmiq-ref-1, "
    ):
        Sweep().to_target("no-such-device")


def test_a_device_with_trap_layouts_is_refused(calls: Calls) -> None:
    with pytest.raises(CapabilityError, match=r"\[R5\] test-dev@1.0.0 needs .* trap layout"):
        Sweep().to_target(make_spec(requires_layout=True))
    assert calls.made == []


def test_targeted_forward_returns_the_discretised_checked_schedule(calls: Calls) -> None:
    program = Sweep().to_target(REF)
    schedule = program()
    assert schedule.device == REF
    assert float(schedule.channels["amplitude"].values[0, 1].detach()) == 9.425  # on the 1e-3 grid
    (data, _), options = calls.named("check_values")[0]
    assert data.channels["amplitude"].values[0, 1] == 9.425
    assert options["rounded_from"].channels["amplitude"].values[0, 1] == 1.5 * MHz
    torch.autograd.backward(schedule.channels["amplitude"].values.sum())  # straight through
    assert program.omega.grad is not None
    assert float(program.omega.grad) == 2.0


def test_the_report_lists_the_last_targeted_evaluations_roundings() -> None:
    program = Sweep()
    program()
    assert program.report is None
    program.to_target(REF)
    trial = program.report
    assert isinstance(trial, DiscretizationReport)
    assert any(r.where == "amplitude.v[1]" and r.after == 9.425 for r in trial.roundings)
    program()
    assert program.report is not trial


def test_a_trial_forward_runs_when_drive_takes_no_inputs(calls: Calls) -> None:
    program = Sweep(omega=3.0 * MHz)
    with pytest.raises(ConstraintError) as raised:
        program.to_target(REF)
    assert rules_of(raised) == [("R6", 1), ("R6", 2)]
    assert all(v.parameters == ("omega",) for v in raised.value.violations)
    assert program.target is None
    assert calls.checks == ["check"]


def test_optional_inputs_still_get_a_trial_forward() -> None:
    class Optional(Sweep):
        def drive(self, x: torch.Tensor | None = None) -> cq.GlobalDrive:
            return super().drive()

    with pytest.raises(ConstraintError):
        Optional(omega=3.0 * MHz).to_target(REF)


def test_no_trial_forward_when_drive_needs_inputs(calls: Calls) -> None:
    program = Encoded().to_target(REF)
    assert calls.checks == []
    with pytest.raises(ConstraintError) as raised:
        program(torch.tensor([1.0, 3.0], dtype=F64))
    (bad,) = raised.value.violations
    assert (bad.rule, bad.index, bad.batch_index) == ("R6", 1, 1)
    assert bad.parameters == ("omega",)  # x carries no gradient, so it isn't named

    class Many(Encoded):
        def drive(self, *xs: torch.Tensor) -> cq.Drive:
            return super().drive(xs[0])

    many = Many().to_target(REF)
    with pytest.raises(ConstraintError) as raised:
        many(torch.tensor([3.0], dtype=F64, requires_grad=True))
    assert raised.value.violations[0].parameters == ("omega", "xs[0]")


def test_retargeting_replaces_the_target_or_keeps_it(calls: Calls) -> None:
    roomy = make_spec("roomy", amplitude_max=40.0)
    program = Sweep(omega=3.0 * MHz).to_target(roomy)
    assert program.target is roomy
    with pytest.raises(ConstraintError):
        program.to_target(REF)
    assert program.target is roomy
    assert program().device == "roomy"


def test_strict_mode_checks_the_strictest_envelope_too(calls: Calls) -> None:
    roomy = make_spec("roomy", amplitude_max=40.0)
    program = Sweep(omega=3.0 * MHz).to_target(roomy)  # 2π·3 MHz fits roomy
    with pytest.raises(ConstraintError) as raised:
        program.to_target(roomy, strict=True)  # but not cosmiq-ref-1's 2π·2.4 MHz
    assert rules_of(raised) == [("R6", 1), ("R6", 2)]
    assert {v.envelope for v in raised.value.violations} == {"strict"}
    assert all(v.parameters == ("omega",) for v in raised.value.violations)
    assert [kwargs["strict"] for _, kwargs in calls.named("check_register")] == [False, True]
    assert program.target is roomy
    strict = Sweep().to_target(REF, strict=True)
    assert repr(strict) == "Sweep(atoms=2, target='cosmiq-ref-1@2.0.0', strict=True)"
    assert strict().device == REF
    assert [kwargs["strict"] for _, kwargs in calls.named("check_values")][-1] is True


# The static rules, checked once per skeleton (real check)


def test_static_rules_are_checked_once_per_skeleton(calls: Calls) -> None:
    program = Sweep().to_target(REF)  # the trial run checks everything
    program()
    program()
    assert calls.checks == ["check", "check_values", "check_values"]


def test_new_times_rerun_the_static_rules_and_catch_what_they_break(calls: Calls) -> None:
    program = Sweep().to_target(REF)
    program()
    program.ramp = 0.02  # a 20 ns segment, shorter than the 52 ns minimum
    with pytest.raises(ConstraintError) as raised:
        program()
    assert "R13" in {v.rule for v in raised.value.violations}
    program.ramp = 0.248  # the skeleton that passed is still the cached one
    program()
    assert calls.checks == ["check", "check_values", "check", "check_values"]


def test_time_rules_name_no_parameters() -> None:
    # N-15: breakpoint times are fixed numbers, so R13 and RT blame no parameter, though the
    # values at the segment's ends depend on one. R10, a value rule, still names it.
    program = Sweep().to_target(REF)
    program.ramp = 0.02
    with pytest.raises(ConstraintError) as raised:
        program()
    found = raised.value.violations
    assert {v.parameters for v in found if v.rule == "R13"} == {()}
    assert {v.parameters for v in found if v.rule == "R10"} == {("omega",)}
    # 0.502 and 0.506 µs both round to 0.504 (ties to even): RT, caused by the rounding.
    merging = cq.program(
        PAIR,
        lambda p: cq.GlobalDrive(
            cq.pwl([0.0, 0.1, 0.502, 0.506, 1.0], [0.0, p["a"], p["a"], p["b"], 0.0]),
            cq.constant(1.0, 0.0),
        ),
        {"a": 5.0, "b": 4.0},
    )
    with pytest.raises(ConstraintError) as raised:
        merging.to_target(REF)
    (merged,) = [v for v in raised.value.violations if v.rule == "RT"]
    assert merged.parameters == ()
    assert merged.caused_by_rounding
    assert "at least 0.056 µs apart before rounding" in str(merged.fix)


def test_new_weights_rerun_the_static_rules(calls: Calls) -> None:
    program = Local().to_target(REF)
    program()
    program.weights = [1.5, 0.0]
    with pytest.raises(ConstraintError) as raised:
        program()
    assert {v.rule for v in raised.value.violations} == {"R18"}
    assert calls.checks == ["check", "check_values", "check"]


def test_a_new_target_or_strict_reruns_the_static_rules(calls: Calls) -> None:
    program = Sweep().to_target(REF)
    program.to_target(REF, strict=True)
    program.to_target(make_spec(REF))  # equal limits, but another spec object
    program()
    assert calls.checks == ["check", "check", "check", "check_values"]


def test_a_value_that_turns_bad_between_forwards_is_caught(calls: Calls) -> None:
    program = Sweep().to_target(REF)
    program()
    with torch.no_grad():
        program.omega.fill_(3.0 * MHz)
    with pytest.raises(ConstraintError) as raised:
        program()
    assert rules_of(raised) == [("R6", 1), ("R6", 2)]
    assert all(v.parameters == ("omega",) for v in raised.value.violations)
    assert calls.checks == ["check", "check_values", "check_values"]


def test_a_failed_check_caches_nothing(calls: Calls) -> None:
    program = Encoded().to_target(REF)
    with pytest.raises(ConstraintError):
        program(torch.tensor([3.0], dtype=F64))
    program(torch.tensor([1.0], dtype=F64))
    program(torch.tensor([1.0, 2.0], dtype=F64))  # another batch, the same skeleton
    assert calls.checks == ["check", "check", "check_values"]


# Naming the parameters behind a bad value (plan E4, real check)


def ramp_to(value: float, *, rise: float = 0.248) -> cq.AnalogProgram:
    def drive(params: torch.nn.ParameterDict) -> cq.GlobalDrive:
        w = params["w"]
        t = [0.0, rise, 3.0 - rise, 3.0]
        return cq.GlobalDrive(cq.pwl(t, [0.0, w, w, 0.0]), cq.constant(3.0, 0.0))

    return cq.program(PAIR, drive, {"w": value})


def constant_drive(channel: str) -> Callable[[torch.nn.ParameterDict], cq.Drive]:
    def drive(params: torch.nn.ParameterDict) -> cq.Drive:
        p = params["p"]
        amplitude = cq.pwl(T, [0.0, 1.0, 1.0, 0.0])
        detuning = cq.constant(3.0, p) if channel == "detuning" else cq.constant(3.0, 0.0)
        phase = p if channel == "phase" else 0.0
        driven = cq.GlobalDrive(amplitude, detuning, phase)
        if channel == "local_detuning":
            return cq.Drive(driven, cq.LocalDetuning([1.0, 0.0], cq.constant(3.0, p)))
        return cq.Drive(driven)

    return drive


@pytest.mark.parametrize(
    ("program", "rules"),
    [
        (ramp_to(20.0), {"R6"}),
        (ramp_to(-1.0), {"R7"}),
        (ramp_to(15.0, rise=0.052), {"R10"}),
        (cq.program(PAIR, constant_drive("detuning"), {"p": 200.0}), {"R9"}),
        (cq.program(PAIR, constant_drive("phase"), {"p": 60.0}), {"R17"}),
        (cq.program(PAIR, constant_drive("local_detuning"), {"p": 1.0}), {"R18"}),
    ],
)
def test_every_value_rule_names_its_parameter(program: cq.AnalogProgram, rules: set[str]) -> None:
    with pytest.raises(ConstraintError) as raised:
        program.to_target(REF)
    assert {v.rule for v in raised.value.violations} == rules
    name = next(iter(dict(program.named_parameters())))
    assert all(v.parameters == (name,) for v in raised.value.violations)


def test_amplitude_must_start_at_zero_and_names_the_start() -> None:
    def drive(params: torch.nn.ParameterDict) -> cq.GlobalDrive:
        return cq.GlobalDrive(cq.pwl(T, [params["a"], 1.0, 1.0, 0.0]), cq.constant(3.0, 0.0))

    with pytest.raises(ConstraintError) as raised:
        cq.program(PAIR, drive, {"a": 0.5}).to_target(REF)
    assert [(v.rule, v.parameters) for v in raised.value.violations] == [("R8", ("params.a",))]


def test_a_slew_from_a_fixed_value_names_the_other_end() -> None:
    with pytest.raises(ConstraintError) as raised:
        ramp_to(15.0, rise=0.052).to_target(REF)  # 0 → w in 52 ns, and back
    assert [(v.rule, v.index, v.parameters) for v in raised.value.violations] == [
        ("R10", 0, ("params.w",)),
        ("R10", 2, ("params.w",)),
    ]


def test_a_slew_between_fixed_values_names_no_parameter() -> None:
    class Fixed(cq.AnalogProgram):
        def drive(self) -> cq.GlobalDrive:
            amplitude = cq.pwl([0.0, 0.052, 2.948, 3.0], [0.0, 15.0, 15.0, 0.0])
            return cq.GlobalDrive(amplitude, cq.constant(3.0, 0.0))

    with pytest.raises(ConstraintError) as raised:
        Fixed(PAIR).to_target(REF)
    assert {(v.rule, v.parameters) for v in raised.value.violations} == {("R10", ())}


def test_a_violation_names_only_the_parameters_its_value_depends_on() -> None:
    class Stacked(cq.AnalogProgram):
        def __init__(self) -> None:
            super().__init__(PAIR)
            self.low = torch.nn.Parameter(torch.tensor(1.0, dtype=F64))
            self.high = torch.nn.Parameter(torch.tensor(30.0, dtype=F64))

        def drive(self) -> cq.GlobalDrive:
            a, b = torch.stack([self.low, self.high])  # one StackBackward for both
            return cq.GlobalDrive(cq.pwl(T, [0.0, a, b, 0.0]), cq.constant(3.0, 0.0))

    with pytest.raises(ConstraintError) as raised:
        Stacked().to_target(REF)
    assert [(v.rule, v.index, v.parameters) for v in raised.value.violations] == [
        ("R6", 2, ("high",))
    ]


def test_a_segment_names_its_known_sources_over_an_unknown_one() -> None:
    captured = torch.tensor(0.0, dtype=F64, requires_grad=True)

    def drive(params: torch.nn.ParameterDict) -> cq.GlobalDrive:
        amplitude = cq.pwl([0.0, 0.052, 0.104, 3.0], [0.0, captured, params["w"], 0.0])
        return cq.GlobalDrive(amplitude, cq.constant(3.0, 0.0))

    with pytest.raises(ConstraintError) as raised:
        cq.program(PAIR, drive, {"w": 15.0}).to_target(REF)  # captured → w in 52 ns
    assert [(v.rule, v.index, v.parameters) for v in raised.value.violations] == [
        ("R10", 1, ("params.w",))
    ]


def test_without_autograd_the_parameters_are_unknown() -> None:
    program = Sweep().to_target(REF)
    with torch.no_grad():
        program.omega.fill_(3.0 * MHz)
    with torch.no_grad(), pytest.raises(ConstraintError) as raised:
        program()
    assert {v.parameters for v in raised.value.violations} == {(UNKNOWN_WITHOUT_AUTOGRAD,)}
    with torch.inference_mode(), pytest.raises(ConstraintError) as raised:
        program()
    assert raised.value.violations[0].parameters == (UNKNOWN_WITHOUT_AUTOGRAD,)


def test_frozen_parameters_are_unknown() -> None:
    program = Sweep(omega=3.0 * MHz)
    program.requires_grad_(False)
    with pytest.raises(ConstraintError) as raised:
        program.to_target(REF)
    assert raised.value.violations[0].parameters == (UNKNOWN_WITHOUT_AUTOGRAD,)


def test_under_functional_call_the_substituted_tensors_are_named() -> None:
    program = Sweep().to_target(REF)
    plain = {"omega": torch.tensor(3.0 * MHz, dtype=F64)}
    with pytest.raises(ConstraintError) as raised:
        functional_call(program, plain, ())
    assert raised.value.violations[0].parameters == (UNKNOWN_WITHOUT_AUTOGRAD,)
    tracked = {"omega": torch.tensor(3.0 * MHz, dtype=F64, requires_grad=True)}
    with pytest.raises(ConstraintError) as raised:
        functional_call(program, tracked, ())
    assert raised.value.violations[0].parameters == ("omega",)


def test_a_value_from_elsewhere_has_an_unknown_source() -> None:
    captured = torch.tensor(3.0 * MHz, dtype=F64, requires_grad=True)

    class Captured(cq.AnalogProgram):
        def drive(self) -> cq.GlobalDrive:
            amplitude = cq.pwl(T, [0.0, captured, captured, 0.0])
            return cq.GlobalDrive(amplitude, cq.constant(3.0, 0.0))

    with pytest.raises(ConstraintError) as raised:
        Captured(PAIR).to_target(REF)
    assert {v.parameters for v in raised.value.violations} == {(UNKNOWN_SOURCE,)}

    class Unrelated(Captured):
        def __init__(self) -> None:
            super().__init__(PAIR)
            self.unused = torch.nn.Parameter(torch.tensor(1.0, dtype=F64))

    with pytest.raises(ConstraintError) as raised:
        Unrelated().to_target(REF)
    assert {v.parameters for v in raised.value.violations} == {(UNKNOWN_SOURCE,)}


def test_one_gradient_per_distinct_value(monkeypatch: pytest.MonkeyPatch) -> None:
    grads: list[int] = []
    grad = torch.autograd.grad

    def counting(*args: Any, **kwargs: Any) -> Any:
        grads.append(1)
        return grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", counting)
    with pytest.raises(ConstraintError) as raised:
        ramp_to(20.0, rise=0.052).to_target(REF)  # R6 at 1 and 2, R10 on 0-1 and 2-3
    assert {v.rule for v in raised.value.violations} == {"R6", "R10"}
    assert all(v.parameters == ("params.w",) for v in raised.value.violations)
    assert len(grads) == 2  # the two free values


def test_violations_the_real_check_never_makes(monkeypatch: pytest.MonkeyPatch) -> None:
    # The only fake: shapes the real check doesn't produce, for the branches that guard them.
    def violation(**fields: Any) -> Violation:
        return Violation(rule="RX", message="test", **fields)

    made = [
        violation(),
        violation(channel="amplitude"),
        violation(channel="amplitude", index=0),
        violation(channel="amplitude", index=7),
        violation(channel="local_detuning", index=0),
        violation(channel="amplitude", index=1, parameters=("from a Jacobian",)),
    ]
    named = [
        violation(channel="amplitude", index=1),
        violation(channel="amplitude", index=1, batch_index=9),
        violation(channel="amplitude", index=1, batch_index=0, t_start=0.1, t_end=0.2),
    ]
    monkeypatch.setattr(devices, "check", lambda *args, **kwargs: [*made, *named])
    program = Encoded().to_target(REF)
    x = torch.tensor([0.1, 0.2], dtype=F64, requires_grad=True)
    with pytest.raises(ConstraintError) as raised:
        program(x)
    assert raised.value.violations[: len(made)] == made
    assert [v.parameters for v in raised.value.violations[len(made) :]] == [("omega", "x")] * 3


# program()


def test_program_registers_its_parameters_as_float64() -> None:
    kept = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
    copied = torch.tensor([1.0, 2.0], dtype=F64)
    seen: list[Any] = []

    def drive(params: torch.nn.ParameterDict, x: torch.Tensor) -> cq.GlobalDrive:
        seen.append(params)
        omega = params["omega"] * x
        return cq.GlobalDrive(cq.pwl(T, [0.0, omega, omega, 0.0]), cq.constant(3.0, 0.0))

    program = cq.program(PAIR, drive, {"omega": 2.0, "kept": kept, "copied": copied})
    names = dict(program.named_parameters())
    assert names.keys() == {"params.omega", "params.kept", "params.copied"}
    assert names["params.omega"].dtype == F64
    assert names["params.kept"] is kept
    assert names["params.copied"] is not copied
    torch.testing.assert_close(names["params.copied"].detach(), copied)
    schedule = program(torch.tensor([1.0, 3.0], dtype=F64))
    assert seen == [program.params]
    torch.testing.assert_close(
        schedule.channels["amplitude"].values[:, 1], torch.tensor([2.0, 6.0], dtype=F64)
    )
    assert dict(cq.program(PAIR, drive).named_parameters()) == {}


def test_program_checks_its_arguments() -> None:
    with pytest.raises(FormatError, match="drive_fn must be callable"):
        cq.program(PAIR, "drive")  # type: ignore[arg-type]
    with pytest.raises(FormatError, match="parameter 'n' must be a floating-point tensor"):
        cq.program(PAIR, Sweep.drive, {"n": torch.tensor(1)})
    with pytest.raises(FormatError, match="parameter 'n' must be a number"):
        cq.program(PAIR, Sweep.drive, {"n": "1"})  # type: ignore[dict-item]


def test_functional_programs_name_inputs_and_parameters(calls: Calls) -> None:
    def drive(params: torch.nn.ParameterDict, x: torch.Tensor) -> cq.GlobalDrive:
        omega = params["omega"] * x
        return cq.GlobalDrive(cq.pwl(T, [0.0, omega, omega, 0.0]), cq.constant(3.0, 0.0))

    program = cq.program(PAIR, drive, {"omega": 20.0}).to_target(REF)
    assert calls.checks == []  # drive_fn takes x, so no trial forward
    x = torch.tensor([1.0], dtype=F64, requires_grad=True)
    with pytest.raises(ConstraintError) as raised:
        program(x)
    assert {v.parameters for v in raised.value.violations} == {("params.omega", "x")}


def test_a_functional_program_without_inputs_gets_a_trial_forward() -> None:
    def drive(params: torch.nn.ParameterDict) -> cq.GlobalDrive:
        omega = params["omega"]
        return cq.GlobalDrive(cq.pwl(T, [0.0, omega, omega, 0.0]), cq.constant(3.0, 0.0))

    with pytest.raises(ConstraintError):
        cq.program(PAIR, drive, {"omega": 20.0}).to_target(REF)

    def star(*args: Any) -> cq.GlobalDrive:
        return drive(args[0])

    program = cq.program(PAIR, star, {"omega": 20.0}).to_target(REF)  # *args: inputs
    with pytest.raises(ConstraintError) as raised:
        program(torch.tensor(1.0, requires_grad=True))
    assert raised.value.violations[0].parameters == ("params.omega",)


def test_when_python_cannot_read_drive_fn_inputs_are_numbered(calls: Calls) -> None:
    class Opaque:
        __signature__ = 1

        def __call__(self, params: torch.nn.ParameterDict, x: torch.Tensor) -> cq.GlobalDrive:
            omega = params["omega"] * x
            return cq.GlobalDrive(cq.pwl(T, [0.0, omega, omega, 0.0]), cq.constant(3.0, 0.0))

    with pytest.raises((TypeError, ValueError)):
        inspect.signature(Opaque())
    program = cq.program(PAIR, Opaque(), {"omega": 20.0}).to_target(REF)
    assert calls.checks == []  # unknown signature: no trial forward
    with pytest.raises(ConstraintError) as raised:
        program(torch.tensor(1.0, dtype=F64, requires_grad=True))
    assert raised.value.violations[0].parameters == ("params.omega", "inputs[0]")


# Bounded


@pytest.mark.parametrize(
    ("low", "high", "init"),
    [
        (0.0, 10.0, 2.5),
        (-1.0, None, 4.0),
        (None, 3.0, -7.0),
        (0.0, None, 1e-12),
        (None, 0.0, -800.0),
    ],
)
def test_bounded_starts_at_init_and_stays_inside(
    low: float | None, high: float | None, init: float
) -> None:
    value = cq.bounded(init, low=low, high=high)
    assert value.raw.dtype == F64
    assert float(value().detach()) == pytest.approx(init, rel=1e-12, abs=1e-15)
    with torch.no_grad():
        value.raw.fill_(1e3)
    big = float(value().detach())
    with torch.no_grad():
        value.raw.fill_(-1e3)
    small = float(value().detach())
    assert low is None or small >= low
    assert high is None or big <= high


def test_gradcheck_bounded() -> None:
    for value in (
        cq.bounded(1.0, low=0.0, high=5.0),
        cq.bounded(1.0, low=0.0),
        cq.bounded(1.0, high=2.0),
    ):
        raw = torch.tensor(0.3, dtype=F64, requires_grad=True)
        assert gradcheck(lambda r, v=value: functional_call(v, {"raw": r}, ()), (raw,))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "needs low=, high= or both"),
        ({"low": 2.0, "high": 1.0}, r"low \(2.0\) must be below high \(1.0\)"),
        ({"low": 1.0, "high": 1.0}, "must be below high"),
        (
            {"low": 0.0, "high": 1.0, "init": 1.0},
            r"init = 1.0 must lie strictly inside .*\(0.0, 1.0\)",
        ),
        ({"low": 2.0}, "strictly inside"),
        ({"high": 0.0}, "strictly inside"),
        ({"high": "max"}, "high must be a number, got str"),
        ({"low": math.inf}, r"\[RF\] low is inf"),
        ({"init": math.nan, "low": 0.0}, r"\[RF\] init is nan"),
        ({"high": "device"}, "a 'device' limit needs field="),
        ({"high": "device", "field": ""}, "a 'device' limit needs field="),
        ({"high": 2.0, "field": AMPLITUDE_MAX}, "field= is only used with a 'device' limit"),
    ],
)
def test_bounded_checks_its_arguments(kwargs: dict[str, Any], message: str) -> None:
    init = kwargs.pop("init", 0.5)
    with pytest.raises(FormatError, match=message):
        cq.Bounded(init, **kwargs)


def test_a_device_limit_is_read_when_resolved() -> None:
    value = cq.bounded(1.5 * MHz, low=0.0, high="device", field=AMPLITUDE_MAX)
    assert repr(value) == f"Bounded(low=0.0, high='device', field='{AMPLITUDE_MAX}')"
    with pytest.raises(FormatError, match=r"call program\.to_target"):
        value()
    value.resolve(make_spec())
    assert value.high == OMEGA_GRID_MAX
    assert float(value().detach()) == pytest.approx(1.5 * MHz, rel=1e-12)
    assert repr(value) == f"Bounded(low=0.0, high={OMEGA_GRID_MAX}, field='{AMPLITUDE_MAX}')"


@pytest.mark.parametrize(
    ("limit", "step", "upper", "inside"),
    [
        (OMEGA_MAX, 1e-3, True, OMEGA_GRID_MAX),
        (-OMEGA_MAX, 1e-3, False, -OMEGA_GRID_MAX),
        (0.007, 1e-3, True, 0.007),
        (-0.007, 1e-3, False, -0.007),
        (math.nextafter(0.007, 0.0), 1e-3, True, 0.006),
        (math.nextafter(-0.007, 0.0), 1e-3, False, -0.006),
        (1.0, 0.3, True, 0.9),  # the decimal grid value, not 3 * 0.3 = 0.8999999999999999
        (-1.0, 0.3, False, -0.9),
    ],
)
def test_device_limits_move_onto_the_grid_inside_them(
    limit: float, step: float, upper: bool, inside: float
) -> None:
    value = grid_inside(limit, step, upper=upper)
    assert value == inside
    assert value <= limit if upper else value >= limit


def test_rounding_a_bounded_value_never_crosses_a_device_limit() -> None:
    class Saturated(cq.AnalogProgram):
        def __init__(self) -> None:
            super().__init__(PAIR)
            self.omega = cq.bounded(1.0, low=0.0, high="device", field=AMPLITUDE_MAX)

        def drive(self) -> cq.GlobalDrive:
            omega = self.omega()
            amplitude = cq.pwl([0.0, 0.248, 2.752, 3.0], [0.0, omega, omega, 0.0])
            return cq.GlobalDrive(amplitude, cq.constant(3.0, 0.0))

    program = Saturated().to_target(REF)
    for raw in (5.0, 9.0, 12.0, 40.0):
        with torch.no_grad():
            program.omega.raw.fill_(raw)
        amplitude = program().channels["amplitude"].values
        assert float(amplitude.max().detach()) <= OMEGA_MAX


def test_to_target_resolves_bounded_values_and_undoes_it_on_failure() -> None:
    class Limited(Sweep):
        def __init__(self, omega: float) -> None:
            super().__init__(omega)
            self.limit = cq.bounded(1.0, low=0.0, high="device", field=AMPLITUDE_MAX)

        def drive(self) -> cq.GlobalDrive:
            limit = self.limit()
            return cq.GlobalDrive(cq.pwl(T, [0.0, limit, self.omega, 0.0]), cq.constant(3.0, 0.0))

    failing = Limited(omega=3.0 * MHz)
    with pytest.raises(ConstraintError) as raised:
        failing.to_target(REF)
    assert raised.value.violations[0].parameters == ("omega",)
    assert failing.limit.high is None
    with pytest.raises(FormatError, match="to_target"):
        failing.limit()
    passing = Limited(omega=1.0).to_target(REF)
    assert passing.limit.high == OMEGA_GRID_MAX
    assert float(passing().channels["amplitude"].values[0, 1].detach()) == 1.0


def test_a_section_gives_both_limits() -> None:
    value = cq.bounded(0.0, low="device", high="device", field="analog.rydberg_global.detuning")
    value.resolve(make_spec())
    assert (value.low, value.high) == (-DELTA_GRID, DELTA_GRID)
    assert float(value().detach()) == pytest.approx(0.0, abs=1e-12)
    one_side = cq.bounded(0.0, low=-1.0, high="device", field="analog.rydberg_global.phase")
    one_side.resolve(make_spec())
    assert (one_side.low, one_side.high) == (-1.0, 50.0)
    other_side = cq.bounded(0.0, low="device", high=1.0, field="analog.rydberg_global.phase")
    other_side.resolve(make_spec())
    assert (other_side.low, other_side.high) == (-50.0, 1.0)
    low_only = cq.bounded(0.0, low="device", field="analog.rydberg_global.phase.min")
    low_only.resolve(make_spec())
    assert (low_only.low, low_only.high) == (-50.0, None)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"low": "device", "high": "device", "field": AMPLITUDE_MAX}, FormatError, "is one number"),
        (
            {"low": "device", "field": "analog.rydberg_global.amplitude"},
            FormatError,
            "no field 'analog.rydberg_global.amplitude.min'",
        ),
        ({"high": "device", "field": "analog.nope.max"}, FormatError, "no field 'analog.nope.max'"),
        ({"high": "device", "field": "device.id.max"}, FormatError, "no field 'device.id.max'"),
        ({"high": "device", "field": "model_config"}, FormatError, "no field 'model_config'"),
        ({"high": "device", "field": "device.id"}, FormatError, "'device.id' is not a number"),
        ({"high": "device", "field": "geometry.requires_layout"}, FormatError, "is not a number"),
        ({"high": "device", "field": "geometry.half_width"}, FormatError, "no resolution beside"),
        (
            {"low": "device", "field": "analog.rydberg_local.min"},
            CapabilityError,
            "has no analog.rydberg_local, so no 'analog.rydberg_local.min'",
        ),
        (
            {"low": 0.0, "high": "device", "field": "analog.rydberg_global.phase.min"},
            CapabilityError,
            r"0.5 is outside the limits \(0.0, -50.0\)",
        ),
    ],
)
def test_resolving_bad_fields(kwargs: dict[str, Any], error: type[Exception], message: str) -> None:
    value = cq.Bounded(0.5, **kwargs)
    with pytest.raises(error, match=message):
        value.resolve(make_spec())


def test_a_local_limit_resolves_when_the_device_has_one() -> None:
    value = cq.bounded(-1.0, low="device", high=0.0, field="analog.rydberg_local.min")
    value.resolve(make_spec(local=True))
    assert value.low == -DELTA_GRID


def test_resolve_without_device_limits_changes_nothing() -> None:
    value = cq.bounded(1.0, low=0.0, high=2.0)
    raw = value.raw.detach().clone()
    value.resolve(make_spec())
    assert (value.low, value.high) == (0.0, 2.0)
    torch.testing.assert_close(value.raw.detach(), raw)
    assert repr(value) == "Bounded(low=0.0, high=2.0)"


def test_retargeting_keeps_the_trained_value() -> None:
    value = cq.bounded(10.0, low=0.0, high="device", field=AMPLITUDE_MAX)
    value.resolve(make_spec())
    with torch.no_grad():
        value.raw.add_(0.5)
    trained = float(value().detach())
    value.resolve(make_spec(amplitude_max=40.0))
    assert value.high == 40.0
    assert float(value().detach()) == pytest.approx(trained, rel=1e-12)
    with pytest.raises(CapabilityError, match="is outside the limits"):
        value.resolve(make_spec(amplitude_max=11.0))
    assert value.high == 40.0
    assert float(value().detach()) == pytest.approx(trained, rel=1e-12)


def test_a_checkpoint_keeps_the_limits_and_the_trained_value() -> None:
    trained = cq.bounded(10.0, low=0.0, high="device", field=AMPLITUDE_MAX)
    trained.resolve(make_spec())
    with torch.no_grad():
        trained.raw.add_(0.5)
    fresh = cq.bounded(10.0, low=0.0, high="device", field=AMPLITUDE_MAX)
    fresh.load_state_dict(trained.state_dict())
    assert fresh.high == OMEGA_GRID_MAX
    assert float(fresh().detach()) == float(trained().detach())
    fresh.resolve(make_spec())
    assert float(fresh().detach()) == pytest.approx(float(trained().detach()), rel=1e-12)


def test_state_and_restore() -> None:
    value = cq.bounded(1.0, low=0.0, high="device", field=AMPLITUDE_MAX)
    state = value.state()
    value.resolve(make_spec())
    value.restore(state)
    assert value.high is None
    with pytest.raises(FormatError, match="to_target"):
        value()


# Clamp mode and project_ (Stage 3 WP2)


def test_clamp_mode_stores_the_value_and_may_start_on_a_limit() -> None:
    value = cq.bounded(2.0, low=0.0, high=2.0, mode="clamp")
    assert value.mode == "clamp"
    assert float(value.raw.detach()) == 2.0
    assert float(value().detach()) == 2.0
    assert repr(value) == "Bounded(low=0.0, high=2.0, mode='clamp')"
    raw = torch.tensor(1.25, dtype=F64, requires_grad=True)
    assert gradcheck(lambda r: functional_call(value, {"raw": r}, ()), (raw,))
    assert cq.bounded(-3.0, high=-3.0, mode="clamp")().item() == -3.0
    assert cq.bounded(7.0, low=7.0, mode="clamp")().item() == 7.0
    with pytest.raises(FormatError, match=r"init = 2.5 must lie inside the limits \(0.0, 2.0\)"):
        cq.bounded(2.5, low=0.0, high=2.0, mode="clamp")
    with pytest.raises(FormatError, match="mode must be 'sigmoid' or 'clamp', got 'relu'"):
        cq.bounded(1.0, low=0.0, mode="relu")  # type: ignore[arg-type]


def test_a_clamp_value_left_outside_its_limits_says_how_to_fix_it() -> None:
    for low, high, raw in ((0.0, 2.0, 2.5), (0.0, None, -1.0), (None, 0.0, math.nan)):
        value = cq.bounded(0.0, low=low, high=high, mode="clamp")
        with torch.no_grad():
            value.raw.fill_(raw)
        with pytest.raises(FormatError, match=r"outside its limits .*fix: cq\.project_\(program\)"):
            value()


def test_project_puts_clamp_values_back_and_leaves_sigmoids_alone() -> None:
    values = {
        "both": cq.bounded(1.0, low=0.0, high=2.0, mode="clamp"),
        "low": cq.bounded(1.0, low=0.0, mode="clamp"),
        "high": cq.bounded(1.0, high=2.0, mode="clamp"),
        "device": cq.bounded(
            1.0,
            low="device",
            high="device",
            field="analog.rydberg_global.detuning",
            mode="clamp",
        ),
        "sigmoid": cq.bounded(1.0, low=0.0, high=2.0),
    }
    model = torch.nn.ModuleDict(values)
    with torch.no_grad():
        for name, raw in (
            ("both", 3.0),
            ("low", -1.0),
            ("high", 5.0),
            ("device", 1e3),
            ("sigmoid", 9.0),
        ):
            values[name].raw.fill_(raw)
    assert cq.project_(model) is None
    projected = {name: float(v.raw.detach()) for name, v in values.items()}
    assert projected == {"both": 2.0, "low": 0.0, "high": 2.0, "device": 1e3, "sigmoid": 9.0}
    with pytest.raises(TypeError, match="project_ needs a torch module"):
        cq.project_("program")  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="after= is a torch optimiser, not list"):
        cq.project_(model, after=[])  # type: ignore[call-overload]


def test_project_after_an_optimiser_projects_after_every_step() -> None:
    value = cq.bounded(1.9, low=0.0, high=2.0, mode="clamp")
    optimizer = torch.optim.SGD(value.parameters(), lr=1.0)
    handle = cq.project_(value, after=optimizer)
    for _ in range(3):
        optimizer.zero_grad()
        (-value()).backward()  # pushes up, past the limit
        optimizer.step()
        assert float(value.raw.detach()) == 2.0
    handle.remove()
    optimizer.zero_grad()
    (-value()).backward()
    optimizer.step()
    assert float(value.raw.detach()) == 3.0  # no hook: the step leaves it outside


def test_clamp_limits_from_the_device_are_closed() -> None:
    value = cq.bounded(OMEGA_GRID_MAX, low=0.0, high="device", field=AMPLITUDE_MAX, mode="clamp")
    assert repr(value) == f"Bounded(low=0.0, high='device', field='{AMPLITUDE_MAX}', mode='clamp')"
    value.resolve(make_spec())
    assert value.high == OMEGA_GRID_MAX
    assert float(value().detach()) == OMEGA_GRID_MAX
    with torch.no_grad():
        value.raw.fill_(15.0)
    value.resolve(make_spec(amplitude_max=40.0))  # retargeting keeps the value
    assert float(value().detach()) == 15.0
    with pytest.raises(CapabilityError, match=r"15.0 is outside the limits \(0.0, 11.0\)"):
        value.resolve(make_spec(amplitude_max=11.0))


def test_the_mode_travels_in_the_state_dict() -> None:
    clamp = cq.bounded(1.0, low=0.0, high=2.0, mode="clamp")
    state = clamp.state_dict()
    assert state["_extra_state"]["mode"] == "clamp"
    fresh = cq.bounded(0.5, low=0.0, high=2.0, mode="clamp")
    fresh.load_state_dict(state)
    assert float(fresh().detach()) == 1.0
    with pytest.raises(FormatError, match="a clamp-mode bounded value, and this one is sigmoid"):
        cq.bounded(0.5, low=0.0, high=2.0).load_state_dict(state)
    older = cq.bounded(1.0, low=0.0, high=2.0).state_dict()
    del older["_extra_state"]["mode"]  # a checkpoint from before clamp mode: sigmoid
    cq.bounded(0.5, low=0.0, high=2.0).load_state_dict(older)


def test_clamp_reaches_an_optimum_on_the_limit_and_the_sigmoid_only_approaches_it() -> None:
    # Exit criterion 4 (plan §6): one atom, a pulse whose area stays below π even at
    # cosmiq-ref-1's Ω maximum, so ⟨n⟩ is largest at full Ω. Adam, the same steps for both.
    class Pulse(cq.AnalogProgram):
        def __init__(self, mode: Any) -> None:
            super().__init__(cq.Register.chain(1, spacing=6.0))
            self.omega = cq.bounded(7.85, low=0.0, high="device", field=AMPLITUDE_MAX, mode=mode)

        def drive(self) -> cq.GlobalDrive:
            omega = self.omega()
            t = [0.0, 0.08, 0.14, 0.22]
            return cq.GlobalDrive(cq.pwl(t, [0.0, omega, omega, 0.0]), cq.constant(0.22, 0.0))

    emulator = cq.Emulator(observable=cq.emulator.density())
    reached: dict[str, int | None] = {}
    final: dict[str, float] = {}
    for mode in ("clamp", "sigmoid"):
        program = Pulse(mode).to_target(REF)
        optimizer = torch.optim.Adam(program.parameters(), lr=0.25)
        cq.project_(program, after=optimizer)
        reached[mode] = None
        for step in range(60):
            optimizer.zero_grad()
            (1 - emulator(program())[0, 0]).backward()
            optimizer.step()
            final[mode] = float(program.omega().detach())
            if reached[mode] is None and final[mode] == OMEGA_GRID_MAX:
                reached[mode] = step + 1
    assert reached["clamp"] == 29  # then stays there
    assert final["clamp"] == OMEGA_GRID_MAX
    assert reached["sigmoid"] is None
    assert OMEGA_GRID_MAX - final["sigmoid"] == pytest.approx(0.0452, abs=5e-4)
