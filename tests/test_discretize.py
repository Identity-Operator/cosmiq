"""Discretisation (plan §4.6, M2): rounding onto the device's grids (ties to even, judged
on the binary value), reported, straight-through for gradients, and exact=True."""

import math
from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import (
    CapabilityError,
    ConstraintError,
    Drive,
    FormatError,
    GlobalDrive,
    LocalDetuning,
    Register,
    Schedule,
    pwc,
    pwl,
)
from cosmiq.devices import (
    DiscretizationReport,
    Rounding,
    check,
    check_register,
    discretize,
    get,
)
from cosmiq.devices._discretize import round_schedule, round_tensor, round_to
from reference._schedules import spec_with

REF = get("cosmiq-ref-1")
OMEGA_MAX = REF.analog.rydberg_global.amplitude.max


def _schedule(
    omega: float | torch.Tensor = 10.0,
    times: tuple[float, ...] = (0.0, 0.1, 0.9, 1.0),
    positions: tuple[tuple[float, float], ...] = ((-3.0, 0.0), (3.0, 0.0)),
    weights: tuple[float, ...] | None = None,
    phase: float = 0.5,
) -> Schedule:
    drive = GlobalDrive(
        amplitude=pwl(times, [0.0, omega, omega, 0.0]),
        detuning=pwl([0.0, times[-1]], [-10.0, 10.0]),
        phase=pwc([0.0, times[-1] / 2, times[-1]], [0.0, phase]),
    )
    local = None
    if weights is not None:
        local = LocalDetuning(weights, pwl([0.0, 0.2, 0.8, times[-1]], [0.0, -5.0, -5.0, 0.0]))
    return Schedule.from_drive(Register(positions), Drive(drive, local))


def test_an_on_grid_schedule_is_unchanged() -> None:
    schedule = _schedule(weights=(1.0, 0.5))
    out, report = discretize(schedule, REF)
    assert report.roundings == ()
    assert out.register is schedule.register
    assert out.device == "cosmiq-ref-1"
    for name, channel in schedule.channels.items():
        assert out.channels[name].times == channel.times
        assert torch.equal(out.channels[name].values, channel.values)
    assert check(out.to_data(), REF) == []


def test_times_round_half_to_even_onto_the_clock() -> None:
    # 0.25 µs and 0.05 µs are 62.5 and 12.5 clock periods; 0.75 µs is 187.5.
    out, report = round_schedule(_schedule(times=(0.0, 0.05, 0.75, 1.0)), REF)
    assert out.channels["amplitude"].times == (0.0, 0.048, 0.752, 1.0)
    assert out.channels["phase"].times == (0.0, 0.5, 1.0)
    assert Rounding("time", "amplitude.t[1]", 0.05, 0.048) in report.roundings
    assert report.max_shift["time"] == pytest.approx(0.002)
    out, _ = discretize(_schedule(times=(0.0, 0.25, 0.75, 1.0)), REF)
    assert out.channels["amplitude"].times == (0.0, 0.248, 0.752, 1.0)
    # 0.102 and 0.154 µs are 25.5 and 38.5 periods: ties go to 26 and 38, so a 52 ns
    # segment becomes 48 ns. discretize itself refuses that (N-14), blaming the rounding and
    # saying how to avoid it (N-11).
    with pytest.raises(ConstraintError) as raised:
        discretize(_schedule(times=(0.0, 0.102, 0.154, 1.0)), REF)
    (short,) = raised.value.violations
    assert (short.rule, short.caused_by_rounding) == ("R13", True)
    assert str(short.fix).startswith("rounding onto the 0.004 µs clock shortened it")


def test_values_round_onto_their_resolutions() -> None:
    out, report = round_schedule(_schedule(omega=OMEGA_MAX, phase=0.12345678), REF)
    assert out.channels["amplitude"].values.tolist() == [[0.0, 15.08, 15.08, 0.0]]
    assert out.channels["phase"].values.tolist() == [[0.0, 0.123457]]
    assert [r.where for r in report.roundings] == ["amplitude.v[1]", "amplitude.v[2]", "phase.v[1]"]
    assert {r.kind for r in report.roundings} == {"value"}


def test_rounding_past_a_limit_is_reported_as_caused_by_rounding() -> None:
    schedule = _schedule(omega=OMEGA_MAX)
    with pytest.raises(ConstraintError) as raised:
        discretize(schedule, REF)
    found = raised.value.violations
    assert [(v.rule, v.caused_by_rounding) for v in found] == [("R6", True), ("R6", True)]
    out, _ = round_schedule(schedule, REF)
    assert check(out.to_data(), REF, rounded_from=schedule.to_data()) == found


def test_a_label_always_means_a_passing_check() -> None:
    # N-14: discretize labels a schedule only after check finds nothing; a schedule that
    # breaks a rule (here Ω = 500 rad/µs, far past R6) raises instead of coming back labelled.
    with pytest.raises(ConstraintError) as raised:
        discretize(_schedule(omega=500.0), REF)
    assert {v.rule for v in raised.value.violations} == {"R6", "R10"}
    assert not any(v.caused_by_rounding for v in raised.value.violations)
    labelled = Schedule.from_drive(Register([(-3.0, 0.0), (3.0, 0.0)]), _drive(), device="lab")
    out, _ = discretize(labelled, REF)  # checked for cosmiq-ref-1, so labelled for it
    assert out.device == "cosmiq-ref-1"
    assert check(out, REF) == []


def test_value_rounding_is_straight_through() -> None:
    # m9: gradcheck can't test this (the numerical gradient of a rounding is 0); the
    # analytic one must be exactly 1.
    omega = torch.tensor(10.0004, dtype=torch.float64, requires_grad=True)
    out, _ = discretize(_schedule(omega=omega), REF)
    values = out.channels["amplitude"].values
    assert values.tolist() == [[0.0, 10.0, 10.0, 0.0]]
    (grad,) = torch.autograd.grad(values.sum(), omega)
    assert grad.item() == 2.0
    direct = torch.tensor([0.0015, -0.0025, 1.2345678], dtype=torch.float64, requires_grad=True)
    rounded = round_tensor(direct, 0.001)
    assert rounded.tolist() == [0.002, -0.002, 1.235]
    (grad,) = torch.autograd.grad((rounded * torch.tensor([1.0, 2.0, 3.0])).sum(), direct)
    assert grad.tolist() == [1.0, 2.0, 3.0]


def test_the_grid_lands_on_the_decimal_value() -> None:
    assert round_to(37.5, 0.05) == 37.5
    assert round_to(0.2479, 0.004) == 0.248
    assert round_to(15.70796, 0.001) == 15.708
    # Ties are judged on the binary product x·n, not the decimal x (P-m2): 1.0005 · 1000 is
    # exactly 1000.5, a tie that goes to even, but 2.0005 · 1000 is 2000.5000000000002.
    assert [round_to(x, 0.001) for x in (1.0005, 2.0005)] == [1.0, 2.001]
    pair = torch.tensor([1.0005, 2.0005], dtype=torch.float64)
    assert round_tensor(pair, 0.001).tolist() == [1.0, 2.001]
    # A step without a whole reciprocal uses x / step.
    assert round_to(1.0, 0.3) == pytest.approx(0.9)
    assert round_tensor(torch.tensor([1.0], dtype=torch.float64), 0.3).item() == pytest.approx(0.9)


def test_positions_round_onto_the_position_grid() -> None:
    out, report = discretize(_schedule(positions=((-3.01, 0.0), (3.0, 2.026))), REF)
    assert out.register.positions.tolist() == [[-3.0, 0.0], [3.0, 2.05]]
    assert out.register.labels == ("q0", "q1")
    assert [(r.kind, r.where) for r in report.roundings] == [
        ("position", "atom 0.x"),
        ("position", "atom 1.y"),
    ]


def test_atoms_that_rounding_merges_raise() -> None:
    with pytest.raises(ConstraintError) as raised:
        discretize(_schedule(positions=((0.0, 0.0), (0.01, 0.0), (6.0, 0.0))), REF)
    (violation,) = raised.value.violations
    assert (violation.rule, violation.atoms) == ("R3", (0, 1))
    assert violation.caused_by_rounding
    assert str(raised.value).splitlines() == [
        "1 device rule broken",
        "[R3] atoms q0, q1 land on the same point after rounding to the 0.05 µm position grid",
        "  fix: rounding onto the 0.05 µm position grid made them meet: put the positions on "
        "that grid first, at least 4.800 µm apart, or space them at least 4.871 µm apart "
        "before rounding (rounding moves a distance by at most √2 grid steps)",
    ]


def test_local_weights_round_too() -> None:
    out, report = discretize(_schedule(weights=(1.0, 0.12345)), REF)
    assert out.local_weights == (1.0, 0.123)
    assert report.roundings == (Rounding("value", "local_weights[1]", 0.12345, 0.123),)


def test_a_local_detuning_needs_a_device_with_one() -> None:
    with pytest.raises(CapabilityError, match="no local detuning"):
        discretize(_schedule(weights=(1.0, 0.0)), spec_with({"analog.rydberg_local": None}))


def test_exact_raises_on_any_rounding() -> None:
    discretize(_schedule(weights=(1.0, 0.5)), REF, exact=True)  # nothing to round
    schedule = _schedule(
        omega=10.0004,
        times=(0.0, 0.1001, 0.9, 1.0),
        positions=((-3.01, 0.0), (3.0, 0.0)),
        weights=(1.0, 0.1234),
    )
    with pytest.raises(ConstraintError) as raised:
        discretize(schedule, REF, exact=True)
    found = [(v.rule, v.field, v.channel, v.index, v.atoms) for v in raised.value.violations]
    assert found == [
        ("R12", "timing.clock_period", "amplitude", 1, ()),
        ("R11", "analog.rydberg_global.amplitude.resolution", "amplitude", 1, ()),
        ("R11", "analog.rydberg_global.amplitude.resolution", "amplitude", 2, ()),
        ("R4", "geometry.position_resolution", None, None, (0,)),
        ("R18", "analog.rydberg_local.weight_resolution", None, None, (1,)),
    ]
    assert str(raised.value).startswith("5 device rules broken\n[R12] amplitude.t[1] = 0.1001")
    first = raised.value.violations[0]
    assert first.device == "cosmiq-ref-1@2.0.0"
    assert first.value == 0.1001
    assert first.limit == 0.004
    assert first.unit == "µs"
    assert "exact=True" in first.message
    assert first.fix == "use 0.1, or call discretize without exact=True"


def test_a_batch_names_its_rows() -> None:
    omega = torch.tensor([10.0004, 10.0], dtype=torch.float64)
    out, report = discretize(_schedule(omega=omega), REF)
    assert out.batch_size == 2
    assert [r.where for r in report.roundings] == [
        "amplitude.v[1] (row 0)",
        "amplitude.v[2] (row 0)",
    ]


def test_discretising_twice_rounds_nothing_more() -> None:
    once, _ = discretize(_schedule(omega=15.0791, times=(0.0, 0.25, 0.75, 1.0)), REF)
    twice, report = discretize(once, REF)
    assert report.roundings == ()
    assert torch.equal(twice.channels["amplitude"].values, once.channels["amplitude"].values)


def test_the_report() -> None:
    assert str(DiscretizationReport()) == "discretisation: nothing rounded"
    assert DiscretizationReport().max_shift == {"time": 0.0, "value": 0.0, "position": 0.0}
    many = DiscretizationReport(
        tuple(Rounding("value", f"detuning.v[{k}]", k * 1e-7, 0.0) for k in range(25))
    )
    text = str(many)
    assert text.splitlines()[0] == (
        "discretisation: 25 roundings (largest: time 0, value 2.4e-06, position 0)"
    )
    assert text.splitlines()[1] == "  detuning.v[0]: 0.0 -> 0.0"
    assert text.endswith("  ... and 5 more")
    assert len(text.splitlines()) == 22
    assert math.isclose(many.max_shift["value"], 2.4e-6)
    one = DiscretizationReport((Rounding("time", "amplitude.t[1]", 0.25, 0.248),))
    assert str(one) == (
        "discretisation: 1 roundings (largest: time 0.002, value 0, position 0)\n"
        "  amplitude.t[1]: 0.25 -> 0.248"
    )


def test_a_deferred_report_equals_an_eager_one() -> None:
    _, report = discretize(_schedule(times=(0.0, 0.25, 0.75, 1.0)), REF)
    eager = DiscretizationReport(report.roundings)
    assert report == eager
    assert hash(report) == hash(eager)
    assert repr(eager) == f"DiscretizationReport(roundings={report.roundings!r})"
    assert (report == "a report") is False
    assert DiscretizationReport() == DiscretizationReport(())


def test_array_rounding_agrees_with_round_to() -> None:
    from cosmiq.devices._discretize import _round_array

    rng = np.random.default_rng(3)
    ties = np.arange(-50, 50) * 0.002  # half a 4 ns clock period each: exact ties
    values = np.concatenate([ties, rng.uniform(-10, 10, 200)])
    for step in (0.004, 0.001, 0.05, 1e-6, 0.3):
        assert _round_array(values, step).tolist() == [round_to(v, step) for v in values]


def test_round_register_rounds_like_discretize() -> None:
    from cosmiq.devices._discretize import round_register

    triangular = Register.triangular(2, 2, spacing=6.0)  # √3/2 rows: off the 0.05 µm grid
    rounded, roundings = round_register(triangular, REF)
    schedule = Schedule.from_drive(triangular, _drive())
    out, report = discretize(schedule, REF)
    assert rounded == out.register
    assert roundings == tuple(r for r in report.roundings if r.kind == "position")
    assert {r.where for r in roundings} >= {"atom 0.y", "atom 2.y"}
    assert check_register(_register_data(rounded), REF) == []
    on_grid = Register([[-3.0, 0.0], [3.0, 0.0]])
    assert round_register(on_grid, REF) == (on_grid, ())
    assert round_register(on_grid, REF)[0] is on_grid
    with pytest.raises(ConstraintError) as raised:
        round_register(Register([[0.0, 0.0], [0.01, 0.0]]), REF)
    assert [(v.rule, v.atoms) for v in raised.value.violations] == [("R3", (0, 1))]


def test_the_straight_through_node_records_what_moved() -> None:
    omega = torch.tensor([10.0004, 10.0], dtype=torch.float64, requires_grad=True)
    out, _ = discretize(_schedule(omega=omega), REF)
    moved = out.channels["amplitude"].values.grad_fn.moved  # type: ignore[union-attr]
    assert moved.tolist() == [[False, True, True, False], [False, False, False, False]]


def _drive() -> Drive:
    return Drive(
        GlobalDrive(
            amplitude=pwl([0.0, 0.1, 0.9, 1.0], [0.0, 10.0, 10.0, 0.0]),
            detuning=pwl([0.0, 1.0], [-10.0, 10.0]),
        )
    )


def _register_data(register: Register) -> Any:
    from cosmiq._wire import ScheduleData

    return ScheduleData(register.positions, register.labels, {}, None, None, 1)


def test_discretize_takes_a_bundled_id_and_refuses_anything_else() -> None:
    schedule = _schedule(omega=10.0004)
    by_id, report = discretize(schedule, "cosmiq-ref-1")
    by_spec, same = discretize(schedule, REF)
    assert by_id.device == "cosmiq-ref-1"
    assert report == same
    assert torch.equal(by_id.channels["amplitude"].values, by_spec.channels["amplitude"].values)
    with pytest.raises(FormatError, match=r"no bundled device 'aquila'.*or pass a DeviceSpec"):
        discretize(schedule, "aquila")
    with pytest.raises(TypeError, match="a DeviceSpec or a bundled device's id, not int"):
        discretize(schedule, 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="needs a Schedule, not ScheduleData"):
        discretize(schedule.to_data(), REF)  # type: ignore[arg-type]
