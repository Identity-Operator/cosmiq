"""Every number a fix line prints, followed, passes the check (N-9 to N-12).

Each case breaks one rule, reads the numbers off its fix line, writes them into the schedule
as the line says, and checks again. A number in the rule's own unit is typed as it is printed,
so it must be on the grid and inside the limit as written (`check` passes). A frequency's MHz
form is typed as `x * MHz` and rounded onto the grid, as a targeted program's forward rounds it
(`discretize`, which checks). Custom devices with other grids and limits are drawn at random,
seeded, since N-9 found the fault on such grids; the duration sweeps follow the audit's
(benchmarks/fix_line_r10.log).
"""

import itertools
import math
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import cosmiq as cq
from cosmiq import ConstraintError, Schedule, Violation
from cosmiq._wire import ScheduleData
from cosmiq.devices import DeviceSpec, available, check, discretize, get
from cosmiq.devices._check import grid_inside, spacing_fix
from cosmiq.units import MHz
from reference._schedules import (
    amplitude,
    detuning,
    local,
    phase,
    schedule,
    spec_with,
    with_channel,
)

REF = get("cosmiq-ref-1")
FREQUENCY = re.compile(r"(-?\d+\.\d+) rad/µs \((-?)2π·(\d+\.\d+) MHz\)")
PHASE = re.compile(r"(-?\d+\.\d+) rad(?!/)")
AT_LEAST = re.compile(r"at least (\d+\.\d+) µs \((\d+) clock periods\)")
MARGIN = re.compile(r"at least (\d+\.\d+) µ[ms] apart before rounding")


def _fix(found: list[Violation], rule: str) -> str:
    fixes = {str(v.fix) for v in found if v.rule == rule}
    assert len(fixes) == 1, (rule, found)
    return fixes.pop()


def _frequencies(fix: str) -> list[tuple[float, float]]:
    """(the rad/µs number, the MHz number in rad/µs) of each frequency a fix line prints."""
    pairs = [
        (float(rad), (-1.0 if sign else 1.0) * float(mhz) * MHz)
        for rad, sign, mhz in FREQUENCY.findall(fix)
    ]
    assert pairs, fix
    return pairs


def _passes_typed(data: ScheduleData, spec: DeviceSpec) -> None:
    assert check(data, spec) == []


def _passes_rounded(data: ScheduleData, spec: DeviceSpec) -> None:
    discretize(Schedule.from_data(data), spec)  # raises ConstraintError on any violation


# --- devices -----------------------------------------------------------------------------------


def _custom(rng: np.random.Generator, k: int) -> DeviceSpec:
    """cosmiq-ref-1 with other grids and limits, inside what the schedules below can play."""

    def pick(*options: float) -> float:
        return float(rng.choice(options))

    return spec_with(
        {
            "analog.rydberg_global.amplitude.resolution": pick(1e-3, 4e-4, 2e-3, 3e-3, 2.5e-3),
            "analog.rydberg_global.amplitude.max": float(rng.uniform(5.0, 35.0)),
            "analog.rydberg_global.detuning.resolution": pick(1e-6, 2e-6, 3e-7, 1e-5, 4e-4),
            "analog.rydberg_global.detuning.min": -float(rng.uniform(20.0, 200.0)),
            "analog.rydberg_global.detuning.max": float(rng.uniform(20.0, 200.0)),
            "analog.rydberg_global.phase.resolution": pick(1e-6, 1e-4, 5e-7, 3e-3),
            "analog.rydberg_global.phase.min": -float(rng.uniform(1.0, 99.0)),
            "analog.rydberg_global.phase.max": float(rng.uniform(1.0, 99.0)),
            "analog.rydberg_local.resolution": pick(1e-6, 2e-6, 1e-5),
            "analog.rydberg_local.min": -float(rng.uniform(10.0, 150.0)),
        },
        device_id=f"custom-{k}",
    )


def _devices() -> list[DeviceSpec]:
    rng = np.random.default_rng(44)
    audit = [  # N-9's own examples: 2π·2.5 MHz on a 1e-4 grid, π rad on a 1e-4 grid
        spec_with(
            {
                "analog.rydberg_global.amplitude.resolution": 1e-4,
                "analog.rydberg_global.amplitude.max": 2.5 * MHz,
                "analog.rydberg_global.phase.resolution": 1e-4,
                "analog.rydberg_global.phase.max": math.pi,
                "analog.rydberg_global.phase.min": -math.pi,
            },
            device_id="audit-grids",
        )
    ]
    return [get(name) for name in available()] + audit + [_custom(rng, k) for k in range(40)]


DEVICES = _devices()


def _ids(spec: DeviceSpec) -> str:
    return spec.device.id


def _for(spec: DeviceSpec, data: ScheduleData) -> ScheduleData:
    return replace(data, device=spec.device.id)


def _base(spec: DeviceSpec, *, weights: list[float] | None = None) -> ScheduleData:
    """A schedule that passes `spec`: every value on its grids (Ω on the grid near 6 rad/µs,
    Δ, φ and δ at 0), for one channel at a time to be replaced."""
    a = spec.analog.rydberg_global.amplitude
    level = grid_inside(6.0, a.resolution, upper=True)
    channels = [
        amplitude([0.0, 0.2, 0.8, 1.0], [0.0, level, level, 0.0]),
        detuning([0.0, 1.0], [0.0, 0.0]),
        phase(values=[0.0, 0.0]),
    ]
    if weights is not None:
        channels.append(local([0.0, 1.0], [0.0, 0.0]))
    return schedule(channels=channels, weights=weights, device=spec.device.id)


# --- range rules (N-9): R6, R9, R17, R18 -----------------------------------------------------


@pytest.mark.parametrize("spec", DEVICES, ids=_ids)
def test_the_omega_maximum_fix_passes(spec: DeviceSpec) -> None:
    a = spec.analog.rydberg_global.amplitude
    times = [0.0, 0.2, 0.8, 1.0]

    def build(omega: float) -> ScheduleData:
        return with_channel(_base(spec), amplitude(times, [0.0, omega, omega, 0.0]))

    bad = grid_inside(a.max, a.resolution, upper=True) + a.resolution
    fix = _fix(check(build(bad), spec), "R6")
    ((typed, rounded),) = _frequencies(fix)
    assert typed <= a.max
    _passes_typed(build(typed), spec)
    _passes_rounded(build(rounded), spec)


@pytest.mark.parametrize("spec", DEVICES, ids=_ids)
def test_the_detuning_range_fix_passes(spec: DeviceSpec) -> None:
    d = spec.analog.rydberg_global.detuning

    def build(low: float, high: float) -> ScheduleData:
        return with_channel(_base(spec), detuning([0.0, 1.0], [low, high]))

    high_in = grid_inside(d.max, d.resolution, upper=True)
    low_in = grid_inside(d.min, d.resolution, upper=False)
    for bad in (build(low_in, high_in + d.resolution), build(low_in - d.resolution, high_in)):
        fix = _fix(check(bad, spec), "R9")
        (low_typed, low_rounded), (high_typed, high_rounded) = _frequencies(fix)
        assert d.min <= low_typed
        assert high_typed <= d.max
        _passes_typed(build(low_typed, high_typed), spec)
        _passes_rounded(build(low_rounded, high_rounded), spec)


@pytest.mark.parametrize("spec", DEVICES, ids=_ids)
def test_the_phase_range_fix_passes(spec: DeviceSpec) -> None:
    p = spec.analog.rydberg_global.phase

    def build(low: float, high: float) -> ScheduleData:
        return with_channel(_base(spec), phase(values=[low, high]))

    high_in = grid_inside(p.max, p.resolution, upper=True)
    low_in = grid_inside(p.min, p.resolution, upper=False)
    for bad in (build(low_in, high_in + p.resolution), build(low_in - p.resolution, high_in)):
        fix = _fix(check(bad, spec), "R17")
        low, high = (float(x) for x in PHASE.findall(fix))
        assert p.min <= low
        assert high <= p.max
        _passes_typed(build(low, high), spec)


@pytest.mark.parametrize("spec", DEVICES, ids=_ids)
def test_the_local_minimum_fix_passes(spec: DeviceSpec) -> None:
    site = spec.analog.rydberg_local
    assert site is not None

    def build(depth: float) -> ScheduleData:
        dip = local([0.0, 0.2, 0.8, 1.0], [0.0, depth, depth, 0.0])
        return with_channel(_base(spec, weights=[1.0, 0.0]), dip)

    bad = grid_inside(site.min, site.resolution, upper=False) - site.resolution
    fix = _fix(check(build(bad), spec), "R18")
    ((typed, rounded),) = _frequencies(fix)
    assert typed >= site.min
    _passes_typed(build(typed), spec)
    _passes_rounded(build(rounded), spec)


def test_a_negative_local_maximum_gets_a_range_fix() -> None:
    # A device whose δ must stay below a negative maximum: no rewrite to suggest, the grid
    # value inside the maximum instead.
    spec = spec_with(
        {"analog.rydberg_local.max": -0.5, "analog.rydberg_local.resolution": 3e-7},
        device_id="shallow",
    )

    def build(depth: float) -> ScheduleData:
        held = local([0.0, 1.0], [depth, depth])
        return with_channel(_base(spec, weights=[1.0, 0.0]), held)

    fix = _fix(check(build(-0.4), spec), "R18")
    assert fix.startswith("keep δ at most -0.")
    ((typed, rounded),) = _frequencies(fix)
    assert typed <= -0.5
    _passes_typed(build(typed), spec)
    _passes_rounded(build(rounded), spec)


def test_a_small_value_on_another_grid_prints_as_a_short_decimal() -> None:
    # -203 steps of 3e-7 is -6.09e-05 as a decimal, but -6.0899999999999996e-05 as 203·3e-7 in
    # floats: the fix prints the decimal, which is on the grid and inside the limit.
    spec = spec_with(
        {"analog.rydberg_local.max": -6.08e-05, "analog.rydberg_local.resolution": 3e-7},
        device_id="shallow",
    )
    held = local([0.0, 1.0], [-1e-5, -1e-5])
    fix = _fix(check(with_channel(_base(spec, weights=[1.0, 0.0]), held), spec), "R18")
    assert fix.startswith("keep δ at most -0.0000609 rad/µs (-2π·")
    ((typed, rounded),) = _frequencies(fix)
    for value, follow in ((typed, _passes_typed), (rounded, _passes_rounded)):
        held_at = local([0.0, 1.0], [value, value])
        follow(with_channel(_base(spec, weights=[1.0, 0.0]), held_at), spec)


# --- R10 (N-10): whole clock periods, rounded up, at least the minimum segment ----------------


def _slew_cases(
    spec: DeviceSpec,
) -> list[tuple[str, Callable[[float], ScheduleData], Callable[[float, float], ScheduleData]]]:
    """(channel, a change over the minimum segment, the same change spread over a duration)."""
    shortest = spec.timing.min_segment

    def omega(change: float, over: float = shortest) -> ScheduleData:
        data = with_channel(
            schedule(), amplitude([0.0, over, 0.7, 1.0], [0.0, change, change, 0.0])
        )
        return _for(spec, data)

    def delta(change: float, over: float = shortest) -> ScheduleData:
        half = round(change / 2, 6)
        return _for(spec, with_channel(schedule(), detuning([0.0, over, 1.0], [-half, half, half])))

    def site(change: float, over: float = shortest) -> ScheduleData:
        dip = local([0.0, over, 0.5, 1.0], [0.0, -change, -change, 0.0])
        return _for(spec, with_channel(schedule(weights=[1.0, 0.0]), dip))

    return [("amplitude", omega, omega), ("detuning", delta, delta), ("local", site, site)]


def _changes(spec: DeviceSpec, channel: str, every: int) -> npt.NDArray[np.float64]:
    """Changes that break the slew over the minimum segment, up to the channel's range:
    every 0.001 rad/µs for Ω and 0.083 for Δ and δ, as the audit swept them, or every
    `every`-th of those."""
    drive, site = spec.analog.rydberg_global, spec.analog.rydberg_local
    assert site is not None
    shortest = spec.timing.min_segment
    if channel == "amplitude":
        low, high, step = drive.amplitude.slew_max * shortest, drive.amplitude.max, 1e-3
    elif channel == "detuning":
        low, high, step = drive.detuning.slew_max * shortest, 2 * drive.detuning.max, 0.083
    else:
        low, high, step = site.slew_max * shortest, -site.min, 0.083
    step *= every
    ticks = np.arange(math.floor(low / step) + 1, math.floor(high / step) + 1)
    return np.round(ticks * step, 6)


SLEW_DEVICES = [
    (REF, 2),
    (spec_with({"timing.clock_period": 0.002, "timing.min_segment": 0.05}, device_id="two-ns"), 9),
]


@pytest.mark.parametrize(("spec", "every"), SLEW_DEVICES, ids=["cosmiq-ref-1", "two-ns"])
def test_every_slew_fix_passes_when_followed(spec: DeviceSpec, every: int) -> None:
    clock = spec.timing.clock_period
    followed = 0
    for channel, broken, spread in _slew_cases(spec):
        for change in _changes(spec, channel, every):
            found = check(broken(float(change)), spec)
            fix = _fix(found, "R10")
            ((text, periods),) = AT_LEAST.findall(fix)
            over = float(text)
            assert over == pytest.approx(int(periods) * clock, abs=1e-12)  # on the clock
            assert over >= spec.timing.min_segment
            assert check(spread(float(change), over), spec) == [], (channel, change, fix)
            followed += 1
    assert followed > 500  # the audit swept 7,513 changes


def test_a_slew_fix_is_never_shorter_than_the_minimum_segment() -> None:
    # 4.1 rad/µs in 20 ns needs only 20.5 ns, but no segment may be shorter than 52 ns.
    data = with_channel(schedule(), amplitude([0.0, 0.02, 0.9, 1.0], [0.0, 4.1, 4.1, 0.0]))
    fix = _fix(check(data, REF), "R10")
    assert "at least 0.052 µs (13 clock periods)" in fix


# --- rounding-caused R3, R13 and RT (N-11): the grid and a margin -----------------------------


def test_the_spacing_margin_survives_rounding() -> None:
    followed = 0
    spacings = [float(s) for s in np.arange(4.80, 4.87, 0.002)]
    shapes = [(3, 3), (4, 4), (2, 5)]
    for (rows, columns), center, spacing in itertools.product(shapes, (True, False), spacings):
        register = cq.Register.triangular(rows, columns, spacing=spacing, center=center)
        flat = cq.program(
            register, lambda p: cq.GlobalDrive(_pulse(p["w"]), cq.constant(1.0, 0.0)), {"w": 6.0}
        )
        try:
            flat.to_target(REF)
            continue
        except ConstraintError as error:
            rounded = [v for v in error.violations if v.rule == "R3"]
            assert rounded
            assert all(v.caused_by_rounding for v in rounded)
            (margin,) = {float(m) for v in rounded for m in MARGIN.findall(str(v.fix))}
        assert margin == pytest.approx(4.8 + math.sqrt(2) * 0.05, abs=1e-3)
        wider = cq.Register.triangular(rows, columns, spacing=margin, center=center)
        cq.program(
            wider, lambda p: cq.GlobalDrive(_pulse(p["w"]), cq.constant(1.0, 0.0)), {"w": 6.0}
        ).to_target(REF)
        followed += 1
    assert followed > 10


def _pulse(w: Any) -> cq.Waveform:
    return cq.pwl([0.0, 0.2, 0.8, 1.0], [0.0, w, w, 0.0])


def _times(start: float, length: float) -> Schedule:
    """A detuning step from `start` to `start + length` µs, off the clock."""
    data = with_channel(
        schedule(device=None),
        detuning([0.0, start, start + length, 1.0], [0.0, 0.0, 1.0, 1.0]),
    )
    return Schedule.from_data(data)


@pytest.mark.parametrize(
    ("rule", "lengths"),
    [
        ("R13", (0.052, 0.0525, 0.054, 0.0555)),  # legal before rounding, shortened by it
        ("RT", (0.0021, 0.004)),  # rounding makes the two times meet
    ],
)
def test_the_clock_margin_survives_rounding(rule: str, lengths: tuple[float, ...]) -> None:
    rng = np.random.default_rng(13)
    followed = 0
    for _ in range(700):
        start = 0.1 + 0.002 * int(rng.integers(0, 200)) + float(rng.choice([0.0, 0.001, 1e-4]))
        length = float(rng.choice(lengths))
        try:
            discretize(_times(start, length), REF)
            continue
        except ConstraintError as error:
            found = error.violations
        caused = [v for v in found if v.rule == rule and v.caused_by_rounding]
        if not caused:  # two times 4 ns apart: R13 already, before any rounding
            assert rule == "RT"
            assert {v.rule for v in found} == {"R13"}
            continue
        (fix,) = {str(v.fix) for v in caused}
        assert "put the breakpoints on the clock first, at least 0.052 µs" in fix
        (margin,) = (float(m) for m in MARGIN.findall(fix))
        assert margin == 0.056  # the minimum segment plus one clock period
        discretize(_times(start, margin), REF)
        followed += 1
    assert followed > 15


# --- R18's δ > 0 (N-12): the exact rewrite keeps every atom's detuning --------------------------


def test_the_rewrite_keeps_every_atoms_detuning_and_passes() -> None:
    rng = np.random.default_rng(12)
    times = [0.0, 0.3, 0.7, 1.0]
    for _ in range(50):
        n = int(rng.integers(2, 5))
        weights = np.round(rng.uniform(0.0, 1.0, n), 3)
        delta = np.round(rng.uniform(-40.0, 40.0, 4), 6)
        bump = np.round(rng.uniform(0.0, 60.0, 4), 6)
        positions = [[-12.0 + 6.0 * i, 0.0] for i in range(n)]
        base = schedule(positions=positions, weights=weights.tolist())
        given = with_channel(with_channel(base, detuning(times, delta)), local(times, bump))
        fix = _fix(check(given, REF), "R18")
        assert "Δ' = Δ + δ, weights c' = 1 - c and δ' = -δ" in fix
        rewritten = replace(
            with_channel(
                with_channel(base, detuning(times, np.round(delta + bump, 6))),
                local(times, -bump + 0.0),
            ),
            local_weights=np.round(1.0 - weights, 3),
        )
        assert check(rewritten, REF) == []
        for c, c_new in zip(weights, 1.0 - weights, strict=True):
            np.testing.assert_allclose(delta + c * bump, (delta + bump) + c_new * -bump, atol=1e-9)


def test_the_audits_rewrite_case() -> None:
    # Weights [1, 0], δ = +2, Δ = 1: the atoms want 3 and 1. "Shift every atom up with Δ"
    # gave [3, 3]; the rewrite gives [3, 1] and passes.
    times = [0.0, 1.0]
    base = schedule(weights=[1.0, 0.0])
    given = with_channel(with_channel(base, detuning(times, [1.0, 1.0])), local(times, [2.0, 2.0]))
    assert {v.rule for v in check(given, REF)} == {"R18"}
    rewritten = replace(
        with_channel(with_channel(base, detuning(times, [3.0, 3.0])), local(times, [-2.0, -2.0])),
        local_weights=np.array([0.0, 1.0]),
    )
    assert check(rewritten, REF) == []
    assert [3.0 + c * -2.0 for c in (0.0, 1.0)] == [3.0, 1.0]


# --- the other rules that print a number, on every bundled device ------------------------------


@pytest.mark.parametrize("name", available())
def test_the_other_numbered_fixes_pass(name: str) -> None:
    spec = get(name)
    g, timing = spec.geometry, spec.timing

    def labelled(**fields: Any) -> ScheduleData:
        return schedule(device=name, **fields)

    def grid(count: int, pitch: float) -> list[list[float]]:
        columns = 11
        return [
            [-30.0 + pitch * (i % columns), -30.0 + pitch * (i // columns)] for i in range(count)
        ]

    too_many = labelled(positions=grid(g.max_atoms + 1, 5.5))
    (count,) = re.findall(r"use at most (\d+) atoms", _fix(check(too_many, spec), "R1"))
    assert check(labelled(positions=grid(int(count), 5.5)), spec) == []

    outside = labelled(positions=[[-3.0, 0.0], [g.half_width + 0.05, 0.0]])
    (x, y) = (
        float(v) for v in re.findall(r"\|[xy]\| <= (\d+\.\d+) µm", _fix(check(outside, spec), "R2"))
    )
    assert check(labelled(positions=[[-x, 0.0], [x, y]]), spec) == []

    close = labelled(positions=[[0.0, 0.0], [g.min_spacing - 0.05, 0.0]])
    (apart,) = re.findall(r"at least (\d+\.\d+) µm apart", _fix(check(close, spec), "R3"))
    assert check(labelled(positions=[[0.0, 0.0], [float(apart), 0.0]]), spec) == []

    short = with_channel(labelled(), amplitude([0.0, 0.1, 0.148, 1.0], [0.0, 5.0, 5.0, 0.0]))
    (segment, _) = AT_LEAST.findall(_fix(check(short, spec), "R13"))[0]
    start = 0.1
    longer = with_channel(
        labelled(),
        amplitude([0.0, start, round(start + float(segment), 6), 1.0], [0.0, 5.0, 5.0, 0.0]),
    )
    assert check(longer, spec) == []

    end = timing.max_duration + 0.104
    long = labelled(
        channels=[
            amplitude([0.0, 0.1, end - 0.1, end]),
            detuning([0.0, end]),
            phase([0.0, end], [0.0]),
        ]
    )
    (most,) = re.findall(r"at most (\d+\.\d+) µs", _fix(check(long, spec), "R14"))
    end = float(most)
    fitted = labelled(
        channels=[
            amplitude([0.0, 0.1, end - 0.1, end]),
            detuning([0.0, end]),
            phase([0.0, end], [0.0]),
        ]
    )
    assert check(fitted, spec) == []


# --- strict mode (M1): fixes on the target's grids and clock, inside both limits ---------------


def _roomy(rng: np.random.Generator, k: int) -> DeviceSpec:
    """A target looser than the strict envelope (cosmiq-ref-1's limits), on grids and a clock
    of its own: strict mode then reports what the target allows, and its fix lines must be
    playable on the target."""

    def pick(*options: float) -> float:
        return float(rng.choice(options))

    clock = pick(0.001, 0.002, 0.004)
    shortest = round(int(rng.integers(10, 26)) * clock, 6)
    return spec_with(
        {
            "timing.clock_period": clock,
            "timing.min_segment": shortest,
            "timing.max_duration": 8.0,
            "geometry.max_atoms": 200,
            "geometry.half_width": 50.0,
            "geometry.half_height": 50.0,
            "geometry.min_spacing": 4.0,
            "geometry.position_resolution": pick(0.05, 0.03, 0.02),
            "analog.rydberg_global.amplitude.resolution": pick(1e-3, 2.5e-3, 4e-4, 3e-3),
            "analog.rydberg_global.amplitude.max": 40.0,
            "analog.rydberg_global.amplitude.slew_max": 400.0,
            "analog.rydberg_global.detuning.resolution": pick(1e-6, 3e-7, 4e-4),
            "analog.rydberg_global.detuning.min": -200.0,
            "analog.rydberg_global.detuning.max": 200.0,
            "analog.rydberg_global.detuning.slew_max": 4000.0,
            "analog.rydberg_global.phase.resolution": pick(1e-6, 3e-3, 1e-4),
            "analog.rydberg_global.phase.min": -99.0,
            "analog.rydberg_global.phase.max": 99.0,
            "analog.rydberg_local.resolution": pick(1e-6, 1e-5, 2e-6),
            "analog.rydberg_local.min": -150.0,
            "analog.rydberg_local.slew_max": 2000.0,
            "analog.rydberg_local.max_sites": 200,
            "analog.rydberg_local.min_spacing": 4.0,
        },
        device_id=f"roomy-{k}",
    )


_ROOMY_RNG = np.random.default_rng(45)
ROOMY = [_roomy(_ROOMY_RNG, k) for k in range(12)]
ENVELOPE = REF  # the bundled devices share their limits, so the envelope is cosmiq-ref-1's


def _strict(data: ScheduleData, spec: DeviceSpec, rule: str) -> str:
    found = check(data, spec, strict=True)
    assert {v.envelope for v in found if v.rule == rule} == {"strict"}, found
    return _fix(found, rule)


def _passes_strict(data: ScheduleData, spec: DeviceSpec) -> None:
    assert check(data, spec, strict=True) == []


def _passes_strict_rounded(data: ScheduleData, spec: DeviceSpec) -> None:
    out, _ = discretize(Schedule.from_data(data), spec)
    assert check(out, spec, strict=True) == []


def test_the_leads_strict_case() -> None:
    # M1: a target on a 2.5e-3 Ω grid up to 40 rad/µs, Ω = 15.08, strict=True. The fix used to
    # name 15.079, on the envelope's 0.001 grid: R11 typed, R6 again once rounded.
    spec = spec_with(
        {
            "analog.rydberg_global.amplitude.resolution": 2.5e-3,
            "analog.rydberg_global.amplitude.max": 40.0,
        },
        device_id="roomy",
    )

    def omega(w: float) -> ScheduleData:
        return with_channel(_base(spec), amplitude([0.0, 0.2, 0.8, 1.0], [0.0, w, w, 0.0]))

    fix = _strict(omega(15.08), spec, "R6")
    ((typed, rounded),) = _frequencies(fix)
    assert typed == 15.0775  # the largest 0.0025 step inside 2π·2.4 MHz
    _passes_strict(omega(typed), spec)
    _passes_strict_rounded(omega(rounded), spec)


@pytest.mark.parametrize("spec", ROOMY, ids=_ids)
def test_strict_value_fixes_are_on_the_targets_grid(spec: DeviceSpec) -> None:
    env, target = ENVELOPE.analog.rydberg_global, spec.analog.rydberg_global
    a = target.amplitude

    def omega(w: float) -> ScheduleData:
        return with_channel(_base(spec), amplitude([0.0, 0.2, 0.8, 1.0], [0.0, w, w, 0.0]))

    bad = grid_inside(env.amplitude.max, a.resolution, upper=True) + a.resolution
    fix = _strict(omega(bad), spec, "R6")
    assert "target's Ω grid inside both its limit and the strict envelope's" in fix
    ((typed, rounded),) = _frequencies(fix)
    _passes_strict(omega(typed), spec)
    _passes_strict_rounded(omega(rounded), spec)

    d = target.detuning

    def delta(low: float, high: float) -> ScheduleData:
        return with_channel(_base(spec), detuning([0.0, 1.0], [low, high]))

    high = grid_inside(env.detuning.max, d.resolution, upper=True) + d.resolution
    (low_typed, low_rounded), (high_typed, high_rounded) = _frequencies(
        _strict(delta(0.0, high), spec, "R9")
    )
    _passes_strict(delta(low_typed, high_typed), spec)
    _passes_strict_rounded(delta(low_rounded, high_rounded), spec)

    p = target.phase
    over = grid_inside(ENVELOPE.analog.rydberg_global.phase.max, p.resolution, upper=True)

    def phi(value: float) -> ScheduleData:
        return with_channel(_base(spec), phase(values=[0.0, value]))

    low, high = (float(x) for x in PHASE.findall(_strict(phi(over + p.resolution), spec, "R17")))
    _passes_strict(phi(high), spec)
    _passes_strict(phi(low), spec)

    site = spec.analog.rydberg_local
    env_site = ENVELOPE.analog.rydberg_local
    assert site is not None
    assert env_site is not None

    def dip(depth: float) -> ScheduleData:
        held = local([0.0, 0.2, 0.8, 1.0], [0.0, depth, depth, 0.0])
        return with_channel(_base(spec, weights=[1.0, 0.0]), held)

    deep = grid_inside(env_site.min, site.resolution, upper=False) - site.resolution
    ((typed, rounded),) = _frequencies(_strict(dip(deep), spec, "R18"))
    _passes_strict(dip(typed), spec)
    _passes_strict_rounded(dip(rounded), spec)


@pytest.mark.parametrize("spec", ROOMY, ids=_ids)
def test_strict_time_and_register_fixes_are_on_the_targets_clock_and_grid(
    spec: DeviceSpec,
) -> None:
    clock, grid = spec.timing.clock_period, spec.geometry.position_resolution
    a = spec.analog.rydberg_global.amplitude
    w = grid_inside(13.0, a.resolution, upper=True)  # 216 rad/µs² over 60 ns: strict R10 only

    def ramp(over: float) -> ScheduleData:
        return with_channel(_base(spec), amplitude([0.0, over, 0.7, 1.0], [0.0, w, w, 0.0]))

    ((text, periods),) = AT_LEAST.findall(_strict(ramp(0.06), spec, "R10"))
    assert float(text) == pytest.approx(int(periods) * clock, abs=1e-12)  # the target's clock
    _passes_strict(ramp(float(text)), spec)

    shortest = spec.timing.min_segment
    if shortest < ENVELOPE.timing.min_segment:  # legal on the target, short for the envelope
        times = [0.0, 0.1, round(0.1 + shortest, 6), 1.0]
        short = with_channel(_base(spec), amplitude(times, [0.0, w, w, 0.0]))
        ((text, periods),) = AT_LEAST.findall(_strict(short, spec, "R13"))
        assert float(text) == pytest.approx(int(periods) * clock, abs=1e-12)
        longer = [0.0, 0.1, round(0.1 + float(text), 6), 1.0]
        _passes_strict(with_channel(_base(spec), amplitude(longer, [0.0, w, w, 0.0])), spec)

    def atoms(positions: list[list[float]]) -> ScheduleData:
        labels = tuple(f"q{i}" for i in range(len(positions)))
        return replace(_base(spec), positions=np.asarray(positions), labels=labels)

    close = grid_inside(4.5, grid, upper=True)
    (apart,) = re.findall(
        r"at least (\d+\.\d+) µm apart", _strict(atoms([[0.0, 0.0], [close, 0.0]]), spec, "R3")
    )
    _passes_strict(atoms([[0.0, 0.0], [float(apart), 0.0]]), spec)

    (x, y) = (
        float(v)
        for v in re.findall(
            r"\|[xy]\| <= (\d+\.\d+) µm", _strict(atoms([[-3.0, 0.0], [40.0, 0.0]]), spec, "R2")
        )
    )
    _passes_strict(atoms([[-x, 0.0], [x, y]]), spec)

    many = [[-30.0 + 6.0 * (i % 11), -30.0 + 6.0 * (i // 11)] for i in range(121)]
    (count,) = re.findall(r"use at most (\d+) atoms", _strict(atoms(many), spec, "R1"))
    _passes_strict(atoms(many[: int(count)]), spec)

    def lasting(end: float) -> ScheduleData:
        level = grid_inside(6.0, a.resolution, upper=True)
        return schedule(
            device=spec.device.id,
            channels=[
                amplitude([0.0, 0.2, end - 0.2, end], [0.0, level, level, 0.0]),
                detuning([0.0, end], [0.0, 0.0]),
                phase([0.0, end], [0.0]),
            ],
        )

    (most,) = re.findall(r"at most (\d+\.\d+) µs", _strict(lasting(6.0), spec, "R14"))
    _passes_strict(lasting(float(most)), spec)


# --- spacing minima off the position grid (m1) ------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_spacing_fixes_print_a_grid_value_at_least_the_minimum(seed: int) -> None:
    rng = np.random.default_rng(seed)
    grid = float(rng.choice([0.05, 0.03, 0.02, 0.04]))
    register_minimum = float(rng.uniform(4.0, 6.0))
    local_minimum = register_minimum + float(rng.uniform(0.5, 2.0))
    spec = spec_with(
        {
            "geometry.position_resolution": grid,
            "geometry.min_spacing": register_minimum,
            "analog.rydberg_local.min_spacing": local_minimum,
        },
        device_id="odd",
    )

    def pair(distance: float, weights: list[float] | None = None) -> ScheduleData:
        return schedule(positions=[[0.0, 0.0], [distance, 0.0]], weights=weights, device="odd")

    below = grid_inside(register_minimum, grid, upper=True) - grid
    (apart,) = re.findall(r"at least (\d+\.\d+) µm apart", _fix(check(pair(below), spec), "R3"))
    assert float(apart) >= register_minimum
    assert check(pair(float(apart)), spec) == []

    near = grid_inside(local_minimum, grid, upper=True) - grid
    found = check(pair(near, weights=[1.0, 1.0]), spec)
    (apart,) = re.findall(r"at least (\d+\.\d+) µm apart", _fix(found, "R18"))
    assert float(apart) >= local_minimum
    assert check(pair(float(apart), weights=[1.0, 1.0]), spec) == []
    # The rounding margin is built from that grid value: √2 steps more, rounded up.
    margin_fix = spacing_fix(register_minimum, grid, "brought them closer")
    (margin,) = (float(m) for m in MARGIN.findall(margin_fix))
    lowest = grid_inside(register_minimum, grid, upper=False)
    assert lowest + math.sqrt(2) * grid <= margin < lowest + math.sqrt(2) * grid + 1e-3


# --- the rewrite's conditions (m2) --------------------------------------------------------------


def test_the_rewrite_says_when_it_holds_and_can_fail() -> None:
    # Weights [1, 0], Δ = 100, δ = +20: Δ' = Δ + δ = 120 is past |Δ| <= 2π·18 MHz, so the
    # rewrite, followed exactly, breaks R9; the fix says it holds only within Δ's limits.
    base = schedule(weights=[1.0, 0.0])
    times = [0.0, 1.0]
    given = with_channel(
        with_channel(base, detuning(times, [100.0, 100.0])), local(times, [20.0, 20.0])
    )
    fix = _fix(check(given, REF), "R18")
    assert "valid when Δ + δ stays within Δ's limits (R9, R10, and R13 on the union" in fix
    assert "the new weights fit the local map" in fix
    rewritten = replace(
        with_channel(
            with_channel(base, detuning(times, [120.0, 120.0])), local(times, [-20.0, -20.0])
        ),
        local_weights=np.array([0.0, 1.0]),
    )
    assert {v.rule for v in check(rewritten, REF)} == {"R9"}
