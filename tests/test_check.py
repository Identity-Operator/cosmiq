"""The device check (plan §6, E2): one pass/fail pair per rule, rounding-caused violations,
strict mode, batches, malformed data, and snapshots of the messages."""

import functools
import math
import os
import sys
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from cosmiq import CapabilityError, FormatError, Violation
from cosmiq._wire import ChannelData, ScheduleData
from cosmiq.devices import DeviceSpec, available, check, check_register, get, strictest
from cosmiq.devices._check import check_values, grid_inside
from reference._schedules import (
    amplitude,
    batched,
    channel,
    detuning,
    local,
    phase,
    schedule,
    spec_with,
    with_channel,
)

REF = get("cosmiq-ref-1")
OMEGA_MAX = REF.analog.rydberg_global.amplitude.max
SNAPSHOT = Path(__file__).parent / "reference" / "check_messages.txt"


def rules(violations: list[Violation]) -> list[str]:
    return [v.rule for v in violations]


def unlabelled(data: ScheduleData) -> ScheduleData:
    """`data` targeting no device, for checks against a test spec (a label names the device
    a schedule was checked for, and check refuses another one: N-14)."""
    return replace(data, device=None)


def test_a_compliant_schedule_passes_every_rule() -> None:
    assert check(schedule(), REF) == []
    assert check(schedule(weights=[1.0, 0.5]), REF) == []
    assert check(schedule(), REF, strict=True) == []
    assert check_register(schedule(), REF) == []


def _grid(count: int) -> list[tuple[float, float]]:
    return [(-30.0 + 6.0 * (i % 11), -27.0 + 6.0 * (i // 11)) for i in range(count)]


# Each case breaks one rule (or one side of it). (name, data, spec, expected rules)
Case = tuple[str, Callable[[], ScheduleData], Callable[[], DeviceSpec], list[str]]
CASES: list[Case] = [
    ("RD", lambda: schedule(positions=[[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]]), lambda: REF, ["RD"]),
    ("RF position", lambda: schedule(positions=[[math.nan, 0.0], [6.0, 0.0]]), lambda: REF, ["RF"]),
    (
        "RF value",
        lambda: with_channel(schedule(), amplitude(values=[0.0, math.inf, 10.0, 0.0])),
        lambda: REF,
        ["RF"],
    ),
    (
        "RF time",
        lambda: with_channel(schedule(), detuning(times=[0.0, math.nan])),
        lambda: REF,
        ["RF"],
    ),
    ("RF weight", lambda: schedule(weights=[math.nan, 1.0]), lambda: REF, ["RF"]),
    ("R1", lambda: schedule(positions=_grid(121)), lambda: REF, ["R1"]),
    ("R2 x", lambda: schedule(positions=[[-3.0, 0.0], [37.55, 0.0]]), lambda: REF, ["R2"]),
    ("R2 y", lambda: schedule(positions=[[0.0, -37.55], [0.0, 3.0]]), lambda: REF, ["R2"]),
    ("R3", lambda: schedule(positions=[[0.0, 0.0], [4.75, 0.0]]), lambda: REF, ["R3"]),
    ("R4", lambda: schedule(positions=[[0.0, 0.0], [6.01, 0.0]]), lambda: REF, ["R4"]),
    (
        "R6",
        lambda: with_channel(schedule(), amplitude(values=[0.0, 15.08, 15.08, 0.0])),
        lambda: REF,
        ["R6", "R6"],
    ),
    (
        "R7",
        lambda: with_channel(schedule(), amplitude(values=[0.0, -1.0, 10.0, 0.0])),
        lambda: REF,
        ["R7"],
    ),
    (
        "R8",
        lambda: with_channel(schedule(), amplitude(values=[1.0, 10.0, 10.0, 2.0])),
        lambda: REF,
        ["R8", "R8"],
    ),
    (
        "R9 max",
        lambda: with_channel(schedule(), detuning(values=[-10.0, 113.098])),
        lambda: REF,
        ["R9"],
    ),
    (
        "R9 min",
        lambda: with_channel(schedule(), detuning(values=[-113.098, 0.0])),
        lambda: REF,
        ["R9"],
    ),
    (
        "R10 amplitude",
        lambda: with_channel(schedule(), amplitude([0.0, 0.052, 0.9, 1.0], [0.0, 15.0, 15.0, 0.0])),
        lambda: REF,
        ["R10"],
    ),
    (
        "R10 detuning",
        lambda: with_channel(schedule(), detuning([0.0, 0.06, 1.0], [-100.0, 100.0, 100.0])),
        lambda: REF,
        ["R10"],
    ),
    (
        "R10 local",
        lambda: with_channel(
            schedule(weights=[1.0, 0.0]), local([0.0, 0.06, 1.0], [0.0, -100.0, 0.0])
        ),
        lambda: REF,
        ["R10"],
    ),
    (
        "R11",
        lambda: with_channel(schedule(), amplitude(values=[0.0, 10.0005, 10.0, 0.0])),
        lambda: REF,
        ["R11"],
    ),
    (
        "R11 phase",
        lambda: with_channel(schedule(), phase(values=[0.0, 0.5000004])),
        lambda: REF,
        ["R11"],
    ),
    (
        "R12",
        lambda: with_channel(schedule(), amplitude(times=[0.0, 0.101, 0.9, 1.0])),
        lambda: REF,
        ["R12"],
    ),
    (
        "R13",
        lambda: with_channel(schedule(), amplitude([0.0, 0.048, 0.9, 1.0], [0.0, 5.0, 5.0, 0.0])),
        lambda: REF,
        ["R13"],
    ),
    (
        "R14",
        lambda: schedule(
            channels=[
                amplitude([0.0, 0.1, 5.0, 5.104]),
                detuning([0.0, 5.104]),
                phase([0.0, 5.104], [0.0]),
            ]
        ),
        lambda: REF,
        ["R14"],
    ),
    (
        "R15",
        lambda: with_channel(schedule(), detuning(times=[0.0, 0.996])),
        lambda: REF,
        ["R15"],
    ),
    (
        "R16 phase",
        lambda: with_channel(schedule(), channel("phase", [0.0, 1.0], [0.0, 0.0], kind="pwl")),
        lambda: REF,
        ["R16"],
    ),
    (
        "R16 amplitude",
        lambda: with_channel(
            schedule(), channel("amplitude", [0.0, 0.5, 1.0], [0.0, 0.0], kind="pwc")
        ),
        lambda: REF,
        ["R16"],
    ),
    ("R17", lambda: with_channel(schedule(), phase(values=[0.0, 50.001])), lambda: REF, ["R17"]),
    ("R17 min", lambda: with_channel(schedule(), phase(values=[-50.5, 0.0])), lambda: REF, ["R17"]),
    ("R18 weight range", lambda: schedule(weights=[1.5, -0.5]), lambda: REF, ["R18", "R18"]),
    ("R18 weight grid", lambda: schedule(weights=[0.0005, 1.0]), lambda: REF, ["R18"]),
    (
        "R18 positive",
        lambda: with_channel(schedule(weights=[1.0, 0.0]), local(values=[0.0, 1.0, 1.0, 0.0])),
        lambda: REF,
        ["R18", "R18"],
    ),
    (
        "R18 min",
        lambda: unlabelled(
            with_channel(
                schedule(weights=[1.0, 0.0]),
                local([0.0, 0.2, 0.8, 1.0], [0.0, -113.098, -113.098, 0.0]),
            )
        ),
        lambda: spec_with({"analog.rydberg_local.slew_max": 2000.0}),
        ["R18", "R18"],
    ),
    (
        "R18 sites",
        lambda: unlabelled(schedule(weights=[1.0, 0.5])),
        lambda: spec_with({"analog.rydberg_local.max_sites": 1}),
        ["R18"],
    ),
    (
        "R18 spacing",
        lambda: unlabelled(schedule(weights=[1.0, 0.5])),
        lambda: spec_with({"analog.rydberg_local.min_spacing": 8.0}),
        ["R18"],
    ),
    (
        "RT start",
        lambda: with_channel(schedule(), amplitude(times=[0.004, 0.1, 0.9, 1.0])),
        lambda: REF,
        ["RT"],
    ),
    (
        "RT order",
        lambda: with_channel(schedule(), amplitude(times=[0.0, 0.5, 0.5, 1.0])),
        lambda: REF,
        ["RT"],
    ),
]


@pytest.mark.parametrize(("name", "data", "spec", "expected"), CASES, ids=[c[0] for c in CASES])
def test_each_rule_rejects_a_violating_schedule(
    name: str,
    data: Callable[[], ScheduleData],
    spec: Callable[[], DeviceSpec],
    expected: list[str],
) -> None:
    del name
    found = check(data(), spec())
    assert rules(found) == expected
    for violation in found:
        assert violation.device == spec().ref
        assert violation.message
        assert violation.fix
        assert violation.envelope == "target"
        assert violation.caused_by_rounding is False


def test_the_spacing_rule_of_the_local_map_passes_when_one_site_is_addressed() -> None:
    spec = spec_with({"analog.rydberg_local.min_spacing": 8.0})
    assert check(unlabelled(schedule(weights=[1.0, 0.0])), spec) == []
    assert check(unlabelled(schedule(weights=[1.0, 0.5])), spec)[0].atoms == (0, 1)


def test_value_violations_say_where_and_how_much() -> None:
    data = with_channel(schedule(), amplitude(values=[0.0, 15.08, 10.0, 0.0]))
    (violation,) = check(data, REF)
    assert violation.rule == "R6"
    assert violation.field == "analog.rydberg_global.amplitude.max"
    assert violation.channel == "amplitude"
    assert violation.index == 1
    assert (violation.t_start, violation.t_end) == (0.1, 0.1)
    assert violation.batch_index == 0
    assert violation.value == 15.08
    assert violation.limit == OMEGA_MAX
    assert violation.unit == "rad/µs"
    # The MHz parts get the digits that tell the value from the limit (2.400 would hide it).
    assert "15.080 rad/µs (2π·2.4001 MHz) (exactly 15.08)" in violation.message
    assert "maximum 15.080 rad/µs (2π·2.4000 MHz) (exactly 15.079644737231007)" in (
        violation.message
    )
    # N-9: the fix names the grid value inside the limit exactly, and its MHz form rounds
    # back onto it (2π·2.39989 MHz is 15.07893 rad/µs, which the 0.001 grid makes 15.079).
    assert "at most 15.079 rad/µs (2π·2.39989 MHz)" in str(violation.fix)


def test_pwc_violations_carry_the_segment_window() -> None:
    (violation,) = check(with_channel(schedule(), phase(values=[0.0, 50.001])), REF)
    assert (violation.index, violation.t_start, violation.t_end) == (1, 0.5, 1.0)
    assert violation.unit == "rad"
    pwc_amplitude = channel("amplitude", [0.0, 0.5, 1.0], [1.0, 0.0], kind="pwc")
    found = check(with_channel(schedule(), pwc_amplitude), REF)
    assert rules(found) == ["R16", "R8"]
    assert (found[1].t_start, found[1].t_end) == (0.0, 0.5)


def test_register_rules_name_the_atoms() -> None:
    (violation,) = check(schedule(positions=[[0.0, 0.0], [4.75, 0.0]]), REF)
    assert violation.atoms == (0, 1)
    assert violation.value == pytest.approx(4.75)
    assert violation.limit == 4.8
    assert violation.unit == "µm"
    (outside,) = check_register(schedule(positions=[[-3.0, 0.0], [37.55, 0.0]]), REF)
    assert (outside.rule, outside.atoms, outside.field) == ("R2", (1,), "geometry.half_width")
    assert outside.value == 37.55
    assert check_register(schedule(positions=[[0.0, 0.0], [37.5, -37.5]]), REF) == []


def test_r5_trap_layouts_raise() -> None:
    spec = spec_with({"geometry.requires_layout": True})
    with pytest.raises(CapabilityError, match="trap layout"):
        check(unlabelled(schedule()), spec)
    with pytest.raises(CapabilityError, match="trap layout"):
        check_register(unlabelled(schedule()), spec)


def test_a_local_detuning_needs_a_device_with_one() -> None:
    spec = spec_with({"analog.rydberg_local": None})
    assert check(unlabelled(schedule()), spec) == []
    too_strong = with_channel(unlabelled(schedule()), amplitude(values=[0.0, 15.08, 10.0, 0.0]))
    assert rules(check(too_strong, spec)) == ["R6"]
    with pytest.raises(CapabilityError, match="no local detuning map"):
        check(unlabelled(schedule(weights=[1.0, 0.0])), spec)


def test_rounding_caused_violations_are_marked() -> None:
    before = with_channel(schedule(), amplitude(values=[0.0, OMEGA_MAX, OMEGA_MAX, 0.0]))
    after = with_channel(schedule(), amplitude(values=[0.0, 15.08, 15.08, 0.0]))
    assert check(before, REF) != []  # off the 0.001 grid, so R11
    found = check(after, REF, rounded_from=before)
    assert rules(found) == ["R6", "R6"]
    assert all(v.caused_by_rounding for v in found)
    assert "before discretisation" in found[0].message
    assert "caused by discretisation" in found[0].message


def test_a_segment_that_rounding_shortens() -> None:
    # 0.502 and 0.554 µs are 125.5 and 138.5 clock periods: round-half-even takes the first
    # up and the second down, so a 52 ns segment becomes 48 ns.
    before = with_channel(schedule(), detuning([0.0, 0.502, 0.554, 1.0], [0.0, 0.0, 1.0, 1.0]))
    after = with_channel(schedule(), detuning([0.0, 0.504, 0.552, 1.0], [0.0, 0.0, 1.0, 1.0]))
    assert rules(check(before, REF)) == ["R12", "R12"]  # off the clock, but no R13
    found = [v for v in check(after, REF, rounded_from=before) if v.rule == "R13"]
    assert len(found) == 1
    assert found[0].caused_by_rounding
    assert found[0].value == pytest.approx(0.048)


def test_breakpoints_that_rounding_merges_say_how_to_avoid_it() -> None:
    # 0.5 and 0.502 µs are 125 and 125.5 clock periods: both round to 0.5.
    before = with_channel(
        schedule(), amplitude([0.0, 0.1, 0.5, 0.502, 1.0], [0.0, 5.0, 5.0, 4.0, 0.0])
    )
    after = with_channel(
        schedule(), amplitude([0.0, 0.1, 0.5, 0.5, 1.0], [0.0, 5.0, 5.0, 4.0, 0.0])
    )
    (merged,) = [v for v in check(after, REF, rounded_from=before) if v.rule == "RT"]
    assert merged.caused_by_rounding
    # N-11: one clock period apart isn't enough (0.502 and 0.506 both round to 0.504), so the
    # fix names the clock and a margin of the minimum segment plus one period.
    assert merged.fix == (
        "rounding onto the 0.004 µs clock made them meet: put the breakpoints on the clock "
        "first, at least 0.052 µs (13 clock periods) apart, or keep them at least 0.056 µs "
        "apart before rounding (rounding moves a time by at most half a clock period)"
    )
    (given,) = check(after, REF)  # the same merge, typed in: no rounding to blame
    assert given.fix is not None
    assert given.fix.startswith("breakpoint times must increase")
    assert "at least 0.052 µs (13 clock periods) apart for R13" in given.fix


def test_a_violation_present_before_rounding_is_not_blamed_on_it() -> None:
    before = with_channel(schedule(), amplitude([0.0, 0.05, 0.9, 1.0], [0.0, 5.0, 5.0, 0.0]))
    after = with_channel(schedule(), amplitude([0.0, 0.048, 0.9, 1.0], [0.0, 5.0, 5.0, 0.0]))
    (violation,) = check(after, REF, rounded_from=before)
    assert violation.rule == "R13"
    assert violation.caused_by_rounding is False
    assert "(it was 0.050 µs before discretisation)" in violation.message


def test_rounding_notes_cover_every_measured_quantity() -> None:
    def build(x: float, gap: float, ramp: float, end: float) -> ScheduleData:
        return schedule(
            positions=[[-3.0, 0.0], [x, 0.0], [x - gap, 0.0]],
            channels=[
                amplitude([0.0, ramp, end - 0.1, end], [0.0, 15.08, 15.0, 0.0]),
                detuning([0.0, end]),
                channel("phase", [0.0, end], [0.0, 0.0], kind="pwl"),
            ],
        )

    before = build(37.53, 4.77, 0.0745, 5.103)
    after = build(37.55, 4.75, 0.072, 5.104)
    found = check(after, REF, rounded_from=before)
    assert rules(found) == ["R2", "R3", "R6", "R10", "R16", "R14"]
    notes = {v.rule: v.message for v in found}
    assert "(it was 37.530 µm before discretisation)" in notes["R2"]
    assert "(it was 4.770 µm before discretisation)" in notes["R3"]
    assert "before discretisation" not in notes["R6"]  # the same value before and after
    assert "rad/µs² (2π·" in notes["R10"].split("(it was")[1]
    assert "(it was 5.103 µs before discretisation)" in notes["R14"]
    assert not any(v.caused_by_rounding for v in found)


def test_local_rules_skip_spacing_when_positions_are_not_2d() -> None:
    data = unlabelled(schedule(positions=[[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]], weights=[1.0, 1.0]))
    assert rules(check(data, spec_with({"analog.rydberg_local.min_spacing": 8.0}))) == ["RD"]


def test_a_label_for_another_device_is_refused() -> None:
    # N-14: a label names the device a schedule was checked for; checking it against another
    # device's limits would let the label claim a check that never ran.
    other = spec_with({})
    with pytest.raises(FormatError, match="labelled for 'cosmiq-ref-1', but spec is 'test-device'"):
        check(schedule(), other)
    with pytest.raises(FormatError, match="labelled for 'cosmiq-ref-1'"):
        check_register(schedule(), other)
    with pytest.raises(FormatError, match="labelled for 'cosmiq-ref-1'"):
        check_values(schedule(), other)
    assert check(unlabelled(schedule()), other) == []
    assert check(replace(schedule(), device="test-device"), other) == []
    # Another capabilities version of the same device is a re-check, not another device.
    assert check(replace(schedule(), capabilities_version="1.0.0"), REF) == []


def test_rounded_from_must_match_the_structure() -> None:
    other = with_channel(schedule(), detuning([0.0, 0.5, 1.0], [0.0, 0.0, 0.0]))
    with pytest.raises(FormatError, match="same structure"):
        check(schedule(), REF, rounded_from=other)


def test_strict_mode_checks_the_strict_envelope_too() -> None:
    wide = spec_with({"analog.rydberg_global.amplitude.max": 30.0})
    data = with_channel(unlabelled(schedule()), amplitude(values=[0.0, 20.0, 20.0, 0.0]))
    assert check(data, wide) == []
    found = check(data, wide, strict=True)
    assert rules(found) == ["R6", "R6"]
    assert {v.envelope for v in found} == {"strict"}
    assert {v.device for v in found} == {"cosmiq-strict@2.0.0"}
    assert found[0].message.startswith("strict envelope: ")
    # A violation the target already reports isn't repeated for the envelope.
    both = with_channel(unlabelled(schedule()), amplitude(values=[0.0, 40.0, 10.0, 0.0]))
    assert [(v.rule, v.envelope) for v in check(both, wide, strict=True)] == [
        ("R6", "target"),
        ("R10", "target"),
    ]


def test_a_value_broken_in_every_batch_row_is_reported_once() -> None:
    two = batched(schedule(), 2)
    fixed = amplitude(values=[[0.0, 15.08, 10.0, 0.0], [0.0, 15.08, 10.0, 0.0]])
    (violation,) = check(with_channel(two, fixed), REF)
    assert violation.batch_index is None
    assert "every batch row" in violation.message
    varying = amplitude(values=[[0.0, 15.08, 10.0, 0.0], [0.0, 15.081, 10.0, 0.0]])
    found = check(with_channel(two, varying), REF)
    assert [v.batch_index for v in found] == [0, 1]
    assert "(batch row 1)" in found[1].message
    some = amplitude(values=[[0.0, 15.08, 10.0, 0.0], [0.0, 10.0, 10.0, 0.0]])
    (only,) = check(with_channel(two, some), REF)
    assert only.batch_index == 0


def test_a_batch_of_two_needs_every_channel_batched() -> None:
    data = with_channel(schedule(), amplitude(values=[[0.0, 1.0, 1.0, 0.0]] * 2))
    with pytest.raises(FormatError, match="detuning: values must be"):
        check(data, REF)


def test_non_finite_values_skip_the_other_rules() -> None:
    nan_end = schedule(
        channels=[
            amplitude([0.0, 0.1, 0.9, math.nan]),
            detuning([0.0, math.nan]),
            phase([0.0, 0.5, math.nan]),
        ]
    )
    assert rules(check(nan_end, REF)) == ["RF", "RF", "RF"]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (schedule(positions=np.zeros((0, 2))), "N >= 1"),
        (schedule(positions=np.zeros(2)), "N >= 1"),
        (schedule(labels=["a"]), "2 positions but 1 labels"),
        (replace(schedule(), batch_size=0), "batch_size"),
        (schedule(channels=[amplitude(), detuning()]), "missing channels: phase"),
        (
            ScheduleData(
                np.zeros((1, 2)),
                ("a",),
                {**schedule().channels, "phase": replace(phase(), name="detuning")},
                None,
                None,
                1,
            ),
            "misnamed",
        ),
        (with_channel(schedule(), replace(amplitude(), kind="spline")), "kind must be"),  # type: ignore[arg-type]
        (with_channel(schedule(), amplitude(times=[0.0, 1.0])), "needs 4 times"),
        (with_channel(schedule(), channel("phase", [0.0, 1.0], [0.0, 0.0])), "needs 3 times"),
        (with_channel(schedule(), channel("detuning", [0.0], [0.0])), "at least 2"),
        (with_channel(schedule(), replace(amplitude(), free=(True,))), "free has 1"),
        (with_channel(schedule(), replace(amplitude(), values=np.zeros(4))), "values must be"),
        (replace(schedule(weights=[1.0, 0.0]), local_weights=None), "exactly when"),
        (replace(schedule(), local_weights=np.ones(2)), "exactly when"),
        (replace(schedule(weights=[1.0, 0.0]), local_weights=np.ones(3)), "local_weights must be"),
    ],
)
def test_malformed_data_raises_format_error(data: ScheduleData, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        check(data, REF)


def test_check_register_reads_only_the_register() -> None:
    broken = with_channel(schedule(), amplitude(values=[0.0, 99.0, 99.0, 0.0]))
    assert check_register(broken, REF) == []
    with pytest.raises(FormatError, match="labels"):
        check_register(schedule(labels=["a"]), REF)


def test_every_violation_field_is_filled_for_value_rules() -> None:
    (violation,) = check(with_channel(schedule(), detuning(values=[-10.0, 113.098])), REF)
    for item in fields(Violation):
        if item.name not in ("atoms", "parameters", "caused_by_rounding"):
            assert getattr(violation, item.name) is not None, item.name


# --- message snapshots (E2) -------------------------------------------------------------------


def _render() -> str:
    lines: list[str] = []
    for name, data, spec, _ in CASES:
        lines.append(f"## {name}")
        lines.extend(str(v) for v in check(data(), spec()))
    lines.append("## rounding")
    before = with_channel(schedule(), amplitude(values=[0.0, OMEGA_MAX, OMEGA_MAX, 0.0]))
    after = with_channel(schedule(), amplitude(values=[0.0, 15.08, 15.08, 0.0]))
    lines.extend(str(v) for v in check(after, REF, rounded_from=before))
    return "\n".join(lines) + "\n"


def test_the_messages_match_the_snapshot() -> None:
    text = _render()
    if os.environ.get("COSMIQ_UPDATE_SNAPSHOTS") == "1":  # pragma: no cover
        SNAPSHOT.write_text(text, encoding="utf-8")
        print(f"updated {SNAPSHOT}", file=sys.stderr)
    assert text == SNAPSHOT.read_text(encoding="utf-8"), (
        "messages changed; rerun with COSMIQ_UPDATE_SNAPSHOTS=1 and review the diff"
    )


def test_channel_data_is_what_the_fixtures_build() -> None:
    built = amplitude()
    assert isinstance(built, ChannelData)
    assert built.values.shape == (1, 4)


def test_check_takes_a_schedule_or_its_data() -> None:
    # E-M5: a Schedule is checked as its to_data(), as the exporters take it; anything else
    # is a TypeError that says what was expected.
    from cosmiq import Schedule

    good = Schedule.from_data(schedule(weights=[1.0, 0.5]))
    assert check(good, REF) == []
    assert check_register(good, REF) == []
    strong = Schedule.from_data(
        with_channel(schedule(), amplitude(values=[0.0, 15.08, 15.08, 0.0]))
    )
    found = check(strong, REF, rounded_from=strong)
    assert rules(found) == ["R6", "R6"]
    assert found == check(strong.to_data(), REF, rounded_from=strong.to_data())
    assert check_register(strong, REF, rounded_from=strong) == []
    with pytest.raises(TypeError, match="data must be a Schedule or a ScheduleData, not int"):
        check(3, REF)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="positions_and_labels must be a Schedule or a"):
        check_register("schedule", REF)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="rounded_from must be a Schedule or a ScheduleData"):
        check(good, REF, rounded_from=[])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="spec must be a DeviceSpec, not str"):
        check(good, "cosmiq-ref-1")  # type: ignore[arg-type]


def test_the_check_module_imports_no_torch() -> None:
    # D25: a GPU box re-runs this module at lease time on the wire model, with numpy only.
    import ast

    import cosmiq.devices._check as module

    tree = ast.parse(Path(str(module.__file__)).read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        str(node.module).split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert "torch" not in imported
    allowed = {"functools", "math", "collections", "dataclasses", "typing", "numpy", "cosmiq"}
    assert imported <= allowed


def test_a_violation_without_a_fix_prints_one_line() -> None:
    assert str(Violation("R1", "too many atoms")) == "[R1] too many atoms"


# --- check_values, strict registers, and the fast pass ------------------------------------------

STATIC = {"RD", "R1", "R2", "R3", "R4", "RT", "R12", "R13", "R14", "R15"}


@pytest.mark.parametrize(("name", "data", "spec", "expected"), CASES, ids=[c[0] for c in CASES])
def test_values_mode_skips_exactly_the_static_rules(
    name: str,
    data: Callable[[], ScheduleData],
    spec: Callable[[], DeviceSpec],
    expected: list[str],
) -> None:
    found = rules(check_values(data(), spec()))
    static = name.startswith(("RF position", "RF time", "RF weight", "R18 weight", "R18 sites"))
    static = static or name.startswith("R18 spacing") or set(expected) <= STATIC
    assert found == ([] if static else expected)


def test_values_mode_still_measures_slew_and_skips_layouts() -> None:
    data = with_channel(schedule(), amplitude([0.0, 0.052, 0.9, 1.0], [0.0, 15.0, 15.0, 0.0]))
    assert rules(check_values(data, REF)) == ["R10"]
    layout = spec_with({"geometry.requires_layout": True})
    assert check_values(unlabelled(schedule()), layout) == []


def test_check_register_in_strict_mode() -> None:
    wide = spec_with({"geometry.min_spacing": 4.0})
    close = unlabelled(schedule(positions=[[0.0, 0.0], [4.5, 0.0]]))
    assert check_register(close, wide) == []
    (violation,) = check_register(close, wide, strict=True)
    assert (violation.rule, violation.envelope) == ("R3", "strict")
    assert violation.device == "cosmiq-strict@2.0.0"
    assert check_register(close, REF, strict=True)[0].envelope == "target"  # same limits
    tighter = spec_with({"geometry.min_spacing": 6.0})
    assert [v.envelope for v in check_register(close, tighter, strict=True)] == ["target"]


def test_check_register_marks_what_rounding_caused() -> None:
    # q1 is 4.8027 µm from q0 before rounding, 4.776 µm after; q2 is outside both times.
    before = schedule(positions=[[0.0, 0.0], [4.774, 0.524], [37.53, 9.0]])
    after = schedule(positions=[[0.0, 0.0], [4.75, 0.5], [37.55, 9.0]])
    found = check_register(after, REF, rounded_from=before)
    assert [(v.rule, v.caused_by_rounding) for v in found] == [("R2", False), ("R3", True)]
    assert "(it was 37.530 µm before discretisation)" in found[0].message
    assert "(it was 4.803 µm (exactly 4.80267" in found[1].message
    assert "at least 4.871 µm apart before rounding" in str(found[1].fix)  # 4.8 + √2·0.05
    assert "caused by discretisation" in found[1].message
    with pytest.raises(FormatError, match="same atoms"):
        check_register(after, REF, rounded_from=schedule())


def test_the_strict_envelope_skips_the_grids() -> None:
    # A target on a 6 ns clock and a 0.002 rad/µs Ω grid, against bundled devices on 4 ns and
    # 0.001: its grid values aren't on theirs, which strict mode mustn't hold against it.
    six = spec_with(
        {
            "timing.clock_period": 0.006,
            "timing.min_segment": 0.054,
            "analog.rydberg_global.amplitude.resolution": 0.002,
            "analog.rydberg_global.amplitude.max": 20.0,
            "geometry.position_resolution": 0.03,
        },
        device_id="six-ns",
    )
    data = schedule(
        device=None,
        positions=[[-3.03, 0.0], [3.03, 0.0]],
        channels=[
            amplitude([0.0, 0.102, 0.9, 1.002], [0.0, 10.002, 10.002, 0.0]),
            detuning([0.0, 1.002]),
            phase([0.0, 0.498, 1.002]),
        ],
        weights=[1.0, 0.5],
    )
    data = with_channel(data, local([0.0, 0.198, 0.804, 1.002]))
    assert check(data, six) == []
    assert check(data, six, strict=True) == []  # the envelope is 4 ns, but grids are skipped
    assert check_register(data, six, strict=True) == []
    strong = with_channel(data, amplitude([0.0, 0.102, 0.9, 1.002], [0.0, 16.0, 16.0, 0.0]))
    assert [(v.rule, v.envelope) for v in check(strong, six, strict=True)] == [
        ("R6", "strict"),
        ("R6", "strict"),
    ]
    assert check_values(strong, six, strict=True) != []


def _slow(data: ScheduleData, spec: DeviceSpec, static: bool, grids: bool) -> list[Violation]:
    from cosmiq.devices import _check

    return _check._check_one(data, spec, "target", None, static, grids)


@pytest.mark.parametrize(("static", "grids"), [(True, True), (False, True), (True, False)])
def test_the_fast_pass_agrees_with_the_detailed_one(static: bool, grids: bool) -> None:
    from cosmiq.devices._check import _passes

    sites = spec_with({"analog.rydberg_local.max_sites": 1})
    samples = [(c[1](), c[2]()) for c in CASES]
    samples += [(schedule(), REF), (schedule(weights=[1.0, 0.5]), REF), (schedule(), sites)]
    samples += [(schedule(weights=[1.0, 0.0]), sites)]
    rng = np.random.default_rng(1)
    base = schedule(weights=[1.0, 0.5])
    for _ in range(300):
        times = np.sort(rng.choice(np.arange(1, 250), size=2, replace=False)) * 0.004
        noisy = rng.random() < 0.3
        amp = [0.0, *np.round(rng.uniform(-0.5, 16.0, 2), 3), 0.0]
        if noisy:
            amp[1] += 1e-4
        if rng.random() < 0.2:
            amp[0] = 0.5
        data = with_channel(base, amplitude([0.0, *times, 1.0], amp))
        data = with_channel(data, detuning(values=np.round(rng.uniform(-130, 130, 2), 6).tolist()))
        data = with_channel(data, phase(values=np.round(rng.uniform(-55, 55, 2), 6).tolist()))
        dip = np.round(rng.uniform(-130.0, 2.0), 6)
        data = with_channel(data, local(values=[0.0, dip, dip, 0.0]))
        if rng.random() < 0.3:
            data = with_channel(data, detuning(times=[0.0, 1.0 - 0.004 * int(rng.integers(0, 2))]))
        positions = np.round(rng.uniform(-40, 40, (2, 2)), 2)
        weights = np.round(rng.uniform(-0.2, 1.2, 2), 3)
        data = replace(data, positions=positions, local_weights=weights)
        samples.append((data, REF))
    agree = [(_passes(d, s, static, grids), _slow(d, s, static, grids) == []) for d, s in samples]
    assert all(fast == slow for fast, slow in agree)
    assert {fast for fast, _ in agree} == {True, False}


_OFFSETS = (1e-12, 1e-9, 1e-7, 1e-5)


def _near(rng: np.random.Generator, low: float, high: float, step: float, snap: bool) -> float:
    """Mostly inside [low, high] or at a limit (on the grid when `snap`); sometimes 1e-12 to
    1e-5 (relative) to either side of a limit."""
    r = rng.random()
    if r < 0.05:
        limit = high if rng.random() < 0.5 else low
        offset = float(rng.choice(_OFFSETS)) * max(1.0, abs(limit))
        return limit + offset * float(rng.choice((-1.0, 1.0)))
    if r < 0.35:  # a limit itself, or on the grid the value nearest it inside
        upper = r < 0.2
        limit = high if upper else low
        return grid_inside(limit, step, upper=upper) if snap else limit
    value = float(rng.uniform(low, high))
    return round(value / step) * step if snap else value


@functools.cache
def _limit_cases() -> tuple[tuple[ScheduleData, DeviceSpec], ...]:
    """E-m9: schedules at the edges of every limit, on every bundled device, the strict
    envelope and one with another clock and grids; batches of 1 to 3, and durations up to
    a little past the maximum. Most break one rule or none, so a rule the fast pass missed
    would show."""
    six = spec_with(
        {
            "timing.clock_period": 0.006,
            "timing.min_segment": 0.054,
            "analog.rydberg_global.amplitude.resolution": 0.002,
            "analog.rydberg_global.amplitude.max": 20.0,
            "geometry.position_resolution": 0.03,
        },
        device_id="six-ns",
    )
    specs = [get(name) for name in available()] + [strictest(), six]
    rng = np.random.default_rng(7)
    out = []
    for _ in range(400):
        spec = specs[int(rng.integers(len(specs)))]
        drive, timing, clock = spec.analog.rydberg_global, spec.timing, spec.timing.clock_period
        batch, snap = int(rng.integers(1, 4)), bool(rng.random() < 0.7)
        longest = round(timing.max_duration / clock)
        past = rng.random() < 0.15
        ticks = longest + int(rng.integers(0, 3)) if past else int(rng.integers(120, longest))
        end = ticks * clock
        if rng.random() < 0.05:
            end += float(rng.choice([1e-12, 1e-10, 1e-8, clock / 2]))  # off the clock (R12)
        k, period = int(rng.integers(2, 6)), round(timing.min_segment / clock)
        starts = rng.choice(np.arange(1, ticks // period), size=k - 2, replace=False)
        inner = np.sort(starts) * period * clock
        if k > 2 and rng.random() < 0.1:
            inner[0] = (period - 1) * clock  # one clock period short of the minimum (R13)
        a, d, p = drive.amplitude, drive.detuning, drive.phase
        amp = [
            [0.0, *(_near(rng, 0.0, a.max, a.resolution, snap) for _ in range(k - 2)), 0.0]
            for _ in range(batch)
        ]
        if rng.random() < 0.05:
            amp[0][0] = float(rng.choice([1e-12, 1e-9, a.resolution]))  # not 0 at the start (R8)
        det = [
            [_near(rng, d.min, d.max, d.resolution, snap) for _ in range(2)] for _ in range(batch)
        ]
        ph = [
            [_near(rng, p.min, p.max, p.resolution, snap) for _ in range(2)] for _ in range(batch)
        ]
        mid = int(rng.integers(period, ticks - period)) * clock
        stop = end + float(rng.choice([1e-12, clock])) if rng.random() < 0.05 else end  # R15
        data = schedule(
            channels=[
                amplitude([0.0, *inner.tolist(), end], amp),
                detuning([0.0, stop], det),
                phase([0.0, mid, end], ph),
            ]
        )
        weights = None
        site = spec.analog.rydberg_local
        if site is not None and rng.random() < 0.4:
            dips = [
                [0.0, _near(rng, site.min, site.max, site.resolution, snap), 0.0]
                for _ in range(batch)
            ]
            data = with_channel(data, local([0.0, mid, end], dips))
            weights = np.array([_near(rng, 0.0, 1.0, site.weight_resolution, snap) for _ in "ab"])
        g = spec.geometry
        spacing = g.min_spacing + float(rng.choice([0.0, 0.0, 0.5, 1e-9, -1e-9, -1e-6]))
        x0 = _near(rng, -g.half_width, g.half_width - spacing, g.position_resolution, snap)
        positions = np.array([[x0, 0.0], [x0 + spacing, 0.0]])
        data = replace(data, positions=positions, local_weights=weights)
        out.append((batched(data, batch) if batch > 1 else data, spec))
    return tuple(out)


@pytest.mark.parametrize(
    ("static", "grids"), [(True, True), (False, True), (True, False), (False, False)]
)
def test_the_fast_pass_agrees_with_the_detailed_one_at_the_limits(
    static: bool, grids: bool
) -> None:
    from cosmiq.devices._check import _passes

    cases = _limit_cases()
    agree = [(_passes(d, s, static, grids), _slow(d, s, static, grids)) for d, s in cases]
    assert all(fast == (slow == []) for fast, slow in agree)
    passing = sum(fast for fast, _ in agree)
    one_rule = sum(len({v.rule for v in slow}) == 1 for _, slow in agree)
    assert passing > 40  # both answers are common, and so are near misses
    assert one_rule > 60  # (72 to 148 of 400 under D44's limits, depending on the mode)
