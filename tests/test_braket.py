"""The Braket export (plan §3, E7, E9), without Braket installed: structure, SI units, the
local-detuning rewrite and its re-check, and the bit conversion. Braket's own parser and
simulator check the same output in tests_upstream/."""

import ast
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cosmiq import (
    CapabilityError,
    ConstraintError,
    FormatError,
    GlobalDrive,
    Register,
    Schedule,
    pwl,
)
from cosmiq.devices import get
from cosmiq.export import shots_to_braket_bits, to_braket_ahs
from cosmiq.export._braket import braket_bits_to_shots
from cosmiq.results import GROUND, LOST, RYDBERG, Shots
from reference._schedules import (
    amplitude,
    batched,
    channel,
    detuning,
    local,
    schedule,
    spec_with,
    with_channel,
)


def _series(field: dict[str, Any]) -> tuple[list[float], list[float]]:
    series = field["time_series"]
    return series["times"], series["values"]


def test_a_program_without_local_detuning() -> None:
    program = to_braket_ahs(schedule())
    assert program["braketSchemaHeader"] == {"name": "braket.ir.ahs.program", "version": "1"}
    assert program["setup"]["ahs_register"] == {
        "sites": [[-3e-6, 0.0], [3e-6, 0.0]],
        "filling": [1, 1],
    }
    (drive,) = program["hamiltonian"]["drivingFields"]
    assert program["hamiltonian"]["localDetuning"] == []
    assert {name: f["pattern"] for name, f in drive.items()} == dict.fromkeys(
        ("amplitude", "phase", "detuning"), "uniform"
    )
    assert _series(drive["amplitude"]) == ([0.0, 1e-7, 9e-7, 1e-6], [0.0, 1e7, 1e7, 0.0])
    assert _series(drive["detuning"]) == ([0.0, 1e-6], [-1e7, 1e7])
    # Braket's phase is piecewise constant over its time points: K edges, K + 1 values.
    assert _series(drive["phase"]) == ([0.0, 5e-7, 1e-6], [0.0, 0.5, 0.5])


def test_si_values_are_clean_decimals() -> None:
    data = with_channel(schedule(), amplitude([0.0, 0.248, 0.752, 1.0], [0.0, 15.079, 15.079, 0.0]))
    (drive,) = to_braket_ahs(data)["hamiltonian"]["drivingFields"]
    assert _series(drive["amplitude"]) == (
        [0.0, 2.48e-7, 7.52e-7, 1e-6],
        [0.0, 1.5079e7, 1.5079e7, 0.0],
    )


def _net(program: dict[str, Any], atom: int, t: float) -> float:
    """Braket's total detuning on an atom: Δ(t) + h·Δ_local(t), in rad/µs."""
    (drive,) = program["hamiltonian"]["drivingFields"]
    times, values = _series(drive["detuning"])
    total = float(np.interp(t * 1e-6, times, values))
    for shift in program["hamiltonian"]["localDetuning"]:
        times, values = _series(shift["magnitude"])
        total += shift["magnitude"]["pattern"][atom] * float(np.interp(t * 1e-6, times, values))
    return total / 1e6


@pytest.mark.parametrize("mode", ["rewrite", "direct"])
def test_both_local_modes_give_every_atom_our_detuning(mode: Any) -> None:
    data = with_channel(
        schedule(weights=[1.0, 0.25]), detuning([0.0, 0.5, 1.0], [-10.0, 3.0, 10.0])
    )
    program = to_braket_ahs(data, local_detuning=mode)
    for t in np.linspace(0.0, 1.0, 41):
        ours = [
            float(np.interp(t, [0.0, 0.5, 1.0], [-10.0, 3.0, 10.0]))
            + c * float(np.interp(t, [0.0, 0.2, 0.8, 1.0], [0.0, -5.0, -5.0, 0.0]))
            for c in (1.0, 0.25)
        ]
        assert [_net(program, i, t) for i in (0, 1)] == pytest.approx(ours, abs=1e-12)


def test_the_rewrite() -> None:
    data = with_channel(
        schedule(weights=[1.0, 0.25]), detuning([0.0, 0.5, 1.0], [-10.0, 3.0, 10.0])
    )
    program = to_braket_ahs(data)
    (drive,) = program["hamiltonian"]["drivingFields"]
    (shift,) = program["hamiltonian"]["localDetuning"]
    times, values = _series(drive["detuning"])
    assert times == [0.0, 2e-7, 5e-7, 8e-7, 1e-6]  # the union of both grids
    assert values == pytest.approx([-1e7, -9.8e6, -2e6, 2.2e6, 1e7])
    assert shift["magnitude"]["pattern"] == [0.0, 0.75]  # h' = 1 - c
    times, values = _series(shift["magnitude"])
    assert values == [0.0, 5e6, 5e6, 0.0]  # Δ_local' = -δ >= 0
    assert all(v >= 0 for v in values)


def test_direct_passes_the_local_detuning_through() -> None:
    (shift,) = to_braket_ahs(schedule(weights=[1.0, 0.5]), local_detuning="direct")["hamiltonian"][
        "localDetuning"
    ]
    assert shift["magnitude"]["pattern"] == [1.0, 0.5]
    assert _series(shift["magnitude"])[1] == [0.0, -5e6, -5e6, 0.0]


def test_the_rewrite_is_rechecked_against_the_global_limits() -> None:
    deep = local([0.0, 0.2, 0.8, 1.0], [0.0, -120.0, -120.0, 0.0])
    data = with_channel(
        with_channel(schedule(weights=[1.0, 0.0]), deep), detuning(values=[-10.0, 10.0])
    )
    with pytest.raises(ConstraintError) as raised:
        to_braket_ahs(data)
    rules = [(v.rule, v.channel) for v in raised.value.violations]
    assert ("R9", "detuning") in rules
    assert all(
        v.message.startswith("after Braket's local-detuning rewrite")
        for v in raised.value.violations
    )
    assert "local_detuning='direct'" in str(raised.value.violations[0].fix)
    assert to_braket_ahs(data, local_detuning="direct")["hamiltonian"]["localDetuning"]
    # An untargeted schedule, or one for a device we don't know, isn't re-checked.
    for device in (None, "my-lab-qpu"):
        untargeted = with_channel(
            with_channel(schedule(weights=[1.0, 0.0], device=device), deep),
            detuning(values=[-10.0, 10.0]),
        )
        assert to_braket_ahs(untargeted)["hamiltonian"]["localDetuning"]


def test_a_spec_rechecks_custom_devices() -> None:
    deep = local([0.0, 0.2, 0.8, 1.0], [0.0, -120.0, -120.0, 0.0])
    data = with_channel(schedule(weights=[1.0, 0.0], device=None), deep)
    data = with_channel(data, detuning(values=[-10.0, 10.0]))
    ref = get("cosmiq-ref-1")
    with pytest.raises(ConstraintError) as raised:
        to_braket_ahs(data, spec=ref)
    assert {v.device for v in raised.value.violations} == {"cosmiq-ref-1@2.0.0"}
    wide = spec_with({"analog.rydberg_global.detuning.min": -300.0}, device_id="my-lab-qpu")
    assert to_braket_ahs(data, spec=wide)["hamiltonian"]["localDetuning"]
    mine = replace(data, device="my-lab-qpu")
    assert to_braket_ahs(mine, spec=wide)["hamiltonian"]["localDetuning"]
    targeted = replace(data, device="cosmiq-ref-1")
    with pytest.raises(ConstraintError):
        to_braket_ahs(targeted)
    # N-14: a label names the device a schedule was checked for, so another device's spec
    # is refused, both ways, rather than winning over it.
    for schedule_for, spec in ((targeted, wide), (mine, ref)):
        with pytest.raises(FormatError, match=r"this schedule targets .* but spec= is"):
            to_braket_ahs(schedule_for, spec=spec)


def test_the_recheck_reads_the_exported_row() -> None:
    rows = batched(schedule(weights=[1.0, 0.0]), 2)
    rows = with_channel(
        rows, local([0.0, 0.2, 0.8, 1.0], [[0.0, -5.0, -5.0, 0.0], [0.0, -120.0, -120.0, 0.0]])
    )
    assert to_braket_ahs(rows, batch_index=0)["hamiltonian"]["localDetuning"]
    with pytest.raises(ConstraintError):
        to_braket_ahs(rows, batch_index=1)


def test_the_union_grid_can_break_the_minimum_segment() -> None:
    near = local([0.0, 0.2, 0.8, 1.0], [0.0, -5.0, -5.0, 0.0])
    data = with_channel(schedule(weights=[1.0, 0.0]), near)
    data = with_channel(data, detuning([0.0, 0.212, 1.0], [-10.0, -9.0, 10.0]))
    with pytest.raises(ConstraintError) as raised:
        to_braket_ahs(data)
    assert [v.rule for v in raised.value.violations] == ["R13"]


def test_rows_and_arguments() -> None:
    rows = batched(schedule(), 2)
    rows = with_channel(rows, amplitude(values=[[0.0, 1.0, 1.0, 0.0], [0.0, 2.0, 2.0, 0.0]]))
    (drive,) = to_braket_ahs(rows, batch_index=1)["hamiltonian"]["drivingFields"]
    assert _series(drive["amplitude"])[1] == [0.0, 2e6, 2e6, 0.0]
    numpy_index = np.int64(1)  # numpy integers work too
    assert to_braket_ahs(rows, batch_index=numpy_index) == to_braket_ahs(rows, batch_index=1)  # type: ignore[arg-type]
    for outside in (2, -1):
        with pytest.raises(FormatError, match=r"outside 0\.\.1"):
            to_braket_ahs(rows, batch_index=outside)
    for wrong in ("0", 1.0, True):
        with pytest.raises(TypeError, match="batch_index must be an int"):
            to_braket_ahs(rows, batch_index=wrong)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exports a Schedule or a ScheduleData, not str"):
        to_braket_ahs("schedule")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="spec must be a DeviceSpec or None, not str"):
        to_braket_ahs(rows, spec="cosmiq-ref-1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'rewrite' or 'direct'"):
        to_braket_ahs(rows, local_detuning="flip")  # type: ignore[arg-type]


def test_what_braket_cant_take() -> None:
    # A hand-built ScheduleData gets the structural checks a Schedule keeps (E-M1).
    pwc_amplitude = channel("amplitude", [0.0, 0.5, 1.0], [0.0, 0.0], kind="pwc")
    with pytest.raises(FormatError, match=r"\[R16\] the amplitude channel must be pwl"):
        to_braket_ahs(with_channel(schedule(), pwc_amplitude))
    with pytest.raises(FormatError, match=r"amplitude: \[RT\] .* must increase strictly"):
        to_braket_ahs(with_channel(schedule(), amplitude(times=[0.0, 0.9, 0.1, 1.0])))
    with pytest.raises(FormatError, match=r"amplitude: \[RT\] .* must start at 0"):
        to_braket_ahs(with_channel(schedule(), amplitude(times=[0.05, 0.1, 0.9, 1.0])))
    with pytest.raises(FormatError, match="'q0' is used twice"):
        to_braket_ahs(schedule(labels=["q0", "q0"]))
    with pytest.raises(FormatError, match="both at"):
        to_braket_ahs(schedule(positions=[[0.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(FormatError, match="finite"):
        to_braket_ahs(with_channel(schedule(), amplitude(values=[0.0, math.nan, 1.0, 0.0])))
    with pytest.raises(FormatError, match="R15"):
        to_braket_ahs(with_channel(schedule(), detuning(times=[0.0, 0.9])))
    with pytest.raises(FormatError, match="RD"):
        to_braket_ahs(schedule(positions=[[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]]))
    with pytest.raises(FormatError, match="local weights must be finite"):
        to_braket_ahs(schedule(weights=[math.nan, 1.0]))


def test_ends_within_float_noise_are_snapped_together() -> None:
    data = with_channel(schedule(), detuning(times=[0.0, 1.0 + 1e-12]))
    (drive,) = to_braket_ahs(data)["hamiltonian"]["drivingFields"]
    ends = {_series(f)[0][-1] for f in drive.values()}
    assert ends == {1e-6}


def test_a_schedule_object_exports() -> None:
    drive = GlobalDrive(
        amplitude=pwl([0.0, 0.5, 1.0], [0.0, 5.0, 0.0]), detuning=pwl([0.0, 1.0], [1.0, 1.0])
    )
    schedule_ = Schedule.from_drive(Register([[0.0, 0.0]]), drive)
    (field,) = to_braket_ahs(schedule_)["hamiltonian"]["drivingFields"]
    assert _series(field["phase"]) == ([0.0, 1e-6], [0.0, 0.0])


# --- shots ----------------------------------------------------------------------------------


def test_labels_become_braket_bits() -> None:
    labels = np.array([[GROUND, RYDBERG], [RYDBERG, RYDBERG]], dtype=np.uint8)
    bits = shots_to_braket_bits(Shots(labels))
    assert bits == {"pre_sequence": [[1, 1], [1, 1]], "post_sequence": [[1, 0], [0, 0]]}
    back = braket_bits_to_shots(bits)
    assert back.labels.tolist() == labels.tolist()


def test_empty_sites_map_exactly() -> None:
    labels = np.array([[GROUND, GROUND], [RYDBERG, GROUND]], dtype=np.uint8)
    pre = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    bits = shots_to_braket_bits(Shots(labels, pre=pre))
    assert bits == {"pre_sequence": [[1, 0], [1, 1]], "post_sequence": [[1, 0], [0, 1]]}
    back = braket_bits_to_shots(bits)
    assert back.labels.tolist() == labels.tolist()
    assert back.pre is not None
    assert back.pre.tolist() == pre.tolist()


def test_images_round_trip_always() -> None:
    labels = np.array([[GROUND, LOST], [RYDBERG, GROUND]], dtype=np.uint8)
    pre = np.ones((2, 2), dtype=np.uint8)
    post = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    bits = shots_to_braket_bits(Shots(labels, pre=pre, post=post), loss="fold")
    assert bits == {"pre_sequence": pre.tolist(), "post_sequence": post.tolist()}
    back = braket_bits_to_shots(bits)
    assert back.post is not None
    assert back.post.tolist() == post.tolist()


def test_a_lost_atom_raises_unless_folded() -> None:
    labels = np.array([[GROUND, LOST], [LOST, GROUND]], dtype=np.uint8)
    with pytest.raises(CapabilityError, match=r"2 atoms were lost .* shot 0, atom 1"):
        shots_to_braket_bits(Shots(labels))
    one = np.array([[GROUND, LOST], [GROUND, GROUND]], dtype=np.uint8)
    with pytest.raises(CapabilityError, match=r"^1 atom was lost .* shot 0, atom 1"):
        shots_to_braket_bits(Shots(one))
    folded = shots_to_braket_bits(Shots(labels), loss="fold")
    assert folded["post_sequence"] == [[1, 0], [0, 1]]  # lost reads as Rydberg
    with pytest.raises(ValueError, match="'error' or 'fold'"):
        shots_to_braket_bits(Shots(labels), loss="drop")  # type: ignore[arg-type]


def test_the_exporters_import_no_upstream_package() -> None:
    import cosmiq.export as package

    for path in Path(str(package.__file__)).parent.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            str(node.module).split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        assert not names & {"pulser", "braket", "scipy"}, path.name
