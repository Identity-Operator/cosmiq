import math
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError

RAMP = cq.pwl([0.0, 1.0, 2.0], [0.0, 5.0, 0.0])
SWEEP = cq.pwl([0.0, 2.0], [-10.0, 10.0])


def test_global_drive_with_the_default_phase() -> None:
    drive = cq.GlobalDrive(amplitude=RAMP, detuning=SWEEP)
    assert drive.phase == 0.0
    assert drive.amplitude is RAMP


def test_a_phase_value_is_kept_and_checked() -> None:
    assert cq.GlobalDrive(RAMP, SWEEP, phase=1).phase == 1.0
    p = torch.tensor([0.1, 0.2])
    assert cq.GlobalDrive(RAMP, SWEEP, phase=p).phase is p
    with pytest.raises(FormatError, match=r"\[RF\] the phase is nan"):
        cq.GlobalDrive(RAMP, SWEEP, phase=math.nan)
    with pytest.raises(FormatError, match="the phase must be a number or a tensor"):
        cq.GlobalDrive(RAMP, SWEEP, phase="0")  # type: ignore[arg-type]


def test_a_pwc_phase_is_kept() -> None:
    phase = cq.pwc([0.0, 1.0, 2.0], [0.0, math.pi])
    assert cq.GlobalDrive(RAMP, SWEEP, phase=phase).phase is phase


def test_a_constant_phase_becomes_one_pwc_segment() -> None:
    p = torch.tensor(0.3, requires_grad=True)
    phase = cq.GlobalDrive(RAMP, SWEEP, phase=cq.constant(2.0, p)).phase
    assert isinstance(phase, cq.Waveform)
    assert phase.kind == "pwc"
    assert phase.times == (0.0, 2.0)
    assert phase.values[0] is p
    equal_floats = cq.GlobalDrive(RAMP, SWEEP, phase=cq.pwl([0.0, 2.0], [0.5, 0.5])).phase
    assert equal_floats == cq.pwc([0.0, 2.0], [0.5])


@pytest.mark.parametrize(
    "phase",
    [
        cq.pwl([0.0, 2.0], [0.0, 1.0]),
        cq.pwl([0.0, 1.0, 2.0], [1.0, 1.0, 1.0]),
        cq.pwl([0.0, 2.0], [1.0, torch.tensor(1.0)]),
        cq.pwl([0.0, 2.0], [torch.tensor(1.0), torch.tensor(1.0)]),
    ],
)
def test_a_varying_pwl_phase_breaks_r16(phase: cq.Waveform) -> None:
    with pytest.raises(FormatError, match=r"\[R16\] the phase must be piecewise-constant"):
        cq.GlobalDrive(RAMP, SWEEP, phase=phase)


@pytest.mark.parametrize("field", ["amplitude", "detuning"])
def test_amplitude_and_detuning_must_be_pwl(field: str) -> None:
    kwargs: dict[str, Any] = {"amplitude": RAMP, "detuning": SWEEP}
    kwargs[field] = cq.pwc([0.0, 2.0], [1.0])
    with pytest.raises(FormatError, match=rf"\[R16\] the {field} must be piecewise-linear"):
        cq.GlobalDrive(**kwargs)
    kwargs[field] = [0.0, 1.0]
    with pytest.raises(FormatError, match=rf"the {field} must be a Waveform.*got list"):
        cq.GlobalDrive(**kwargs)


def test_local_detuning_stores_weights_as_floats() -> None:
    weights: Any = np.array([1, 0.5, 0])
    local = cq.LocalDetuning(weights=weights, detuning=cq.constant(2.0, -1.0))
    assert local.weights == (1.0, 0.5, 0.0)
    assert all(type(c) is float for c in local.weights)


def test_local_weights_outside_0_1_are_left_to_the_device_check() -> None:
    assert cq.LocalDetuning([2.0, -1.0], cq.constant(2.0, 1.0)).weights == (2.0, -1.0)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (torch.tensor([1.0, 0.0]), "fixed numbers .* not a tensor"),
        ("10", "fixed numbers .* not a tensor or a string"),
        ([], "one weight per atom, got none"),
        ([1.0, math.nan], r"\[RF\] weight 1 is nan"),
        ([1.0, None], "weight 1 must be a number"),
    ],
)
def test_bad_local_weights(weights: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        cq.LocalDetuning(weights, cq.constant(2.0, -1.0))


def test_local_detuning_must_be_pwl() -> None:
    with pytest.raises(FormatError, match=r"\[R16\] the local detuning must be piecewise"):
        cq.LocalDetuning([1.0], cq.pwc([0.0, 1.0], [-1.0]))


def test_drive_combines_the_global_drive_and_the_local_detuning() -> None:
    global_drive = cq.GlobalDrive(RAMP, SWEEP)
    local = cq.LocalDetuning([1.0, 0.0], cq.constant(2.0, -1.0))
    drive = cq.Drive(global_drive, local)
    assert drive.global_drive is global_drive
    assert drive.local_detuning is local
    assert cq.Drive(global_drive).local_detuning is None


def test_drive_checks_its_parts() -> None:
    with pytest.raises(FormatError, match="global_drive must be a GlobalDrive, got Waveform"):
        cq.Drive(RAMP)  # type: ignore[arg-type]
    with pytest.raises(FormatError, match="local_detuning must be a LocalDetuning or None"):
        cq.Drive(cq.GlobalDrive(RAMP, SWEEP), RAMP)  # type: ignore[arg-type]
