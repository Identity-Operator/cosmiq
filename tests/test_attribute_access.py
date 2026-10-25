"""The public API as a user reaches it: `import cosmiq as cq`, then attributes only, never
`from cosmiq.formats import ...`. mypy checks this file too, so a lazy subpackage that type
checkers see as a plain `object`, or a Register that won't take a tensor, fails CI."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

import cosmiq as cq

REF = "cosmiq-ref-1"


def _schedule() -> cq.Schedule:
    t = [0.0, 0.248 * cq.units.us, 2.752 * cq.units.us, 3.0 * cq.units.us]
    register = cq.Register(torch.tensor([[-3.05, 0.0], [3.05, 0.0]], dtype=torch.float64))
    program = cq.program(
        register,
        lambda p: cq.GlobalDrive(
            amplitude=cq.pwl(t, [0.0, p["omega"], p["omega"], 0.0]),
            detuning=cq.constant(3.0 * cq.units.us, 0.0),
        ),
        {"omega": 1.5 * cq.units.MHz},
    ).to_target(REF)
    schedule: cq.Schedule = program()
    return schedule


def test_a_register_from_a_tensor() -> None:
    register = cq.Register(torch.tensor([[0.0, 0.0], [6.1, 0.0]], dtype=torch.float64))
    assert register.positions.tolist() == [[0.0, 0.0], [6.1, 0.0]]
    assert cq.Register.from_coordinates(torch.zeros(1, 2)).positions.tolist() == [[0.0, 0.0]]


def test_formats() -> None:
    schedule = _schedule()
    text = cq.formats.dumps(schedule)
    assert json.loads(text)["format"] == "cosmiq.schedule/1"
    loaded = cq.formats.loads(text)
    assert isinstance(loaded, cq.ScheduleData)  # public, so a type checker can narrow to it
    assert cq.formats.digest(loaded) == cq.formats.digest(schedule)
    assert isinstance(loaded.channels["amplitude"], cq.ChannelData)
    assert cq.devices.check(loaded, cq.devices.get(REF)) == []
    spec = cq.devices.get(REF)
    assert cq.formats.loads(cq.formats.dumps(spec)) == spec
    assert cq.formats.schema("schedule")["title"] == "ScheduleDocument"
    assert cq.formats.schema("device")["title"] == "DeviceSpec"


def test_exports() -> None:
    schedule = _schedule()
    pulser = json.loads(cq.export.to_pulser(schedule))
    assert pulser["register"] == [
        {"name": "q0", "x": -3.05, "y": 0.0},
        {"name": "q1", "x": 3.05, "y": 0.0},
    ]
    ahs = cq.export.to_braket_ahs(schedule)
    assert ahs["setup"]["ahs_register"]["sites"] == [[-3.05e-06, 0.0], [3.05e-06, 0.0]]
    labels = np.array([[cq.results.GROUND, cq.results.RYDBERG, cq.results.LOST]], np.uint8)
    shots = cq.results.Shots(labels, pre=np.ones((1, 3), np.uint8))
    assert cq.export.shots_to_braket_bits(shots, loss="fold") == {
        "pre_sequence": [[1, 1, 1]],
        "post_sequence": [[1, 0, 0]],
    }
    with pytest.raises(cq.CapabilityError, match="lost during the sequence"):
        cq.export.shots_to_braket_bits(shots)


def test_devices_units_and_conventions() -> None:
    assert REF in cq.devices.available()
    spec = cq.devices.get(REF)
    assert cq.devices.check(_schedule().to_data(), spec, strict=True) == []
    assert cq.devices.check(_schedule(), spec, strict=True) == []  # a Schedule, as is
    assert cq.devices.check_register(_schedule(), spec) == []
    assert cq.devices.strictest().geometry == spec.geometry
    assert cq.units.MHz == pytest.approx(2 * np.pi)
    shots = cq.results.Shots(np.zeros((1, 1), np.uint8))
    assert shots.conventions_version == cq.conventions.CONVENTIONS.version == "1"


def test_import_cosmiq_leaves_the_lazy_subpackages_unloaded() -> None:
    # cosmiq.devices and cosmiq.units are imported by the program model, so they load anyway.
    lazy = [
        "cosmiq.conventions",
        "cosmiq.emulator",
        "cosmiq.export",
        "cosmiq.formats",
        "cosmiq.results",
    ]
    code = (
        "import sys\nimport cosmiq\n"
        f"print([m for m in {lazy!r} if m in sys.modules])\n"
        "print(cosmiq.formats is sys.modules['cosmiq.formats'])\n"  # loaded on first use
    )
    result = subprocess.run(  # noqa: S603 (our own interpreter and code)
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "[]\nTrue\n"


def test_the_emulator_is_reachable_from_the_top_level() -> None:
    assert cq.Emulator is cq.emulator.Emulator
    assert cq.Emulator().samples_only is False
    with pytest.raises(AttributeError, match="no attribute 'Emulatr'"):
        cq.Emulatr  # noqa: B018
