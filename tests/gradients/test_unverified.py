"""`cq.gradients.estimate` refuses an unverified emulator (Stage 6c-1, contracts C6, M6,
exit 5): a GradientEstimate carries no report, so the flag would leave no trace
(GE_UNVERIFIED)."""

from typing import Any

import pytest
import torch

import cosmiq as cq
from cosmiq._errors import FormatRefusal
from cosmiq.emulator import EmulationResult, Emulator, density
from cosmiq.gradients import estimate


def program() -> cq.AnalogProgram:
    def pulse(params: Any) -> cq.GlobalDrive:
        omega = params["omega"]
        return cq.GlobalDrive(
            cq.pwl([0.0, 0.08, 0.14, 0.22], [0.0, omega, omega, 0.0]), cq.constant(0.22, 1.0)
        )

    return cq.program(cq.Register.chain(2, 9.0), pulse, {"omega": 12.0}).to_target("cosmiq-ref-1")


def loss(result: EmulationResult) -> torch.Tensor:
    return result.expectations["density"].sum()


def test_estimate_refuses_an_unverified_emulator() -> None:
    hatch = Emulator(observable=density(), unverified="a study")
    for method in ("auto", "adjoint", "spsa"):
        with pytest.raises(cq.FormatError) as info:
            estimate(program(), loss, emulator=hatch, method=method)
        assert isinstance(info.value, FormatRefusal)
        assert info.value.codes == ("GE_UNVERIFIED",)
        assert "a GradientEstimate carries no report; use Emulator.run" in str(info.value)
    found = estimate(program(), loss, emulator=Emulator(observable=density()))
    assert set(found.value) == {name for name, _ in program().named_parameters()}
