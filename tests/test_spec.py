"""The DeviceSpec contract's own validation (lead-owned): limits in order, timing consistent."""

import pytest
from pydantic import ValidationError

from cosmiq.devices import get
from cosmiq.devices._spec import DetuningLimits, LocalDetuningLimits, PhaseLimits, Timing


def test_bundled_devices_pass_the_contract() -> None:
    spec = get("cosmiq-ref-1")
    assert spec.timing.min_segment / spec.timing.clock_period == pytest.approx(13)


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (DetuningLimits, {"min": 1.0, "max": -1.0, "resolution": 1e-6, "slew_max": 1.0}),
        (PhaseLimits, {"min": 0.0, "max": 0.0, "resolution": 1e-6}),
        (
            LocalDetuningLimits,
            {
                "min": 0.0,
                "max": 0.0,
                "resolution": 1e-6,
                "slew_max": 1.0,
                "weight_resolution": 1e-3,
                "max_sites": 1,
                "min_spacing": 5.0,
            },
        ),
    ],
)
def test_a_range_must_be_ordered(model: type, fields: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match="must be below max"):
        model(**fields)


def test_the_minimum_segment_is_a_whole_number_of_clock_periods() -> None:
    assert Timing(clock_period=0.004, min_segment=0.052, max_duration=6.0)
    with pytest.raises(ValidationError, match="whole number of clock periods"):
        Timing(clock_period=0.004, min_segment=0.05, max_duration=6.0)


def test_the_minimum_segment_fits_in_the_longest_program() -> None:
    with pytest.raises(ValidationError, match="must not exceed max_duration"):
        Timing(clock_period=0.004, min_segment=0.008, max_duration=0.004)
