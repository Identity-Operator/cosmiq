import math

import pytest

from cosmiq import units
from cosmiq.units import MHz, format_frequency


def test_the_multipliers_convert_into_us_um_and_rad_per_us() -> None:
    assert 250 * units.ns == pytest.approx(0.25)
    assert units.ms == 1e3 * units.us
    assert units.s == 1e6
    assert 50 * units.nm == pytest.approx(0.05 * units.um)
    assert units.m == 1e6
    assert units.rad_per_us == 1.0
    assert MHz == 2 * math.pi
    assert 1000 * units.kHz == pytest.approx(MHz)


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (2.5 * MHz, "15.708 rad/µs (2π·2.500 MHz)"),
        (2.4 * MHz, "15.080 rad/µs (2π·2.400 MHz)"),  # the docstring's example
        (-2.5 * MHz, "-15.708 rad/µs (-2π·2.500 MHz)"),
        (0.0, "0.000 rad/µs (2π·0.000 MHz)"),
        (-0.0, "0.000 rad/µs (2π·0.000 MHz)"),
        (2000.0, "2000.000 rad/µs (2π·318.310 MHz)"),
        (1e-6, "1.000e-06 rad/µs (2π·1.592e-07 MHz)"),
        (2e8, "2.000e+08 rad/µs (2π·3.183e+07 MHz)"),
        (math.inf, "inf rad/µs (2π·inf MHz)"),
        (math.nan, "nan rad/µs (2π·nan MHz)"),
    ],
)
def test_format_frequency_shows_rad_per_us_and_mhz(value: float, text: str) -> None:
    assert format_frequency(value) == text


def test_format_frequency_accepts_ints() -> None:
    assert format_frequency(2) == "2.000 rad/µs (2π·0.318 MHz)"


@pytest.mark.parametrize(
    ("value", "versus", "text"),
    [
        # 15.707 is the largest 0.001 step inside 2π·2.5 MHz: 2π·2.49985 MHz, not 2π·2.500.
        (15.707, 2.5 * MHz, "15.707 rad/µs (2π·2.4998 MHz)"),
        (15.079, 2.4 * MHz, "15.079 rad/µs (2π·2.3999 MHz)"),  # cosmiq-ref-1's, the docstring's
        (2.5 * MHz, 15.707, "15.708 rad/µs (2π·2.5000 MHz)"),
        (15.708, 2.5 * MHz, "15.708 rad/µs (2π·2.50001 MHz)"),
        (-15.708, -2.5 * MHz, "-15.708 rad/µs (-2π·2.50001 MHz)"),
        # Different MHz text already, or the same value, or float noise: three decimals.
        (10.0, 2.5 * MHz, "10.000 rad/µs (2π·1.592 MHz)"),
        (2.5 * MHz, 2.5 * MHz, "15.708 rad/µs (2π·2.500 MHz)"),
        (2.5 * MHz, 2.5 * MHz * (1 + 1e-15), "15.708 rad/µs (2π·2.500 MHz)"),
        (2.5 * MHz, math.nan, "15.708 rad/µs (2π·2.500 MHz)"),
        (1e-6, 1.0000001e-6, "1.000e-06 rad/µs (2π·1.591549e-07 MHz)"),
    ],
)
def test_format_frequency_shows_the_mhz_digits_that_tell_two_values_apart(
    value: float, versus: float, text: str
) -> None:
    assert format_frequency(value, versus=versus) == text
