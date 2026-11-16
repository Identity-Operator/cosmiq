"""Units. cosmiq computes in µs, µm and rad/µs; these multipliers convert into them.

    from cosmiq.units import us, ns, um, MHz
    duration = 250 * ns         # 0.25 (µs)
    omega = 1.5 * MHz           # 9.424777... (rad/µs), since 1 MHz = 2π rad/µs

Plain numbers mean µs, µm, rad/µs and rad. MHz is an input and display unit only; nothing
is stored in MHz.
"""

import math

__all__ = ["MHz", "format_frequency", "kHz", "m", "ms", "nm", "ns", "rad_per_us", "s", "um", "us"]

# time, in µs
us: float = 1.0
ns: float = 1e-3
ms: float = 1e3
s: float = 1e6

# distance, in µm
um: float = 1.0
nm: float = 1e-3
m: float = 1e6

# angular frequency, in rad/µs
rad_per_us: float = 1.0
MHz: float = 2 * math.pi
kHz: float = 2 * math.pi * 1e-3  # noqa: N816 (the unit's real spelling)


def format_frequency(value: float, *, versus: float | None = None) -> str:
    r"""An angular frequency for people, in both units: `"15.080 rad/µs (2π·2.400 MHz)"`.

    Three decimals; magnitudes below 0.01 or from 1e7 up switch to scientific notation, so a
    resolution such as 1e-6 rad/µs doesn't print as zero. The sign goes in front of :math:`2\pi`.

    `versus` is a value shown beside this one, such as the limit it's compared with. When the
    two differ but their MHz parts would print the same, the MHz part gets the digits that
    tell them apart: 15.079 rad/µs against the limit :math:`2\pi \cdot 2.4\,\mathrm{MHz}` is
    `"(2π·2.3999 MHz)"`.
    """
    value = float(value) + 0.0  # -0.0 prints as 0
    sign = "-" if value < 0 else ""
    digits = _distinct_digits(value / MHz, None if versus is None else float(versus) / MHz)
    return f"{_number(value)} rad/µs ({sign}2π·{_number(abs(value) / MHz, digits)} MHz)"


def _distinct_digits(a: float, b: float | None) -> int:
    """The decimals (3 at least, 12 at most) that make `a` and `b` print differently; 3 when
    there is no `b`, when they are equal, or equal at 12 decimals (float noise)."""
    if b is None or a == b or not (math.isfinite(a) and math.isfinite(b)):
        return 3
    for digits in range(3, 13):
        if _number(a, digits) != _number(b, digits):
            return digits
    return 3


def _number(x: float, digits: int = 3) -> str:
    if x == 0 or not math.isfinite(x) or 1e-2 <= abs(x) < 1e7:
        return f"{x:.{digits}f}"
    return f"{x:.{digits}e}"
