"""Units. cosmiq computes in µs, µm and rad/µs; these multipliers convert into them.

    from cosmiq.units import us, ns, um, MHz
    duration = 250 * ns         # 0.25 (µs)
    omega = 2.5 * MHz           # 15.707963... (rad/µs), since 1 MHz = 2π rad/µs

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


def format_frequency(value: float) -> str:
    """An angular frequency for people, in both units: "15.708 rad/µs (2π·2.500 MHz)".

    Three decimals; magnitudes below 0.01 or from 1e7 up switch to scientific notation, so a
    resolution such as 1e-6 rad/µs doesn't print as zero. The sign goes in front of 2π.
    """
    value = float(value) + 0.0  # -0.0 prints as 0
    sign = "-" if value < 0 else ""
    return f"{_number(value)} rad/µs ({sign}2π·{_number(abs(value) / MHz)} MHz)"


def _number(x: float) -> str:
    if x == 0 or not math.isfinite(x) or 1e-2 <= abs(x) < 1e7:
        return f"{x:.3f}"
    return f"{x:.3e}"
