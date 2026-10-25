"""Devices: their limits, the bundled reference devices, discretisation and the check."""

from cosmiq.devices._check import check, check_register
from cosmiq.devices._discretize import DiscretizationReport, Rounding, discretize
from cosmiq.devices._registry import available, get, strictest
from cosmiq.devices._spec import DeviceSpec

__all__ = [
    "DeviceSpec",
    "DiscretizationReport",
    "Rounding",
    "available",
    "check",
    "check_register",
    "discretize",
    "get",
    "strictest",
]
