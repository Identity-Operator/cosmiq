"""The digital profiles (Stage 8.1a): each device's native gates, their timing and its Pauli
noise model, read from digital/data/<device>.json, keyed to the device id.

The profile is separate from the device spec on purpose: cosmiq-ref-1 stays at capabilities
2.0.0, and `devices/*` and `schemas/device-1.json` are unchanged (contracts 8.1a, ruling M5). Each
profile has its own `profile_version`.

Units: µm, µs, rad/µs; rates are probabilities, except `idle_dephasing`, which is 1/T2 in 1/µs.
"""

import functools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from types import MappingProxyType
from typing import Any

from cosmiq._errors import refuse

FORMAT = "cosmiq.digital/1"
GATES = ("cz_range_um", "spectator_range_um", "rabi_global", "rabi_local", "rz_rate")
TIMING = ("t_cz", "t_readout")
PROBABILITIES = (
    "depol_1q_global",
    "depol_1q_local",
    "depol_cz",
    "spectator_z",
    "loss_sequence",
    "spam_preparation",
    "spam_false_01",
    "spam_false_10",
)
RATES = (*PROBABILITIES[:4], "idle_dephasing", *PROBABILITIES[4:])
"""The rates, in the file's order."""
TOP = ("profile_format", "profile_version", "device", "description", "gates", "timing", "rates")


@dataclass(frozen=True)
class DigitalProfile:
    r"""A device's digital profile, frozen (`cosmiq.digital.profile`): read it, don't change it.

    Gates: `cz` between atoms within `cz_range_um`; `r(θ, φ)`, global or local, at `rabi_global`
    or `rabi_local`; `rz(λ)`, local, at `rz_rate`. A gate's duration is its angle, reduced to
    :math:`[-\pi, \pi]`, over its rate (`t_cz` for a CZ). `sources` holds each number's source."""

    device: str
    profile_version: str
    description: str
    cz_range_um: float
    spectator_range_um: float
    rabi_global: float
    """rad/µs."""
    rabi_local: float
    rz_rate: float
    t_cz: float
    """µs."""
    t_readout: float
    depol_1q_global: float
    """Per qubit, per global r."""
    depol_1q_local: float
    """Per local r or rz."""
    depol_cz: float
    """Two-qubit, per CZ."""
    spectator_z: float
    """Per CZ, for each other atom within `spectator_range_um` of its pair."""
    idle_dephasing: float
    """1/T2, in 1/µs: an idle time t gives Z with probability (1 - exp(-t/T2))/2."""
    loss_sequence: float
    """Per atom, per shot: a lost atom idles and reads as 1."""
    spam_preparation: float
    """An atom prepared in 1."""
    spam_false_01: float
    """A 0 read as 1."""
    spam_false_10: float
    """A 1 read as 0."""
    sources: Mapping[str, str]


def profile(device: str) -> DigitalProfile:
    """The frozen digital profile of a bundled device: "cosmiq-ref-1" or "cosmiq-ref-1-ideal"
    (every rate 0). Any other device is refused (`DIGITAL_DEVICE`)."""
    return load(device)


def load(device: object) -> DigitalProfile:
    """`profile`, shared and read-only."""
    bundled = _bundled()
    if not isinstance(device, str) or device not in bundled:
        refuse("DIGITAL_DEVICE", device=repr(device), available=", ".join(sorted(bundled)))
    return bundled[device]


@functools.cache
def _bundled() -> dict[str, DigitalProfile]:
    files = resources.files("cosmiq.digital").joinpath("data").iterdir()
    loaded = [
        parse(json.loads(entry.read_text(encoding="utf-8")))
        for entry in files
        if entry.name.endswith(".json")
    ]
    return {item.device: item for item in loaded}


def parse(data: Any) -> DigitalProfile:
    """A profile from its JSON document, checked: exactly the known keys, finite numbers, every
    probability in [0, 1], every rate and range positive (dephasing and the spectator range may
    be 0). Raises ValueError naming what's wrong."""
    _keys(data, (*TOP, "sources"), "the profile")
    if data["profile_format"] != FORMAT:
        raise ValueError(f"profile_format must be {FORMAT!r}, not {data['profile_format']!r}")
    for name in ("profile_version", "device", "description"):
        if not isinstance(data[name], str) or not data[name]:
            raise ValueError(f"{name} must be a non-empty string")
    values: dict[str, float] = {}
    for section, names in (("gates", GATES), ("timing", TIMING), ("rates", RATES)):
        _keys(data[section], names, section)
        for name in names:
            low = 0.0 if name in ("spectator_range_um", "idle_dephasing", *PROBABILITIES) else None
            values[name] = _number(data[section][name], f"{section}.{name}", low)
            if name in PROBABILITIES and values[name] > 1.0:
                raise ValueError(f"{section}.{name} is a probability, at most 1")
    sources = data["sources"]
    wanted = [f"{s}.{n}" for s, names in (("gates", GATES), ("timing", TIMING)) for n in names]
    _keys(sources, (*wanted, *(f"rates.{n}" for n in RATES)), "sources")
    if not all(isinstance(text, str) and text for text in sources.values()):
        raise ValueError("every source must be a non-empty string")
    return DigitalProfile(
        device=data["device"],
        profile_version=data["profile_version"],
        description=data["description"],
        sources=MappingProxyType(dict(sources)),
        **values,
    )


def _keys(section: Any, names: tuple[str, ...], where: str) -> None:
    if not isinstance(section, dict) or set(section) != set(names):
        got = sorted(section) if isinstance(section, dict) else type(section).__name__
        raise ValueError(f"{where} must have exactly the keys {sorted(names)}, not {got}")


def _number(value: Any, name: str, low: float | None) -> float:
    """A finite float: above 0, or at least `low` when given."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, not {value!r}")
    if (low is None and value <= 0) or (low is not None and value < low):
        raise ValueError(f"{name} must be {'positive' if low is None else '>= 0'}, not {value!r}")
    return float(value)
