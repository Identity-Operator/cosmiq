"""The QEC noise model (Stage 8.4): circuit-level depolarising noise, readout and reset flips,
and atom loss as a heralded erasure per qubit per round (the atom is replaced).

`noise_from_device` maps a device's calibration and its digital profile onto these rates. The
mapping is a modelling choice, listed in `DEVICE_MAPPING`; it is not the device's QEC
performance (audit m3)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cosmiq._errors import refuse
from cosmiq.devices import get as _device
from cosmiq.digital._profile import load as _profile

FIELDS = ("p", "p_loss", "p_measure", "p_reset", "p_idle")

DEVICE_MAPPING: tuple[tuple[str, str, str], ...] = (
    (
        "p",
        "digital profile rates.depol_cz",
        "the two-qubit depolarising probability per CZ, used as Stim's depolarising after every "
        "Clifford gate",
    ),
    (
        "p_idle",
        "digital profile rates.depol_1q_local",
        "the depolarising probability per local gate, used as the data qubits' depolarising at "
        "the start of each round",
    ),
    (
        "p_measure",
        "digital profile rates.spam_false_01 and rates.spam_false_10",
        "their mean, as a symmetric flip before each measurement: a QEC circuit is digital, so "
        "its readout is the digital profile's, not the analog calibration's fluorescence SPAM",
    ),
    (
        "p_reset",
        "device calibration spam.preparation_error",
        "a flip after each reset",
    ),
    (
        "p_loss",
        "device calibration loss.sequence_probability",
        "a per-sequence analog loss rate used as a per-qubit, per-round erasure rate: a modelling "
        "choice, not the device's QEC performance",
    ),
)
"""(Noise field, source, how it's used) for each field `noise_from_device` sets. A calibration
key the device doesn't carry is refused by name (`QEC_CALIBRATION`), never taken as 0."""


@dataclass(frozen=True)
class Noise:
    """The noise of a memory experiment, as probabilities in [0, 0.5).

    - `p`: depolarising after every Clifford gate; also the default of the three below;
    - `p_loss`: a heralded erasure on every qubit in every round (data qubits at the round's
      start, ancillas just before their measurement);
    - `p_measure`: a flip before each measurement;
    - `p_reset`: a flip after each reset;
    - `p_idle`: depolarising on the data qubits at the start of each round;
    - `sources`: (field, source) pairs, set by `noise_from_device`."""

    p: float
    p_loss: float = 0.0
    p_measure: float | None = None
    p_reset: float | None = None
    p_idle: float | None = None
    sources: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for name in ("p_measure", "p_reset", "p_idle"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, self.p)
        for name in FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"Noise.{name} must be a number, not {value!r}")
            if not (math.isfinite(value) and 0.0 <= value < 0.5):
                raise ValueError(f"Noise.{name} must be a probability in [0, 0.5), not {value!r}")
            object.__setattr__(self, name, float(value))


def noise_from_device(device: str) -> Noise:
    """The noise a device's calibration and digital profile map to (`DEVICE_MAPPING`): a
    modelling choice, not the device's QEC performance. A device needs a digital profile
    (otherwise `DIGITAL_DEVICE`) and the calibration keys the mapping reads (otherwise
    `QEC_CALIBRATION`): cosmiq-ref-1 has both; cosmiq-ref-1-ideal carries no calibration."""
    profile = _profile(device)
    values = _device(device).calibration.values
    return Noise(
        p=profile.depol_cz,
        p_idle=profile.depol_1q_local,
        p_measure=(profile.spam_false_01 + profile.spam_false_10) / 2,
        p_reset=_calibration(values, device, "spam.preparation_error"),
        p_loss=_calibration(values, device, "loss.sequence_probability"),
        sources=tuple((name, source) for name, source, _ in DEVICE_MAPPING),
    )


def _calibration(values: Mapping[str, Any], device: str, key: str) -> float:
    """A calibration value the mapping reads; a missing key is refused by name."""
    if key not in values:
        refuse("QEC_CALIBRATION", device=device, key=key)
    return float(values[key].value)
