"""DeviceSpec: the `cosmiq.device/1` document (D24, notes: gaps/E §3a).

Hard limits (capabilities) plus a timestamped calibration snapshot. Units are cosmiq's:
µm, µs, rad/µs, rad, rad/µs², rad·µm⁶/µs. A Violation names the limit it hit by the dotted
path of the field here, for example "analog.rydberg_global.amplitude.max".

The calibration's keys are a fixed vocabulary (`CALIBRATION_KEYS`), each with its unit and
range, checked when a spec loads: a typo in a key would otherwise mean "no noise of that
kind", silently.
"""

import difflib
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_serializer,
    field_validator,
    model_validator,
)


class _Model(BaseModel):
    # An unknown field in physics content would change the physics silently: forbid it.
    # Strict, so "75" isn't read as a number, nor true as 1 (an integer is still a float).
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class DeviceInfo(_Model):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    kind: Literal["virtual", "hardware"]
    capabilities_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    """Semantic versioning of everything but the calibration (which has its own id): the
    major number moves when a schedule that passed may now fail or run differently (a limit
    tightens, C6 changes, a field changes meaning), the minor when limits only loosen or a
    capability is added, the patch when only descriptions or provenance change."""
    description: str


class Species(_Model):
    atom: str
    rydberg_state: str
    c6: float = Field(gt=0, description="rad·µm⁶/µs")
    c6_source: str


class Geometry(_Model):
    dimensions: Literal[2] = 2
    max_atoms: int = Field(ge=1)
    half_width: float = Field(gt=0, description="µm; the field of view is |x| <= half_width")
    half_height: float = Field(gt=0, description="µm; the field of view is |y| <= half_height")
    min_spacing: float = Field(gt=0, description="µm")
    position_resolution: float = Field(gt=0, description="µm")
    requires_layout: bool = False


class Timing(_Model):
    clock_period: float = Field(gt=0, description="µs")
    min_segment: float = Field(gt=0, description="µs; a multiple of clock_period")
    max_duration: float = Field(gt=0, description="µs")

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        periods = self.min_segment / self.clock_period
        if abs(periods - round(periods)) > 1e-9 * max(1.0, periods):
            raise ValueError(
                f"min_segment ({self.min_segment} µs) must be a whole number of clock periods "
                f"({self.clock_period} µs)"
            )
        if not self.min_segment <= self.max_duration:
            raise ValueError("min_segment must not exceed max_duration")
        return self


class AmplitudeLimits(_Model):
    max: float = Field(gt=0, description="rad/µs; the minimum is 0 (R7)")
    resolution: float = Field(gt=0, description="rad/µs")
    slew_max: float = Field(gt=0, description="rad/µs²")
    start_end_zero: bool = True


class DetuningLimits(_Model):
    min: float = Field(description="rad/µs")
    max: float = Field(description="rad/µs")
    resolution: float = Field(gt=0, description="rad/µs")
    slew_max: float = Field(gt=0, description="rad/µs²")

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.min < self.max:
            raise ValueError(f"min ({self.min}) must be below max ({self.max})")
        return self


class PhaseLimits(_Model):
    min: float = Field(description="rad")
    max: float = Field(description="rad")
    resolution: float = Field(gt=0, description="rad")

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.min < self.max:
            raise ValueError(f"min ({self.min}) must be below max ({self.max})")
        return self


class GlobalDriveLimits(_Model):
    amplitude: AmplitudeLimits
    detuning: DetuningLimits
    phase: PhaseLimits


class LocalDetuningLimits(_Model):
    min: float = Field(le=0, description="rad/µs; local detuning is δ <= 0 (notes: plan §3)")
    max: float = Field(default=0.0, le=0, description="rad/µs")
    resolution: float = Field(gt=0, description="rad/µs")
    slew_max: float = Field(gt=0, description="rad/µs²")
    weight_resolution: float = Field(gt=0)
    max_sites: int = Field(ge=1)
    min_spacing: float = Field(gt=0, description="µm, between addressed sites")

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.min < self.max:
            raise ValueError(f"min ({self.min}) must be below max ({self.max})")
        return self


class AnalogCapabilities(_Model):
    rydberg_global: GlobalDriveLimits
    rydberg_local: LocalDetuningLimits | None = None


@dataclass(frozen=True)
class CalibrationKey:
    """What a calibration value means: its unit and its range, [low, high]."""

    unit: str
    low: float
    high: float | None
    """None: no upper bound."""
    meaning: str
    low_open: bool = False
    """True when `low` itself is excluded (a waist or a lifetime of 0 means nothing)."""


def _probability(meaning: str) -> CalibrationKey:
    return CalibrationKey("probability", 0.0, 1.0, meaning)


def _sigma(unit: str, meaning: str) -> CalibrationKey:
    return CalibrationKey(unit, 0.0, None, meaning)


CALIBRATION_KEYS: dict[str, CalibrationKey] = {
    "filling.vacancy_probability": _probability("an empty trap before the sequence"),
    "spam.preparation_error": _probability("an atom not prepared in the ground state"),
    "spam.false_positive": _probability("a ground atom read as Rydberg"),
    "spam.false_negative": _probability("a Rydberg atom read as ground"),
    "loss.sequence_probability": _probability("an atom lost during the sequence, per shot"),
    "coherence.t1_rydberg": CalibrationKey(
        "us", 0.0, None, "T1 of the Rydberg state", low_open=True
    ),
    "coherence.dephasing_rate": _sigma("1/us", "the residual dephasing rate, 1/T2"),
    "thermal.doppler_sigma": _sigma("rad/us", "the rms Doppler detuning, per atom"),
    "thermal.position_sigma": _sigma("um", "the rms error of each position coordinate"),
    "laser.amplitude_sigma": _sigma(
        "relative", "the rms error of the Rabi frequency, shot to shot"
    ),
    "laser.waist": CalibrationKey(
        "um", 0.0, None, "the global beam's waist, for the amplitude profile", low_open=True
    ),
    "laser.detuning_sigma": _sigma("rad/us", "the rms error of the global detuning, shot to shot"),
    "laser.detuning_offset_sigma": _sigma(
        "rad/us", "the rms calibration offset of the global detuning"
    ),
    "local.crosstalk": CalibrationKey(
        "relative", 0.0, 1.0, "the fraction of the local detuning that spills onto a neighbour"
    ),
    "local.weight_sigma": _sigma("relative", "the rms error of the local weights"),
    "ramp.rabi_correction_52ns": CalibrationKey(
        "factor", 0.0, 1.0, "the Rabi frequency reached in a 52 ns ramp", low_open=True
    ),
    "ramp.rabi_correction_100ns": CalibrationKey(
        "factor", 0.0, 1.0, "the Rabi frequency reached in a 100 ns ramp", low_open=True
    ),
    "ramp.rabi_correction_200ns": CalibrationKey(
        "factor", 0.0, 1.0, "the Rabi frequency reached in a 200 ns ramp", low_open=True
    ),
}
"""Every calibration value a device spec may carry, by key. The emulator's noise model
(cosmiq.emulator.NoiseModel) reads them; `coherence.*` and `ramp.*` only under
`noise="hardware"` (T2 and the ramp filter, Stage 5)."""


class CalibrationValue(_Model):
    value: float
    unit: str
    stderr: float | None = None
    worst: float | None = None
    source: str | None = None


def _instant(value: object) -> object:
    """An ISO 8601 string or a datetime, as a datetime in UTC (time zone required)."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError(
                f"{value!r} is not an ISO 8601 date and time; write it like 2026-10-25T00:00:00Z"
            ) from None
    if not isinstance(value, datetime):
        raise ValueError(
            f"expected an ISO 8601 date and time, like 2026-10-25T00:00:00Z, not "
            f"{type(value).__name__}"
        )
    if value.utcoffset() is None:
        raise ValueError(f"{value.isoformat()} has no time zone; end it with Z (UTC)")
    return value.astimezone(UTC)


_KEY_NAMES: list[JsonValue] = [*sorted(CALIBRATION_KEYS)]


def _ascii_unit(unit: str) -> str:
    """The unit as the table spells it: µ (the micro sign, or the Greek mu) as u, so "µs" is
    "us"; cosmiq's own messages write units with µ."""
    return unit.replace("\u00b5", "u").replace("\u03bc", "u")


class Calibration(_Model):
    """A timestamped snapshot of a device's noise. Each key of `values` has a fixed unit and
    range (cosmiq.emulator.NoiseModel.KEYS lists them); anything else is refused when the
    spec loads."""

    id: str
    valid_from: datetime = Field(
        description="ISO 8601 with a time zone, required (2026-10-25T00:00:00Z); read and "
        "written in UTC"
    )
    valid_until: datetime | None = Field(
        default=None, description="ISO 8601 with a time zone, like valid_from"
    )
    values: dict[str, CalibrationValue] = Field(
        default_factory=dict,
        # So an external validator refuses the keys the loader refuses.
        json_schema_extra={"propertyNames": {"enum": _KEY_NAMES}},
    )

    @field_validator("valid_from", "valid_until", mode="before")
    @classmethod
    def _parse_instant(cls, value: object) -> object:
        # Strict models take a datetime only as a Python datetime, so a JSON string (or one
        # in a dict, as formats.loads passes it) is parsed here, before that check.
        return None if value is None else _instant(value)

    @field_serializer("valid_from", "valid_until", when_used="json")
    def _write_instant(self, value: datetime | None) -> str | None:
        """UTC, with a Z: the bundled files' spelling, so a round trip keeps their bytes."""
        if value is None:
            return None
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")

    @model_validator(mode="after")
    def _known_values(self) -> Self:
        if self.valid_until is not None and not self.valid_until > self.valid_from:
            raise ValueError("valid_until must be after valid_from")
        for key, entry in self.values.items():
            known = CALIBRATION_KEYS.get(key)
            if known is None:
                close = difflib.get_close_matches(key, CALIBRATION_KEYS, n=1)
                hint = f"did you mean {close[0]!r}?" if close else "see NoiseModel.KEYS"
                raise ValueError(f"unknown calibration key {key!r}; {hint}")
            if _ascii_unit(entry.unit) != known.unit:
                raise ValueError(
                    f"calibration value {key!r} is in {entry.unit!r}, but cosmiq reads it in "
                    f"{known.unit!r}; fix: convert it to {known.unit!r}"
                )
            low_ok = entry.value > known.low if known.low_open else entry.value >= known.low
            if not low_ok or (known.high is not None and entry.value > known.high):
                high = "∞)" if known.high is None else f"{known.high:g}]"
                low = f"({known.low:g}" if known.low_open else f"[{known.low:g}"
                raise ValueError(
                    f"calibration value {key!r} is {entry.value!r}, outside {low}, {high} "
                    f"{known.unit}"
                )
        return self


class DeviceSpec(_Model):
    """A device's limits and calibration. Load the bundled ones with `cosmiq.devices.get`."""

    spec_format: Literal["cosmiq.device/1"] = "cosmiq.device/1"
    device: DeviceInfo
    species: Species
    geometry: Geometry
    timing: Timing
    analog: AnalogCapabilities
    calibration: Calibration
    provenance: dict[str, str] = Field(
        default_factory=dict,
        description="field path -> where its value comes from (D5: no verbatim vendor numbers)",
    )

    @property
    def ref(self) -> str:
        """The device as violations and results record it: "id@capabilities_version"."""
        return f"{self.device.id}@{self.device.capabilities_version}"
