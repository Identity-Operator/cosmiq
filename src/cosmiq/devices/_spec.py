"""DeviceSpec: the `cosmiq.device/1` document (D24, notes: gaps/E §3a).

Hard limits (capabilities) plus a timestamped calibration snapshot. Units are cosmiq's:
µm, µs, rad/µs, rad, rad/µs², rad·µm⁶/µs. A Violation names the limit it hit by the dotted
path of the field here, for example "analog.rydberg_global.amplitude.max".
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Model(BaseModel):
    # An unknown field in physics content would change the physics silently: forbid it.
    # Strict, so "75" isn't read as a number, nor true as 1 (an integer is still a float).
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class DeviceInfo(_Model):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    kind: Literal["virtual", "hardware"]
    capabilities_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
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


class CalibrationValue(_Model):
    value: float
    unit: str
    stderr: float | None = None
    worst: float | None = None
    source: str | None = None


class Calibration(_Model):
    id: str
    valid_from: str = Field(description="ISO 8601 UTC")
    valid_until: str | None = None
    values: dict[str, CalibrationValue] = Field(default_factory=dict)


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
