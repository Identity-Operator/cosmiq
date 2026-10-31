"""The bundled reference devices (WP2, agent B): cosmiq-ref-1, -ideal and -future.

They live as JSON in devices/data/ and are read with importlib.resources, never written
(the package directory is read-only in Code Studio).
"""

import functools
from importlib import resources

from cosmiq.devices._spec import (
    AmplitudeLimits,
    AnalogCapabilities,
    Calibration,
    DetuningLimits,
    DeviceInfo,
    DeviceSpec,
    Geometry,
    GlobalDriveLimits,
    LocalDetuningLimits,
    PhaseLimits,
    Timing,
)

STRICT_ID = "cosmiq-strict"
"""The id of the strict envelope (D12), as violations record it."""


@functools.cache
def _bundled() -> dict[str, DeviceSpec]:
    files = resources.files("cosmiq.devices").joinpath("data").iterdir()
    loaded = [
        DeviceSpec.model_validate_json(entry.read_text(encoding="utf-8"))
        for entry in files
        if entry.name.endswith(".json")
    ]
    return {spec.device.id: spec for spec in loaded}


def get(device_id: str) -> DeviceSpec:
    """A bundled device by id: a fresh copy, so changing its `provenance` or calibration
    values can't change anyone else's. Raises KeyError naming the available ids."""
    return cached(device_id).model_copy(deep=True)


def cached(device_id: str) -> DeviceSpec:
    """The shared bundled spec, for cosmiq's own read-only use (no copy)."""
    try:
        return _bundled()[device_id]
    except KeyError:
        names = ", ".join(available())
        raise KeyError(f"no bundled device {device_id!r}; available: {names}") from None


def available() -> list[str]:
    """The ids of the bundled devices, sorted."""
    return sorted(_bundled())


def strictest() -> DeviceSpec:
    """The strict envelope (D12): every bundled device's limits at once (the smallest
    maxima, the largest minima), as a fresh copy. `check(..., strict=True)` checks against
    it, except for its grids."""
    return cached_strictest().model_copy(deep=True)


@functools.cache
def cached_strictest() -> DeviceSpec:
    """The shared envelope, for cosmiq's own read-only use (no copy)."""
    return envelope([cached(name) for name in available()])


def envelope(specs: list[DeviceSpec]) -> DeviceSpec:
    """Every limit of `specs` at once. Resolutions, the clock and the minimum segment take
    the coarsest value; a local detuning map is kept only when every device has one."""
    if not specs:
        raise ValueError("an envelope needs at least one device")
    geometry = [s.geometry for s in specs]
    timing = [s.timing for s in specs]
    amplitude = [s.analog.rydberg_global.amplitude for s in specs]
    detuning = [s.analog.rydberg_global.detuning for s in specs]
    phase = [s.analog.rydberg_global.phase for s in specs]
    local = [s.analog.rydberg_local for s in specs]
    refs = ", ".join(s.ref for s in specs)
    rydberg_local = None
    if all(item is not None for item in local):
        present = [item for item in local if item is not None]
        rydberg_local = LocalDetuningLimits(
            min=max(item.min for item in present),
            max=min(item.max for item in present),
            resolution=max(item.resolution for item in present),
            slew_max=min(item.slew_max for item in present),
            weight_resolution=max(item.weight_resolution for item in present),
            max_sites=min(item.max_sites for item in present),
            min_spacing=max(item.min_spacing for item in present),
        )
    return DeviceSpec(
        device=DeviceInfo(
            id=STRICT_ID,
            kind="virtual",
            capabilities_version="2.0.0",  # moves with the bundled limits (D44)
            description=f"The strict envelope (D12): the limits of {refs}, all at once.",
        ),
        species=specs[0].species,
        geometry=Geometry(
            max_atoms=min(g.max_atoms for g in geometry),
            half_width=min(g.half_width for g in geometry),
            half_height=min(g.half_height for g in geometry),
            min_spacing=max(g.min_spacing for g in geometry),
            position_resolution=max(g.position_resolution for g in geometry),
            requires_layout=any(g.requires_layout for g in geometry),
        ),
        timing=Timing(
            clock_period=max(t.clock_period for t in timing),
            min_segment=max(t.min_segment for t in timing),
            max_duration=min(t.max_duration for t in timing),
        ),
        analog=AnalogCapabilities(
            rydberg_global=GlobalDriveLimits(
                amplitude=AmplitudeLimits(
                    max=min(a.max for a in amplitude),
                    resolution=max(a.resolution for a in amplitude),
                    slew_max=min(a.slew_max for a in amplitude),
                    start_end_zero=any(a.start_end_zero for a in amplitude),
                ),
                detuning=DetuningLimits(
                    min=max(d.min for d in detuning),
                    max=min(d.max for d in detuning),
                    resolution=max(d.resolution for d in detuning),
                    slew_max=min(d.slew_max for d in detuning),
                ),
                phase=PhaseLimits(
                    min=max(p.min for p in phase),
                    max=min(p.max for p in phase),
                    resolution=max(p.resolution for p in phase),
                ),
            ),
            rydberg_local=rydberg_local,
        ),
        calibration=Calibration(
            id=f"{STRICT_ID}/limits-only", valid_from=max(s.calibration.valid_from for s in specs)
        ),
        provenance={"*": f"computed by cosmiq.devices.strictest() from {refs}"},
    )
