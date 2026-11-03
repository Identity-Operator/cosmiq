"""The noise model (WP7, agent B; plan §3's table, D33; Stage 5a, D53, D57, D58): a device's
calibration turned into per-trajectory draws for the emulator.

- **T0, classical per shot:** an empty site, an atom badly prepared, an atom lost at readout.
- **T1, quasi-static per trajectory:** the Rabi frequency's scale and the beam profile, the
  detuning's jitter and its calibration offset, Doppler shifts, position jitter, local-weight
  errors and crosstalk. Reparameterised (value + sigma·ξ with a fixed ξ), so gradients pass.
- **T3, the readout map:** g read as r with ε, r read as g with ε'.
- **`hardware=True` only** (`noise="hardware"`, forward only): T2 by quantum jumps
  (`coherence.*`), the ramp filter on the amplitude (`ramp.*`), and loss during the sequence
  (`cosmiq.emulator._hardware` runs them).

Every draw comes from a CPU float64 `torch.Generator`, seeded per (row, trajectory) from one
root seed (`child_seed`), so a run reproduces whatever its chunking, and a row's draws don't
depend on the batch around it. Normals come from uniforms by Box-Muller, so each stream has a
fixed layout: switching a mechanism off or scaling it changes no other draw.

The streams of trajectory k of batch row b, each `uniforms(child_seed(root, b, k, name), ...)`:
- `"noise"`: N uniforms for the filling, N for the preparation, then 4N + 2 normals (`draw`);
- `"shots"`: per shot the outcome, then per shot and atom the loss, then the readout flips
  (`_sampling.sample`);
- `"jumps"` (`hardware` only): N loss times, then N loss measurements (one per atom), then per
  quantum jump its threshold E and its channel uniform (`_hardware.JUMPS_LAYOUT`).
"""

import difflib
import hashlib
import itertools
import math
import numbers
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import FormatError
from cosmiq.devices._spec import CALIBRATION_KEYS, CalibrationKey, DeviceSpec

GROUPS = ("filling", "spam", "loss", "laser", "thermal", "local")
"""The groups `from_spec(include=...)` reads by default: a key's first part."""
HARDWARE_GROUPS = ("coherence", "ramp")
"""The groups only a `hardware=True` model reads (T2 and the ramp filter, D58: opt-in)."""

READS: Mapping[str, str] = MappingProxyType(
    {
        "filling.vacancy_probability": "T0",
        "spam.preparation_error": "T0",
        "loss.sequence_probability": "T0",
        "laser.amplitude_sigma": "T1",
        "laser.waist": "T1",
        "laser.detuning_sigma": "T1",
        "laser.detuning_offset_sigma": "T1",
        "thermal.doppler_sigma": "T1",
        "thermal.position_sigma": "T1",
        "local.weight_sigma": "T1",
        "local.crosstalk": "T1",
        "spam.false_positive": "T3",
        "spam.false_negative": "T3",
    }
)
"""The calibration keys the Stage 2 noise model reads, with their tier."""

HARDWARE_READS: Mapping[str, str] = MappingProxyType(
    {
        "coherence.t1_rydberg": "T2",
        "coherence.dephasing_rate": "T2",
        "ramp.rabi_correction_52ns": "ramp",
        "ramp.rabi_correction_100ns": "ramp",
        "ramp.rabi_correction_200ns": "ramp",
    }
)
"""The keys a `hardware=True` model reads too: T2 (quantum jumps) and the ramp filter."""

OPT_IN = "opt-in: noise='hardware'"
_LATER = {
    "coherence": f"{OPT_IN} (T2 by quantum jumps, forward only: T2 gradients wait for Stage 6)",
    "ramp": f"{OPT_IN} (the ramp filter on the amplitude)",
}
"""Why a model without `hardware` leaves a group out."""
_REFUSED = "T2 and the ramp filter are opt-in: noise='hardware' or hardware=True"

RAMP_TIMES: Mapping[str, float] = MappingProxyType(
    {
        "ramp.rabi_correction_52ns": 0.052,
        "ramp.rabi_correction_100ns": 0.1,
        "ramp.rabi_correction_200ns": 0.2,
    }
)
"""µs: each ramp correction's ramp time."""
RAMP_AGREEMENT = 0.02
"""The ramp corrections' time constants must agree within this (max/min - 1)."""

CROSSTALK_REACH = 1.5
"""Crosstalk reaches atoms within this many nearest-neighbour distances of an addressed one."""

Value = float | torch.Tensor
"""A noise value: a float, or a 0-d float tensor. Only the keys in `DIFFERENTIABLE` may be
given as a tensor that requires grad (fitting them is then ordinary training)."""

DIFFERENTIABLE = frozenset(
    {
        "laser.amplitude_sigma",
        "laser.waist",
        "laser.detuning_sigma",
        "laser.detuning_offset_sigma",
        "thermal.doppler_sigma",
        "local.weight_sigma",
        "local.crosstalk",
        "spam.false_positive",
        "spam.false_negative",
    }
)
"""The noise values a gradient reaches: they enter the Hamiltonian as value + sigma·ξ with ξ
fixed, or the readout map linearly. Not `thermal.position_sigma` (positions aren't
differentiated in Stage 2), nor the probabilities of empty sites, preparation errors and
loss, which pick discrete outcomes."""


def child_seed(root: int, *parts: object) -> int:
    """A 63-bit seed for one stream, from the root seed and the stream's name ((row,
    trajectory), and what it's for). Independent of everything else in the run."""
    text = repr((int(root), *parts)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "little") >> 1


def uniforms(seed: int, count: int) -> torch.Tensor:
    """`count` float64 uniforms in [0, 1) from a fresh CPU generator."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.rand(count, generator=generator, dtype=torch.float64)


def normals(u: torch.Tensor) -> torch.Tensor:
    """Standard normals from uniforms, two per pair (Box-Muller), along the last axis."""
    radius = torch.sqrt(-2.0 * torch.log1p(-u[..., 0::2]))
    angle = 2.0 * math.pi * u[..., 1::2]
    return torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], -1).flatten(-2)


class NoiseModel:
    """The noise of a run: calibration values by key, in the units of `NoiseModel.KEYS`.

    Build it from a device (`from_spec`), or by hand: `NoiseModel({"laser.amplitude_sigma":
    0.02})`. Values are checked when it's built (known key, finite, in range); a value of a
    key in `DIFFERENTIABLE` may be a 0-d tensor that requires grad. A
    `laser.detuning_offset_sigma` needs a `calibration_id`: the offset is drawn once per
    snapshot, from its id.

    `hardware=True` (what `noise="hardware"` builds) also reads `coherence.*` (T2, by quantum
    jumps) and `ramp.*` (the ramp filter), and makes `loss.sequence_probability` act during
    the sequence; such a model runs forward only. Without it, those keys are refused in a model
    by hand and kept in `unused`, with the reason, by `from_spec`.
    """

    KEYS: ClassVar[Mapping[str, CalibrationKey]] = MappingProxyType(CALIBRATION_KEYS)
    """Every calibration key, its unit and its range (cosmiq.devices' vocabulary)."""

    def __init__(
        self,
        values: Mapping[str, Value] | None = None,
        *,
        calibration_id: str | None = None,
        unused: Mapping[str, str] | None = None,
        hardware: bool = False,
    ) -> None:
        if calibration_id is not None and not isinstance(calibration_id, str):
            raise FormatError(f"calibration_id must be a string, not {type(calibration_id)}")
        if not isinstance(hardware, bool):
            raise FormatError(f"hardware must be True or False, not {hardware!r}")
        if values is not None and not isinstance(values, Mapping):
            raise TypeError(
                f"a NoiseModel takes a mapping of calibration key to value, not "
                f"{type(values).__name__}"
            )
        kept: dict[str, Value] = {}
        left = dict(unused or {})
        for key, value in (values or {}).items():
            checked = _checked(key, value)
            if key in HARDWARE_READS and not hardware:
                raise FormatError(f"{key}: {_REFUSED}")
            kept[key] = checked
        offset = kept.get("laser.detuning_offset_sigma")
        if offset is not None and _number(offset) != 0.0 and calibration_id is None:
            raise FormatError(
                "laser.detuning_offset_sigma is drawn once per calibration snapshot, seeded by "
                "its id, and this model has none; fix: pass calibration_id= (any name for the "
                "snapshot)"
            )
        ramps = {k: _number(v) for k, v in kept.items() if k in RAMP_TIMES}
        self._ramp = ramp_fit(ramps) if ramps else None
        self._values = MappingProxyType(kept)
        self._unused = MappingProxyType(left)
        self._calibration_id = calibration_id
        self._hardware = hardware

    @property
    def values(self) -> Mapping[str, Value]:
        """The values this model uses, by key."""
        return self._values

    @property
    def unused(self) -> Mapping[str, str]:
        """Keys of the calibration this model leaves out, and why."""
        return self._unused

    @property
    def calibration_id(self) -> str | None:
        """The snapshot it came from. It seeds the detuning's calibration offset."""
        return self._calibration_id

    @property
    def hardware(self) -> bool:
        """True for `noise="hardware"`'s model: T2, the ramp filter and loss during the
        sequence act (forward only)."""
        return self._hardware

    @classmethod
    def from_spec(
        cls, spec: DeviceSpec, include: Iterable[str] = GROUPS, *, hardware: bool = False
    ) -> "NoiseModel":
        """Every mechanism the spec's calibration has values for, in the groups (or keys) of
        `include`. `cosmiq-ref-1-ideal` has none, so its model is empty and its runs are
        exactly the noiseless ones. `hardware=True` reads the groups "coherence" and "ramp"
        too (asking for them without it raises FormatError); it refuses ramp corrections that
        don't agree on one filter (`ramp_fit`)."""
        if not isinstance(spec, DeviceSpec):
            raise TypeError(f"from_spec needs a DeviceSpec, not {type(spec).__name__}")
        if not isinstance(hardware, bool):
            raise FormatError(f"hardware must be True or False, not {hardware!r}")
        chosen = _names(include, "include")
        if not hardware and any(_opt_in(name) for name in chosen):
            raise FormatError(_REFUSED)
        values: dict[str, Value] = {}
        unused: dict[str, str] = {}
        for key, entry in spec.calibration.values.items():
            if key in HARDWARE_READS:
                if hardware:
                    values[key] = entry.value
                else:
                    unused[key] = _LATER[key.split(".")[0]]
            elif _selected(key, chosen):
                values[key] = entry.value
            else:
                unused[key] = "left out by include="
        return cls(values, calibration_id=spec.calibration.id, unused=unused, hardware=hardware)

    @classmethod
    def none(cls) -> "NoiseModel":
        """No noise at all: the same as `noise=None`."""
        return cls()

    def without(self, *names: str) -> "NoiseModel":
        """The same model without these groups ("spam") or keys ("spam.false_positive")."""
        chosen = _names(names, "without")
        values = {k: v for k, v in self._values.items() if not _selected(k, chosen)}
        unused = dict(self._unused)
        unused.update({k: "left out by without()" for k in self._values if k not in values})
        if self._ramp is not None and all(k in values for k in self._values if k in RAMP_TIMES):
            # Every correction kept: the model keeps its fitted filter, not a refit of values
            # that may have rounded to 1 (a scaled() model's at small factors).
            return self._with_ramp(values, unused, self._ramp)
        return NoiseModel(
            values, calibration_id=self._calibration_id, unused=unused, hardware=self._hardware
        )

    def _with_ramp(
        self, values: dict[str, Value], unused: dict[str, str], ramp: tuple[float, float]
    ) -> "NoiseModel":
        """A model of `values` whose ramp filter is `ramp` (A, τ), not refitted from its
        corrections."""
        model = NoiseModel(
            {k: v for k, v in values.items() if k not in RAMP_TIMES},
            calibration_id=self._calibration_id,
            unused=unused,
            hardware=self._hardware,
        )
        model._values = MappingProxyType(dict(values))
        model._ramp = ramp
        return model

    def scaled(self, factor: float) -> "NoiseModel":
        """Every noise strength times `factor` (0 turns it off, 0.5 halves it): the sigmas
        and probabilities, the rates 1/T1 and the dephasing rate (so T1 becomes T1/factor),
        and the ramp filter's time constant. The beam waist isn't an error, so it stays; a
        probability scaled above 1 raises FormatError. `scaled(0)` never raises: T1 is then
        infinite (the key moves to `unused`) and the ramp corrections are all 1."""
        if isinstance(factor, bool) or not isinstance(factor, numbers.Real):
            raise FormatError(f"scaled() needs a number, not {type(factor).__name__}")
        factor = float(factor)
        if not (math.isfinite(factor) and factor >= 0):
            raise FormatError(f"scaled() needs a factor >= 0, got {factor}")
        values: dict[str, Value] = {}
        unused = dict(self._unused)
        for key, value in self._values.items():
            if key == "laser.waist":
                values[key] = value
            elif key == "coherence.t1_rydberg":
                if factor == 0:
                    unused[key] = "scaled(0): T1 is infinite, no relaxation"
                else:
                    values[key] = value / factor
            elif key in RAMP_TIMES:
                values[key] = 1.0  # set below, from the scaled filter
            else:
                values[key] = value * factor
        if self._ramp is None:
            return NoiseModel(
                values, calibration_id=self._calibration_id, unused=unused, hardware=self._hardware
            )
        # From the fitted filter, not key by key: each correction stays exact however small
        # its shortfall gets, and the filter is (shortfall, tau x factor).
        shortfall, tau = self._ramp[0], self._ramp[1] * factor
        for key in values:
            if key in RAMP_TIMES:
                values[key] = (
                    1.0 if tau == 0 else 1.0 - shortfall * math.exp(-RAMP_TIMES[key] / tau)
                )
        return self._with_ramp(values, unused, (shortfall, tau))

    def value(self, key: str) -> Value:
        """The value of `key`, or 0.0 when the model doesn't have it."""
        return self._values.get(key, 0.0)

    def active(self, key: str) -> bool:
        """True when `key` is in the model and acts: a non-zero value, or for the ramp
        corrections a filter with a time constant above 0."""
        value = self._values.get(key)
        if value is None:
            return False
        if key in RAMP_TIMES:
            return self._ramp is not None and self._ramp[1] > 0
        return _number(value) != 0.0

    def stochastic(self, has_local: bool) -> bool:
        """True when a trajectory draws something: then a run needs K trajectories. T2 and
        loss during the sequence (`hardware`) draw per trajectory too."""
        keys = ["coherence.t1_rydberg", "coherence.dephasing_rate"]
        if self._hardware:
            keys.append("loss.sequence_probability")
        return self._tabled(has_local) or any(self.active(key) for key in keys)

    def _drawn(self, has_local: bool, *, exact_t2: bool) -> bool:
        """`stochastic`, when T2 is exact (`method="density_matrix"`, contracts §A1): only the
        draws that pick classical rows, T0 and T1 (`_tabled`) and the atoms lost during the
        sequence (T0's loss draw, `hardware`), not T2, which has no jumps to draw."""
        if not exact_t2:
            return self.stochastic(has_local)
        loss = self._hardware and self.active("loss.sequence_probability")
        return self._tabled(has_local) or loss

    def _tabled(self, has_local: bool) -> bool:
        """True when a trajectory's "noise" stream is drawn: a T0 or T1 mechanism is on."""
        keys = [
            "filling.vacancy_probability",
            "spam.preparation_error",
            "laser.amplitude_sigma",
            "laser.detuning_sigma",
            "thermal.doppler_sigma",
            "thermal.position_sigma",
        ]
        if has_local:
            keys.append("local.weight_sigma")
        return any(self.active(key) for key in keys)

    @property
    def is_empty(self) -> bool:
        """True when nothing is active: a run is then exactly the noiseless one."""
        return not any(self.active(key) for key in self._values)

    def __repr__(self) -> str:
        shown = ", ".join(f"{k}={_number(v):g}" for k, v in self._values.items())
        hardware = ", hardware=True" if self._hardware else ""
        return f"NoiseModel({shown or 'none'}, calibration_id={self._calibration_id!r}{hardware})"


def ramp_fit(corrections: Mapping[str, float]) -> tuple[float, float]:
    """(A, τ): the ramp filter the `ramp.*` corrections describe, τ in µs (0: no filter).

    The model (D44, contracts §A3): a ramp of length t reaches c(t) = 1 - A·exp(-t/τ) of its
    target, from a first-order low-pass of time constant τ on a fraction A of the amplitude
    (the rest passes straight). The contract's rule is A = 1, τₖ = -tₖ/ln(1 - cₖ): when those
    agree within RAMP_AGREEMENT, A is 1 and τ their mean (cosmiq-ref-1: τ ≈ 25 ns). Otherwise A
    is fitted on the two shortest ramps (cosmiq-ref-1-future's "half the shortfall": A = 0.5),
    and τₖ = -tₖ/ln((1 - cₖ)/A) must agree instead. A correction of exactly 1 says no more than
    "no shortfall left" and joins neither rule, but the corrections must not fall with longer
    ramps. Raises FormatError when they don't fit one filter.

    Corrections rounded to 1 carry no τ, so a model rebuilt from a `scaled(f)` model's values
    recovers its (A, τ) only while at least two corrections still fall short of 1 (f above
    about 0.1 for cosmiq-ref-1-future); `scaled()` and `without()` themselves keep the fitted
    filter, never a refit."""
    pairs = sorted((RAMP_TIMES[key], 1.0 - value) for key, value in corrections.items())
    shown = ", ".join(f"{t * 1000:g} ns: {1 - s:g}" for t, s in pairs)
    if any(later > earlier for (_, earlier), (_, later) in itertools.pairwise(pairs)):
        raise FormatError(
            f"the ramp corrections ({shown}) fall with a longer ramp, which no filter does"
        )
    shortfalls = [(t, s) for t, s in pairs if s > 0]
    if not shortfalls:
        return 1.0, 0.0
    taus = [-t / math.log(s) for t, s in shortfalls]
    if max(taus) <= (1 + RAMP_AGREEMENT) * min(taus):
        return 1.0, sum(taus) / len(taus)
    # Two shortfalls at least (one always agrees with itself), falling with t (checked above),
    # so every one is below the fitted A.
    (t1, s1), (t2, s2) = shortfalls[:2]
    rate = math.log(s1 / s2) / (t2 - t1)  # 1/τ
    part = s1 * math.exp(t1 * rate) if rate > 0 else math.inf
    if part <= 1:
        fitted = [-t / math.log(s / part) for t, s in shortfalls]
        if max(fitted) <= (1 + RAMP_AGREEMENT) * min(fitted):
            return part, sum(fitted) / len(fitted)
    found = ", ".join(f"{tau * 1000:.3g} ns" for tau in taus)
    raise FormatError(
        f"the ramp corrections ({shown}) don't describe one first-order filter: their time "
        f"constants -t/ln(1 - c) are {found}, more than {RAMP_AGREEMENT:.0%} apart, and no "
        f"shortfall fraction makes them agree; fix: correct the calibration's ramp.* values"
    )


def _checked(key: object, value: object) -> Value:
    if not isinstance(key, str) or key not in CALIBRATION_KEYS:
        close = difflib.get_close_matches(str(key), CALIBRATION_KEYS, n=1)
        hint = f"did you mean {close[0]!r}?" if close else "see NoiseModel.KEYS"
        raise FormatError(f"unknown noise key {key!r}; {hint}")
    if isinstance(value, torch.Tensor):
        if value.dim() != 0 or not value.is_floating_point():
            raise FormatError(f"{key} must be a float or a 0-d float tensor")
        if value.requires_grad and key not in DIFFERENTIABLE:
            why = (
                "positions aren't differentiated in Stage 2"
                if key == "thermal.position_sigma"
                else "it picks discrete outcomes, so no gradient reaches it"
            )
            raise FormatError(
                f"{key} can't require grad: {why}; fix: pass a float (the keys a gradient "
                f"reaches are {', '.join(sorted(DIFFERENTIABLE))})"
            )
        checked: Value = value.to(torch.float64)
    elif isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise FormatError(f"{key} must be a number, not {type(value).__name__}")
    else:
        checked = float(value)
    number = _number(checked)
    known = CALIBRATION_KEYS[key]
    low_ok = number > known.low if known.low_open else number >= known.low
    if not math.isfinite(number) or not low_ok or (known.high is not None and number > known.high):
        high = "inf)" if known.high is None else f"{known.high:g}]"
        low = f"({known.low:g}" if known.low_open else f"[{known.low:g}"
        raise FormatError(f"{key} is {number!r}, outside {low}, {high} {known.unit}")
    return checked


def _number(value: Value) -> float:
    return float(value.detach()) if isinstance(value, torch.Tensor) else float(value)


def _names(names: Iterable[str], argument: str) -> frozenset[str]:
    if isinstance(names, str):
        names = (names,)
    if not isinstance(names, Iterable):
        raise TypeError(f"{argument} takes group or key names, not {type(names).__name__}")
    out = frozenset(names)
    for name in out:
        if name not in GROUPS + HARDWARE_GROUPS and name not in CALIBRATION_KEYS:
            raise FormatError(
                f"{argument}: {name!r} is neither a group ({', '.join(GROUPS + HARDWARE_GROUPS)})"
                f" nor a calibration key"
            )
    return out


def _opt_in(name: str) -> bool:
    """True for a hardware group or one of its keys."""
    return name.split(".")[0] in HARDWARE_GROUPS


def _selected(key: str, names: frozenset[str]) -> bool:
    return key in names or key.split(".")[0] in names


# --- the draws --------------------------------------------------------------------------------


Floats = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class Draws:
    """One run's noise, per trajectory (R = B·K rows, trajectory k of row b at b·K + k), as
    CPU float64 tensors. Factors that don't apply are None."""

    rows: torch.Tensor
    """[R] int64: the batch row of each trajectory."""
    seeds: tuple[int, ...]
    """The root of each trajectory's shot stream."""
    present: torch.Tensor | None
    """[R, N]: 1 where the site is filled (`pre`), 0 for an empty site."""
    driven: torch.Tensor | None
    """[R, N]: 1 where the atom is driven (present and well prepared), else 0."""
    amplitude: torch.Tensor | None
    """[R, N]: the factor on Ω (the beam profile times 1 + sigma·ξ)."""
    detuning: torch.Tensor | None
    """[R, N]: added to every cell's Δᵢ (jitter, calibration offset, Doppler)."""
    weights: torch.Tensor | None
    """[R, N]: the local weights each atom feels (weight errors and crosstalk)."""
    positions: torch.Tensor | None
    """[R, N, 2]: jittered positions, or None for the register's own."""


def draw(
    model: NoiseModel,
    *,
    positions: Floats,
    weights: Floats | None,
    batch: int,
    trajectories: int,
    root: int,
) -> Draws:
    """The noise of every (row, trajectory). `positions` [N, 2] µm (the beam axis at the
    origin), `weights` [N] or None (no local detuning)."""
    count = len(positions)
    rows = torch.arange(batch, dtype=torch.int64).repeat_interleave(trajectories)
    keys = [(b, k) for b in range(batch) for k in range(trajectories)]
    seeds = tuple(child_seed(root, b, k, "shots") for b, k in keys)
    # The layout of a trajectory's stream: N uniforms for the filling, N for the
    # preparation, then 4N + 2 normals (Ω scale, Δ jitter, N Doppler, 2N position, N weight).
    if model._tabled(weights is not None):
        table = torch.stack(
            [uniforms(child_seed(root, b, k, "noise"), 6 * count + 2) for b, k in keys]
        )
        u_empty, u_prep = table[:, :count], table[:, count : 2 * count]
        z = normals(table[:, 2 * count :])
    else:
        u_empty = u_prep = torch.ones(len(keys), count, dtype=torch.float64)
        z = torch.zeros(len(keys), 4 * count + 2, dtype=torch.float64)
    z_amp, z_det, z_doppler = z[:, 0], z[:, 1], z[:, 2 : 2 + count]
    z_position = z[:, 2 + count : 2 + 3 * count].reshape(-1, count, 2)
    z_weight = z[:, 2 + 3 * count :]

    present = driven = None
    if model.active("filling.vacancy_probability") or model.active("spam.preparation_error"):
        present = (u_empty >= _number(model.value("filling.vacancy_probability"))).double()
        prepared = (u_prep >= _number(model.value("spam.preparation_error"))).double()
        driven = present * prepared

    nominal = torch.tensor(np.asarray(positions), dtype=torch.float64)
    jittered = None
    if model.active("thermal.position_sigma"):
        jittered = nominal + model.value("thermal.position_sigma") * z_position

    amplitude = None
    if model.active("laser.amplitude_sigma") or "laser.waist" in model.values:
        scale = torch.clamp(1.0 + model.value("laser.amplitude_sigma") * z_amp, min=0.0)
        amplitude = scale[:, None].expand(-1, count)
        if "laser.waist" in model.values:
            # Our model: the beam propagates along y, through the origin, so an atom's
            # distance to its axis is |x| (Pulser's default axis).
            x = (nominal if jittered is None else jittered)[..., 0]
            amplitude = amplitude * torch.exp(-((x / model.value("laser.waist")) ** 2))

    detuning = None
    jitters = ("laser.detuning_offset_sigma", "laser.detuning_sigma", "thermal.doppler_sigma")
    if any(model.active(key) for key in jitters):
        # The calibration offset is one draw per snapshot (seeded by its id), so every run
        # and every training step sees the same one.
        offset = model.value("laser.detuning_offset_sigma") * _snapshot_normal(model)
        shift = offset + model.value("laser.detuning_sigma") * z_det
        detuning = shift[:, None] + model.value("thermal.doppler_sigma") * z_doppler

    felt = None
    local_keys = ("local.weight_sigma", "local.crosstalk")
    if weights is not None and any(model.active(key) for key in local_keys):
        error = torch.clamp(1.0 + model.value("local.weight_sigma") * z_weight, min=0.0)
        felt = torch.tensor(np.asarray(weights), dtype=torch.float64) * error
        if model.active("local.crosstalk"):
            spill = felt @ _neighbours(positions, weights)
            felt = felt + model.value("local.crosstalk") * spill

    return Draws(rows, seeds, present, driven, amplitude, detuning, felt, jittered)


def _snapshot_normal(model: NoiseModel) -> float:
    """The calibration offset's standard normal: one per snapshot id."""
    text = f"cosmiq calibration offset: {model.calibration_id}".encode()
    seed = int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "little") >> 1
    return float(normals(uniforms(seed, 2))[0])


def _neighbours(positions: Floats, weights: Floats) -> torch.Tensor:
    """[N, N]: entry (i, j) is 1 when atom j picks up crosstalk from atom i, an addressed
    atom (cᵢ > 0) within CROSSTALK_REACH nearest-neighbour distances of j. The nearest-
    neighbour distance is the register's smallest pairwise distance, so any 2D or irregular
    register has one; a single atom has no neighbours."""
    count = len(positions)
    if count < 2:
        return torch.zeros(count, count, dtype=torch.float64)
    delta = positions[:, None, :] - positions[None, :, :]
    distance = np.hypot(delta[..., 0], delta[..., 1])
    nearest = distance[~np.eye(count, dtype=bool)].min()
    near = (distance <= CROSSTALK_REACH * nearest * (1 + 1e-12)) & ~np.eye(count, dtype=bool)
    reach = near & (np.asarray(weights) > 0)[:, None]
    return torch.as_tensor(reach, dtype=torch.float64)
