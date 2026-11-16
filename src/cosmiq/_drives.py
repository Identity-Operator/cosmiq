"""Drives: what the lasers do (WP4, agent A). Notes: stage-1-plan §3 for the physics."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from cosmiq._errors import FormatError
from cosmiq._waveforms import Value, Waveform, check_value, finite

_PWL_HINT = "use cq.pwl, cq.constant or cq.sampled"


@dataclass(frozen=True)
class GlobalDrive:
    r"""The global Rydberg drive. :math:`\Omega` (amplitude) and :math:`\Delta` (detuning) are
    PWL, :math:`\varphi` (phase) is PWC or a constant. :math:`\Omega \ge 0` and the other device
    limits are checked when the program is targeted.

    A phase built with `cq.constant` (two breakpoints, one value) is a constant, so it is
    stored as the equivalent one-segment PWC waveform."""

    amplitude: Waveform
    detuning: Waveform
    phase: Waveform | Value = 0.0

    def __post_init__(self) -> None:
        """Structural checks (R16 waveform classes; FormatError)."""
        _check_pwl(self.amplitude, "amplitude")
        _check_pwl(self.detuning, "detuning")
        phase = self.phase
        if isinstance(phase, Waveform):
            if phase.kind == "pwl":
                if not _is_constant(phase):
                    raise FormatError(
                        "[R16] the phase must be piecewise-constant: use cq.pwc, or pass one "
                        "value (phase=φ) for a constant phase"
                    )
                phase = Waveform("pwc", phase.times, phase.values[:1])
        else:
            phase = check_value(phase, "the phase")
        object.__setattr__(self, "phase", phase)


@dataclass(frozen=True)
class LocalDetuning:
    r"""The local detuning map: a fixed weight :math:`c_i \in [0, 1]` per atom, and one PWL
    waveform :math:`\delta(t) \le 0` shared by all, entering as :math:`-c_i \delta(t)\, n_i`.

    The weights' range :math:`[0, 1]` and :math:`\delta \le 0` are device rules (R18), checked
    when the program is targeted; here they need only be fixed, finite numbers, one per atom."""

    weights: Sequence[float]
    detuning: Waveform

    def __post_init__(self) -> None:
        if isinstance(self.weights, torch.Tensor | str):
            raise FormatError(
                "local weights are fixed numbers (one per atom), not a tensor or a string; "
                "pass a list of floats"
            )
        weights = tuple(finite(c, f"weight {i}") for i, c in enumerate(self.weights))
        if not weights:
            raise FormatError("a local detuning needs one weight per atom, got none")
        _check_pwl(self.detuning, "local detuning")
        object.__setattr__(self, "weights", weights)


@dataclass(frozen=True)
class Drive:
    """Everything a program drives. `AnalogProgram.drive` may return this or a GlobalDrive."""

    global_drive: GlobalDrive
    local_detuning: LocalDetuning | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.global_drive, GlobalDrive):
            raise FormatError(
                f"Drive.global_drive must be a GlobalDrive, got {type(self.global_drive).__name__}"
            )
        if self.local_detuning is not None and not isinstance(self.local_detuning, LocalDetuning):
            raise FormatError(
                "Drive.local_detuning must be a LocalDetuning or None, got "
                f"{type(self.local_detuning).__name__}"
            )


def _check_pwl(waveform: object, name: str) -> None:
    if not isinstance(waveform, Waveform):
        raise FormatError(
            f"the {name} must be a Waveform ({_PWL_HINT}), got {type(waveform).__name__}"
        )
    if waveform.kind != "pwl":
        raise FormatError(f"[R16] the {name} must be piecewise-linear ({_PWL_HINT}), got pwc")


def _is_constant(waveform: Waveform) -> bool:
    if len(waveform.values) != 2:
        return False
    first, second = waveform.values
    if first is second:
        return True
    return isinstance(first, float) and isinstance(second, float) and first == second
