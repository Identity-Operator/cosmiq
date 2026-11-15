"""EmulationReport (WP6, agent B; plan §4.6): everything a result rests on, so it can be
judged and reproduced.

The engine's own account (method, backend, dtype, substeps, error estimate) is one
`EngineInfo` per chunk of the batch. The certificate and the gradient mode arrive with the
backward pass, so read them after `loss.backward()`.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

import torch

from cosmiq.emulator._contracts import EngineInfo

_N = TypeVar("_N", int, float)

UNVERIFIED_NOTE = (
    "no accuracy claim (unverified): this call bypassed refusals through unverified=, so no "
    "tested cell covers it"
)
"""The note of a report whose call bypassed a refusal, in either space (6c-2 m4)."""


@dataclass(frozen=True)
class TensorReport:
    """`space="tensor"`'s account of a run (Stage 8.2, contracts B3)."""

    bond_dim: int
    """χ, the bond dimension the run was capped at (32, the only tested value)."""
    max_bond_used: int
    """The largest bond any row reached."""
    n_sub: int
    """Two-site TDVP substeps (sweep pairs) per 20 ns cell."""
    interaction_range: int
    """r_c: the MPO holds every pair with |i - j| <= r_c (N - 1: every pair)."""
    dropped_tail_rad_per_us: float
    """Σ Vᵢⱼ over the pairs beyond r_c, which the run leaves out."""
    discarded_weight: tuple[float, ...]
    """Per batch row, the summed weight the SVD truncations dropped: a diagnostic, not an error
    bound or estimate (D64)."""
    lanczos_residual: float
    """The worst Lanczos residual estimate at a stop: above 1e-12 only when an exponential
    reached m = 40, and then the run warned."""
    cells: tuple[tuple[int, str, str | None], ...]
    """Per batch row, (N, class, program): "A" or "B", and a tested program's name ("sweep",
    "r1", "r2", "r3"; "constant" for class B), or None for other knots in the envelope."""
    space: str = "tensor"


@dataclass(frozen=True, eq=False)
class EmulationReport:
    """How a run was done. Compares by identity."""

    device: str
    """The device ref the physics came from, "cosmiq-ref-1@1.0.0"."""
    torch_device: str
    """Where the state lived: "cpu", "cuda:0"."""
    dt: float
    """µs: the cell length (the device clock, or `dt=`)."""
    n_cells: int
    batch_size: int
    trajectories: int
    """K, per batch row: 1 when nothing is drawn per trajectory."""
    shots: int | None
    """Per batch row, in shot mode."""
    shots_per_trajectory: int | None
    """The most shots any trajectory gave (shots spread evenly when shots > K)."""
    effective_sample_size: int | None
    """Independent noise draws behind the shots: K when the noise is drawn per trajectory
    (shots of one trajectory share it), else the number of shots."""
    noise_used: tuple[str, ...]
    """The calibration keys that acted on this run."""
    noise_unused: Mapping[str, str]
    """Calibration keys left out, and why (`coherence.*` and `ramp.*` unless the noise is
    `"hardware"`: "opt-in: noise='hardware'")."""
    standard_error: Mapping[str, torch.Tensor]
    """Per observable, the standard error of its average over the K trajectories (empty when
    K = 1). Detached."""
    calibration_id: str | None
    """The calibration snapshot of the noise, or None for a noiseless run."""
    seed: int | None
    """The root seed of the noise and shot draws (None when the run drew nothing)."""
    chunks: int
    """How many pieces the batch was evolved in (memory)."""
    checkpointed: bool
    """True when each chunk was wrapped in torch.utils.checkpoint (a gradient run in more
    than one chunk)."""
    wall_seconds: float
    """The whole run, front end included (the backward pass not)."""
    notes: tuple[str, ...]
    """Every automatic choice and every model assumption, in plain words."""
    infos: Sequence[EngineInfo | None] = field(default=(), repr=False)
    """The engine's account, per chunk (kept live: a backward pass can replace an entry)."""
    verified: bool = True
    """False when this call bypassed a refusal through `Emulator(..., unverified=...)`: then no
    accuracy claim of any kind applies to its result (Stage 6c-1). A tested call through an
    unverified emulator is verified."""
    bypassed: tuple[str, ...] = ()
    """The refusal codes the call bypassed, in the order it met them."""
    reason: str | None = None
    """The emulator's `unverified=` reason, when the call bypassed a refusal."""
    tensor: TensorReport | None = None
    """`space="tensor"`'s account (bond dimension, discarded weight, cells), None in the other
    spaces (Stage 8.2)."""

    @property
    def engines(self) -> tuple[EngineInfo, ...]:
        """The engine's `EngineInfo` of each chunk."""
        return tuple(info for info in self.infos if info is not None)

    @property
    def method(self) -> str:
        return _joined(info.method for info in self.engines)

    @property
    def backend(self) -> str | None:
        return _joined(info.backend for info in self.engines) or None

    @property
    def dtype(self) -> str:
        return _joined(info.dtype for info in self.engines)

    @property
    def n_sub(self) -> int | None:
        """Substeps per cell (`split`), the largest over the chunks."""
        return _largest(info.n_sub for info in self.engines)

    @property
    def error_estimate(self) -> float | None:
        """The engine's error estimate, the largest over the chunks."""
        return _largest(info.error_estimate for info in self.engines)

    @property
    def estimate_seconds(self) -> float:
        """Time spent on the error control: its probe runs other than the kept one (about half a
        forward pass)."""
        return sum(info.estimate_seconds for info in self.engines)

    @property
    def peak_memory(self) -> int | None:
        """Bytes, when the device reports them: the largest over the chunks."""
        return _largest(info.peak_memory for info in self.engines)

    @property
    def certificate(self) -> float | None:
        r""":math:`\lVert \psi_0^\mathrm{rebuilt} - \psi_0 \rVert_2` of the adjoint, the largest
        over the chunks, after a backward
        pass; None before one, or when no chunk ran the adjoint."""
        return _largest(info.certificate for info in self.engines)

    @property
    def gradient_mode(self) -> str | None:
        """ "adjoint" or "checkpoint" (or both, joined), once a backward pass has run."""
        return _joined(info.gradient_mode for info in self.engines) or None

    @property
    def all_notes(self) -> tuple[str, ...]:
        """The front end's notes, then each engine note once."""
        engine = [note for info in self.engines for note in info.notes]
        return (*self.notes, *dict.fromkeys(note for note in engine if note not in self.notes))

    def __str__(self) -> str:
        lines = [
            f"emulation on {self.device} ({self.torch_device}): {self.batch_size} row(s), "
            f"{self.n_cells} cells of {self.dt:g} µs",
            f"  engine: {self.method}"
            + (f" / {self.backend}" if self.backend else "")
            + f", {self.dtype}"
            + (f", {self.n_sub} substeps" if self.n_sub is not None else "")
            + (f", error estimate {self.error_estimate:.2e}" if self.error_estimate else ""),
            f"  trajectories: {self.trajectories}"
            + (f", shots: {self.shots}" if self.shots is not None else "")
            + (
                f" (effective sample size {self.effective_sample_size})"
                if self.shots is not None
                else ""
            ),
            f"  noise: {', '.join(self.noise_used) or 'none'}"
            + (f" (calibration {self.calibration_id})" if self.calibration_id else ""),
        ]
        if self.noise_unused:
            unused = "; ".join(f"{key}: {why}" for key, why in self.noise_unused.items())
            lines.append(f"  unused: {unused}")
        if self.seed is not None:
            lines.append(f"  seed: {self.seed}")
        if self.certificate is not None:
            lines.append(f"  certificate: {self.certificate:.2e} ({self.gradient_mode})")
        if self.tensor is not None:
            weight = max(self.tensor.discarded_weight, default=0.0)
            lines.append(
                f"  tensor: bond_dim {self.tensor.bond_dim} (largest used "
                f"{self.tensor.max_bond_used}), discarded weight up to {weight:.2e} (a "
                "diagnostic)"
            )
        lines.append(
            f"  {self.chunks} chunk(s){', checkpointed' if self.checkpointed else ''}, "
            f"{self.wall_seconds:.3f} s"
        )
        if not self.verified:
            lines.append(
                f"  UNVERIFIED ({self.reason}): bypassed {', '.join(self.bypassed)}; no accuracy "
                "claim applies"
            )
        lines += [f"  note: {note}" for note in self.all_notes]
        return "\n".join(lines)


def _joined(values: Iterable[str | None]) -> str:
    return "+".join(dict.fromkeys(v for v in values if v is not None))


def _largest(values: Iterable[_N | None]) -> _N | None:
    found = [v for v in values if v is not None]
    return max(found) if found else None
