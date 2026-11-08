"""`Emulator(space="blockade")`: a run in the blockade subspace, only on the cells round 5
tested (Stage 6b, contracts §B, D64; docs/emulator.md, "The blockade fast mode").

A run:
1. checks the request against what was tested: the options, the noise (T3 readout only), the
   register (`_blockade_envelope.recognise`), each batch row's program (`classify`), its cell
   (`allowed`), the observables the cell supports, and for a gradient run class f's knots;
2. for every batch row, before any row runs, refuses a program that fails the regime check
   (κ = 10) or whose phase step fails the 1e-4 jump rule;
3. evolves each row in the subspace (`_blockade`), reads it in the lab frame, and reduces
   the distribution to the observables (the readout map applied as in the full space) and
   shots.

No error estimate is computed or shown: round 5's P4 found that the self-check estimate isn't
a bound (D64).
"""

import contextlib
import functools
import math
import numbers
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from cosmiq._errors import CapabilityError, FormatError
from cosmiq._schedule import Schedule
from cosmiq._wire import ScheduleData
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import _blockade as engine
from cosmiq.emulator import _blockade_envelope as envelope
from cosmiq.emulator._contracts import EngineInfo, EngineOptions
from cosmiq.emulator._noise import NoiseModel, Value, child_seed, uniforms
from cosmiq.emulator._observables import (
    Observable,
    Readout,
    _Correlation,
    _Density,
    _index,
    _Probabilities,
    _Projector,
)
from cosmiq.emulator._report import EmulationReport
from cosmiq.results import GROUND, RYDBERG, Shots

if TYPE_CHECKING:
    from cosmiq.emulator._api import EmulationResult, Emulator

READOUT_KEYS = frozenset({"spam.false_positive", "spam.false_negative"})
"""T3, the only noise allowed: an exact classical map on the bitstrings (round 4's Q6)."""
TESTED_CHAINS = {
    "a": (8, 12, 16, 20, 24, 28),
    "b": (8, 12, 16, 20, 24, 28),
    "e": (12, 16, 20, 24),
    "f": (8, 12, 16),
}
"""The chain sizes round 5 ran, per class; the others in between are allowed by interpolation
(D65)."""
TESTED_CUDA_CHAINS = (24, 28)
"""The chain sizes the GPU session ran, on CUDA in complex128 and in complex64 (the constant
drive; the sweep and the step at 24 only)."""
DENSITY_ONLY = (
    "this cell was tested in densities only (the sweeps at 25-35 atoms, and complex64, which was "
    "compared with complex128 in densities)"
)
NO_ESTIMATE = (
    "no error estimate: space='blockade' shows none (round 5's P4 found the self-check isn't a "
    "bound, D64); its accuracy is the tested cell's, in docs/emulator.md"
)


def check_options(options: EngineOptions, samples_only: bool, blockade: object) -> None:
    """The constructor's options that space='blockade' runs with: the tested ones."""
    if blockade not in (None, "kings"):
        raise FormatError(f"blockade must be None or 'kings', not {blockade!r}")
    fixed = {"method": options.method, "backend": options.backend}
    for name, value in fixed.items():
        if value != "auto":
            raise CapabilityError(
                f"space='blockade' has its own integrator (Chebyshev per 20 ns cell), so "
                f"{name} must be 'auto', not {value!r}"
            )
    if options.gradient not in ("auto", "checkpoint", "none"):
        raise CapabilityError(
            "space='blockade' takes gradients by autograd, checkpointed cell by cell: gradient "
            f"must be 'auto', 'checkpoint' or 'none', not {options.gradient!r}"
        )
    if options.tol is not None:
        raise CapabilityError(
            "space='blockade' runs its tested tolerance (Chebyshev to 1e-13 per cell), so no tol="
        )
    if options.max_memory is not None:
        raise CapabilityError("space='blockade' doesn't split a run by memory, so no max_memory=")
    if samples_only:
        raise CapabilityError("samples-only mode wasn't tested with space='blockade'")


def run(
    emulator: "Emulator",
    schedule: Schedule | ScheduleData,
    *,
    observables: Sequence[Observable],
    shots: int | None,
    noise: object,
    trajectories: int | None,
    seed: int | None,
    spec: DeviceSpec | None,
    dt: float | None,
    keep_state: bool,
    initial: torch.Tensor | None,
) -> "EmulationResult":
    """`Emulator.run` for space='blockade' (the arguments as there)."""
    from cosmiq.emulator._api import (
        EmulationResult,
        _accounting,
        _model,
        _observables,
        _optional_count,
        _refuse_mps,
        _target,
        _trajectories,
    )

    start = time.perf_counter()
    chosen = _observables(observables)
    shots = _optional_count(shots, "shots")
    trajectories = _optional_count(trajectories, "trajectories")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0
    ):
        raise FormatError(f"seed must be a whole number >= 0, not {seed!r}")
    if keep_state or initial is not None:
        raise CapabilityError(
            "keep_state and initial= are refused in space='blockade': its state is the dressed "
            "subspace amplitudes, not a 2^N vector; fix: ask for observables or shots"
        )
    schedule, spec = _target(schedule, spec)
    if dt is not None and not math.isclose(dt, envelope.DT, rel_tol=1e-12):
        raise CapabilityError(
            f"space='blockade' runs on 20 ns cells, as tested; dt must be None or 0.02, not {dt!r}"
        )
    if not math.isclose(spec.species.c6, envelope.C6, rel_tol=1e-12):
        raise CapabilityError(
            f"space='blockade' was tested with C6 = {envelope.C6} rad·µm⁶/µs; this device's is "
            f"{spec.species.c6}"
        )
    model = _model(noise, spec)
    readout = (model.value("spam.false_positive"), model.value("spam.false_negative"))
    samples = schedule.sample(envelope.DT)
    device = emulator.device or samples.amplitude.device
    _refuse_mps(device)
    _check_noise(model, device.type == "cuda")
    shape = envelope.recognise(schedule.register.positions, emulator.blockade)
    single = emulator.options.precision == "single"
    grad = (
        torch.is_grad_enabled()
        and emulator.options.gradient != "none"
        and (envelope.requires_grad(schedule) or envelope.any_requires_grad(readout))
    )
    batch = schedule.batch_size
    programs = [envelope.classify(schedule, b, shape, grad) for b in range(batch)]
    levels = [envelope.allowed(shape, p, single, device.type == "cuda") for p in programs]
    level = envelope.DENSITY if envelope.DENSITY in levels else envelope.ALL
    _check_request(chosen, shots, level, grad, readout)
    if grad:
        for p in programs:
            envelope.check_gradient(schedule, p)

    notes: list[str] = []
    k = _trajectories(False, shots, trajectories, notes)
    root = seed
    if root is None and shots is not None:
        root = int(torch.randint(0, 2**62, (1,)).item())
    geometry = engine.Geometry(
        schedule.register.positions,
        shape.nominal,
        shape.spacing,
        shape.radius,
        spec.species.c6,
    )
    # Every row's regime check and jump rule before any row runs (a refused row k must not
    # wait for rows 0 ... k-1).
    drives = [
        (samples.amplitude[b].to(device), samples.detuning[b].to(device)) for b in range(batch)
    ]
    gaps = [_regime(geometry, om, de, b, batch) for b, (om, de) in enumerate(drives)]
    kicks = [
        _kicks(geometry, p, om, de, b, batch)
        for b, (p, (om, de)) in enumerate(zip(programs, drives, strict=True))
    ]
    sub = engine.Subspace(geometry, device)
    dtype = engine.C64 if single else engine.C128
    rows: list[list[Any]] = [[] for _ in chosen]
    shot_rows = []
    context = contextlib.nullcontext() if grad else torch.no_grad()
    with context:
        for b, (omega, deff) in enumerate(drives):
            chi = engine.evolve(
                sub, omega, deff, envelope.DT, kicks=kicks[b], dtype=dtype, checkpointed=grad
            )
            keys, dist = sub.distribution(chi, omega[-1], deff[-1])
            reading = SparseReadout(keys, dist, geometry.n, *readout)
            for slot, o in zip(rows, chosen, strict=True):
                slot.append(_value(o, reading, geometry.n, device))
            if shots is not None:
                seed_b = child_seed(root or 0, b, 0, "shots")
                shot_rows.append(_sample(keys, dist, geometry.n, shots, seed_b, readout))
    expectations = {o.name: torch.cat(slot) for o, slot in zip(chosen, rows, strict=True)}
    shot_tuple = None
    if shots is not None:
        shot_tuple = tuple(
            Shots(labels, pre=pre, post=post, seed=root, device=spec.device.id)
            for labels, pre, post in shot_rows
        )
    used, unused = _accounting(model, False, shots is not None, notes)
    notes += _notes(shape, programs, sub, min(gaps), level, chosen, single, device.type == "cuda")
    seconds = time.perf_counter() - start
    info = EngineInfo(
        method="blockade",
        backend="torch",
        dtype=str(dtype).removeprefix("torch."),
        n_sub=None,
        error_estimate=None,
        re_estimated=False,
        estimate_seconds=0.0,
        wall_seconds=seconds,
        peak_memory=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        gradient_mode="checkpoint" if grad else None,
    )
    report = EmulationReport(
        device=spec.ref,
        torch_device=str(device),
        dt=envelope.DT,
        n_cells=int(samples.t.shape[0]),
        batch_size=batch,
        trajectories=k,
        shots=shots,
        shots_per_trajectory=shots,
        effective_sample_size=shots,
        noise_used=used,
        noise_unused=unused,
        standard_error={},
        calibration_id=model.calibration_id,
        seed=root,
        chunks=1,
        checkpointed=grad,
        wall_seconds=seconds,
        notes=tuple(notes),
        infos=[info],
    )
    probability = next((expectations[o.name] for o in chosen if o.name == "probabilities"), None)
    return EmulationResult(None, expectations, shot_tuple, report, probabilities=probability)


def _check_noise(model: NoiseModel, cuda: bool) -> None:
    if model.hardware:
        raise CapabilityError(
            "noise='hardware' is refused in space='blockade': only T3 readout errors were "
            "tested there; fix: noise=None, or a NoiseModel with spam.false_positive and "
            "spam.false_negative only"
        )
    acting = sorted(key for key in model.values if model.active(key) and key not in READOUT_KEYS)
    if acting:
        raise CapabilityError(
            f"space='blockade' takes T3 readout errors only (spam.false_positive, "
            f"spam.false_negative); this noise also has {', '.join(acting)} (T0, T1 and T2 "
            "weren't tested in the subspace); fix: NoiseModel.from_spec(spec, include=['spam'])"
            " without spam.preparation_error, or noise=None"
        )
    if cuda and any(model.active(key) for key in READOUT_KEYS):
        raise CapabilityError(
            "T3 readout errors in space='blockade' were tested on the CPU, not on CUDA; fix: "
            "device='cpu', or noise=None"
        )


def _check_request(
    chosen: list[Observable],
    shots: int | None,
    level: str,
    grad: bool,
    readout: tuple[Value, Value],
) -> None:
    tested = (_Density, _Correlation, _Probabilities, _Projector)
    for o in chosen:
        if not isinstance(o, tested):
            raise CapabilityError(
                f"{o.name!r}: space='blockade' measures density(), correlation(), "
                "probabilities() and projector(...) only (diagonal() weights weren't tested; "
                "fix: weight probabilities() yourself)"
            )
        if level == envelope.DENSITY and not isinstance(o, _Density):
            raise CapabilityError(f"{o.name!r}: {DENSITY_ONLY}; fix: ask for density()")
        if grad and not isinstance(o, _Density):
            raise CapabilityError(
                f"{o.name!r}: gradients in space='blockade' are tested for final densities only "
                "(class f); fix: ask for density(), or detach the program"
            )
    if shots is not None and level == envelope.DENSITY:
        raise CapabilityError(f"shots: {DENSITY_ONLY}; fix: ask for density()")
    if grad and envelope.any_requires_grad(readout):
        raise CapabilityError(
            "gradients in space='blockade' are taken with respect to class f's knots only, not "
            "the readout errors"
        )


def _regime(
    geometry: engine.Geometry, omega: torch.Tensor, deff: torch.Tensor, row: int, batch: int
) -> float:
    om, de = omega.detach().cpu().numpy(), deff.detach().cpu().numpy()
    gap = engine.regime(geometry, om, de)
    if gap < engine.KAPPA:
        where = f"batch row {row}: " if batch > 1 else ""
        raise CapabilityError(
            f"{where}the regime check fails: min G/(Ω·w) = {gap:.4g} < κ = {engine.KAPPA:g} "
            "(G = V - max(Δ + local detuning) on a blockade edge); fix: a lower Ω or Δ, or "
            "space='full'"
        )
    return gap


def _kicks(
    geometry: engine.Geometry,
    program: envelope.Program,
    omega: torch.Tensor,
    deff: torch.Tensor,
    row: int,
    batch: int,
) -> dict[int, float]:
    if program.step is None:
        return {}
    k = envelope.STEP_CELL
    leak = engine.jump(geometry, float(omega[k].detach()), float(deff[k].detach()), program.step)
    if leak > engine.JUMP_LIMIT:
        where = f"batch row {row}: " if batch > 1 else ""
        raise CapabilityError(
            f"{where}the phase step of {program.step:+.4g} rad fails the jump rule: leakage "
            f"{leak:.3g} > {engine.JUMP_LIMIT:g} on a blockade edge; fix: a smaller step, or "
            "space='full'"
        )
    return {k: program.step}


class SparseReadout(Readout):
    """`Readout` over a sparse distribution: (keys, probabilities), keys with bit q = atom q.
    Densities and correlations go through `Readout`'s readout map unchanged; the read
    distribution is built dense only when asked for (`probabilities()`)."""

    def __init__(
        self, keys: torch.Tensor, p: torch.Tensor, n_atoms: int, fp: Value, fn: Value
    ) -> None:
        super().__init__(p[None], n_atoms, None, fp, fn)
        self.keys = keys

    @functools.cached_property
    def raw_density(self) -> torch.Tensor:
        p = self.probabilities[0]
        total = p.new_zeros(self.n_atoms)
        for s in range(0, len(self.keys), engine._BITS_CHUNK):
            total = total + p[s : s + engine._BITS_CHUNK] @ engine.bits(
                self.keys[s : s + engine._BITS_CHUNK], self.n_atoms
            )
        return total[None]

    @functools.cached_property
    def raw_pairs(self) -> torch.Tensor:
        p = self.probabilities[0]
        n = self.n_atoms
        total = p.new_zeros(n, n)
        for s in range(0, len(self.keys), engine._BITS_CHUNK):
            b = engine.bits(self.keys[s : s + engine._BITS_CHUNK], n)
            total = total + (b * p[s : s + engine._BITS_CHUNK, None]).T @ b
        return total[None]

    @functools.cached_property
    def mapped(self) -> torch.Tensor:
        p = self.probabilities[0]
        dense = p.new_zeros(1 << self.n_atoms)
        dense = dense.index_add(0, engine.cosmiq_index(self.keys, self.n_atoms), p)
        full = Readout(dense[None], self.n_atoms, None, self.false_positive, self.false_negative)
        return full.mapped

    def projector(self, bits: tuple[int, ...]) -> torch.Tensor:
        """P(read `bits`), atom 0 first: Σ_x p(x)·Π_i P(read b_i | x_i)."""
        p, n = self.probabilities[0], self.n_atoms
        eps, eps2 = self.false_positive, self.false_negative
        b = torch.tensor(bits, dtype=p.dtype, device=p.device)
        one = b * (1.0 - eps2) + (1.0 - b) * eps2  # P(read b_i | x_i = 1)
        zero = b * eps + (1.0 - b) * (1.0 - eps)  # P(read b_i | x_i = 0)
        total = p.new_zeros(())
        for s in range(0, len(self.keys), engine._BITS_CHUNK):
            x = engine.bits(self.keys[s : s + engine._BITS_CHUNK], n)
            factor = (x * one + (1.0 - x) * zero).prod(1)
            total = total + (p[s : s + engine._BITS_CHUNK] * factor).sum()
        return total


def _value(o: Observable, reading: SparseReadout, n: int, device: torch.device) -> torch.Tensor:
    if isinstance(o, _Projector):
        total = reading.probabilities.new_zeros(())
        for bits in sorted(set(o.bitstrings)):
            _index(bits, n)  # the full space's check and message
            total = total + reading.projector(bits)
        return total[None]
    value, _ = o.bind(n, 1, device)(reading)
    return value


def _sample(
    keys: torch.Tensor, p: torch.Tensor, n: int, shots: int, seed: int, readout: tuple[Value, Value]
) -> tuple[Any, Any, Any]:
    """(labels, pre, post) as `_sampling.sample`, from a sparse distribution: the outcome, then
    the readout flips, in the same uniform layout (no atom is empty or lost here)."""
    u = uniforms(seed, shots * (1 + 2 * n))
    cdf = torch.cumsum(p.detach().to(torch.float64), 0)
    index = torch.searchsorted(cdf, u[:shots].to(cdf.device) * cdf[-1], right=True)
    picked = keys[index.clamp(max=len(keys) - 1)].cpu()
    outcome = ((picked[:, None] >> torch.arange(n)) & 1).numpy().astype(bool)
    flip = u[shots * (1 + n) :].reshape(shots, n).numpy()
    fp, fn = (float(v) for v in readout)
    read = np.where(outcome, flip >= fn, flip < fp)
    labels = np.where(read, RYDBERG, GROUND).astype(np.uint8)
    return labels, np.ones((shots, n), dtype=np.uint8), (~read).astype(np.uint8)


def _notes(
    shape: envelope.Shape,
    programs: list[envelope.Program],
    sub: engine.Subspace,
    gap: float,
    level: str,
    chosen: list[Observable],
    single: bool,
    cuda: bool,
) -> list[str]:
    cells = sorted({p.cell for p in programs})
    classes = [envelope.CLASS_NAMES[cell] for cell in cells]
    notes = [
        f"space='blockade' on {shape.name}, {', '.join(classes)}: local SW3 at r_c = 2 in the "
        f"blockade subspace (D_P = {sub.dp}, Q1 = {sub.dq}), on 20 ns cells (not the device's "
        "4 ns clock), read in the lab frame (first-order e^-S1)",
        f"regime check: min G/(Ω·w) = {gap:.4g} (κ = {engine.KAPPA:g})",
        NO_ESTIMATE,
    ]
    if shape.family == "chain":
        where = " in complex64 on CUDA" if single else " on CUDA" if cuda else ""
        for cell in cells:
            tested = TESTED_CUDA_CHAINS if single or cuda else TESTED_CHAINS[cell]
            if shape.n not in tested:
                listed = ", ".join(str(n) for n in tested)
                notes.append(
                    f"chain {shape.n}: {envelope.CLASS_NAMES[cell]} was tested{where} at N = "
                    f"{listed}; in-between chain sizes are allowed by interpolation"
                )
    if level == envelope.DENSITY:
        notes.append(DENSITY_ONLY)
    if any(isinstance(o, _Correlation) for o in chosen):
        notes.append(
            "correlation(): the blockade graph's pairs (diagonals included on kings) are the "
            "tested ones; the other pairs are not claimed"
        )
    if any(isinstance(o, _Projector) for o in chosen):
        notes.append("projector(): not claimed (round 5 set no pass rule for projectors)")
    return notes
