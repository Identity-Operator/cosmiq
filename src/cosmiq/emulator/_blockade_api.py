"""`Emulator(space="blockade")`: a run in the blockade subspace, only on the cells round 5
tested (Stage 6b, contracts §B, D64; docs/emulator.md, "The blockade fast mode").

A run, in the order of Stage 6c-1's contracts C7:
1. checks the options and the noise (T3 readout only);
2. checks the request against what was tested: the register (`_blockade_envelope.recognise`),
   each batch row's program (`classify`), its cell (`allowed`), the observables the cell
   supports, and for a gradient run class f's knots;
3. closes the call's `Checks`: a strict emulator raises every bypassable refusal met so far in
   one error; an unverified one (`Emulator(..., unverified="reason")`) goes on past them. Then
   the readout's own refusals: a projector's length, PROBS_LARGE;
4. refuses more than 63 atoms (BLK_ATOMS_63);
5. builds the geometry (N² couplings, no keys) and, for a call that bypassed a refusal only
   (D75), the memory guard (`_blockade_memory`): the subspace counted, the call's bytes
   estimated, BLK_MEMORY above the budget;
6. for every batch row, before any row runs, refuses a program that fails the regime check
   (κ = 10) or whose phase step fails the 1e-4 jump rule. This is the point of record: a call
   that bypassed a refusal is counted and warned about here (`_provenance.bypassed`);
7. builds the subspace, evolves each row in it (`_blockade`), reads it in the lab frame, and
   reduces the distribution to the observables (the readout map applied as in the full
   space) and shots.

Nothing of size D_P is allocated before step 7. No error estimate is computed or shown: round
5's P4 found that the self-check estimate isn't a bound (D64).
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

from cosmiq._errors import Checks, FormatError, Hit, Refused, refuse
from cosmiq._schedule import Schedule
from cosmiq._wire import ScheduleData
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import _blockade as engine
from cosmiq.emulator import _blockade_envelope as envelope
from cosmiq.emulator import _blockade_memory, _provenance, _rust_blockade, _rust_obs
from cosmiq.emulator._contracts import EngineInfo, EngineOptions
from cosmiq.emulator._noise import NoiseModel, Value, child_seed, uniforms
from cosmiq.emulator._observables import (
    Observable,
    Readout,
    _Correlation,
    _Density,
    _index,
    _nonzero,
    _Probabilities,
    _Projector,
    refuse_large,
)
from cosmiq.emulator._report import UNVERIFIED_NOTE, EmulationReport
from cosmiq.results import GROUND, RYDBERG, Shots

if TYPE_CHECKING:
    from cosmiq.emulator._api import EmulationResult, Emulator

READOUT_KEYS = frozenset({"spam.false_positive", "spam.false_negative"})
"""T3, the only noise allowed: an exact classical map on the bitstrings (round 4's Q6)."""
DENSITY_ONLY = (
    "this cell was tested in densities only (the sweeps at 28-35 atoms, and complex64, which was "
    "compared with complex128 in densities)"
)
NO_ESTIMATE = (
    "no error estimate: space='blockade' shows none (its self-check was found not to be an "
    "error bound); its accuracy is the tested cell's, in Claims and limits"
)
MAX_MEMORY_NOTE = "max_memory= not applied: the guard is for bypassing calls only"
"""A tested call through an unverified emulator with max_memory=."""
_KINDS: tuple[tuple[type[Observable], str], ...] = (
    (_Density, "density"),
    (_Correlation, "correlation"),
    (_Projector, "projector"),
    (_Probabilities, "probabilities"),
)
"""The memory guard's name for each observable space='blockade' reads."""


def check_options(
    options: EngineOptions, samples_only: bool, blockade: object, unverified: bool = False
) -> None:
    """The constructor's options that space='blockade' runs with: the tested ones. max_memory=
    is the memory guard's budget (contracts C7), and only a call that bypassed a refusal meets
    the guard, so a strict emulator refuses it."""
    if blockade not in (None, "kings"):
        raise FormatError(f"blockade must be None or 'kings', not {blockade!r}")
    fixed = {"method": options.method, "backend": options.backend}
    for name, value in fixed.items():
        if value != "auto":
            why = (
                f"has its own integrator (Chebyshev per 20 ns cell), so {name} must be 'auto', "
                f"not {value!r}"
            )
            refuse("BLK_OPTIONS", why=why)
    if options.gradient not in ("auto", "checkpoint", "none"):
        why = (
            "takes gradients by autograd, checkpointed cell by cell: gradient must be 'auto', "
            f"'checkpoint' or 'none', not {options.gradient!r}"
        )
        refuse("BLK_OPTIONS", why=why)
    if options.tol is not None:
        refuse(
            "BLK_OPTIONS", why="runs its tested tolerance (Chebyshev to 1e-13 per cell), so no tol="
        )
    if options.max_memory is not None and not unverified:
        refuse(
            "BLK_OPTIONS",
            why="doesn't split a run by memory, so no max_memory=",
            fix="leave max_memory None (it is the memory guard's budget, which only a call "
            "through unverified= that bypasses a refusal meets)",
        )
    if samples_only:
        refuse("BLK_SAMPLES_ONLY")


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
    checks: Checks,
) -> "EmulationResult":
    """`Emulator.run` for space='blockade' (the arguments as there; `checks` is the call's)."""
    from cosmiq.emulator._api import (
        EmulationResult,
        _accounting,
        _model,
        _observables,
        _optional_count,
        _positive,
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
    # 1. The options and the noise.
    if keep_state or initial is not None:
        checks.fail("BLK_STATE")
    schedule, spec = _target(schedule, spec)
    step = envelope.DT
    if dt is not None and not math.isclose(_positive(dt, "dt"), envelope.DT, rel_tol=1e-12):
        checks.hit("BLK_DT", dt=dt)
        ratio = envelope.STEP_TIME / float(dt)
        if abs(ratio - round(ratio)) > 1e-9:
            checks.fail("BLK_DT_GRID", dt=dt, ratio=ratio)
        step = float(dt)
    if not math.isclose(spec.species.c6, envelope.C6, rel_tol=1e-12):
        checks.hit("BLK_C6", tested=envelope.C6, c6=spec.species.c6)
    model = _model(noise, spec)
    readout = (model.value("spam.false_positive"), model.value("spam.false_negative"))
    # At the tested 20 ns as before 6c; another dt only once its refusal is bypassed.
    samples = schedule.sample(step) if step == envelope.DT else None
    device = emulator.device or schedule.channels["amplitude"].values.device
    if device.type == "mps":
        checks.fail("BLK_MPS")
    _check_noise(model, device.type == "cuda", checks)
    # 2. The register, the programs, the cells and the request.
    shape = envelope.recognise(schedule.register.positions, emulator.blockade, checks)
    single = emulator.options.precision == "single"
    grad = (
        torch.is_grad_enabled()
        and emulator.options.gradient != "none"
        and (envelope.requires_grad(schedule) or envelope.any_requires_grad(readout))
    )
    batch = schedule.batch_size
    programs = [envelope.classify(schedule, b, shape, grad, checks) for b in range(batch)]
    cuda = device.type == "cuda"
    levels = [envelope.allowed(shape, p, single, cuda, checks) for p in programs]
    _check_request(chosen, shots, envelope.DENSITY in levels, grad, readout, checks)
    if grad:
        for p in programs:
            envelope.check_gradient(schedule, p, checks)
    # 3. Strict: every bypassable refusal met so far, in one error. Unverified: go on. Then
    # the readout's own refusals, still before the guard and the point of record.
    hits = checks.close()
    _check_readout(chosen, shape.n)
    # 4.-5. 63 atoms; the geometry (N² couplings, no keys) and, for a call that bypassed a
    # refusal only (D75), the memory guard.
    _blockade_memory.atoms(shape)
    if samples is None:
        samples = schedule.sample(step)
    geometry = engine.Geometry(
        schedule.register.positions,
        shape.nominal,
        shape.spacing,
        shape.radius,
        spec.species.c6,
    )
    drives = [
        (samples.amplitude[b].to(device), samples.detuning[b].to(device)) for b in range(batch)
    ]
    n_cells = int(samples.t.shape[0])
    guard: str | None = None
    if _guarded(hits):
        budget = emulator.options.max_memory
        if budget is None:
            budget = _blockade_memory.default_budget(device)
        _, estimate = _blockade_memory.check(
            shape,
            geometry,
            budget=budget,
            batch=batch,
            n_cells=n_cells,
            grad=grad,
            itemsize=8 if single else 16,
            dt=step,
            omega=np.stack([om.detach().abs().cpu().numpy() for om, _ in drives]),
            detuning=np.stack([de.detach().abs().cpu().numpy() for _, de in drives]),
            kinds=_kinds(chosen),
            shots=shots,
            maps=any(_nonzero(v) for v in readout),
        )
        guard = (
            f"memory guard: about {estimate} bytes estimated for this call, within the "
            f"{budget}-byte budget"
        )
    # 6. Every row's regime check and jump rule before any row runs (a refused row k must not
    # wait for rows 0 ... k-1). Past them, the point of record (contracts C5.2).
    cell = envelope.STEP_CELL if step == envelope.DT else round(envelope.STEP_TIME / step)
    gaps = [_regime(geometry, om, de, b, batch) for b, (om, de) in enumerate(drives)]
    kicks = [
        _kicks(geometry, p, om, de, b, batch, cell)
        for b, (p, (om, de)) in enumerate(zip(programs, drives, strict=True))
    ]
    reason = _provenance.bypassed(emulator, hits) if hits else None
    # 7. The subspace, and every row's run. A refusal from here on (BLK_C64_OMEGA_GRAD,
    # BLK_FRAME) leaves the count as it is, and says what the call had bypassed (C5.2).
    try:
        notes: list[str] = []
        k = _trajectories(False, shots, trajectories, notes)
        root = seed
        if root is None and shots is not None:
            root = int(torch.randint(0, 2**62, (1,)).item())
        sub = engine.Subspace(geometry, device)
        dtype = engine.C64 if single else engine.C128
        native = _rust_blockade.available(dtype, device)  # as `engine.evolve` chooses
        rows: list[list[Any]] = [[] for _ in chosen]
        shot_rows = []
        context = contextlib.nullcontext() if grad else torch.no_grad()
        with context:
            for b, (omega, deff) in enumerate(drives):
                chi = engine.evolve(
                    sub, omega, deff, step, kicks=kicks[b], dtype=dtype, checkpointed=grad
                )
                keys, dist = sub.distribution(chi, omega[-1], deff[-1])
                # The engine's cells are read on the engine too (`Readout.native`).
                reading = SparseReadout(keys, dist, geometry.n, *readout, native=native)
                for slot, o in zip(rows, chosen, strict=True):
                    slot.append(_value(o, reading, geometry.n, device))
                if shots is not None:
                    seed_b = child_seed(root or 0, b, 0, "shots")
                    shot_rows.append(_sample(keys, dist, geometry.n, shots, seed_b, readout))
    except Refused as error:
        if hits:
            error._add(f"this call had bypassed: {', '.join(_codes(hits))}")
        raise
    expectations = {o.name: torch.cat(slot) for o, slot in zip(chosen, rows, strict=True)}
    shot_tuple = None
    if shots is not None:
        shot_tuple = tuple(
            Shots(labels, pre=pre, post=post, seed=root, device=spec.device.id)
            for labels, pre, post in shot_rows
        )
    used, unused = _accounting(model, False, shots is not None, notes)
    notes += _notes(shape, programs, sub, min(gaps), levels, chosen, step, not hits)
    if guard is not None:
        notes.append(guard)
    elif emulator.options.max_memory is not None:
        notes.append(MAX_MEMORY_NOTE)
    seconds = time.perf_counter() - start
    info = EngineInfo(
        method="blockade",
        backend="rust" if _rust_blockade.available(dtype, device) else "torch",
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
        dt=step,
        n_cells=n_cells,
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
        verified=not hits,
        bypassed=_codes(hits),
        reason=reason,
    )
    probability = next((expectations[o.name] for o in chosen if o.name == "probabilities"), None)
    return EmulationResult(None, expectations, shot_tuple, report, probabilities=probability)


def _guarded(hits: tuple[Hit, ...]) -> bool:
    """Whether the call meets the memory guard: only when it bypassed a refusal (D75). A tested
    call runs as in 6b; exit 7c's runner patches this to read the guard's estimate of one."""
    return bool(hits)


def _check_readout(chosen: list[Observable], n: int) -> None:
    """The readout's own refusals before the point of record: a projector's
    bitstring of the wrong length, and PROBS_LARGE (one row's 2^N distribution), so neither is
    counted, warned about, guarded or evolved before it's refused."""
    for o in chosen:
        if isinstance(o, _Projector):
            for bits in o.bitstrings:
                _index(bits, n)
        elif isinstance(o, _Probabilities):
            refuse_large(1, n, o.allow_large)


def _kinds(chosen: list[Observable]) -> list[str]:
    """The memory guard's kinds of these observables: a projector's once per bitstring."""
    out = []
    for o in chosen:
        for cls, kind in _KINDS:
            if isinstance(o, cls):
                out += [kind] * (len(set(o.bitstrings)) if isinstance(o, _Projector) else 1)
    return out


def _codes(hits: tuple[Hit, ...]) -> tuple[str, ...]:
    """The codes in hit order, without duplicates."""
    return tuple(dict.fromkeys(hit.code for hit in hits))


def _check_noise(model: NoiseModel, cuda: bool, checks: Checks | None = None) -> None:
    with envelope._collecting(checks) as own:
        if model.hardware:
            why = (
                "noise='hardware' is refused in space='blockade': only readout errors were "
                "tested there, and the path would drop the rest"
            )
            own.fail("BLK_NOISE", why=why)
        acting = sorted(
            key for key in model.values if model.active(key) and key not in READOUT_KEYS
        )
        if acting:
            why = (
                f"space='blockade' takes readout errors only (spam.false_positive, "
                f"spam.false_negative); this noise also has {', '.join(acting)} (no other noise "
                "was tested in the subspace, and the path would drop it)"
            )
            own.fail("BLK_NOISE", why=why)
        if cuda and any(model.active(key) for key in READOUT_KEYS):
            own.hit("BLK_READOUT_CUDA")


def _check_request(
    chosen: list[Observable],
    shots: int | None,
    density: bool,
    grad: bool,
    readout: tuple[Value, Value],
    checks: Checks,
) -> None:
    """The observables space='blockade' reads (BLK_OBSERVABLE), a density-only cell's
    (BLK_LEVEL; `density`: a row's cell is density-only), a gradient's (BLK_GRAD_OBS, and
    BLK_GRAD_READOUT for the readout errors)."""
    tested = (_Density, _Correlation, _Probabilities, _Projector)
    for o in chosen:
        if not isinstance(o, tested):
            checks.fail("BLK_OBSERVABLE", name=repr(o.name))
        if density and not isinstance(o, _Density):
            checks.hit("BLK_LEVEL", what=repr(o.name))
        if grad and not isinstance(o, _Density):
            checks.hit("BLK_GRAD_OBS", name=repr(o.name))
    if shots is not None and density:
        checks.hit("BLK_LEVEL", what="shots")
    if grad and envelope.any_requires_grad(readout):
        checks.fail("BLK_GRAD_READOUT")


def _regime(
    geometry: engine.Geometry, omega: torch.Tensor, deff: torch.Tensor, row: int, batch: int
) -> float:
    om, de = omega.detach().cpu().numpy(), deff.detach().cpu().numpy()
    gap = engine.regime(geometry, om, de)
    if gap < engine.KAPPA:
        where = f"batch row {row}: " if batch > 1 else ""
        refuse("BLK_REGIME", where=where, gap=gap, kappa=engine.KAPPA)
    return gap


def _kicks(
    geometry: engine.Geometry,
    program: envelope.Program,
    omega: torch.Tensor,
    deff: torch.Tensor,
    row: int,
    batch: int,
    cell: int = envelope.STEP_CELL,
) -> dict[int, float]:
    """The row's phase step as a kick before `cell` (the 2 µs boundary on the run's cells),
    or BLK_JUMP when it fails the 1e-4 jump rule."""
    if program.step is None:
        return {}
    leak = engine.jump(
        geometry, float(omega[cell].detach()), float(deff[cell].detach()), program.step
    )
    if leak > engine.JUMP_LIMIT:
        where = f"batch row {row}: " if batch > 1 else ""
        refuse("BLK_JUMP", where=where, step=program.step, leak=leak, limit=engine.JUMP_LIMIT)
    return {cell: program.step}


class SparseReadout(Readout):
    """`Readout` over a sparse distribution: (keys, probabilities), keys with bit q = atom q.
    Densities and correlations go through `Readout`'s readout map unchanged; the read
    distribution is built dense only when asked for (`probabilities()`)."""

    def __init__(
        self,
        keys: torch.Tensor,
        p: torch.Tensor,
        n_atoms: int,
        fp: Value,
        fn: Value,
        native: bool = False,
    ) -> None:
        super().__init__(p[None], n_atoms, None, fp, fn, native=native)
        self.keys = keys

    @functools.cached_property
    def raw_density(self) -> torch.Tensor:
        if self.native:
            return _rust_obs.sums(self.probabilities, self.n_atoms, False, self.keys)
        p = self.probabilities[0]
        total = p.new_zeros(self.n_atoms)
        for s in range(0, len(self.keys), engine._BITS_CHUNK):
            total = total + p[s : s + engine._BITS_CHUNK] @ engine.bits(
                self.keys[s : s + engine._BITS_CHUNK], self.n_atoms
            )
        return total[None]

    @functools.cached_property
    def raw_pairs(self) -> torch.Tensor:
        if self.native:
            return _rust_obs.sums(self.probabilities, self.n_atoms, True, self.keys)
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
    levels: list[str],
    chosen: list[Observable],
    step: float,
    verified: bool,
) -> list[str]:
    cells = sorted({p.cell for p in programs})
    classes = [envelope.CLASS_NAMES[cell] for cell in cells]
    on = "20 ns cells (not the device's 4 ns clock)"
    if step != envelope.DT:
        on = f"{step * 1000:g} ns cells (dt={step!r}, not the tested 20 ns)"
    notes = [
        f"space='blockade' on {shape.name}, {', '.join(classes)}: local SW3 at r_c = 2 in the "
        f"blockade subspace (D_P = {sub.dp}, Q1 = {sub.dq}), on {on}, read in the lab frame "
        "(first-order e^-S1)",
        f"regime check: min G/(Ω·w) = {gap:.4g} (κ = {engine.KAPPA:g})",
        NO_ESTIMATE,
    ]
    if not verified:
        notes.append(UNVERIFIED_NOTE)
    if envelope.DENSITY in levels:
        notes.append(DENSITY_ONLY)
    if any(isinstance(o, _Correlation) for o in chosen):
        notes.append(
            "correlation(): the blockade graph's pairs (diagonals included on kings) are the "
            "tested ones; the other pairs are not claimed"
        )
    if any(isinstance(o, _Projector) for o in chosen):
        notes.append("projector(): not claimed (the tests set no pass rule for projectors)")
    return notes
