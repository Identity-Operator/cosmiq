"""`Emulator(space="tensor")`: an MPS run by two-site TDVP, only on the cells its exits tested
(Stage 8.2, contracts B2-B3, D64; docs/emulator.md, "The tensor space").

A run:
1. checks the request: no kept state or `initial=`, no shots, density() and correlation()
   only, no noise, dt None or 0.02, the CPU;
2. checks the register (a uniform 4.8 µm chain on cosmiq-ref-1's C6) and its size, then each
   batch row's program (`classify`: class A or B, φ = 0, no local detuning) against its cell
   (`_tensor_cells`), and for a gradient run the gradient cell, class A's layout and its six
   knots;
3. builds the MPO (every pair, r_c = N - 1; `_tensor_mpo`) and evolves the rows one after
   another (`_tensor_tdvp`) at χ = 32 on 20 ns cells, from |g…g⟩;
4. measures ⟨nᵢ⟩ and ⟨nᵢnⱼ⟩ (`_tensor`) and reports.

Every refusal is hard in v0.1 (`unverified=` opens none of them). The discarded weight is a
diagnostic, not an error bound or estimate (D64); no error estimate is shown.
"""

import contextlib
import math
import numbers
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import Checks, FormatError, refuse
from cosmiq._schedule import Schedule
from cosmiq._wire import ChannelName, ScheduleData
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import _blockade_envelope as envelope
from cosmiq.emulator import _tensor, _tensor_mpo, _tensor_tdvp
from cosmiq.emulator import _tensor_cells as cells
from cosmiq.emulator._contracts import EngineInfo, EngineOptions
from cosmiq.emulator._noise import NoiseModel
from cosmiq.emulator._observables import Observable, _Correlation, _Density
from cosmiq.emulator._report import EmulationReport, TensorReport

if TYPE_CHECKING:
    from cosmiq.emulator._api import EmulationResult, Emulator

Floats = npt.NDArray[np.float64]

DIAGNOSTIC = "discarded weight: a diagnostic, not an error bound or estimate (D64)"
_TESTED = (
    "space='tensor' runs class A (Ω pwl with knots at 0, 0.5, 2, 3.5 and 4 µs, 0 at both ends; Δ "
    "pwl with knots at 0, 2 and 4 µs; φ = 0) and class B (Ω = "
    f"{cells.OMEGA_MAX!r}, Δ = 0), both 4 µs, on 20 ns cells"
)
_GRADIENT_KNOTS: tuple[tuple[ChannelName, frozenset[int]], ...] = (
    ("amplitude", frozenset({1, 2, 3})),
    ("detuning", frozenset({0, 1, 2})),
)
"""Class A's six knots, by channel: the only values a gradient may depend on."""


@dataclass(frozen=True)
class Program:
    """A batch row's program: class "A" or "B", its tested name ("constant" for B; None for
    other knots in the envelope) and class A's knots θ."""

    kind: str
    name: str | None
    theta: tuple[float, ...] | None


def check_options(options: EngineOptions, samples_only: bool, bond_dim: object) -> None:
    """The constructor's options that space='tensor' runs with: the tested ones."""
    if bond_dim is not None and (
        isinstance(bond_dim, bool)
        or not isinstance(bond_dim, int)
        or bond_dim not in cells.BOND_DIMS
    ):
        refuse("TN_BOND", bond_dim=bond_dim, tested="32 (N <= 12) or 64 (N >= 16)")
    if options.precision == "single":
        refuse("TN_PRECISION")
    for name, value in (("method", options.method), ("backend", options.backend)):
        if value != "auto":
            refuse("TN_OPTIONS", why=f"has its own integrator (2TDVP), so no {name}={value!r}")
    if options.tol is not None:
        refuse("TN_OPTIONS", why="runs its tested tolerances (Lanczos to 1e-12), so no tol=")
    if options.max_memory is not None:
        refuse("TN_OPTIONS", why="doesn't split a run by memory, so no max_memory=")
    if options.gradient not in ("auto", "checkpoint", "none"):
        why = (
            "takes gradients by autograd, checkpointed cell by cell: gradient must be 'auto', "
            f"'checkpoint' or 'none', not {options.gradient!r}"
        )
        refuse("TN_OPTIONS", why=why)
    if samples_only:
        refuse("TN_OPTIONS", why="returns expectation values only, so no samples_only")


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
    """`Emulator.run` for space='tensor' (the arguments as there; `checks` is the call's)."""
    from cosmiq.emulator._api import (
        EmulationResult,
        _accounting,
        _observables,
        _optional_count,
        _positive,
        _refuse_mps,
        _target,
    )

    start = time.perf_counter()
    chosen = _observables(observables)
    shots = _optional_count(shots, "shots")
    trajectories = _optional_count(trajectories, "trajectories")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0
    ):
        raise FormatError(f"seed must be a whole number >= 0, not {seed!r}")
    # 1. The request.
    if keep_state or initial is not None:
        refuse("TN_OPTIONS", why="returns expectation values only, so no keep_state or initial=")
    if shots is not None:
        refuse("TN_LEVEL", what="shots")
    for o in chosen:
        if not isinstance(o, _Density | _Correlation):
            refuse("TN_LEVEL", what=f"{o.name!r}")
    if noise is not None or trajectories is not None:
        what = "trajectories=" if noise is None else f"noise={noise!r}"
        refuse("TN_NOISE", what=what)
    if dt is not None and not math.isclose(_positive(dt, "dt"), cells.DT, rel_tol=1e-12):
        refuse("TN_DT", dt=dt)
    schedule, spec = _target(schedule, spec)
    device = emulator.device or schedule.channels["amplitude"].values.device
    _refuse_mps(device)
    if device.type != "cpu":
        refuse("TN_DEVICE", device=str(device))
    # 2. The register, its size, each row's program and cell.
    n = check_register(schedule.register.positions, spec.species.c6)
    chi = cells.bond(n)
    if emulator.bond_dim is not None and emulator.bond_dim != chi:
        refuse("TN_BOND", bond_dim=emulator.bond_dim, tested=f"{chi} at N = {n}")
    grad = (
        torch.is_grad_enabled()
        and emulator.options.gradient != "none"
        and any(c.values.requires_grad for c in schedule.channels.values())
    )
    batch = schedule.batch_size
    programs = [classify(schedule, b) for b in range(batch)]
    for b, program in enumerate(programs):
        where = f"batch row {b}: " if batch > 1 else ""
        check_cell(n, program, grad, where)
        if grad:
            check_gradient(schedule, b, program, where)
    if grad and any(not isinstance(o, _Density) for o in chosen):
        refuse("TN_GRAD", why="gradients in space='tensor' are claimed for density() only")
    checks.close()  # nothing here is bypassable; replayed construction hits would show here
    # 3.-4. The MPO, every row's run and its measurements.
    samples = schedule.sample(cells.DT)
    mpo = _tensor_mpo.static(
        np.asarray(schedule.register.positions, dtype=np.float64),
        spec.species.c6,
        cells.reach(n),
    )
    pairs = any(isinstance(o, _Correlation) for o in chosen)
    dens: list[torch.Tensor] = []
    corr: list[torch.Tensor] = []
    weights: list[float] = []
    bond, residual = 1, 0.0
    context = contextlib.nullcontext() if grad else torch.no_grad()
    with context:
        for b in range(batch):
            omega = samples.amplitude[b].to(torch.float64)
            delta = samples.detuning[b].to(torch.float64)
            mps, _, stats = _tensor_tdvp.evolve(
                mpo, omega, delta, dt=cells.DT, chi=chi, checkpointed=grad
            )
            d, c = _tensor.measure(mps, pairs)
            dens.append(d)
            if c is not None:
                corr.append(c)
            weights.append(stats.discarded)
            bond, residual = max(bond, stats.max_bond), max(residual, stats.residual)
    expectations: dict[str, torch.Tensor] = {}
    for o in chosen:
        expectations[o.name] = torch.stack(dens if isinstance(o, _Density) else corr)
    notes: list[str] = []
    used, unused = _accounting(NoiseModel.none(), False, False, notes)
    tensor = TensorReport(
        bond_dim=chi,
        max_bond_used=bond,
        n_sub=_tensor_tdvp.N_SUB,
        interaction_range=cells.reach(n),
        dropped_tail_rad_per_us=mpo.tail,
        discarded_weight=tuple(weights),
        lanczos_residual=residual,
        cells=tuple((n, p.kind, p.name) for p in programs),
    )
    notes += _notes(n, tensor)
    seconds = time.perf_counter() - start
    info = EngineInfo(
        method="tdvp",
        backend="torch",
        dtype="complex128",
        n_sub=_tensor_tdvp.N_SUB,
        error_estimate=None,
        re_estimated=False,
        estimate_seconds=0.0,
        wall_seconds=seconds,
        peak_memory=None,
        gradient_mode="checkpoint" if grad else None,
    )
    report = EmulationReport(
        device=spec.ref,
        torch_device=str(device),
        dt=cells.DT,
        n_cells=int(samples.t.shape[0]),
        batch_size=batch,
        trajectories=1,
        shots=None,
        shots_per_trajectory=None,
        effective_sample_size=None,
        noise_used=used,
        noise_unused=unused,
        standard_error={},
        calibration_id=None,
        seed=seed,
        chunks=1,
        checkpointed=grad,
        wall_seconds=seconds,
        notes=tuple(notes),
        infos=[info],
        tensor=tensor,
    )
    return EmulationResult(None, expectations, None, report)


def check_register(positions: Floats, c6: float) -> int:
    """The chain's length, or TN_REGISTER (another shape, spacing or C6) or TN_SIZE."""
    n = int(positions.shape[0])
    if not math.isclose(c6, cells.C6, rel_tol=1e-12):
        refuse("TN_REGISTER", why=f"this device's C6 is {c6!r}")
    nominal = envelope.canonical("chain", 1, n, cells.SPACING)
    far = float(np.linalg.norm(positions - positions[0] - nominal, axis=1).max())
    if far > cells.POSITION_TOLERANCE:
        refuse("TN_REGISTER", why=f"this register of {n} atoms is {far:.4g} µm from it")
    if n not in cells.SIZES:
        refuse("TN_SIZE", n=n, tested=", ".join(map(str, cells.SIZES)))
    return n


def classify(schedule: Schedule, row: int) -> Program:
    """Row `row`'s program, matched as a function of time (the module docstring of
    `_tensor_cells`), or TN_DRIVE (local detuning, φ ≠ 0) or TN_PROGRAM."""
    where = f"batch row {row}: " if schedule.batch_size > 1 else ""
    channels = schedule.channels
    if "local_detuning" in channels:
        refuse("TN_DRIVE", where=where, why="a local detuning is refused")
    if bool((channels["phase"].values[row] != 0).any()):
        refuse("TN_DRIVE", where=where, why="this program's phase isn't 0")
    amplitude, detuning = channels["amplitude"], channels["detuning"]
    if amplitude.kind != "pwl" or detuning.kind != "pwl":
        why = f"Ω and Δ must be piecewise linear, as every tested program was; {_TESTED}"
        refuse("TN_PROGRAM", where=where, why=why)
    if not math.isclose(schedule.duration, cells.DURATION, abs_tol=cells.TIME_TOLERANCE):
        why = f"the program lasts {schedule.duration:g} µs; {_TESTED}"
        refuse("TN_PROGRAM", where=where, why=why)
    t = np.union1d(
        np.union1d(amplitude.times, detuning.times), (*cells.OMEGA_TIMES, *cells.DELTA_TIMES)
    )
    om = np.interp(t, amplitude.times, amplitude.values[row].detach().cpu().numpy())
    de = np.interp(t, detuning.times, detuning.values[row].detach().cpu().numpy())
    if max(np.abs(om - cells.OMEGA_MAX).max(), np.abs(de).max()) <= cells.VALUE_TOLERANCE:
        return Program("B", cells.CONSTANT, None)
    knots_om = np.interp(cells.OMEGA_TIMES[1:4], t, om)
    knots_de = np.interp(cells.DELTA_TIMES, t, de)
    theta = tuple(float(x) for x in (*knots_om, *knots_de))
    want_om = np.interp(t, cells.OMEGA_TIMES, (0.0, *theta[:3], 0.0))
    want_de = np.interp(t, cells.DELTA_TIMES, theta[3:])
    if max(np.abs(om - want_om).max(), np.abs(de - want_de).max()) <= cells.VALUE_TOLERANCE:
        return Program("A", cells.tested_name(theta), theta)
    refuse("TN_PROGRAM", where=where, why=f"this program isn't class A or B; {_TESTED}")


def check_cell(n: int, program: Program, grad: bool, where: str) -> None:
    """The program against its cell (TN_PROGRAM), and a gradient against the gradient cell
    (TN_GRAD)."""
    programs = cells.FORWARD.get((program.kind, n))
    if programs is None:
        sizes = sorted(m for kind, m in cells.FORWARD if kind == program.kind)
        why = f"class {program.kind} is claimed at N = {', '.join(map(str, sizes))}, not {n}"
        refuse("TN_PROGRAM", where=where, why=why)
    if not cells.allows(programs, program.name, program.theta):
        why = (
            f"at N = {n}, class {program.kind} is claimed for {cells.listed(programs)}; this "
            f"program's knots are {program.theta}"
        )
        refuse("TN_PROGRAM", where=where, why=why)
    if not grad:
        return
    if program.kind != "A":
        refuse("TN_GRAD", why=f"{where}gradients in space='tensor' are claimed for class A only")
    allowed = cells.GRADIENT.get(n)
    if allowed is None:
        grads = ", ".join(map(str, sorted(cells.GRADIENT)))
        refuse("TN_GRAD", why=f"{where}gradients in space='tensor' are claimed at N = {grads}")
    if not cells.allows(allowed, program.name, program.theta):
        why = f"{where}at N = {n}, gradients are claimed for {cells.listed(allowed)}"
        refuse("TN_GRAD", why=why)


def check_gradient(schedule: Schedule, row: int, program: Program, where: str) -> None:
    """A gradient run is written in class A's layout, and depends on its six knots only."""
    channels = schedule.channels
    if channels["phase"].values.requires_grad:
        refuse("TN_GRAD", why=f"{where}gradients with respect to the phase are refused")
    layout = cells.knots_layout(channels["amplitude"].times, cells.OMEGA_TIMES)
    if not layout or not cells.knots_layout(channels["detuning"].times, cells.DELTA_TIMES):
        why = (
            f"{where}a gradient run must be written in class A's layout itself (Ω knots at 0, "
            "0.5, 2, 3.5 and 4 µs, Δ knots at 0, 2 and 4 µs)"
        )
        refuse("TN_GRAD", why=why)
    for name, free in _GRADIENT_KNOTS:
        loose = {k for k, f in enumerate(channels[name].free) if f} - free
        if channels[name].values.requires_grad and loose:
            why = (
                f"{where}gradients in space='tensor' are taken with respect to class A's six "
                f"knots only; the {name}'s knot(s) {sorted(loose)} depend on parameters too"
            )
            refuse("TN_GRAD", why=why)


def _notes(n: int, tensor: TensorReport) -> list[str]:
    notes = [
        f"space='tensor' on a chain of {n} atoms: an MPS by two-site TDVP at bond_dim "
        f"{tensor.bond_dim} (largest bond used {tensor.max_bond_used}), the MPO holding every "
        f"pair (r_c = {tensor.interaction_range}, dropped tail "
        f"{tensor.dropped_tail_rad_per_us:.4g} rad/µs), {tensor.n_sub} substep(s) per 20 ns "
        "cell (not the device's 4 ns clock), complex128 on the CPU",
        DIAGNOSTIC,
    ]
    if tensor.lanczos_residual > _tensor_tdvp.LANCZOS_TOL:
        notes.append(
            f"a Lanczos exponential stopped at m = {_tensor_tdvp.LANCZOS_MAX} with its residual "
            f"estimate {tensor.lanczos_residual!r} above {_tensor_tdvp.LANCZOS_TOL!r}"
        )
    return notes
