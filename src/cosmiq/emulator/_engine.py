"""The engine's entry points (owner: agent A). The signatures and docstrings are the contract
with the front end; the bodies are agent A's.
"""

import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

import torch

from cosmiq._errors import STRICT, Accepted, FormatError, Gate, refuse
from cosmiq.emulator import (
    _density,
    _memory,
    _provenance,
    _rust,
    _rust_dense,
    _rust_density,
    _split,
    _threads,
    _trajectory,
    _triton,
)
from cosmiq.emulator._adjoint import Run, SplitFunction
from cosmiq.emulator._contracts import (
    Backend,
    EngineInfo,
    EngineOptions,
    Evolution,
    Probe,
    Problem,
    Record,
)
from cosmiq.emulator._dense import check_size, evolve_dense, initial_state
from cosmiq.emulator._hamiltonian import interaction_diagonal, local_field, occupation_diagonal
from cosmiq.emulator._krylov import evolve_krylov
from cosmiq.emulator._precision import (
    certificate_limit,
    default_tol,
    dtype_name,
    finest_tol,
    storage_dtype,
)

KRYLOV_SINGLE_FROM = 20
"""`precision="auto"` on CUDA, when split in complex64 can't meet tol and no gradient is
needed: from this many atoms, `krylov` in complex64 instead of split in complex128 (an RTX
3090 measured it 1.6-2.1x faster from N = 20, and 35-45x more accurate; slower at N = 16)."""
ORDERS = (2, 4)
"""The split orders `evolve` weighs: order 4 when it's guessed to cost fewer rotation layers."""
BACKWARD = 3
"""A gradient run's backward pass costs about this many forward passes a rotation layer (an
RTX 3090 at N = 26: 38 ms against 13; the CPU at N = 20: about 2): the order rule weighs its
kept run's layers by it."""
N_SUB_MAX = {"cpu": 512, "cuda": 64}
"""`method="auto"` without gradients: above this many substeps per cell, `krylov` instead
of `split`. Per device class. CPU (Intel i7, torch 2.2, N = 6-14, 4-6 µm): a Krylov cell
costs as much as 100-1700 split substeps, while split needed only 18-96, so split wins
throughout and Krylov is kept for extreme interactions. CUDA: set by the GPU session."""
N_DENSE = 4
"""method="auto" runs `dense` on the CPU up to this many atoms: there, dense was faster than
split's auto path, with a gradient and without; above it, it wasn't with a gradient. Below 2,
no routing (`_routed`)."""

C128 = torch.complex128
_METHODS = ("auto", "split", "krylov", "dense", "density_matrix")
_BACKENDS = ("auto", "torch-ref", "torch-kron", "triton", "rust")
_PRECISIONS = ("auto", "single", "double")
_GRADIENTS = ("auto", "adjoint", "checkpoint", "none", "trajectory")
_CELLS = ("midpoint", "cf4")


def evolve(
    problem: Problem, options: EngineOptions | None = None, gate: Accepted = STRICT
) -> Evolution:
    """ψ(T) for every row of `problem`, on the problem's torch device.

    - Gradients: when any of `omega`, `phase`, `detuning` or `initial` requires grad, the
      returned state is differentiable with respect to them, by the reversible adjoint
      (`gradient="adjoint"`) or by checkpointing, which stores at most
      `_memory.CHECKPOINT_SLOTS` states. The forward pass keeps only ψ(T) and the per-cell
      inputs, whatever n_t is.
    - The batch is evolved as given: chunking is the front end's job (`memory_estimate`).
    - Raises FormatError for options that contradict the problem (`gradient="none"` with
      inputs that require grad, `dense` above 12 atoms, `krylov` with inputs that require
      grad, `device="mps"`), and MemoryError, naming the estimate, when the batch can't fit
      `max_memory`.
    - `method="density_matrix"` evolves rho (`_density`), with `Problem.channels`; every other
      method refuses channels.
    - `gate`: the codes the front end's call bypassed through `unverified=` (6c-2), from its
      `Checks.close()`. The engine re-checks DM_SIZE, DM_GRAD_SIZE, TRAJ_SIZE, TRAJ_C64 and
      ENG_CPU against it, and refuses any it doesn't hold: `STRICT`, the default, holds none.
    - `method="auto"` runs `dense` on the CPU up to N_DENSE atoms (`_routed`), with no error
      estimate: the exact cell model.
    - CPU threads: the call runs at `_threads.applied`'s count (`options.threads`), restored
      when it returns or raises; the count it set is the last note. Under "auto" a
      density_matrix run skips `_threads.TABLE` (its entries each cost far more than an
      amplitude): torch's count, held to the usable CPUs.
    """
    options = EngineOptions() if options is None else options
    _check_options(options, gate)
    with _threads.applied(
        problem.n_atoms,
        problem.batch_size,
        options.threads,
        problem.omega.device,
        table=options.method != "density_matrix",
    ) as note:
        start = time.perf_counter()
        device = problem.omega.device
        check_rust_device(options.backend, device)
        grad = _needs_grad(problem)
        if options.method == "density_matrix":
            return _noted(_evolve_density(problem, options, grad, start, gate), note)
        if problem.channels is not None:
            raise FormatError(
                f"Problem.channels are method='density_matrix''s, not {options.method!r}'s"
            )
        dtype = storage_dtype(options.precision, device)
        if problem.open:
            _check_open(options, grad, problem, gate)
        if grad and options.gradient == "trajectory":
            if not problem.open:
                raise FormatError(
                    "gradient='trajectory' is for noise='hardware' (damping and a per-cell"
                    " callback, with its Record); this problem has neither"
                )
            return _noted(_evolve_trajectory(problem, options, start, gate), note)
        if grad and options.gradient == "none":
            raise FormatError("gradient='none', but some of the problem's inputs require grad")
        if grad and options.method == "krylov":
            refuse("ENG_KRYLOV_GRAD")
        if options.method == "dense":
            check_size(problem.n_atoms)
        tol = default_tol(dtype) if options.tol is None else options.tol
        # Under "auto", a tol only complex128 can reach moves the run to double, below.
        floor_dtype = C128 if options.precision == "auto" else dtype
        if not tol >= finest_tol(floor_dtype):
            refuse(
                "ENG_TOL_FLOOR",
                floor=finest_tol(floor_dtype),
                dtype=dtype_name(floor_dtype),
                tol=tol,
            )
        budget = _Memory.of(options, device)
        notes: list[str] = []
        if options.precision == "auto":
            notes.append(f"precision auto: {dtype_name(dtype)} on {device.type}")
        _reset_peak(device)
        if _routed(problem, options, grad, device, budget.limit):
            notes.append(
                f"method auto: dense (N <= {N_DENSE} on the CPU: the exact cell model, no error"
                " estimate)"
            )
            native = _rust_dense.chosen(problem, options.backend)
            state = evolve_dense(problem, native=native)
            info = _info("dense", _rust.NAME if native else None, C128, start, device, notes)
            return _noted(Evolution(state, info), note)
        if options.method == "dense":
            _fits(problem, "dense", _dense_backend(problem, options), C128, grad, budget.limit)
            if dtype != torch.complex128:
                notes.append("dense always runs in complex128")
            native = _rust_dense.chosen(problem, options.backend)
            state = evolve_dense(problem, native=native)
            info = _info("dense", _rust.NAME if native else None, C128, start, device, notes)
            return _noted(Evolution(state, info), note)
        if options.method == "krylov":
            evolution = _krylov(problem, options, dtype, tol, budget, start, notes, gate=gate)
            return _noted(evolution, note)
        evolution = _split_or_krylov(
            problem, options, dtype, tol, grad, budget, start, notes, gate=gate
        )
        return _noted(evolution, note)


def _noted(evolution: Evolution, note: str | None) -> Evolution:
    """`evolution`, with the thread count `evolve` set (`_threads.applied`) as its last note."""
    if note is not None:
        evolution.info.notes = (*evolution.info.notes, note)
    return evolution


def _routed(
    problem: Problem, options: EngineOptions, grad: bool, device: torch.device, limit: int
) -> bool:
    """`method="auto"` runs `dense` when all hold: N_DENSE ≥ 2, the CPU, at most N_DENSE atoms,
    a closed problem, `gradient` "auto" or "none" (dense is exact for the cell model, and
    faster without a gradient too),
    `backend` "auto", `precision` not "single" (dense runs in complex128), no `n_sub`, and
    dense's memory within `limit` (`max_memory`). Otherwise split's path, as in 0.1.0."""
    return (
        options.method == "auto"
        and N_DENSE >= 2
        and device.type == "cpu"
        and problem.n_atoms <= N_DENSE
        and not problem.open
        and options.gradient in ("auto", "none")
        and options.backend == "auto"
        and options.precision != "single"
        and options.n_sub is None
        and _need(problem, "dense", _dense_backend(problem, options), torch.complex128, grad)
        <= limit
    )


def _dense_backend(problem: Problem, options: EngineOptions) -> str:
    """The memory model's backend for `dense`: "rust" when the engine runs it (its own count,
    `_memory.native_dense`), else torch's."""
    return _rust.NAME if _rust_dense.chosen(problem, options.backend) else ""


def repeat(options: EngineOptions, info: EngineInfo) -> EngineOptions:
    """The options that take the very steps of the run `info` reports, with no error control
    (and so no tol): a split run's backend, precision, n_sub and order (other runs' options are
    returned as they are). The front end's checkpointed chunks recompute their forward with
    them in the backward pass, so that the recompute can't settle on another n_sub or order
    where the arithmetic isn't bitwise reproducible (CUDA), and the gradient is the state's.
    A `density_matrix` run's are its backend and n_sub (complex128 and Strang always)."""
    if info.method == "density_matrix" and info.n_sub is not None:
        return replace(
            options, backend=cast(Backend, info.backend), tol=None, n_sub=info.n_sub, order=2
        )
    if info.method != "split" or info.n_sub is None or info.order not in (2, 4):
        return options
    return replace(
        options,
        method="split",
        backend=cast(Backend, info.backend),
        precision="double" if info.dtype == "complex128" else "single",
        tol=None,
        n_sub=info.n_sub,
        order=cast(Literal[2, 4], info.order),
    )


def memory_estimate(
    n_atoms: int,
    batch_size: int,
    *,
    shared_positions: bool,
    requires_grad: bool,
    options: EngineOptions,
    device: torch.device,
    n_cells: int | None = None,
    gate: Accepted = STRICT,
) -> int:
    """Bytes `evolve` would need for a problem of this size, with the method, backend and
    precision that `options` resolve to on `device`. The front end chunks its batch with it,
    and wraps each chunk in `torch.utils.checkpoint` when a gradient run needs more than one
    chunk.

    `n_cells` (n_t) sizes the per-cell arrays (uᵢ and its cotangent, [W, B, n_t, N]) and
    dense's autograd graph; without it, they aren't counted. `gradient="checkpoint"` stores at
    most `_memory.CHECKPOINT_SLOTS` states (`_memory.checkpoint_plan`); n_sub comes from the
    error control on the problem's values, so this counts the cap, and `evolve` checks the
    exact figure. `gate`: as `evolve`'s (6c-2); a size or option it doesn't accept is refused
    here too, before any chunk is sized."""
    _check_options(options, gate)
    dtype = storage_dtype(options.precision, device)
    method = options.method
    if method == "density_matrix":
        _density.check_size(n_atoms, requires_grad, gate)
    if method in ("dense", "density_matrix"):
        dtype = torch.complex128
    elif method == "auto":
        method = "split"
    backend = "torch-ref" if options.backend == "torch-ref" else "torch-kron"
    if method == "density_matrix" and _rust_density.chosen(n_atoms, options.backend, device):
        backend = _rust.NAME  # the engine's own count (`_memory.native_density`)
    schemes = (_split.STRANG, _split.FOURTH)
    if requires_grad and options.gradient == "trajectory":
        # The record pass (a forward) and then its replay under autograd: the larger.
        forward = memory_estimate(
            n_atoms,
            batch_size,
            shared_positions=shared_positions,
            requires_grad=False,
            options=options,
            device=device,
            n_cells=n_cells,
            gate=gate,
        )
        strang = _split.STRANG
        return max(
            forward,
            _memory.trajectory(
                n_atoms,
                batch_size,
                shared_positions=shared_positions,
                backend=backend,
                dtype=dtype,
                n_cells=n_cells,
                steps=_memory.DENSITY_SUBSTEPS * strang.stages,
                phase_arrays=len(strang.phase_weights),
                rotation_weights=len(strang.rotation_weights),
            ),
        )
    return _memory.estimate(
        n_atoms,
        batch_size,
        shared_positions=shared_positions,
        requires_grad=requires_grad,
        method=method,
        backend=backend,
        dtype=dtype,
        n_cells=n_cells,
        checkpoint=requires_grad and options.gradient == "checkpoint",
        phase_arrays=max(len(s.phase_weights) for s in schemes),
        rotation_weights=max(len(s.rotation_weights) for s in schemes),
        sub_cells=2 if options.cells == "cf4" else 1,
    )


def _evolve_density(
    problem: Problem, options: EngineOptions, grad: bool, start: float, gate: Accepted = STRICT
) -> Evolution:
    """`method="density_matrix"`: rho(T) at the n_sub split's error control picks on the full
    problem (channels and losses included), or at `options.n_sub`; with a gradient, a run of
    its own at that n_sub under autograd (`_density`)."""
    if grad and options.gradient == "none":
        raise FormatError("gradient='none', but some of the problem's inputs require grad")
    _density.check_problem(problem, grad, gate)
    device = problem.omega.device
    storage_dtype(options.precision, device)  # refuses "mps"
    check_cpu(device, "method='density_matrix'", gate)
    tol = default_tol(C128) if options.tol is None else options.tol
    if not tol >= finest_tol(C128):
        refuse("ENG_TOL_FLOOR", floor=finest_tol(C128), dtype="complex128", tol=tol)
    budget = _Memory.of(options, device)
    name = "torch-ref" if options.backend == "torch-ref" else "torch-kron"
    if _rust_density.chosen(problem.n_atoms, options.backend, device):
        name = _rust.NAME
    atoms, cells = problem.n_atoms, problem.n_cells
    notes = [
        f"method density_matrix: rho as a state of 2N = {2 * atoms} atoms on {name}, complex128;"
        " per substep D(τ/2)·Strang(τ)·D(τ/2), D the exact single-atom channels"
    ]
    if options.precision == "auto":
        notes.append("precision auto: complex128 (density_matrix runs in complex128 only)")
    _reset_peak(device)
    _fits(problem, "density_matrix", name, C128, grad, budget.limit)
    density = _density.Density(problem, name, grad=grad)
    error, seconds, runs, re_estimated = None, 0.0, [], False
    if options.n_sub is not None:
        n_sub = options.n_sub
        notes.append(f"order 2 (Strang) and n_sub {n_sub} given: no error control")
        state = None
    else:
        bound = _split.drive_bound(
            problem.omega.detach(),
            problem.detuning.detach(),
            local_field(problem.positions, problem.c6),
        )
        strang = _split.STRANG
        least = _split.least_n(strang, problem.dt, bound)
        guess = _split.guess(strang, dt=problem.dt, cells=cells, atoms=atoms, bound=bound, tol=tol)

        def run(n: int) -> torch.Tensor:
            began = time.perf_counter()
            state = density.run(n)
            _sync(device)
            runs.append(Probe(n, strang.name, name, "complex128", time.perf_counter() - began))
            return state

        choice = _split.control(
            run=run,
            order=2,
            tol=tol,
            rounding=_split.rounding_rate(2 * atoms, cells, C128, strang, backend=name),
            start=max(least, guess),
            least=least,
            smallest=grad,
        )
        n_sub, error, re_estimated = choice.n_sub, choice.error, True
        notes.append(_runs(runs))
        coarse, fine = choice.pair
        notes.append(
            f"n_sub {n_sub}: of the probe pair at {coarse} and {fine}, Richardson on the"
            " Hilbert-Schmidt norm of rho, channels and losses included"
        )
        if not choice.meets:
            notes.append(_above(C128, n_sub * cells, "steps", choice.error, tol))
            _warn_above(options, C128, n_sub * cells, "steps", choice.error, tol, gate)
        kept = next(r for r in reversed(runs) if r.n == n_sub)
        # A gradient run's kept probe isn't the result: its run of its own is, under autograd.
        seconds = choice.seconds - (0.0 if grad else kept.seconds)
        state = None if grad else choice.state
        del choice  # a gradient run's probe, before its run of its own
    if grad:
        _fits(problem, "density_matrix", name, C128, grad, budget.limit, n_sub=n_sub)
        notes.append(density.gradient_note(n_sub))
        state = density.tracked(n_sub)
    elif state is None:
        state = density.run(n_sub)
    info = _info("density_matrix", name, C128, start, device, notes)
    info.n_sub, info.order = n_sub, 2
    info.error_estimate, info.re_estimated, info.estimate_seconds = error, re_estimated, seconds
    info.probes = tuple(runs)
    if grad:
        state = _density.mark(state, info, density.gradient_mode)
    info.wall_seconds, info.peak_memory = time.perf_counter() - start, _peak(device)
    return Evolution(state, info)


def _evolve_trajectory(
    problem: Problem, options: EngineOptions, start: float, gate: Accepted = STRICT
) -> Evolution:
    """`gradient="trajectory"` (`_trajectory`, contracts §A2): the record pass, the problem's
    own forward without autograd (its callback fills `problem.record`), then the replay under
    autograd at that pass's n_sub, scheme, backend and dtype, with each row's log p(record)."""
    record = cast(Record, problem.record)  # `_check_open` checked it
    check_cpu(problem.omega.device, "gradient='trajectory'", gate)
    with torch.no_grad():
        detached = replace(
            problem,
            omega=problem.omega.detach(),
            phase=problem.phase.detach(),
            detuning=problem.detuning.detach(),
            initial=None if problem.initial is None else problem.initial.detach(),
        )
        # The record pass runs at the count this call set: it doesn't choose its own.
        info = evolve(detached, replace(options, threads="torch"), gate).info
    if record.deferred:
        refuse("TRAJ_DEFERRAL")
    budget = _Memory.of(options, problem.omega.device)
    scheme = _split.STRANG  # the record pass's: `_order` and `_check_options` keep it there
    dtype = C128 if info.dtype == "complex128" else torch.complex64
    need = _memory.trajectory(
        problem.n_atoms,
        problem.batch_size,
        shared_positions=problem.positions.shape[0] == 1,
        backend=str(info.backend),
        dtype=dtype,
        n_cells=problem.n_cells,
        steps=int(info.n_sub or 1) * scheme.stages,
        phase_arrays=len(scheme.phase_weights),
        rotation_weights=len(scheme.rotation_weights),
        events=_trajectory.boundaries(record),
    )
    if need > budget.limit:
        refuse("ENG_MEMORY", why=_too_big(need, budget.limit, problem, "trajectory replay", dtype))
    state, score = _trajectory.replay(problem, info)
    info.notes = (
        *info.notes,
        f"{_trajectory.NOTE}: the run above is the record pass; its replay under autograd, at"
        f" n_sub {info.n_sub}, applies its {sum(map(len, record.events))} recorded events and"
        " sums each trajectory's log p(record)",
    )
    info.wall_seconds = time.perf_counter() - start
    return Evolution(_trajectory.mark(state, info), info, score)


def _split_or_krylov(
    problem: Problem,
    options: EngineOptions,
    dtype: torch.dtype,
    tol: float,
    grad: bool,
    budget: "_Memory",
    start: float,
    notes: list[str],
    spent: float = 0.0,
    probes: tuple[Probe, ...] = (),
    *,
    gate: Accepted = STRICT,
) -> Evolution:
    """`spent` and `probes`: the error control's seconds and runs of an earlier attempt
    (complex64, before double). `gate`: `evolve`'s, for `_warn_above`."""
    atoms, device = problem.n_atoms, problem.omega.device
    estimator: _split.Backend = (
        _split.RefBackend(atoms) if options.backend == "torch-ref" else _split.KronBackend(atoms)
    )
    if _rust.chosen(options.backend, device, dtype):
        estimator = _rust.RustBackend(atoms)
    v = interaction_diagonal(problem.positions, problem.c6)
    if options.n_sub is not None:
        scheme = _split.FOURTH if options.order == 4 else _split.STRANG
        _fits(problem, "split", estimator.name, dtype, grad, budget.limit, scheme)
        notes.append(
            f"order {scheme.order} ({scheme.name}) and n_sub {options.n_sub} given: no error"
            " control"
        )
        bound = _split.drive_bound(
            problem.omega.detach(),
            problem.detuning.detach(),
            local_field(problem.positions, problem.c6),
        )
        least = _split.least_n(scheme, problem.dt, bound)
        if options.n_sub < least:
            notes.append(
                f"n_sub {options.n_sub} is below the {least} substeps the error control's"
                f" angle floor asks for (PROBE_ANGLE, {_split.PROBE_ANGLE:g} rad)"
            )
        layers = options.n_sub * scheme.stages
        backend = _backend(options, problem, dtype, layers, estimator, notes)
        n_sub = options.n_sub
        return _main(problem, options, dtype, grad, budget, start, notes, backend, scheme, n_sub, v)
    omega, phase, detuning = (
        problem.omega.detach(),
        problem.phase.detach(),
        problem.detuning.detach(),
    )
    psi0 = initial_state(problem, dtype).detach()
    bound = _split.drive_bound(omega, detuning, local_field(problem.positions, problem.c6))
    scheme, guesses = _order(
        problem,
        bound,
        tol,
        dtype,
        grad,
        estimator.name,
        budget,
        notes,
        strang_only=options.gradient == "trajectory",
    )
    _fits(problem, "split", estimator.name, dtype, grad, budget.limit, scheme)
    least = _split.least_n(scheme, problem.dt, bound)
    first = guesses[scheme.order]
    limit = N_SUB_MAX.get(device.type, N_SUB_MAX["cpu"])
    krylov = _need(problem, "krylov", "", dtype, False) <= budget.limit
    # method auto without a gradient: past `limit` layers a cell, krylov instead (when it fits),
    # but never for an open problem (damping or a callback), which only split evolves.
    routed = options.method == "auto" and not grad and krylov and not problem.open
    backend = _backend(options, problem, dtype, first * scheme.stages, estimator, notes)
    runs = list(probes)

    def run(n: int) -> torch.Tensor:
        began = time.perf_counter()
        tau = problem.dt / n
        u = _split.scheme_u(omega, phase, detuning, tau, scheme, native=backend.name == "rust")
        phases = _split.Phases.build(v, tau, dtype, scheme)
        state = _split.integrate(backend, u, psi0, phases, n, scheme)
        _sync(device)
        seconds = time.perf_counter() - began
        runs.append(Probe(n, scheme.name, backend.name, dtype_name(dtype), seconds))
        return state

    choice = _split.control(
        run=run,
        order=scheme.order,
        tol=tol,
        rounding=_split.rounding_rate(atoms, problem.n_cells, dtype, scheme, backend=backend.name),
        start=first,
        least=least,
        smallest=grad,
        cap=limit // scheme.stages if routed else None,
        fine_at_one=None if probes or problem.open else _split.FINE_AT_ONE.get(scheme.order),
    )
    ours = runs[len(probes) :]
    if ours:
        notes.append(_runs(ours))
    if choice.capped:
        notes.append(
            f"method auto: krylov, since split would need about {choice.n_sub * scheme.stages}"
            f" layers a cell > {limit}"
        )
        seconds = spent + choice.seconds
        return _krylov(
            problem, options, dtype, tol, budget, start, notes, v, seconds, runs, gate=gate
        )
    # The kept run is a probe run: its own time is the forward's, not the error control's. An
    # open problem keeps none (its run is a separate one with damping and callback).
    kept = next(r for r in reversed(ours) if r.n == choice.n_sub)
    reused = 0.0 if problem.open else kept.seconds
    if problem.open:  # its probe isn't the result: let go of it before the run of its own
        choice = replace(choice, state=None)
    seconds = spent + choice.seconds - reused
    coarse, fine = choice.pair
    notes.append(f"n_sub {choice.n_sub}: of the probe pair at {coarse} and {fine}")
    if choice.fine_at_one:
        margin = _split.FINE_AT_ONE[scheme.order]
        notes.append(
            f"the fine run at 2 substeps reported with the margin {margin:g}"
            " (its coarse run at 1 missed tol)"
        )
    layers = choice.n_sub * scheme.stages
    if not choice.meets:
        why = _above(dtype, layers * problem.n_cells, "steps", choice.error, tol)
        spent_all = seconds + reused  # nothing of this attempt is kept
        if (
            _to_double(options, dtype)
            and options.method == "auto"
            and not grad
            and not problem.open
            and atoms >= KRYLOV_SINGLE_FROM
            and krylov
        ):
            notes.append(f"{why}; using krylov in {dtype_name(dtype)}")
            return _krylov(
                problem, options, dtype, tol, budget, start, notes, v, spent_all, runs, gate=gate
            )
        if (
            _to_double(options, dtype)
            and _need(problem, "split", estimator.name, C128, grad) <= budget.limit
        ):
            notes.append(f"{why}; using double")
            return _split_or_krylov(
                problem,
                options,
                C128,
                tol,
                grad,
                budget,
                start,
                notes,
                spent_all,
                tuple(runs),
                gate=gate,
            )
        notes.append(why)
        _warn_above(options, dtype, layers * problem.n_cells, "steps", choice.error, tol, gate)
    if options.method == "auto":
        if grad:
            notes.append("method auto: split, since inputs require grad (n_sub uncapped)")
        elif layers > limit:
            notes.append(
                f"method auto: split with {layers} layers a cell > {limit}, since krylov's"
                " vectors don't fit max_memory"
            )
        else:
            notes.append(f"method auto: split ({layers} layers a cell <= {limit})")
    evolution = _main(
        problem,
        options,
        dtype,
        grad,
        budget,
        start,
        notes,
        backend,
        scheme,
        choice.n_sub,
        v,
        choice.state,
    )
    info = evolution.info
    info.error_estimate, info.re_estimated, info.estimate_seconds = choice.error, True, seconds
    info.probes = tuple(runs)
    return evolution


def _order(
    problem: Problem,
    bound: tuple[float, float, float],
    tol: float,
    dtype: torch.dtype,
    grad: bool,
    backend: str,
    budget: "_Memory",
    notes: list[str],
    *,
    strang_only: bool = False,
) -> tuple[_split.Scheme, dict[int, int]]:
    """The split order, and each order's guess at its kept run's n, from the drive bound and the
    problem (`_split.guess`, at least `_split.least_n`), without probing either: the order
    guessed to cost fewer rotation layers a cell (order 4 on a tie). The cost is the first
    probe pair's two runs (`_split.pair_for`), and in a gradient run BACKWARD times the kept
    run's, the coarse one when the guess says it meets tol. Order 4 falls back to Strang when
    only Strang fits max_memory, the budget `_fits` enforces. `strang_only`
    (`gradient="trajectory"`): Strang, the order its record pass and replay are tested at."""
    strang, fourth = _split.STRANG, _split.FOURTH
    guesses, layers = {}, {}
    for s in (strang, fourth):
        least = _split.least_n(s, problem.dt, bound)
        guess = _split.guess(
            s, dt=problem.dt, cells=problem.n_cells, atoms=problem.n_atoms, bound=bound, tol=tol
        )
        coarse, fine = _split.pair_for(max(least, guess), least)
        kept = coarse if grad and guess <= coarse else fine
        guesses[s.order] = max(least, guess)
        layers[s.order] = s.stages * (coarse + fine + (BACKWARD * kept if grad else 0))
    if strang_only:
        notes.append(
            f"order 2 (Strang): gradient='trajectory' records and replays Strang only; guessed"
            f" {guesses[2]} substeps a cell"
        )
        return strang, guesses
    four = 4 in ORDERS and (2 not in ORDERS or layers[4] <= layers[2])
    if four and 2 in ORDERS:
        need = _need(problem, "split", backend, dtype, grad, fourth)
        if need > budget.limit:
            notes.append(
                f"order 2 (Strang): order 4 would need about {need / 2**30:.2f} GiB, more than"
                f" max_memory ({budget.limit / 2**30:.2f} GiB)"
            )
            return strang, guesses
    chosen, other = (fourth, strang) if four else (strang, fourth)
    notes.append(
        f"order {chosen.order} ({chosen.name}): guessed {guesses[chosen.order]} substeps a cell,"
        f" {layers[chosen.order]} rotation layers with its probes"
        + (" and backward" if grad else "")
        + f", against order {other.order}'s {layers[other.order]}"
    )
    return chosen, guesses


def _backend(
    options: EngineOptions,
    problem: Problem,
    dtype: torch.dtype,
    layers: int,
    estimator: _split.Backend,
    notes: list[str],
) -> _split.Backend:
    """`estimator`, or Triton when its gate passes for a run of `layers` rotation layers a cell
    (the probes and the kept run all use it)."""
    if options.backend not in ("auto", "triton"):
        return estimator
    if problem.open:  # backend="triton" is refused for it (`_check_open`)
        notes.append(
            f"backend auto: {estimator.name} (damping and a per-cell callback run on torch)"
        )
        return estimator
    explicit = options.backend == "triton"
    use, why = _triton.gate(
        problem.omega.device,
        dtype,
        problem.n_atoms,
        problem.batch_size,
        layers * problem.n_cells,
        explicit=explicit,
    )
    backend = _triton.TritonBackend(problem.n_atoms, explicit=explicit) if use else estimator
    notes.append(f"backend {options.backend}: {backend.name}" + ("" if use else f" ({why})"))
    return backend


def _main(
    problem: Problem,
    options: EngineOptions,
    dtype: torch.dtype,
    grad: bool,
    budget: "_Memory",
    start: float,
    notes: list[str],
    backend: _split.Backend,
    scheme: _split.Scheme,
    n_sub: int,
    v: torch.Tensor,
    precomputed: torch.Tensor | None = None,
) -> Evolution:
    """The run itself at n_sub, on V = `v`: the error control's kept run (`precomputed`), or a
    run of its own (`options.n_sub` given); with a gradient, wrapped in the adjoint's
    Function."""
    atoms, device = problem.n_atoms, problem.omega.device
    damping = None if problem.damping is None else occupation_diagonal(problem.damping)
    phases = _split.Phases.build(v, problem.dt / n_sub, dtype, scheme, damping)
    mode = options.gradient
    steps_count = n_sub * scheme.stages * problem.n_cells
    sizes = {
        "shared_positions": problem.positions.shape[0] == 1,
        "requires_grad": True,
        "method": "split",
        "backend": backend.name,
        "dtype": dtype,
        "n_cells": problem.n_cells,
        "phase_arrays": len(scheme.phase_weights),
        "rotation_weights": len(scheme.rotation_weights),
    }
    adjoint_bytes = _memory.estimate(atoms, problem.batch_size, **sizes)  # type: ignore[arg-type]
    state_bytes = problem.batch_size * (1 << atoms) * torch.empty((), dtype=dtype).element_size()
    spare = (budget.capacity - adjoint_bytes) // state_bytes
    slots = int(max(4, min(_memory.CHECKPOINT_SLOTS, spare)))
    checkpoint_bytes = _memory.estimate(
        atoms,
        problem.batch_size,
        n_steps=steps_count,
        checkpoint=True,
        slots=slots,
        **sizes,  # type: ignore[arg-type]
    )
    if grad and mode == "checkpoint" and checkpoint_bytes > budget.limit:
        why = _too_big(checkpoint_bytes, budget.limit, problem, "split, checkpoint", dtype)
        refuse("ENG_MEMORY", why=why)
    state: torch.Tensor
    if grad:
        u = _split.tracked_scheme_u(
            problem.omega,
            problem.phase,
            problem.detuning,
            problem.dt / n_sub,
            scheme,
            native=backend.name == "rust",
        )
        steps = _split.Steps(backend, u.detach(), phases, n_sub, dtype, scheme)
        initial = None if problem.initial is None else problem.initial.to(dtype)
        info = _info("split", backend.name, dtype, start, device, notes)
        payload = Run(
            steps=steps,
            initial=initial,
            info=info,
            mode=mode,
            limit=certificate_limit(dtype),
            checkpoint_bytes=checkpoint_bytes,
            max_memory=budget.limit,
            precomputed=precomputed,
            slots=slots,
        )
        state = SplitFunction.apply(u, initial, payload)  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
    elif precomputed is not None:
        state = precomputed
        info = _info("split", backend.name, dtype, start, device, notes)
    else:
        omega, phase, detuning = (
            problem.omega.detach(),
            problem.phase.detach(),
            problem.detuning.detach(),
        )
        u = _split.scheme_u(
            omega, phase, detuning, problem.dt / n_sub, scheme, native=backend.name == "rust"
        )
        psi0 = initial_state(problem, dtype).detach()
        if problem.open:
            notes.append(
                f"damping and a per-cell callback: a run of its own at n_sub {n_sub}, cell by"
                " cell (the error control ran without them)"
            )
            state = _split.integrate_cells(
                backend,
                u,
                psi0,
                phases,
                n_sub,
                scheme,
                problem.boundary,
                renormalise=problem.damping is not None,
            )
        else:
            state = _split.integrate(backend, u, psi0, phases, n_sub, scheme)
        info = _info("split", backend.name, dtype, start, device, notes)
    info.n_sub, info.order = n_sub, scheme.order
    info.wall_seconds, info.peak_memory = time.perf_counter() - start, _peak(device)
    return Evolution(state, info)


def _krylov(
    problem: Problem,
    options: EngineOptions,
    dtype: torch.dtype,
    tol: float,
    budget: "_Memory",
    start: float,
    notes: list[str],
    v: torch.Tensor | None = None,
    spent: float = 0.0,
    probes: Sequence[Probe] = (),
    *,
    gate: Accepted = STRICT,
) -> Evolution:
    _fits(problem, "krylov", "", dtype, False, budget.limit)
    if v is None:
        v = interaction_diagonal(problem.positions, problem.c6)
    native = _rust.chosen(options.backend, problem.omega.device, dtype)
    with torch.no_grad():
        state, error = evolve_krylov(problem, v, dtype, tol, native=native)
    if error > tol:
        why = _above(dtype, problem.n_cells, "cells", error, tol)
        if _to_double(options, dtype) and _need(problem, "krylov", "", C128, False) <= budget.limit:
            notes.append(f"{why}; using double")
            return _krylov(
                problem, options, C128, tol, budget, start, notes, v, spent, probes, gate=gate
            )
        notes.append(why)
        _warn_above(options, dtype, problem.n_cells, "cells", error, tol, gate)
    info = _info(
        "krylov", _rust.NAME if native else None, dtype, start, problem.omega.device, notes
    )
    info.error_estimate, info.estimate_seconds = error, spent
    info.probes = tuple(probes)
    return Evolution(state, info)


@dataclass(frozen=True)
class _Memory:
    """`limit` (80% of the free CUDA memory) refuses a run that can't fit (MemoryError), so the
    choices of method, order and precision weigh it too: a fallback that `_fits` would refuse
    isn't taken. `capacity` (80% of the total), the same on every call, sizes the checkpoint
    path's slots."""

    limit: int
    capacity: int

    @classmethod
    def of(cls, options: EngineOptions, device: torch.device) -> "_Memory":
        if options.max_memory is not None:
            return cls(options.max_memory, options.max_memory)
        return cls(_memory.default_max_memory(device), _memory.capacity(device))


def _to_double(options: EngineOptions, dtype: torch.dtype) -> bool:
    """`precision="auto"` chose complex64, so it may move to complex128 to meet tol."""
    return options.precision == "auto" and dtype == torch.complex64


def _above(dtype: torch.dtype, count: int, unit: str, error: float, tol: float) -> str:
    return (
        f"{dtype_name(dtype)}'s rounding over {count} {unit} keeps the error estimate"
        f" ({error:.1e}) above tol ({tol:.0e})"
    )


def _warn_above(
    options: EngineOptions,
    dtype: torch.dtype,
    count: int,
    unit: str,
    error: float,
    tol: float,
    gate: Accepted = STRICT,
) -> None:
    """A run that goes on with its error estimate above tol warns (UserWarning), beside its
    note: the estimate only bounds the error from above (for complex64 it can run well above
    the actual error), so the result isn't shown to meet tol. That is `precision="single"`;
    `"auto"` in complex64 when complex128 doesn't fit max_memory; and complex128 at its
    rounding floor. Since 0.2.0 the front end refuses `precision="single"` with an explicit tol
    below complex64's floor (ENG_TOL_SINGLE); a run that bypassed it (`gate` holds the code,
    `unverified=`) says so. Emitted at the user's frame."""
    if dtype == torch.complex64 and options.precision == "auto":
        advice = "complex128 doesn't fit max_memory; use a larger max_memory or a larger tol"
    elif dtype == torch.complex64:
        advice = "use precision='double' or a larger tol"
    else:
        advice = "use a larger tol"
    message = (
        f"the error estimate ({error:.2e}) is above tol ({tol:g}): {dtype_name(dtype)}'s"
        f" rounding over {count:,} {unit}; the result isn't shown to meet tol; {advice}"
    )
    single = dtype == torch.complex64 and options.precision == "single"
    if single and options.tol is not None and "ENG_TOL_SINGLE" in gate.codes:
        message += (
            " (ENG_TOL_SINGLE, refused below complex64's floor, was bypassed with unverified=)"
        )
    warnings.warn(message, UserWarning, stacklevel=2 + _provenance._frames())


def _info(
    method: str,
    backend: str | None,
    dtype: torch.dtype,
    start: float,
    device: torch.device,
    notes: list[str],
) -> EngineInfo:
    return EngineInfo(
        method=method,
        backend=backend,
        dtype=dtype_name(dtype),
        n_sub=None,
        error_estimate=None,
        re_estimated=False,
        estimate_seconds=0.0,
        wall_seconds=time.perf_counter() - start,
        peak_memory=_peak(device),
        notes=tuple(notes),
    )


def _need(
    problem: Problem,
    method: str,
    backend: str,
    dtype: torch.dtype,
    grad: bool,
    scheme: _split.Scheme = _split.STRANG,
    n_sub: int | None = None,
) -> int:
    from cosmiq.emulator import _rust_density

    native = method == "density_matrix" and backend == _rust.NAME
    return _memory.estimate(
        problem.n_atoms,
        problem.batch_size,
        shared_positions=problem.positions.shape[0] == 1,
        requires_grad=grad,
        method=method,
        backend=backend,
        dtype=dtype,
        n_cells=problem.n_cells,
        n_steps=n_sub,
        phase_arrays=len(scheme.phase_weights),
        rotation_weights=len(scheme.rotation_weights),
        recompute=not native or _rust_density.recomputes(problem),
    )


def _fits(
    problem: Problem,
    method: str,
    backend: str,
    dtype: torch.dtype,
    grad: bool,
    budget: int,
    scheme: _split.Scheme = _split.STRANG,
    n_sub: int | None = None,
) -> None:
    """MemoryError when `_need` is above `budget`. `n_sub`: density_matrix's substeps, when
    known (its gradient's per-cell recompute)."""
    need = _need(problem, method, backend, dtype, grad, scheme, n_sub)
    if need > budget:
        refuse("ENG_MEMORY", why=_too_big(need, budget, problem, method, dtype))


def _too_big(need: int, budget: int, problem: Problem, what: str, dtype: torch.dtype) -> str:
    return (
        f"evolve needs about {need / 2**30:.2f} GiB for B={problem.batch_size},"
        f" N={problem.n_atoms} ({what}, {dtype_name(dtype)}), more than max_memory"
        f" ({budget / 2**30:.2f} GiB); chunk the batch with memory_estimate"
    )


def _runs(probes: Sequence[Probe]) -> str:
    """One attempt's error-control runs (one scheme, backend and dtype), without their
    times."""
    first = probes[0]
    ns = ", ".join(str(probe.n) for probe in probes)
    return f"error control ran {first.scheme} n = {ns} ({first.backend}, {first.dtype})"


def _sync(device: torch.device) -> None:
    """Waits for a CUDA device, so a probe's time is its run's."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak(device: torch.device) -> int | None:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    return None


def check_cpu(device: torch.device, what: str, gate: Gate = STRICT) -> None:
    """FormatError off the CPU for `what` (`method="density_matrix"`, `gradient="trajectory"`):
    they ran only on CPUs, in complex128, so far. A `gate.hit` (6c-2): the front end's
    `Checks` records it under `unverified=`; the engine's `Accepted` lets through only that."""
    if device.type != "cpu":
        gate.hit("ENG_CPU", what=what, device=device.type)


def check_rust_device(backend: str, device: torch.device) -> None:
    """FormatError for backend="rust" off the CPU: the engine is CPU code."""
    if backend == "rust" and device.type != "cpu":
        raise FormatError(
            f"backend='rust' runs on the CPU, got device {device.type!r}; fix: backend='auto'"
        )


def _check_options(options: EngineOptions, gate: Accepted = STRICT) -> None:
    for name, value, allowed in (
        ("method", options.method, _METHODS),
        ("backend", options.backend, _BACKENDS),
        ("precision", options.precision, _PRECISIONS),
        ("gradient", options.gradient, _GRADIENTS),
        ("cells", options.cells, _CELLS),
    ):
        if value not in allowed:
            raise FormatError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
    threads = options.threads
    if not (threads in ("auto", "torch") or (type(threads) is int and threads >= 1)):
        raise FormatError(f"threads must be 'auto', 'torch' or an int >= 1, got {threads!r}")
    if options.backend == "rust" and options.precision == "single":
        raise FormatError(
            "backend='rust' runs in complex128 only, got precision='single'; fix: precision='auto'"
            " or 'double', or another backend"
        )
    if options.cells == "cf4" and options.method == "density_matrix":
        refuse(
            "CF4_SCOPE", why="isn't built for method='density_matrix' (its channels act per cell)"
        )
    if options.cells == "cf4" and options.gradient == "trajectory":
        refuse("CF4_SCOPE", why="isn't built for gradient='trajectory' (its record is per cell)")
    if options.max_memory is not None and not options.max_memory > 0:
        raise FormatError(
            f"max_memory must be a positive number of bytes, got {options.max_memory!r}"
        )
    n_sub, order = options.n_sub, options.order
    if (n_sub is None) != (order is None):
        raise FormatError(
            f"n_sub and order go together, got n_sub={n_sub!r} and order={order!r}; fix: give"
            " both, or neither for the error control"
        )
    if n_sub is not None:
        if not (isinstance(n_sub, int) and n_sub >= 1):
            raise FormatError(f"n_sub must be a positive int, got {n_sub!r}")
        if order not in (2, 4):
            raise FormatError(f"order must be 2 or 4, got {order!r}")
        if options.method not in ("auto", "split", "density_matrix"):
            raise FormatError(
                f"n_sub and order are split's, got method={options.method!r}; fix: use"
                " method='split'"
            )
        if options.tol is not None:
            raise FormatError(
                f"n_sub fixes split's steps, so no error control meets a tol, got"
                f" tol={options.tol!r}; fix: drop tol, or n_sub and order for the error control"
            )
    _density.check_options(options)
    _trajectory.check_options(options, gate)


def _check_open(
    options: EngineOptions, grad: bool, problem: Problem, gate: Accepted = STRICT
) -> None:
    """An open problem (damping or a per-cell callback) runs forward, on split, on torch;
    with a gradient only under `gradient="trajectory"` (`_trajectory.check`)."""
    if grad and options.gradient != "trajectory":
        why = (
            "damping and a per-cell callback (noise='hardware') take gradients only under"
            " gradient='trajectory' (experimental); method='density_matrix' takes T2 and losses"
            " as channels instead: the problem's inputs can't require grad here"
        )
        refuse("NOISE_HW_GRAD", why=why)
    if options.method in ("krylov", "dense"):
        why = (
            f"method={options.method!r} can't run damping or a per-cell callback (noise="
            "'hardware'): the evolution is non-Hermitian, which only split's diagonal step takes"
        )
        refuse("ENG_OPEN", why=why)
    if options.backend == "triton":
        why = "backend='triton' doesn't run damping or a per-cell callback (noise='hardware')"
        refuse("ENG_OPEN", why=why)
    if options.cells == "cf4":
        refuse("CF4_SCOPE", why="doesn't run damping or a per-cell callback (noise='hardware')")
    if grad:
        _trajectory.check(problem, gate)


def _needs_grad(problem: Problem) -> bool:
    """True when autograd is on and an input requires grad."""
    tensors = (problem.omega, problem.phase, problem.detuning, problem.initial)
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)
