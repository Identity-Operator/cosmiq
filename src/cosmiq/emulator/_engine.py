"""The engine's entry points (owner: agent A). The signatures and docstrings are the contract
with the front end; the bodies are agent A's.
"""

import time

import torch

from cosmiq._errors import FormatError
from cosmiq.emulator import _memory, _split, _triton
from cosmiq.emulator._adjoint import Run, SplitFunction
from cosmiq.emulator._contracts import EngineInfo, EngineOptions, Evolution, Problem
from cosmiq.emulator._dense import check_size, evolve_dense, initial_state
from cosmiq.emulator._hamiltonian import interaction_diagonal, local_field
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
"""The split orders `evolve` weighs: order 4 when its estimate needs fewer rotation layers."""
ASSUMED_N_SUB = 16
"""memory_estimate's n_sub: the real one comes from the error control on the problem."""
N_SUB_MAX = {"cpu": 512, "cuda": 64}
"""`method="auto"` without gradients: above this many substeps per cell, `krylov` instead
of `split`. Per device class. CPU (Intel i7, torch 2.2, N = 6-14, 4-6 µm): a Krylov cell
costs as much as 100-1700 split substeps, while split needed only 18-96, so split wins
throughout and Krylov is kept for extreme interactions. CUDA: set by the GPU session."""

C128 = torch.complex128
_METHODS = ("auto", "split", "krylov", "dense")
_BACKENDS = ("auto", "torch-ref", "torch-kron", "triton")
_PRECISIONS = ("auto", "single", "double")
_GRADIENTS = ("auto", "adjoint", "checkpoint", "none")


def evolve(problem: Problem, options: EngineOptions | None = None) -> Evolution:
    """ψ(T) for every row of `problem`, on the problem's torch device.

    - Gradients: when any of `omega`, `phase`, `detuning` or `initial` requires grad, the
      returned state is differentiable with respect to them, by the reversible adjoint
      (`gradient="adjoint"`) or by √n_t checkpointing. The forward pass keeps only ψ(T) and
      the per-cell inputs, whatever n_t is.
    - The batch is evolved as given: chunking is the front end's job (`memory_estimate`).
    - Raises FormatError for options that contradict the problem (`gradient="none"` with
      inputs that require grad, `dense` above 12 atoms, `krylov` with inputs that require
      grad, `device="mps"`), and MemoryError, naming the estimate, when the batch can't fit
      `max_memory`.
    """
    options = EngineOptions() if options is None else options
    _check_options(options)
    start = time.perf_counter()
    device = problem.omega.device
    dtype = storage_dtype(options.precision, device)
    grad = _needs_grad(problem)
    if grad and options.gradient == "none":
        raise FormatError("gradient='none', but some of the problem's inputs require grad")
    if grad and options.method == "krylov":
        raise FormatError(
            "krylov is forward-only in this version; inputs that require grad need 'split'"
            " (or method='auto', which picks it)"
        )
    if options.method == "dense":
        check_size(problem.n_atoms)
    tol = default_tol(dtype) if options.tol is None else options.tol
    if not tol >= finest_tol(dtype):
        raise FormatError(
            f"tol must be at least {finest_tol(dtype):.1e} in {dtype_name(dtype)}, got {tol!r}"
        )
    budget = (
        _memory.default_max_memory(device) if options.max_memory is None else options.max_memory
    )
    notes: list[str] = []
    if options.precision == "auto":
        notes.append(f"precision auto: {dtype_name(dtype)} on {device.type}")
    _reset_peak(device)
    if options.method == "dense":
        _fits(problem, "dense", "", torch.complex128, grad, budget)
        if dtype != torch.complex128:
            notes.append("dense always runs in complex128")
        state = evolve_dense(problem)
        info = _info("dense", None, torch.complex128, start, device, notes)
        return Evolution(state, info)
    if options.method == "krylov":
        return _krylov(problem, options, dtype, tol, budget, start, notes)
    return _split_or_krylov(problem, options, dtype, tol, grad, budget, start, notes)


def memory_estimate(
    n_atoms: int,
    batch_size: int,
    *,
    shared_positions: bool,
    requires_grad: bool,
    options: EngineOptions,
    device: torch.device,
    n_cells: int | None = None,
) -> int:
    """Bytes `evolve` would need for a problem of this size, with the method, backend and
    precision that `options` resolve to on `device`. The front end chunks its batch with it,
    and wraps each chunk in `torch.utils.checkpoint` when a gradient run needs more than one
    chunk.

    `n_cells` (n_t) sizes `gradient="checkpoint"`'s stored states, and dense's autograd
    graph. Checkpointing stores about 2·√(n_t·n_sub) states, and n_sub comes from the error
    control on the problem's values, so this counts `ASSUMED_N_SUB`; `evolve` checks the
    exact figure. Without `n_cells`, the run counts as 1024 steps."""
    _check_options(options)
    dtype = storage_dtype(options.precision, device)
    method = options.method
    if method == "dense":
        dtype = torch.complex128
    elif method == "auto":
        method = "split"
    backend = "torch-ref" if options.backend == "torch-ref" else "torch-kron"
    n_steps = None if n_cells is None else n_cells * ASSUMED_N_SUB
    return _memory.estimate(
        n_atoms,
        batch_size,
        shared_positions=shared_positions,
        requires_grad=requires_grad,
        method=method,
        backend=backend,
        dtype=dtype,
        n_cells=n_cells,
        n_steps=n_steps,
        checkpoint=requires_grad and options.gradient == "checkpoint",
        phase_arrays=max(len(s.phase_weights) for s in (_split.STRANG, _split.FOURTH)),
    )


def _split_or_krylov(
    problem: Problem,
    options: EngineOptions,
    dtype: torch.dtype,
    tol: float,
    grad: bool,
    budget: int,
    start: float,
    notes: list[str],
) -> Evolution:
    atoms, device = problem.n_atoms, problem.omega.device
    estimator: _split.Backend = (
        _split.RefBackend(atoms) if options.backend == "torch-ref" else _split.KronBackend(atoms)
    )
    _fits(problem, "split", estimator.name, dtype, grad, budget)
    v = interaction_diagonal(problem.positions, problem.c6)
    omega, phase, detuning = (
        problem.omega.detach(),
        problem.phase.detach(),
        problem.detuning.detach(),
    )
    psi0 = initial_state(problem, dtype).detach()
    local = local_field(problem.positions, problem.c6)
    bound = _split.drive_bound(omega, detuning, local)

    def estimate(scheme: _split.Scheme, grow: bool = True) -> _split.Choice:
        def run(n: int) -> torch.Tensor:
            tau = problem.dt / n
            u = _split.scheme_u(omega, phase, detuning, tau, scheme)
            phases = _split.Phases.build(v, tau, dtype, scheme)
            return _split.integrate(estimator, u, psi0, phases, n, scheme)

        rounding = _split.rounding_rate(atoms, problem.n_cells, dtype, scheme)
        return _split.choose_n_sub(
            bound=bound,
            dt=problem.dt,
            tol=tol,
            rounding=rounding,
            run=run,
            order=scheme.order,
            reach=scheme.reach,
            grow=grow,
        )

    fourth, strang = _split.FOURTH, _split.STRANG
    four = 4 in ORDERS and _need(problem, "split", estimator.name, dtype, grad, fourth) <= budget
    # With order 4 on the table, one Strang pair tells whether it's worth a look.
    scheme, choice = strang, estimate(strang, grow=not four)
    seconds = choice.seconds
    if four and choice.n_sub > fourth.stages:
        other = estimate(fourth)
        seconds += other.seconds
        if not choice.settled and not _better(other, fourth, choice, scheme):
            choice = estimate(strang)  # Strang may win: settle its estimate first
            seconds += choice.seconds
        if 2 not in ORDERS or _better(other, fourth, choice, scheme):
            notes.append(_compare(fourth, other, scheme, choice))
            scheme, choice = fourth, other
        else:
            notes.append(_compare(scheme, choice, fourth, other))
    else:
        if not choice.settled:
            choice = estimate(strang)
            seconds += choice.seconds
        notes.append(f"order 2 ({scheme.name}): n_sub {choice.n_sub}")
    notes.append(f"n_sub estimated: probe pair at {choice.probe} and {2 * choice.probe}")
    n_sub = choice.n_sub
    layers = n_sub * scheme.stages
    if not choice.meets:
        why = _above(dtype, layers * problem.n_cells, "steps", choice.error, tol)
        if (
            _to_double(options, dtype)
            and options.method == "auto"
            and not grad
            and atoms >= KRYLOV_SINGLE_FROM
            and _need(problem, "krylov", "", dtype, False) <= budget
        ):
            notes.append(f"{why}; using krylov in {dtype_name(dtype)}")
            return _krylov(problem, options, dtype, tol, budget, start, notes, v)
        if (
            _to_double(options, dtype)
            and _need(problem, "split", estimator.name, C128, grad) <= budget
        ):
            notes.append(f"{why}; using double")
            return _split_or_krylov(problem, options, C128, tol, grad, budget, start, notes)
        notes.append(why)
    if options.method == "auto":
        limit = N_SUB_MAX.get(device.type, N_SUB_MAX["cpu"])
        if grad:
            notes.append("method auto: split, since inputs require grad (n_sub uncapped)")
        elif layers > limit and _need(problem, "krylov", "", dtype, False) <= budget:
            notes.append(f"method auto: krylov, since split needs {layers} layers a cell > {limit}")
            return _krylov(problem, options, dtype, tol, budget, start, notes, v)
        elif layers > limit:
            notes.append(
                f"method auto: split with {layers} layers a cell > {limit}, since krylov's"
                " vectors don't fit max_memory"
            )
        else:
            notes.append(f"method auto: split ({layers} layers a cell <= {limit})")
    backend = estimator
    if options.backend in ("auto", "triton"):
        use, why = _triton.gate(
            device,
            dtype,
            atoms,
            problem.batch_size,
            layers * problem.n_cells,
            explicit=options.backend == "triton",
        )
        if use:
            backend = _triton.TritonBackend(atoms)
        notes.append(f"backend {options.backend}: {backend.name}" + ("" if use else f" ({why})"))
    phases = _split.Phases.build(v, problem.dt / n_sub, dtype, scheme)
    mode = options.gradient
    steps_count = layers * problem.n_cells
    checkpoint_bytes = _memory.estimate(
        atoms,
        problem.batch_size,
        shared_positions=problem.positions.shape[0] == 1,
        requires_grad=True,
        method="split",
        backend=backend.name,
        dtype=dtype,
        n_steps=steps_count,
        checkpoint=True,
        phase_arrays=len(scheme.phase_weights),
    )
    if grad and mode == "checkpoint" and checkpoint_bytes > budget:
        raise MemoryError(_too_big(checkpoint_bytes, budget, problem, "split, checkpoint", dtype))
    state: torch.Tensor
    if grad:
        u = _split.scheme_u(
            problem.omega, problem.phase, problem.detuning, problem.dt / n_sub, scheme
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
            max_memory=budget,
            precomputed=choice.state if backend is estimator else None,
        )
        state = SplitFunction.apply(u, initial, payload)  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
    else:
        if choice.state is not None and backend is estimator:
            state = choice.state
        else:
            u = _split.scheme_u(omega, phase, detuning, problem.dt / n_sub, scheme)
            state = _split.integrate(backend, u, psi0, phases, n_sub, scheme)
        info = _info("split", backend.name, dtype, start, device, notes)
    info.n_sub, info.error_estimate = n_sub, choice.error
    info.re_estimated, info.estimate_seconds = True, seconds
    info.wall_seconds, info.peak_memory = time.perf_counter() - start, _peak(device)
    return Evolution(state, info)


def _krylov(
    problem: Problem,
    options: EngineOptions,
    dtype: torch.dtype,
    tol: float,
    budget: int,
    start: float,
    notes: list[str],
    v: torch.Tensor | None = None,
) -> Evolution:
    _fits(problem, "krylov", "", dtype, False, budget)
    if v is None:
        v = interaction_diagonal(problem.positions, problem.c6)
    with torch.no_grad():
        state, error = evolve_krylov(problem, v, dtype, tol)
    if error > tol:
        why = _above(dtype, problem.n_cells, "cells", error, tol)
        if _to_double(options, dtype) and _need(problem, "krylov", "", C128, False) <= budget:
            notes.append(f"{why}; using double")
            return _krylov(problem, options, C128, tol, budget, start, notes, v)
        notes.append(why)
    info = _info("krylov", None, dtype, start, problem.omega.device, notes)
    info.error_estimate = error
    return Evolution(state, info)


def _better(a: _split.Choice, sa: _split.Scheme, b: _split.Choice, sb: _split.Scheme) -> bool:
    """Whether a beats b: meeting tol first, then fewer rotation layers (or, when neither
    meets it, the smaller estimate)."""
    if a.meets != b.meets:
        return a.meets
    if a.meets:
        return a.n_sub * sa.stages < b.n_sub * sb.stages
    return a.error < b.error


def _compare(
    chosen: _split.Scheme, c: _split.Choice, other: _split.Scheme, o: _split.Choice
) -> str:
    return (
        f"order {chosen.order} ({chosen.name}): n_sub {c.n_sub}, {c.n_sub * chosen.stages}"
        f" rotation layers a cell, against order {other.order}'s {o.n_sub * other.stages}"
    )


def _to_double(options: EngineOptions, dtype: torch.dtype) -> bool:
    """`precision="auto"` chose complex64, so it may move to complex128 to meet tol."""
    return options.precision == "auto" and dtype == torch.complex64


def _above(dtype: torch.dtype, count: int, unit: str, error: float, tol: float) -> str:
    return (
        f"{dtype_name(dtype)}'s rounding over {count} {unit} keeps the error estimate"
        f" ({error:.1e}) above tol ({tol:.0e})"
    )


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
) -> int:
    return _memory.estimate(
        problem.n_atoms,
        problem.batch_size,
        shared_positions=problem.positions.shape[0] == 1,
        requires_grad=grad,
        method=method,
        backend=backend,
        dtype=dtype,
        n_cells=problem.n_cells,
        phase_arrays=len(scheme.phase_weights),
    )


def _fits(
    problem: Problem, method: str, backend: str, dtype: torch.dtype, grad: bool, budget: int
) -> None:
    need = _need(problem, method, backend, dtype, grad)
    if need > budget:
        raise MemoryError(_too_big(need, budget, problem, method, dtype))


def _too_big(need: int, budget: int, problem: Problem, what: str, dtype: torch.dtype) -> str:
    return (
        f"evolve needs about {need / 2**30:.2f} GiB for B={problem.batch_size},"
        f" N={problem.n_atoms} ({what}, {dtype_name(dtype)}), more than max_memory"
        f" ({budget / 2**30:.2f} GiB); chunk the batch with memory_estimate"
    )


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak(device: torch.device) -> int | None:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    return None


def _check_options(options: EngineOptions) -> None:
    for name, value, allowed in (
        ("method", options.method, _METHODS),
        ("backend", options.backend, _BACKENDS),
        ("precision", options.precision, _PRECISIONS),
        ("gradient", options.gradient, _GRADIENTS),
    ):
        if value not in allowed:
            raise FormatError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
    if options.max_memory is not None and not options.max_memory > 0:
        raise FormatError(
            f"max_memory must be a positive number of bytes, got {options.max_memory!r}"
        )


def _needs_grad(problem: Problem) -> bool:
    """True when autograd is on and an input requires grad."""
    tensors = (problem.omega, problem.phase, problem.detuning, problem.initial)
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)
