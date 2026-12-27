"""`dense`: the exact reference; since 0.2.0 (B2, contracts §2.7) its exponentials are built in
batched chunks, and `method="auto"` runs it on the CPU up to `_engine.N_DENSE` atoms."""

import dataclasses
import math
from typing import Any

import pytest
import torch

import cosmiq as cq
from cosmiq._errors import FormatError
from cosmiq.devices import get
from cosmiq.emulator import Emulator, _dense, _engine, _memory, _split, density
from cosmiq.emulator._contracts import EngineOptions, Problem
from cosmiq.emulator._dense import chunk_cells, evolve_dense, hamiltonians, initial_state
from cosmiq.emulator._engine import evolve
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_h

F64, C128 = torch.float64, torch.complex128
C6 = 5420158.53


def chain(
    atoms: int, cells: int, batch: int = 1, seed: int = 0, *, per_row: bool = False
) -> Problem:
    g = torch.Generator().manual_seed(seed)
    positions = torch.stack(
        [6.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1
    )
    rows = batch if per_row else 1
    return Problem(
        dt=0.004,
        omega=5.0 + 5.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64),
        phase=torch.rand(batch, cells, generator=g, dtype=F64),
        detuning=10.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 5.0,
        positions=positions.expand(rows, atoms, 2)
        + 0.1 * torch.randn(rows, atoms, 2, generator=g, dtype=F64),
        c6=C6,
    )


def test_h_matches_the_kronecker_sum() -> None:
    p = chain(3, 1, batch=2)
    h = single_atom_h(p.omega, p.phase, p.detuning)[:, 0]
    v = interaction_diagonal(p.positions, C6)
    eye = torch.eye(2, dtype=C128)
    for b in range(2):
        expected = torch.diag(v[0].to(C128))
        for i in range(3):
            factors = [eye] * 3
            factors[i] = h[b, i]
            expected = expected + torch.kron(torch.kron(factors[0], factors[1]), factors[2])
        assert torch.allclose(hamiltonians(h, v)[b], expected)


def test_runs_of_identical_cells_share_one_exponential() -> None:
    # A constant drive: without grad, 40 cells are one matrix power.
    p = chain(2, 1)
    many = Problem(
        p.dt,
        p.omega.expand(1, 40, 2),
        p.phase.expand(1, 40),
        p.detuning.expand(1, 40, 2),
        p.positions,
        C6,
    )
    single = torch.linalg.matrix_exp(
        -1j
        * 40
        * p.dt
        * hamiltonians(
            single_atom_h(p.omega, p.phase, p.detuning)[:, 0], interaction_diagonal(p.positions, C6)
        )
    )
    assert torch.allclose(evolve_dense(many), single[:, :, 0], atol=1e-12)
    tracked = Problem(
        p.dt,
        p.omega.expand(1, 40, 2).clone().requires_grad_(),
        p.phase.expand(1, 40),
        p.detuning.expand(1, 40, 2),
        p.positions,
        C6,
    )
    assert torch.allclose(evolve_dense(tracked), single[:, :, 0], atol=1e-12)


def test_the_initial_state_is_used_and_defaults_to_all_ground() -> None:
    p = chain(2, 3)
    assert torch.equal(initial_state(p, C128), torch.tensor([[1, 0, 0, 0]], dtype=C128))
    plus = torch.full((1, 4), 0.5, dtype=torch.complex64)
    q = Problem(p.dt, p.omega, p.phase, p.detuning, p.positions, C6, plus)
    assert initial_state(q, C128).dtype == C128
    norm = float(evolve_dense(q).abs().pow(2).sum())
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_dense_is_refused_above_twelve_atoms() -> None:
    p = chain(13, 1)
    with pytest.raises(FormatError, match="above 12 atoms"):
        evolve_dense(p)


def test_a_pi_pulse_on_a_batch() -> None:
    omega = torch.tensor([[[2 * math.pi]] * 125, [[math.pi]] * 125], dtype=F64)
    p = Problem(
        0.004,
        omega,
        torch.zeros(2, 125, dtype=F64),
        torch.zeros(2, 125, 1, dtype=F64),
        torch.zeros(1, 1, 2, dtype=F64),
        C6,
    )
    populations = evolve_dense(p).abs() ** 2
    assert populations[0, 1] == pytest.approx(1.0, abs=1e-12)
    assert populations[1, 1] == pytest.approx(0.5, abs=1e-12)


# --- 0.2.0 B2: batched exponentials ------------------------------------------------------------


def per_cell(problem: Problem) -> torch.Tensor:
    """0.1.0's `evolve_dense`, verbatim (a matrix_exp per cell; without grad, runs of identical
    cells by matrix_power): the product the batched one is held to (contracts §2.7)."""
    v = interaction_diagonal(problem.positions, problem.c6)
    h = single_atom_h(problem.omega, problem.phase, problem.detuning)
    psi = initial_state(problem, torch.complex128)
    tracked = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (problem.omega, problem.phase, problem.detuning, problem.initial)
    )
    k = 0
    while k < problem.n_cells:
        run = 1
        if not tracked:
            while k + run < problem.n_cells and _same_cell(problem, k, k + run):
                run += 1
        u = torch.linalg.matrix_exp(-1j * problem.dt * hamiltonians(h[:, k], v))
        if run > 1:
            u = torch.linalg.matrix_power(u, run)
        psi = (u @ psi[..., None])[..., 0]
        k += run
    return psi


def _same_cell(problem: Problem, a: int, b: int) -> bool:
    return bool(
        torch.equal(problem.omega[:, a], problem.omega[:, b])
        and torch.equal(problem.phase[:, a], problem.phase[:, b])
        and torch.equal(problem.detuning[:, a], problem.detuning[:, b])
    )


def plateaus(p: Problem, length: int) -> Problem:
    """`p` with every cell repeated `length` times, but the first cell once: runs of identical
    cells, as a PWC drive's or a PWL plateau's midpoint samples give."""

    def repeat(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x[:, :1], x[:, 1:].repeat_interleave(length, dim=1)], dim=1)

    return dataclasses.replace(
        p, omega=repeat(p.omega), phase=repeat(p.phase), detuning=repeat(p.detuning)
    )


def initial(atoms: int, batch: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    psi = torch.randn(batch, 1 << atoms, generator=g, dtype=torch.complex128)
    unit: torch.Tensor = psi / psi.norm(dim=-1, keepdim=True)
    return unit


CASES = [  # (atoms, cells, batch, per-row positions, an initial state, plateaus)
    (1, 7, 2, False, False, 1),
    (2, 250, 1, False, False, 1),  # T10's shape: 250 cells of one row
    (2, 40, 3, True, True, 4),
    (3, 40, 3, True, False, 1),
    (4, 33, 2, False, True, 3),
    (6, 9, 1, False, False, 2),
    (8, 5, 2, True, False, 1),
]


@pytest.mark.parametrize("chunk", [None, 3])
@pytest.mark.parametrize(("atoms", "cells", "batch", "per_row", "start", "runs"), CASES)
def test_the_batched_product_matches_the_per_cell_product(
    monkeypatch: pytest.MonkeyPatch,
    chunk: int | None,
    atoms: int,
    cells: int,
    batch: int,
    per_row: bool,
    start: bool,
    runs: int,
) -> None:
    """Within 1e-13 of 0.1.0's per-cell product, with and without grad, whole and in chunks
    of `chunk` cells (several chunks, the last one short)."""
    if chunk is not None:
        monkeypatch.setattr(_dense, "DENSE_CHUNK_BYTES", chunk * batch * (16 << 2 * atoms))
    p = plateaus(chain(atoms, cells, batch, seed=atoms, per_row=per_row), runs)
    if start:
        p = dataclasses.replace(p, initial=initial(atoms, batch, seed=atoms))
    with torch.no_grad():
        reference = per_cell(p)
    assert float((evolve_dense(p) - reference).abs().max()) <= 1e-13
    tracked = dataclasses.replace(p, omega=p.omega.clone().requires_grad_())
    state = evolve_dense(tracked)
    assert state.requires_grad
    assert float((state.detach() - reference).abs().max()) <= 1e-13


def test_a_gradient_chunk_holds_a_quarter_of_the_cells() -> None:
    matrix = 16 * 4 * 4  # N = 2
    assert chunk_cells(2, 1, False) == _dense.DENSE_CHUNK_BYTES // matrix
    assert chunk_cells(2, 1, True) == _dense.DENSE_CHUNK_BYTES // (4 * matrix)
    assert chunk_cells(2, 8, False) == _dense.DENSE_CHUNK_BYTES // (8 * matrix)
    assert chunk_cells(10, 1, False) == 4  # 16 MiB a cell
    assert chunk_cells(10, 1, True) == 1
    assert chunk_cells(12, 3, False) == 1  # at least one


def test_runs_of_identical_cells_are_found_on_every_row() -> None:
    p = plateaus(chain(2, 4, batch=2), 3)  # cells 0 | 1 1 1 | 2 2 2 | 3 3 3
    assert _dense._runs(p, tracked=False) == ([0, 1, 4, 7], [1, 3, 3, 3])
    moved = p.detuning.clone()
    moved[1, 5, 0] += 1.0  # one row's one atom moves inside a run: the run splits there
    q = dataclasses.replace(p, detuning=moved)
    assert _dense._runs(q, tracked=False) == ([0, 1, 4, 5, 6, 7], [1, 3, 1, 1, 1, 3])
    phase = p.phase.clone()
    phase[0, 8] = 2.0
    r = dataclasses.replace(p, phase=phase)
    assert _dense._runs(r, tracked=False) == ([0, 1, 4, 7, 8, 9], [1, 3, 3, 1, 1, 1])
    assert _dense._runs(p, tracked=True) == (list(range(10)), [1] * 10)


def test_the_batched_product_passes_gradcheck_at_three_atoms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_dense, "DENSE_CHUNK_BYTES", 2 * 2 * 4 * (16 << 6))  # 2 cells a chunk
    p = chain(3, 5, batch=2, per_row=True)
    start = initial(3, 2, seed=5)

    def run(
        omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor, psi: torch.Tensor
    ) -> torch.Tensor:
        q = Problem(p.dt, omega, phase, detuning, p.positions, C6, psi)
        return torch.view_as_real(evolve_dense(q))

    inputs = (
        p.omega.clone().requires_grad_(),
        p.phase.clone().requires_grad_(),
        p.detuning.clone().requires_grad_(),
        start.clone().requires_grad_(),
    )
    assert torch.autograd.gradcheck(run, inputs)


# --- 0.2.0 B2: method="auto" routes N <= N_DENSE to dense on the CPU ---------------------------

NOTE = "method auto: dense (N <= 4 on the CPU: the exact cell model, no error estimate)"


@pytest.mark.parametrize("atoms", [1, 2, 3, 4])
def test_auto_runs_dense_up_to_n_dense(atoms: int) -> None:
    assert _engine.N_DENSE == 4
    p = chain(atoms, 30, batch=2)
    evolution = evolve(p, EngineOptions(threads="torch"))
    info = evolution.info
    assert (info.method, info.backend, info.dtype, info.n_sub) == (
        "dense",
        "rust",
        "complex128",
        None,
    )
    assert info.notes == ("precision auto: complex128 on cpu", NOTE)
    assert info.error_estimate is None
    assert (info.probes, info.re_estimated, info.estimate_seconds) == ((), False, 0.0)
    assert torch.equal(evolution.state, evolve_dense(p, native=True))
    split = evolve(p, EngineOptions(method="split", tol=1e-9)).state
    assert float((evolution.state - split).norm(dim=-1).max()) <= 1e-9 + 1e-12
    double = evolve(p, EngineOptions(precision="double", tol=1e-5, threads="torch")).info
    assert (double.method, double.notes) == ("dense", (NOTE,))  # double is dense's own


def test_auto_runs_split_above_n_dense() -> None:
    info = evolve(chain(_engine.N_DENSE + 1, 10), EngineOptions()).info
    assert info.method == "split"
    assert info.error_estimate is not None
    assert NOTE not in info.notes


def test_auto_runs_dense_with_a_gradient() -> None:
    p = chain(3, 20, batch=2)
    omega = p.omega.clone().requires_grad_()
    q = dataclasses.replace(p, omega=omega)
    evolution = evolve(q, EngineOptions())
    assert evolution.info.method == "dense"
    (g,) = torch.autograd.grad(loss(evolution.state), [omega])
    assert evolution.info.gradient_mode is None  # plain autograd: no adjoint, no certificate
    assert evolution.info.certificate is None
    (exact,) = torch.autograd.grad(loss(evolve(q, EngineOptions(method="dense")).state), [omega])
    assert torch.equal(g, exact)
    adjoint = evolve(q, EngineOptions(method="split", tol=1e-10))
    (a,) = torch.autograd.grad(loss(adjoint.state), [omega])
    assert torch.allclose(g, a, rtol=1e-6, atol=1e-9)


def test_auto_runs_dense_with_gradient_none() -> None:
    # The lead's ruling 2 (8 Dec): gradient="none" routes as "auto" does, with the same note.
    p = chain(3, 20, batch=2)
    evolution = evolve(p, EngineOptions(gradient="none", threads="torch"))
    info = evolution.info
    assert (info.method, info.error_estimate) == ("dense", None)
    assert info.notes == ("precision auto: complex128 on cpu", NOTE)
    assert torch.equal(evolution.state, evolve_dense(p, native=True))
    # Its other exclusions still hold: a named backend keeps split.
    named = evolve(p, EngineOptions(gradient="none", backend="torch-kron")).info
    assert named.method == "split"


def loss(state: torch.Tensor) -> torch.Tensor:
    weights = torch.linspace(0.0, 1.0, state.shape[1], dtype=F64)
    value: torch.Tensor = (state.abs() ** 2 @ weights).sum()
    return value


EXCLUDED = [  # contracts §2.7: each keeps 0.1.0's path
    ({"gradient": "adjoint"}, True),
    ({"gradient": "checkpoint"}, True),
    ({"gradient": "trajectory"}, False),
    ({"backend": "torch-kron"}, False),
    ({"backend": "torch-ref"}, False),
    ({"backend": "triton"}, False),
    ({"precision": "single"}, False),
    ({"n_sub": 2, "order": 2}, False),
    ({"method": "split"}, False),
    ({"method": "krylov"}, False),
]


@pytest.mark.parametrize(("options", "grad"), EXCLUDED)
def test_each_exclusion_keeps_split(options: dict[str, Any], grad: bool) -> None:
    p = chain(2, 10)
    if grad:
        p = dataclasses.replace(p, omega=p.omega.clone().requires_grad_())
    info = evolve(p, EngineOptions(**options)).info
    assert info.method == options.get("method", "split")
    assert NOTE not in info.notes


def test_an_open_problem_keeps_split() -> None:
    damped = dataclasses.replace(chain(2, 10), damping=torch.full((2,), 0.1, dtype=F64))
    info = evolve(damped, EngineOptions()).info
    assert info.method == "split"
    assert NOTE not in info.notes


def test_only_the_cpu_routes() -> None:
    p = chain(2, 10)
    options, limit = EngineOptions(), 1 << 40
    assert _engine._routed(p, options, False, torch.device("cpu"), limit)
    assert not _engine._routed(p, options, False, torch.device("cuda"), limit)
    assert not _engine._routed(p, options, False, torch.device("mps"), limit)


def test_dense_that_does_not_fit_max_memory_keeps_split() -> None:
    p = chain(4, 200, batch=4)
    # threads="torch": evolve runs at torch's count, the one _need reads here. The native need
    # counts a buffer per thread, and under "auto" evolve sets its own count first: where that
    # differed from the suite's (GitHub's runners; the boxes pin 1), dense - 1 still fit.
    options = EngineOptions(threads="torch")
    native = _engine._dense_backend(p, options)
    # routing counts the need of the engine that would run it (native on the CPU)
    dense = _engine._need(p, "dense", native, torch.complex128, False)
    split = _engine._need(p, "split", "torch-kron", torch.complex128, False, _split.FOURTH)
    assert split < dense
    assert evolve(p, dataclasses.replace(options, max_memory=dense)).info.method == "dense"
    info = evolve(p, dataclasses.replace(options, max_memory=dense - 1)).info
    assert info.method == "split"
    assert NOTE not in info.notes


@pytest.mark.parametrize("n_dense", [0, 1])
def test_no_routing_below_two(monkeypatch: pytest.MonkeyPatch, n_dense: int) -> None:
    monkeypatch.setattr(_engine, "N_DENSE", n_dense)
    for atoms in (1, 2):
        assert evolve(chain(atoms, 10), EngineOptions()).info.method == "split"


def test_the_front_end_reports_a_routed_run() -> None:
    drive = cq.GlobalDrive(cq.pwl([0.0, 0.4], [3.0, 3.0]), cq.constant(0.4, 1.0))
    schedule = cq.Schedule.from_drive(cq.Register.chain(2, 8.0), cq.Drive(drive, None))
    ref = get("cosmiq-ref-1")
    result = Emulator().run(schedule, spec=ref, observables=[density()])
    report = result.report
    assert (report.method, report.n_sub, report.error_estimate) == ("dense", None, None)
    assert NOTE in report.all_notes
    split = Emulator(method="split", tol=1e-9).run(schedule, spec=ref, observables=[density()])
    gap = result.expectations["density"] - split.expectations["density"]
    assert float(gap.abs().max()) <= 1e-8


# --- the memory model's dense branch against the dense run ------------------------------------


def test_the_dense_estimate_follows_the_chunks() -> None:
    sizes: dict[str, Any] = {"shared_positions": True, "method": "dense", "backend": ""}
    sizes["dtype"] = torch.complex128

    def at(atoms: int, batch: int, cells: int | None, grad: bool) -> int:
        return _memory.estimate(atoms, batch, requires_grad=grad, n_cells=cells, **sizes)

    # Past a chunk's cells only the per-cell terms grow: hᵢ, the drive and, with grad, the
    # saved H, U and state of every cell.
    full = chunk_cells(8, 1, False)
    per = 8 * (_memory.DENSE_H_BYTES[0] + _memory.INPUT_BYTES[0])
    assert at(8, 1, full + 10, False) - at(8, 1, full, False) == 10 * per
    full = chunk_cells(8, 1, True)
    matrix, state = 16 << 16, 16 << 8
    per = 8 * (_memory.DENSE_H_BYTES[1] + _memory.INPUT_BYTES[1]) + 2 * matrix + state
    assert at(8, 1, full + 10, True) - at(8, 1, full, True) == 10 * per
    # Without n_cells, a full chunk's matrix_exp and none of the per-cell terms.
    full = chunk_cells(8, 1, False)
    per = 8 * (_memory.DENSE_H_BYTES[0] + _memory.INPUT_BYTES[0])
    assert at(8, 1, None, False) == at(8, 1, full, False) - full * per
    assert at(4, 2, 30, True) > at(4, 2, 30, False)
    per_row = _memory.estimate(
        4, 3, requires_grad=False, n_cells=5, **{**sizes, "shared_positions": False}
    )
    assert per_row > at(4, 3, 5, False)  # V per row, repeated per cell
