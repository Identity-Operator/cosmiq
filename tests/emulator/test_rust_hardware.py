"""`noise="hardware"`'s record pass on the `rust` engine (`_rust_hardware`, rust/src/hw.rs)
against the torch path (`backend="torch-kron"`, the reference): the same jump records and loss
outcomes, exactly, on seeded runs; states and expectations within 1e-12 absolute; the same
counts and `Record.deferred`; the same bits at 1 and 4 threads; the scalar path against AVX;
malformed arrays refused at the boundary; complex64 on torch's path. Thresholds fixed before
the runs (brief-hw.md, 3)."""

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import _rs
from cosmiq.devices import get
from cosmiq.emulator import Emulator, _engine, _hardware, _rust_hardware, density
from cosmiq.emulator._contracts import (
    DEPHASING,
    EARLY_DEPHASING,
    EARLY_RELAXATION,
    MEASURED_G,
    MEASURED_R,
    RELAXATION,
    EngineOptions,
    Problem,
)

F64, C128 = torch.float64, torch.complex128
C6 = get("cosmiq-ref-1").species.c6
STATE_TOL = 1e-12
EXPECTATION_TOL = 1e-12
CPU = torch.device("cpu")


def _problem(
    jumps: _hardware.Trajectories,
    *,
    rows: int,
    atoms: int,
    cells: int,
    dt: float,
    seed: int,
    own_positions: bool,
    initial: torch.Tensor | None,
    still: int = 0,
) -> Problem:
    g = torch.Generator().manual_seed(seed)
    omega = 2 * math.pi * (0.6 + 0.4 * torch.rand(rows, cells, atoms, generator=g, dtype=F64))
    omega[:still] = 0.0  # undriven rows
    detuning = 3.0 * (torch.rand(rows, cells, atoms, generator=g, dtype=F64) - 0.5)
    phase = 0.3 * torch.rand(rows, cells, generator=g, dtype=F64)
    chain = torch.tensor([[7.5 * i, 0.0] for i in range(atoms)], dtype=F64)
    positions = chain[None]
    if own_positions:
        positions = chain[None] + 0.4 * torch.rand(rows, atoms, 2, generator=g, dtype=F64)
    return Problem(
        dt=dt,
        omega=jumps.masked(omega),
        phase=phase,
        detuning=detuning,
        positions=positions,
        c6=C6,
        initial=initial,
        damping=None if jumps.rates is None else jumps.damping(CPU),
        boundary=jumps.boundary,
        record=jumps.record,
    )


def run(
    backend: str,
    *,
    rates: _hardware.Rates | None,
    lose: float = 0.0,
    rows: int = 6,
    atoms: int = 3,
    cells: int = 30,
    dt: float = 0.05,
    seed: int = 11,
    own_positions: bool = False,
    initial: torch.Tensor | None = None,
    threshold: float | None = None,
    threads: int = 1,
    still: int = 0,
    wrapped: bool = False,
) -> tuple[torch.Tensor, _hardware.Trajectories, Any]:
    """One chunk's record pass on `backend`: (ψ(T), its Trajectories, the engine's info);
    `wrapped`, with its callback behind a wrapper (the per-cell path)."""
    lost = None
    if lose:
        g = torch.Generator().manual_seed(seed + 1)
        lost = torch.rand(rows, atoms, generator=g, dtype=F64) < lose
    jumps = _hardware.Trajectories(
        range(rows),
        rows,
        seed,
        atoms=atoms,
        cells=cells,
        dt=dt,
        rates=rates,
        lost=lost,
        device=CPU,
        recording=True,
    )
    if threshold is not None:
        jumps.threshold.fill_(threshold)
    problem = _problem(
        jumps,
        rows=rows,
        atoms=atoms,
        cells=cells,
        dt=dt,
        seed=seed,
        own_positions=own_positions,
        initial=initial,
        still=still,
    )
    if wrapped:

        def boundary(k: int, s: torch.Tensor, d: torch.Tensor | None, r: Any) -> None:
            jumps.boundary(k, s, d, r)

        problem = dataclasses.replace(problem, boundary=boundary)
    options = EngineOptions(n_sub=2, order=2, backend=backend, threads=threads)  # type: ignore[arg-type]
    evolution = _engine.evolve(problem, options)
    return evolution.state, jumps, evolution.info


def agree(**case: Any) -> tuple[_hardware.Trajectories, _hardware.Trajectories]:
    """The rust run against torch-kron's: events, counts and deferral exactly, ψ(T) within
    STATE_TOL; returns (rust's, torch's) Trajectories."""
    state, mine, info = run("auto", **case)
    ref_state, ref, ref_info = run("torch-kron", **case)
    assert info.backend == "rust"
    assert ref_info.backend == "torch-kron"
    assert mine.record is not None
    assert ref.record is not None
    assert mine.record.events == ref.record.events
    assert mine.record.deferred == ref.record.deferred
    assert (mine.relaxations, mine.dephasings) == (ref.relaxations, ref.dephasings)
    assert torch.equal(mine.threshold, ref.threshold) or torch.allclose(
        mine.threshold, ref.threshold, rtol=0, atol=1e-15
    )
    torch.testing.assert_close(mine.clock, ref.clock, rtol=0, atol=1e-12)
    torch.testing.assert_close(state, ref_state, rtol=0, atol=STATE_TOL, equal_nan=True)
    return mine, ref


def kinds(jumps: _hardware.Trajectories) -> list[int]:
    assert jumps.record is not None
    return [kind for events in jumps.record.events for _, _, kind in events]


def test_t2_only_several_jumps_per_trajectory_and_refills() -> None:
    mine, _ = agree(rates=_hardware.Rates(2.0, 3.0), cells=40, rows=12)
    assert mine.record is not None
    per_row = [len(e) for e in mine.record.events]
    # A row past PAIRS jumps has stopped for more pairs and resumed; past 3 * PAIRS, twice.
    assert max(per_row) > 3 * _rust_hardware.PAIRS, per_row
    assert {RELAXATION, DEPHASING, EARLY_RELAXATION, EARLY_DEPHASING} <= set(kinds(mine))
    # Some row stopped at a cell's start (its pairs ran out on a jump placed there) and
    # resumed from that cell: the jump after each call's pairs is placed at a cell's start.
    firsts = {_rust_hardware.PAIRS * (2**c - 1) for c in range(1, 5)}
    assert any(
        events[i][2] in (EARLY_RELAXATION, EARLY_DEPHASING)
        for events in mine.record.events
        for i in firsts
        if i < len(events)
    )


def test_loss_only() -> None:
    mine, _ = agree(rates=None, lose=0.6, rows=8)
    assert {MEASURED_R, MEASURED_G} <= set(kinds(mine))
    assert set(kinds(mine)) <= {MEASURED_R, MEASURED_G}


def test_t2_and_loss() -> None:
    mine, _ = agree(rates=_hardware.Rates(1.5, 2.5), lose=0.5, rows=8, seed=5)
    assert {RELAXATION, DEPHASING, MEASURED_R, MEASURED_G} <= set(kinds(mine))


@pytest.mark.parametrize(
    ("rates", "kind"),
    [
        (_hardware.Rates(3.0, 0.0), (RELAXATION, EARLY_RELAXATION)),
        (_hardware.Rates(0.0, 4.0), (DEPHASING, EARLY_DEPHASING)),
    ],
)
def test_one_channel(rates: _hardware.Rates, kind: tuple[int, int]) -> None:
    mine, _ = agree(rates=rates, seed=7)
    assert set(kinds(mine)) == set(kind)  # at a cell's end and at its start


def test_a_deferred_jump_and_rows_of_norm_0() -> None:
    """Every row due at once (threshold 0): rows 0-1 start in |g…g⟩ undriven (nothing in r:
    deferred, as row 3, of norm 0, whose loss measurement gives NaN on both paths), the others
    jump."""
    rows, atoms, cells = 5, 2, 6
    initial = torch.zeros(rows, 1 << atoms, dtype=C128)
    initial[:, 0] = 1.0
    initial[2] = torch.tensor([0.5, 0.5, 0.5, 0.5])
    initial[3] = 0.0
    initial[4, 3] = 1.0
    case: dict[str, Any] = {
        "rates": _hardware.Rates(1.0, 2.0),
        "rows": rows,
        "atoms": atoms,
        "cells": cells,
        "initial": initial,
        "threshold": 0.0,
        "seed": 3,
        "still": 2,
    }
    mine, _ = agree(**case)
    assert mine.record is not None
    assert mine.record.deferred
    state, _, _ = run("auto", **case)
    assert torch.equal(state[3], torch.zeros(1 << atoms, dtype=C128))
    lossy, _ = agree(**case, lose=1.0)
    assert lossy.record is not None
    assert any(kind in (MEASURED_R, MEASURED_G) for kind in kinds(lossy))


def test_per_row_positions_and_larger_batches() -> None:
    agree(rates=_hardware.Rates(1.0, 2.0), lose=0.3, rows=12, atoms=4, own_positions=True, seed=9)


def test_large_rows_split_their_layers_across_threads() -> None:
    """N = 14 (2^14 amplitudes, rows one at a time with each layer on threads)."""
    case: dict[str, Any] = {
        "rates": _hardware.Rates(4.0, 6.0),
        "lose": 0.2,
        "rows": 2,
        "atoms": 14,
        "cells": 4,
        "seed": 2,
    }
    agree(**case, threads=4)
    one, _, _ = run("auto", **case, threads=1)
    four, _, _ = run("auto", **case, threads=4)
    assert torch.equal(one, four)


def test_the_same_bits_at_1_and_4_threads() -> None:
    case: dict[str, Any] = {"rates": _hardware.Rates(2.0, 3.0), "lose": 0.4, "rows": 16}
    one, a, _ = run("auto", **case, threads=1)
    four, b, _ = run("auto", **case, threads=4)
    assert torch.equal(one, four)
    assert a.record is not None
    assert b.record is not None
    assert a.record.events == b.record.events
    assert torch.equal(a.clock, b.clock)


def test_the_scalar_path_against_avx(monkeypatch: pytest.MonkeyPatch) -> None:
    case: dict[str, Any] = {"rates": _hardware.Rates(2.0, 3.0), "lose": 0.4, "rows": 8}
    fast, a, _ = run("auto", **case)
    monkeypatch.setenv("COSMIQ_RUST_SCALAR", "1")
    assert _rs.isa_name() == "scalar"
    slow, b, _ = run("auto", **case)
    assert a.record is not None
    assert b.record is not None
    assert a.record.events == b.record.events
    torch.testing.assert_close(fast, slow, rtol=0, atol=STATE_TOL)


def test_complex64_takes_torchs_path() -> None:
    """precision="single": the engine runs only complex128, so the torch path runs."""
    jumps = _hardware.Trajectories(
        range(2),
        2,
        1,
        atoms=2,
        cells=4,
        dt=0.05,
        rates=_hardware.Rates(1.0, 1.0),
        lost=None,
        device=CPU,
    )
    problem = _problem(
        jumps, rows=2, atoms=2, cells=4, dt=0.05, seed=1, own_positions=False, initial=None
    )
    options = EngineOptions(n_sub=1, order=2, precision="single")
    evolution = _engine.evolve(problem, options)
    assert evolution.state.dtype == torch.complex64
    assert evolution.info.backend == "torch-kron"


def test_another_callback_runs_cell_by_cell() -> None:
    """A callback that isn't a Trajectories' `boundary` keeps the per-cell path on rust."""
    seen: list[int] = []
    jumps = _hardware.Trajectories(
        range(1), 1, 1, atoms=2, cells=3, dt=0.05, rates=None, lost=None, device=CPU
    )
    problem = _problem(
        jumps, rows=1, atoms=2, cells=3, dt=0.05, seed=1, own_positions=False, initial=None
    )
    problem = dataclasses.replace(problem, boundary=lambda k, s, d, r: seen.append(k))
    evolution = _engine.evolve(problem, EngineOptions(n_sub=1, order=2))
    assert evolution.info.backend == "rust"
    assert seen == [0, 1, 2, 3]
    assert _rust_hardware.trajectories(problem.boundary) is None
    assert _rust_hardware.trajectories(jumps.boundary) is jumps
    assert _rust_hardware.trajectories(jumps.masked) is None


def test_a_wrapped_callback_reruns_cells_natively() -> None:
    """A Trajectories' `boundary` behind a wrapper runs cell by cell on rust (per-row
    positions: the rerun's phases are the rows' own), and a cell whose jump lands at its start
    runs again natively: the same records as the one-call engine's."""
    case: dict[str, Any] = {"rates": _hardware.Rates(2.0, 3.0), "cells": 30, "rows": 8}
    _, fused, _ = run("auto", own_positions=True, **case)
    _, mine, info = run("auto", own_positions=True, wrapped=True, **case)
    assert info.backend == "rust"
    assert mine.record is not None
    assert fused.record is not None
    assert {EARLY_RELAXATION, EARLY_DEPHASING} & set(kinds(mine))
    assert mine.record.events == fused.record.events
    assert (mine.relaxations, mine.dephasings) == (fused.relaxations, fused.dephasings)


def _arrays(rows: int = 2, atoms: int = 2, cells: int = 2, kp: int = 1) -> dict[str, Any]:
    """A valid hw_forward call's arguments (identity rotations, no interaction)."""
    d = 1 << atoms
    x = np.zeros((rows, d), dtype=np.complex128)
    x[:, 0] = 1.0
    u = np.zeros((1, rows, cells, atoms, 2, 2), dtype=np.complex128)
    u[..., 0, 0] = u[..., 1, 1] = 1.0
    return {
        "x": x,
        "n": atoms,
        "w": 1,
        "b": rows,
        "t": cells,
        "weight": [0],
        "post": [0],
        "start_phase": 0,
        "end_phase": 0,
        "n_sub": 1,
        "u": u,
        "thetas": [0.1],
        "j": np.zeros((1, atoms, atoms)),
        "j_rows": 1,
        "gamma": np.ones(atoms),
        "norms": np.ones(rows),
        "clock": np.zeros(rows),
        "threshold": np.ones(rows),
        "pairs": np.full((rows, kp, 2), 0.5),
        "kp": kp,
        "loss": np.full((rows, atoms), -1, dtype=np.int64),
        "measure": np.full((rows, atoms), 0.5),
        "rates": (1.0, 1.0),
        "reach": 0.0,
        "used": np.zeros(rows, dtype=np.int64),
        "at": np.zeros(rows, dtype=np.int64),
        "begun": np.zeros(rows, dtype=np.int64),
        "events": np.zeros((rows, kp + atoms, 3), dtype=np.int64),
        "counts": np.zeros(rows, dtype=np.int64),
        "deferred": np.zeros(rows, dtype=np.int64),
    }


def test_the_boundary_runs_a_valid_call() -> None:
    args = _arrays()
    _rs.hw_forward(**args)
    assert args["at"].tolist() == [3, 3]
    assert np.allclose(np.abs(args["x"][:, 0]), 1.0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"clock": np.zeros(3)}, "clock has 3 elements"),
        ({"threshold": np.zeros(1)}, "threshold has 1 elements"),
        ({"norms": np.ones(5)}, "norms has 5 elements"),
        ({"pairs": np.zeros((2, 2, 2))}, "pairs has 8 elements"),
        ({"loss": np.full((2, 2), 2, dtype=np.int64)}, "a loss cell must be -1 or in"),
        ({"loss": np.full((2, 2), -2, dtype=np.int64)}, "a loss cell must be -1 or in"),
        ({"loss": np.zeros(3, dtype=np.int64)}, "loss has 3 elements"),
        ({"measure": np.zeros(1)}, "measure has 1 elements"),
        ({"rates": (-1.0, 0.0)}, "rates must be finite"),
        ({"rates": (math.inf, 0.0)}, "rates must be finite"),
        ({"at": np.array([0, 4], dtype=np.int64)}, "at must be in"),
        ({"at": np.array([-1, 0], dtype=np.int64)}, "at must be in"),
        ({"used": np.zeros(1, dtype=np.int64)}, "used has 1 elements"),
        ({"begun": np.zeros(3, dtype=np.int64)}, "begun has 3 elements"),
        ({"begun": np.array([2, 0], dtype=np.int64)}, "begun must be 0, or 1 at a cell"),
        ({"begun": np.ones(2, dtype=np.int64), "at": np.full(2, 2)}, "begun must be 0, or 1"),
        ({"reach": math.nan}, "reach must be a number"),
        ({"events": np.zeros((2, 2, 3), dtype=np.int64)}, "events has 12 elements"),
        ({"counts": np.zeros(3, dtype=np.int64)}, "counts has 3 elements"),
        ({"deferred": np.zeros(1, dtype=np.int64)}, "deferred has 1 elements"),
        ({"x": np.zeros((2, 8), dtype=np.complex128)}, "x has 16 elements"),
        ({"x": np.zeros((2, 8), dtype=np.complex128)[:, ::2]}, "x is not C-contiguous"),
        ({"u": np.zeros(3, dtype=np.complex128)}, "u has 3 elements"),
        ({"gamma": np.ones(3)}, "gamma has 3 elements"),
        ({"kp": 1 << 21}, "kp must be at most"),
    ],
)
def test_malformed_arrays_are_refused(change: dict[str, Any], message: str) -> None:
    args = {**_arrays(), **change}
    with pytest.raises(ValueError, match=message):
        _rs.hw_forward(**args)
    with pytest.raises(ValueError, match=r"n must be 2\.\.=30"):
        _rs.hw_forward(**_arrays(atoms=1))


def test_the_emulator_agrees_with_torch_kron() -> None:
    """noise="hardware" through the front end, 3 atoms, 24 trajectories: the expectations
    within EXPECTATION_TOL, the same jump counts, the report's backend."""
    register = cq.Register.chain(3, 6.0)
    drive = cq.GlobalDrive(cq.constant(1.2, 2 * math.pi * 1.5), cq.constant(1.2, 1.0))
    schedule = cq.Schedule.from_drive(register, cq.Drive(drive, None))
    out = {}
    for backend in ("auto", "torch-kron"):
        emulator = Emulator(backend=backend)
        emulator.options = dataclasses.replace(emulator.options, n_sub=2, order=2)
        out[backend] = emulator.run(
            schedule,
            observables=[density()],
            spec=get("cosmiq-ref-1"),
            noise="hardware",
            trajectories=24,
            seed=3,
        )
    mine, ref = out["auto"], out["torch-kron"]
    assert {i.backend for i in mine.report.infos if i is not None} == {"rust"}
    assert {i.backend for i in ref.report.infos if i is not None} == {"torch-kron"}
    torch.testing.assert_close(
        mine.expectations["density"],
        ref.expectations["density"],
        rtol=0,
        atol=EXPECTATION_TOL,
    )
    jumps = [n for n in mine.report.notes if "quantum jumps" in n]
    assert jumps == [n for n in ref.report.notes if "quantum jumps" in n]


def test_damping_without_a_callback_runs_cell_by_cell() -> None:
    """Damping alone (no callback): rust's per-cell path, within STATE_TOL of torch-kron's."""
    jumps = _hardware.Trajectories(
        range(3),
        3,
        4,
        atoms=3,
        cells=5,
        dt=0.05,
        rates=_hardware.Rates(1.0, 2.0),
        lost=None,
        device=CPU,
    )
    problem = _problem(
        jumps, rows=3, atoms=3, cells=5, dt=0.05, seed=4, own_positions=False, initial=None
    )
    problem = dataclasses.replace(problem, boundary=None, record=None)
    out = {}
    for backend in ("auto", "torch-kron"):
        options = EngineOptions(n_sub=2, order=2, backend=backend)
        evolution = _engine.evolve(problem, options)
        out[evolution.info.backend] = evolution.state
    torch.testing.assert_close(out["rust"], out["torch-kron"], rtol=0, atol=STATE_TOL)
