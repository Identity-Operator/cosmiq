"""Problem's own validation: each broken input names what's wrong. And the 0.2.0 base: the
lead's hooks (contracts §3, H1-H10) are in place, and do nothing yet beyond their refusals."""

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch

import cosmiq as cq
from cosmiq import _threads_seen
from cosmiq._errors import FormatError, Refused
from cosmiq._schedule import Samples
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    _cells,
    _engine,
    _memory,
    _precision,
    _split,
    _threads,
    density,
)
from cosmiq.emulator._contracts import EngineOptions, Problem

F64 = torch.float64
CPU = torch.device("cpu")
REF = get("cosmiq-ref-1")


def good(batch: int = 2, cells: int = 3, atoms: int = 2) -> Problem:
    return Problem(
        dt=0.004,
        omega=torch.ones(batch, cells, atoms, dtype=F64),
        phase=torch.zeros(batch, cells, dtype=F64),
        detuning=torch.zeros(batch, cells, atoms, dtype=F64),
        positions=torch.tensor([[[0.0, 0.0], [7.0, 0.0]]], dtype=F64),
        c6=5420158.53,
    )


def nan_at_start(tensor: torch.Tensor) -> torch.Tensor:
    out = tensor.clone()
    out.view(-1)[0] = math.nan
    return out


BROKEN: list[tuple[str, Callable[[Problem], dict[str, Any]], str]] = [
    ("dt zero", lambda p: {"dt": 0.0}, "dt must be"),
    ("dt int", lambda p: {"dt": 1}, "dt must be"),
    ("c6 negative", lambda p: {"c6": -1.0}, "c6 must be"),
    ("c6 inf", lambda p: {"c6": math.inf}, "c6 must be"),
    ("omega 2d", lambda p: {"omega": p.omega[0]}, "omega must have 3 dimensions"),
    ("phase not a tensor", lambda p: {"phase": [[0.0]]}, "phase must be a float64 tensor"),
    ("no cells", lambda p: {"omega": p.omega[:, :0]}, "every size >= 1"),
    ("detuning shape", lambda p: {"detuning": p.detuning[:, :, :1]}, "detuning must be"),
    ("positions atoms", lambda p: {"positions": p.positions[:, :1]}, "positions must be"),
    (
        "positions grad",
        lambda p: {"positions": p.positions.clone().requires_grad_(True)},
        "can't require grad",
    ),
    (
        "initial real",
        lambda p: {"initial": torch.ones(2, 4, dtype=F64)},
        "initial must be a complex tensor",
    ),
    (
        "initial shape",
        lambda p: {"initial": torch.ones(2, 3, dtype=torch.complex128)},
        "initial must be",
    ),
    (
        "two devices",
        lambda p: {"positions": torch.empty(1, 2, 2, dtype=F64, device="meta")},
        "one device",
    ),
    ("nan detuning", lambda p: {"detuning": nan_at_start(p.detuning)}, "detuning holds"),
    ("negative omega", lambda p: {"omega": -p.omega}, "omega must be >= 0"),
]


@pytest.mark.parametrize(("label", "change", "message"), BROKEN, ids=[b[0] for b in BROKEN])
def test_a_broken_problem_is_refused(
    label: str, change: Callable[[Problem], dict[str, Any]], message: str
) -> None:
    with pytest.raises(FormatError, match=message):
        replace(good(), **change(good()))


def test_a_good_problem_reports_its_sizes() -> None:
    p = good(batch=2, cells=3, atoms=2)
    assert (p.batch_size, p.n_cells, p.n_atoms) == (2, 3, 2)
    with_state = replace(p, initial=torch.ones(2, 4, dtype=torch.complex128) / 2)
    assert with_state.initial is not None


# --- the 0.2.0 base: the lead's hooks (contracts §3) ------------------------------------------


def refused(call: Callable[[], Any], code: str) -> Refused:
    with pytest.raises(FormatError) as info:
        call()
    error = info.value
    assert isinstance(error, Refused)
    assert error.codes == (code,)
    return error


def constant_drive(n: int, duration: float) -> cq.Schedule:
    """n atoms at 8 µm, Ω = 3 rad/µs and Δ = 1 for `duration` µs."""
    drive = cq.GlobalDrive(cq.pwl([0.0, duration], [3.0, 3.0]), cq.constant(duration, 1.0))
    return cq.Schedule.from_drive(cq.Register.chain(n, 8.0), cq.Drive(drive, None))


def test_the_engine_options_default_to_0_1_s_behaviour() -> None:
    options = EngineOptions()
    assert (options.cells, options.threads) == ("midpoint", "auto")
    built = Emulator(cells="cf4", threads=2).options
    assert (built.cells, built.threads) == ("cf4", 2)
    assert Emulator(threads="torch").options.threads == "torch"


@pytest.mark.parametrize("threads", [0, -1, True, 2.0, "all"])
def test_threads_takes_auto_torch_or_a_positive_int(threads: Any) -> None:
    with pytest.raises(FormatError, match="threads must be 'auto', 'torch' or an int >= 1"):
        Emulator(threads=threads)
    with pytest.raises(FormatError, match="threads must be 'auto', 'torch' or an int >= 1"):
        _engine.evolve(good(), EngineOptions(threads=threads))


def test_cells_is_a_literal() -> None:
    with pytest.raises(FormatError, match="cells must be one of midpoint, cf4"):
        Emulator(cells="cf2")  # type: ignore[arg-type]
    with pytest.raises(FormatError, match="cells must be one of midpoint, cf4"):
        _engine.evolve(good(), EngineOptions(cells="cf2"))  # type: ignore[arg-type]


def test_threads_and_cf4_are_the_full_spaces() -> None:
    with pytest.raises(FormatError, match="threads= is for space='full'"):
        Emulator(space="blockade", threads=1)
    with pytest.raises(FormatError, match="space must be one of"):
        Emulator(space="other", threads=1)  # type: ignore[arg-type]
    error = refused(lambda: Emulator(space="blockade", cells="cf4"), "CF4_SCOPE")
    assert "cells='cf4' isn't built for space='blockade'" in str(error)
    assert "fix: cells='midpoint'" in str(error)
    error = refused(lambda: Emulator(space="tensor", cells="cf4"), "CF4_SCOPE")
    assert "cells='cf4' isn't built for space='tensor'" in str(error)


def test_cf4_is_refused_where_the_engine_works_per_cell() -> None:
    def estimate(**options: Any) -> int:
        return _engine.memory_estimate(
            2,
            1,
            shared_positions=True,
            requires_grad=False,
            options=EngineOptions(cells="cf4", **options),
            device=CPU,
        )

    refused(lambda: estimate(method="density_matrix"), "CF4_SCOPE")
    refused(lambda: estimate(gradient="trajectory"), "CF4_SCOPE")
    damped = replace(good(), damping=torch.zeros(2, dtype=F64))
    error = refused(lambda: _engine.evolve(damped, EngineOptions(cells="cf4")), "CF4_SCOPE")
    assert "doesn't run damping or a per-cell callback" in str(error)
    hardware = Emulator(cells="cf4")
    error = refused(
        lambda: hardware.run(constant_drive(2, 0.2), spec=REF, noise="hardware"), "CF4_SCOPE"
    )
    assert "noise='hardware'" in str(error)


def test_the_memory_estimate_counts_cf4s_sub_cells() -> None:
    def estimate(cells: Any, n_cells: int, requires_grad: bool) -> int:
        return _engine.memory_estimate(
            6,
            2,
            shared_positions=True,
            requires_grad=requires_grad,
            options=EngineOptions(cells=cells),
            device=CPU,
            n_cells=n_cells,
        )

    for grad in (False, True):
        assert estimate("cf4", 100, grad) == estimate("midpoint", 200, grad)
        assert estimate("cf4", 100, grad) > estimate("midpoint", 100, grad)
    sizes: dict[str, Any] = {
        "shared_positions": True,
        "requires_grad": True,
        "method": "split",
        "backend": "torch-kron",
        "dtype": torch.complex128,
    }
    assert _memory.estimate(4, 1, **sizes, n_cells=30, sub_cells=2) == _memory.estimate(
        4, 1, **sizes, n_cells=60
    )
    assert _memory.estimate(4, 1, **sizes, sub_cells=2) == _memory.estimate(4, 1, **sizes)


def test_the_split_call_passes_fine_at_one_and_the_stub_ignores_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Base passes FINE_AT_ONE's m to the split call; `control` ignores it until agent 2's
    rule (C1-a), so the choice is base's. A choice marked `fine_at_one` gets its note."""
    assert _split.FINE_AT_ONE == {2: 1.35, 4: 1.71}
    real = _split.control
    seen: list[float | None] = []
    plain = _engine.evolve(good(), EngineOptions(method="split"))

    def marked(**kwargs: Any) -> _split.Choice:
        seen.append(kwargs["fine_at_one"])
        return replace(real(**kwargs), fine_at_one=True)

    monkeypatch.setattr(_split, "control", marked)
    evolution = _engine.evolve(good(), EngineOptions(method="split"))
    assert torch.equal(evolution.state, plain.state)
    assert len(seen) == 1
    assert seen[0] in _split.FINE_AT_ONE.values()
    note = (
        f"the fine run at 2 substeps reported with the margin {seen[0]:g} (its coarse run at 1"
        " missed tol)"
    )
    assert note in evolution.info.notes
    assert not any("margin" in n for n in plain.info.notes)
    seen.clear()
    damped = replace(good(), damping=torch.zeros(2, dtype=F64))
    _engine.evolve(damped, EngineOptions(method="split"))
    assert seen == [None]  # an open problem keeps 0.1's control


def test_single_floor_takes_the_smallest_kappa_left_open() -> None:
    eps = torch.finfo(torch.float32).eps
    for krylov, per_atom, kappa in (
        (True, False, _precision.KRYLOV_ROUNDING),
        (True, True, _precision.KRYLOV_ROUNDING),
        (False, True, _precision.PER_ATOM_ROUNDING),
        (False, False, _precision.ROUNDING),
    ):
        floor = _precision.single_floor(6, 1500, krylov=krylov, per_atom=per_atom)
        assert floor == _precision.rounding_error(6, 1500, torch.complex64, kappa)
        assert floor == kappa * math.sqrt(6) * eps * 1500
    assert _precision.KRYLOV_ROUNDING < _precision.ROUNDING < _precision.PER_ATOM_ROUNDING


def test_eng_tol_single_refuses_a_tol_below_the_floor_before_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schedule = constant_drive(2, 0.8)  # 200 cells of 4 ns
    floor = _precision.single_floor(2, 200, krylov=False, per_atom=False)
    tol = 2e-6
    assert _precision.finest_tol(torch.complex64) < tol < floor
    real = _engine.evolve
    calls: list[int] = []

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_engine, "evolve", counted)
    emulator = Emulator(precision="single", method="split", tol=tol)
    error = refused(lambda: emulator.run(schedule, spec=REF), "ENG_TOL_SINGLE")
    assert error.hits[0].detail == {"tol": tol, "floor": floor, "atoms": 2, "cells": 200}
    assert "precision='single' can't show tol=2e-06 met" in str(error)
    assert calls == []
    result = Emulator(precision="single", method="split", tol=1e-3).run(
        schedule, spec=REF, observables=[density()]
    )
    assert result.report.dtype == "complex64"
    assert calls


def test_check_phase_names_the_first_cell_whose_phase_moves() -> None:
    def samples(phase: list[list[float]]) -> Samples:
        rows, cells = len(phase), len(phase[0])
        zeros = torch.zeros(rows, cells, dtype=F64)
        return Samples(
            dt=0.004,
            t=torch.arange(cells, dtype=F64) * 0.004,
            amplitude=zeros,
            detuning=zeros,
            phase=torch.tensor(phase, dtype=F64),
            local_detuning=None,
            local_weights=None,
        )

    early = samples([[0.0, 0.5, 0.5], [0.0, 0.0, 0.0]])
    _cells.check_phase(early, samples([[0.0, 0.5, 0.5], [0.0, 0.0, 0.0]]))
    error = refused(
        lambda: _cells.check_phase(early, samples([[0.0, 0.5, 0.5], [0.0, 0.25, 0.0]])),
        "CF4_PHASE",
    )
    assert error.hits[0].detail == {"row": 1, "cell": 1, "early": 0.0, "late": 0.25}
    assert "fix: a PWC phase on the dt grid, or cells='midpoint'" in str(error)
    assert _cells.ALPHA[0] + _cells.ALPHA[1] == pytest.approx(0.5, abs=1e-15)
    assert _cells.GAUSS[0] + _cells.GAUSS[1] == pytest.approx(1.0, abs=1e-15)


def test_the_frozen_values() -> None:
    assert _threads.TABLE == ((10, 1), (11, 2), (12, 8))
    assert [bound for bound, _ in _threads.TABLE] == sorted(b for b, _ in _threads.TABLE)
    assert _threads.ENV == ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS")
    assert _engine.N_DENSE == 4
    assert isinstance(_threads_seen.AT_IMPORT, int)
    assert _threads_seen.AT_IMPORT >= 1
