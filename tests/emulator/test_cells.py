"""0.2.0 B1-a: `cells="cf4"` (contracts §2.1, §4, §5). Each cell of the user's dt becomes two
sub-cells of dt/2 whose drives are the fourth-order commutator-free Magnus blend of the drive at
the cell's two Gauss points (`_schedule._gauss`, `_cells.blend`); the engine evolves them as any
cells. Here: the sampling and the blend, the report, the refusals by name, the forward rules
against the continuous-pulse proxy, and the memory estimate against the measured peak. The
gradient's exit G1 is test_gradient_accuracy.py's."""

import dataclasses
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq._errors import FormatError, Refused
from cosmiq._schedule import Channel, Samples, _gauss
from cosmiq._wire import ChannelName
from cosmiq.devices import get
from cosmiq.emulator import Emulator, _api, _cells, _engine, density
from cosmiq.emulator._contracts import EngineOptions, Problem

F64 = torch.float64
REF = get("cosmiq-ref-1")
DT = 0.004
"""cosmiq-ref-1's clock period, µs."""


def refused(call: Callable[[], Any], code: str) -> Refused:
    with pytest.raises(FormatError) as info:
        call()
    error = info.value
    assert isinstance(error, Refused)
    assert error.codes == (code,)
    return error


def schedule(
    amplitude: cq.Waveform,
    detuning: cq.Waveform,
    phase: Any = 0.0,
    local: cq.LocalDetuning | None = None,
    atoms: int = 2,
) -> cq.Schedule:
    drive = cq.GlobalDrive(amplitude, detuning, phase)
    return cq.Schedule.from_drive(cq.Register.chain(atoms, 7.0), cq.Drive(drive, local))


def short(atoms: int = 2, duration: float = 0.2) -> cq.Schedule:
    """Ω = 3 rad/µs and Δ = 1 for `duration` µs, at 7 µm."""
    return schedule(cq.pwl([0.0, duration], [3.0, 3.0]), cq.constant(duration, 1.0), atoms=atoms)


def everything(x: Any = 1.0) -> cq.Schedule:
    """Multi-segment PWL Ω (scaled by x) and Δ, a PWC phase, a local detuning: 0.2 µs."""
    return schedule(
        cq.pwl([0.0, 0.04, 0.1, 0.16, 0.2], [0.0, 12.0 * x, 8.0 * x, 12.0 * x, 0.0]),
        cq.pwl([0.0, 0.08, 0.2], [-15.0, 5.0, 15.0]),
        cq.pwc([0.0, 0.1, 0.2], [0.0, 0.7]),
        cq.LocalDetuning([1.0, 0.5], cq.pwl([0.0, 0.1, 0.2], [0.0, -6.0, 0.0])),
    )


def norms(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """‖a - b‖₂ per batch row."""
    out: torch.Tensor = torch.linalg.vector_norm(a - b, dim=-1)
    return out


# --- the sampling: `_schedule._gauss` ---------------------------------------------------------


def test_gauss_samples_each_cell_at_its_two_gauss_points() -> None:
    s = everything()
    early, late = _gauss(s, DT)
    count = round(0.2 / DT)
    for samples, offset in ((early, _cells.GAUSS[0]), (late, _cells.GAUSS[1])):
        times = (np.arange(count) + offset) * DT
        assert samples.dt == DT
        torch.testing.assert_close(samples.t, torch.tensor(times, dtype=F64), rtol=0, atol=1e-15)
        pairs: list[tuple[ChannelName, torch.Tensor | None]] = [
            ("amplitude", samples.amplitude),
            ("detuning", samples.detuning),
            ("local_detuning", samples.local_detuning),
        ]
        for name, got in pairs:
            channel = s.channels[name]
            want = np.interp(times, channel.times, channel.values[0].numpy())
            assert got is not None
            torch.testing.assert_close(got[0], torch.tensor(want, dtype=F64), rtol=0, atol=1e-13)
        # The PWC phase: each cell's segment value, exactly.
        segment = torch.tensor(times, dtype=F64) < 0.1
        want_phase = torch.where(
            segment, torch.tensor(0.0, dtype=F64), torch.tensor(0.7, dtype=F64)
        )
        assert torch.equal(samples.phase[0], want_phase)
        assert samples.local_weights is not None
        assert samples.local_weights.tolist() == [1.0, 0.5]
    assert (early.t < late.t).all()
    # The Gauss points of a cell lie inside it, and the midpoint between them is sample()'s.
    middle = s.sample(DT).t
    torch.testing.assert_close((early.t + late.t) / 2, middle, rtol=0, atol=1e-15)


def test_gauss_keeps_samples_checks_and_errors() -> None:
    off = schedule(cq.pwl([0.0, 0.006, 0.2], [0.0, 3.0, 3.0]), cq.constant(0.2, 1.0))
    with pytest.raises(FormatError) as plain:
        off.sample(DT)
    with pytest.raises(FormatError) as gauss:
        _gauss(off, DT)
    assert str(gauss.value) == str(plain.value)
    assert "amplitude breakpoint 1 (t = 0.006 µs) is off the dt = 0.004 µs grid" in str(gauss.value)
    with pytest.raises(FormatError, match="is not a whole number of dt"):
        _gauss(short(), 0.003)
    with pytest.raises(FormatError, match="no device, so no clock"):
        _gauss(short())
    drive = cq.GlobalDrive(cq.pwl([0.0, 0.2], [0.0, 3.0]), cq.constant(0.2, 1.0))
    targeted = cq.Schedule.from_drive(
        cq.Register.chain(2, 7.0), cq.Drive(drive, None), device="cosmiq-ref-1"
    )
    early, late = _gauss(targeted)  # dt=None: the device's clock
    assert early.dt == late.dt == REF.timing.clock_period


def test_gauss_is_differentiable_in_the_channel_values() -> None:
    omega = torch.tensor(8.0, dtype=F64, requires_grad=True)
    s = schedule(cq.pwl([0.0, 0.2], [0.0, omega]), cq.constant(0.2, 1.0))
    early, late = _gauss(s, DT)
    torch.autograd.backward(early.amplitude.sum() + late.amplitude.sum())
    # Σ over both points of t/T: each cell's two points sum to 2·t_mid/T.
    assert omega.grad is not None
    torch.testing.assert_close(omega.grad, 2 * s.sample(DT).t.sum() / 0.2, rtol=1e-14, atol=0)


# --- the blend: `_cells.blend` ----------------------------------------------------------------


def at(t: list[float], amplitude: list[float], phase: list[float], local: bool = True) -> Samples:
    row = torch.tensor([amplitude], dtype=F64)
    return Samples(
        dt=DT,
        t=torch.tensor(t, dtype=F64),
        amplitude=row,
        detuning=2 * row,
        phase=torch.tensor([phase], dtype=F64),
        local_detuning=-row if local else None,
        local_weights=torch.tensor([1.0, 0.5], dtype=F64) if local else None,
    )


def test_blend_makes_two_sub_cells_a_then_b_per_cell() -> None:
    g0, g1 = _cells.GAUSS
    early = at([g0 * DT, (1 + g0) * DT], [1.0, 3.0], [0.2, 0.4])
    late = at([g1 * DT, (1 + g1) * DT], [2.0, 5.0], [0.2, 0.4])
    out = _cells.blend(early, late)
    a1, a2 = _cells.ALPHA
    want = [2 * a2 * 1 + 2 * a1 * 2, 2 * a1 * 1 + 2 * a2 * 2, 2 * a2 * 3 + 2 * a1 * 5]
    want.append(2 * a1 * 3 + 2 * a2 * 5)
    assert out.dt == DT / 2
    assert out.amplitude.shape == (1, 4)
    torch.testing.assert_close(out.amplitude[0], torch.tensor(want, dtype=F64), rtol=0, atol=0)
    torch.testing.assert_close(out.detuning, 2 * out.amplitude, rtol=0, atol=0)
    assert out.local_detuning is not None
    torch.testing.assert_close(out.local_detuning, -out.amplitude, rtol=0, atol=0)
    assert out.phase.tolist() == [[0.2, 0.2, 0.4, 0.4]]
    assert out.local_weights is early.local_weights
    quarter = [0.25, 0.75, 1.25, 1.75]
    torch.testing.assert_close(out.t, torch.tensor(quarter, dtype=F64) * DT, rtol=0, atol=1e-16)
    # Without a local detuning there is none.
    plain = _cells.blend(at([g0 * DT], [1.0], [0.0], False), at([g1 * DT], [2.0], [0.0], False))
    assert (plain.local_detuning, plain.local_weights) == (None, None)


def test_the_blend_is_the_fourth_order_step() -> None:
    """The weights: 2(a₁ + a₂) = 1, so a constant channel keeps its value (to rounding), and
    sub-cell a leans on t₋, b on t₊."""
    a1, a2 = _cells.ALPHA
    assert 2 * (a1 + a2) == pytest.approx(1.0, abs=1e-15)
    assert a1 == (3 - 2 * math.sqrt(3)) / 12
    assert a2 == (3 + 2 * math.sqrt(3)) / 12
    g0, g1 = _cells.GAUSS
    early = at([g0 * DT], [7.5], [0.0])
    out = _cells.blend(early, at([g1 * DT], [7.5], [0.0]))
    torch.testing.assert_close(
        out.amplitude[0], torch.full((2,), 7.5, dtype=F64), rtol=1e-15, atol=0
    )


def test_blend_refuses_a_phase_that_moves_within_a_cell() -> None:
    g0, g1 = _cells.GAUSS
    error = refused(
        lambda: _cells.blend(at([g0 * DT], [1.0], [0.0]), at([g1 * DT], [1.0], [0.3])), "CF4_PHASE"
    )
    assert error.hits[0].detail == {"row": 0, "cell": 0, "early": 0.0, "late": 0.3}


def test_blend_is_differentiable() -> None:
    def blended(early: torch.Tensor, late: torch.Tensor) -> torch.Tensor:
        def samples(values: torch.Tensor) -> Samples:
            zeros = torch.zeros_like(values)
            return Samples(
                DT, torch.zeros(values.shape[1], dtype=F64), values, values, zeros, values, None
            )

        out = _cells.blend(samples(early), samples(late))
        assert out.local_detuning is not None
        return out.amplitude + out.detuning + out.local_detuning

    early = torch.rand(2, 3, dtype=F64, requires_grad=True)
    late = torch.rand(2, 3, dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(blended, (early, late))


def test_a_pwl_that_is_nonnegative_on_a_cell_blends_to_a_nonnegative_amplitude() -> None:
    """Contracts §2.1: on a cell where a PWL Ω is ≥ 0 it is linear, so Ω(t₋)/Ω(t₊) (or its
    inverse) is at least the Gauss points' ratio, 0.268 > -a₁/a₂ = 0.0718, and both blends are
    ≥ 0. A ramp to 0 at a cell's edge, from either side, is the worst case."""
    g0, g1 = _cells.GAUSS
    a1, a2 = _cells.ALPHA
    assert g0 / g1 > -a1 / a2
    ramp = schedule(
        cq.pwl([0.0, DT, 2 * DT, 3 * DT, 4 * DT], [0.0, 9.0, 0.0, 0.0, 4.0]),
        cq.constant(4 * DT, 0.0),
    )
    out = _cells.blend(*_gauss(ramp, DT))
    assert bool((out.amplitude >= 0).all()), out.amplitude
    assert float(out.amplitude[0, 0]) > 0  # the ramp up from 0 is above 0 in its first half
    generator = torch.Generator().manual_seed(20261212)
    for _ in range(20):
        values = (10 * torch.rand(9, generator=generator, dtype=F64)).tolist()
        zero = [0.0 if i % 3 == 0 else v for i, v in enumerate(values)]
        random = schedule(cq.pwl([DT * i for i in range(9)], zero), cq.constant(8 * DT, 0.0))
        assert bool((_cells.blend(*_gauss(random, DT)).amplitude >= 0).all())


# --- cf4 through the Emulator -----------------------------------------------------------------


def test_a_cf4_run_reports_the_users_dt_and_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Problem] = []
    real = _engine.evolve

    def spy(problem: Problem, *args: Any, **kwargs: Any) -> Any:
        seen.append(problem)
        return real(problem, *args, **kwargs)

    monkeypatch.setattr(_engine, "evolve", spy)
    result = Emulator(cells="cf4").run(short(), spec=REF, observables=[density()])
    report = result.report
    assert (report.dt, report.n_cells) == (DT, 50)
    assert _api.CF4_NOTE in report.notes
    assert "50 cells of 0.004 µs" in str(report)
    (problem,) = seen
    assert (problem.dt, problem.n_cells) == (DT / 2, 100)
    midpoint = Emulator().run(short(), spec=REF, observables=[density()]).report
    assert _api.CF4_NOTE not in midpoint.notes
    assert "cells='cf4'" in repr(Emulator(cells="cf4"))


def test_a_constant_drive_runs_as_on_midpoint_cells() -> None:
    """A PWC drive is constant on each cell, so its two sub-cells hold its value and their
    two exponentials of dt/2 make the cell's own: the same state as midpoint cells."""
    s = schedule(
        cq.pwl([0.0, 0.2], [5.0, 5.0]),
        cq.pwl([0.0, 0.2], [2.0, 2.0]),
        cq.pwc([0.0, 0.1, 0.2], [0.0, 1.1]),
    )
    cf4 = Emulator(method="dense", cells="cf4").run(s, spec=REF, keep_state=True)
    plain = Emulator(method="dense").run(s, spec=REF, keep_state=True)
    assert cf4.state is not None
    assert plain.state is not None
    assert float(norms(cf4.state, plain.state).max()) <= 1e-12


FORWARD: dict[str, Callable[[], cq.Schedule]] = {
    "pwc phase": lambda: schedule(
        cq.pwl([0.0, 0.048, 0.152, 0.2], [0.0, 12.0, 12.0, 0.0]),
        cq.pwl([0.0, 0.2], [-15.0, 15.0]),
        cq.pwc([0.0, 0.1, 0.2], [0.0, 0.7]),
    ),
    "multi-segment pwl": lambda: schedule(
        cq.pwl([0.0, 0.04, 0.1, 0.16, 0.2], [0.0, 12.0, 8.0, 12.0, 0.0]),
        cq.pwl([0.0, 0.08, 0.2], [-15.0, 5.0, 15.0]),
    ),
    "local detuning": lambda: schedule(
        cq.pwl([0.0, 0.048, 0.152, 0.2], [0.0, 12.0, 12.0, 0.0]),
        cq.pwl([0.0, 0.2], [-15.0, 15.0]),
        local=cq.LocalDetuning([1.0, 0.5], cq.pwl([0.0, 0.1, 0.2], [0.0, -6.0, 0.0])),
    ),
    "batch": lambda: everything(torch.tensor([1.0, 0.6], dtype=F64)),
}
FORWARD_TOL = 1e-6


@pytest.mark.parametrize("case", list(FORWARD))
def test_forward_within_tol_of_the_continuous_pulse(case: str) -> None:
    """Contracts §5: within tol of the continuous-pulse proxy, `method="dense"` on midpoint
    cells at dt/64, per batch row (‖ψ - ψ_proxy‖₂, the norm tol bounds). Midpoint cells at dt
    miss it by more than 10·tol, so the rule tells the two apart. `method="split"` named: the
    run's tol is split's error control (since 0.2.0, auto runs dense at N <= N_DENSE, B2)."""
    s = FORWARD[case]()
    proxy = Emulator(method="dense").run(s, spec=REF, dt=DT / 64, keep_state=True).state
    cf4 = Emulator(method="split", precision="double", tol=FORWARD_TOL, cells="cf4").run(
        s, spec=REF, keep_state=True
    )
    plain = Emulator(method="split", precision="double", tol=FORWARD_TOL).run(
        s, spec=REF, keep_state=True
    )
    assert proxy is not None
    assert cf4.state is not None
    assert plain.state is not None
    assert cf4.state.shape[0] == (2 if case == "batch" else 1)
    error = norms(cf4.state, proxy)
    print(f"{case}: cf4 {error.tolist()}, midpoint {norms(plain.state, proxy).tolist()}")
    assert float(error.max()) <= FORWARD_TOL
    assert float(norms(plain.state, proxy).min()) > 10 * FORWARD_TOL


FALL_DTS = (0.02, 0.01, 0.005, 0.0025)


def test_the_cell_error_falls_16_fold_per_halving_of_dt() -> None:
    """Contracts §5: against the continuous-pulse proxy, cf4's error falls 16-fold ± 25% per
    halving of dt over 4 dt values (its cell model is fourth order).

    cf4 runs `method="dense"`, so only its cell model is measured. The proxy is `method="dense"`
    on midpoint cells at the finest dt/64, Richardson-extrapolated with dt/32 (4·P(h) - P(2h))/3:
    midpoint cells are second order, and alone at dt/64 their own error is not small against
    cf4's at the finest dts (contracts' plain dt/64 proxy: see the agent 1 hand-back)."""
    s = schedule(
        cq.pwl([0.0, 0.1, 0.3, 0.4], [0.0, 15.0, 15.0, 0.0]), cq.pwl([0.0, 0.4], [-20.0, 20.0])
    )
    h = FALL_DTS[-1] / 64
    dense = Emulator(method="dense")
    fine = dense.run(s, spec=REF, dt=h, keep_state=True).state
    coarse = dense.run(s, spec=REF, dt=2 * h, keep_state=True).state
    assert fine is not None
    assert coarse is not None
    proxy = (4 * fine - coarse) / 3
    cf4 = Emulator(method="dense", cells="cf4")
    errors = []
    for dt in FALL_DTS:
        state = cf4.run(s, spec=REF, dt=dt, keep_state=True).state
        assert state is not None
        errors.append(float(norms(state, proxy)[0]))
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    print(f"cf4 against the proxy at dt {FALL_DTS}: {errors}; ratios {ratios}")
    assert all(12.0 <= r <= 20.0 for r in ratios), (errors, ratios)


# --- refusals, by name (contracts §4) ---------------------------------------------------------


def test_cf4_is_refused_by_name_outside_its_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = _engine.evolve

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_engine, "evolve", counted)
    spaces: tuple[Literal["blockade", "tensor"], ...] = ("blockade", "tensor")
    for space in spaces:

        def build(space: Literal["blockade", "tensor"] = space) -> Emulator:
            return Emulator(space=space, cells="cf4")

        error = refused(build, "CF4_SCOPE")
        assert f"cells='cf4' isn't built for space='{space}'" in str(error)
        assert "fix: cells='midpoint'" in str(error)
    error = refused(
        lambda: Emulator(cells="cf4").run(short(), spec=REF, noise="hardware"), "CF4_SCOPE"
    )
    assert "isn't built for noise='hardware' (ramps, T2 and losses act per cell)" in str(error)
    error = refused(
        lambda: Emulator(method="density_matrix", cells="cf4").run(short(), spec=REF), "CF4_SCOPE"
    )
    assert "isn't built for method='density_matrix'" in str(error)
    # Through the API gradient="trajectory" needs noise="hardware", which cf4 refuses first.
    error = refused(
        lambda: Emulator(gradient="trajectory", cells="cf4").run(
            short(), spec=REF, noise="hardware", observables=[density()]
        ),
        "CF4_SCOPE",
    )
    assert "noise='hardware'" in str(error)
    assert calls == []
    # The engine's own rows: gradient="trajectory", and an open problem (damping).
    problem = Problem(
        dt=DT,
        omega=torch.ones(1, 3, 2, dtype=F64),
        phase=torch.zeros(1, 3, dtype=F64),
        detuning=torch.zeros(1, 3, 2, dtype=F64),
        positions=torch.tensor([[[0.0, 0.0], [7.0, 0.0]]], dtype=F64),
        c6=REF.species.c6,
    )
    error = refused(
        lambda: _engine.evolve(problem, EngineOptions(cells="cf4", gradient="trajectory")),
        "CF4_SCOPE",
    )
    assert "isn't built for gradient='trajectory'" in str(error)
    damped = dataclasses.replace(problem, damping=torch.zeros(2, dtype=F64))
    error = refused(lambda: _engine.evolve(damped, EngineOptions(cells="cf4")), "CF4_SCOPE")
    assert "doesn't run damping or a per-cell callback" in str(error)


def moving_phase(atoms: int = 2) -> cq.Schedule:
    """A schedule whose phase is a PWL ramp: `GlobalDrive` refuses one (R16), so it is built by
    hand, as a user could build a Schedule."""
    base = short(atoms)
    channels = dict(base.channels)
    values = torch.tensor([[0.0, 0.4]], dtype=F64)
    channels["phase"] = Channel("phase", "pwl", (0.0, 0.2), values, (False, False))
    return dataclasses.replace(base, channels=channels)


def test_a_phase_that_moves_within_a_cell_is_refused_by_name() -> None:
    error = refused(lambda: Emulator(cells="cf4").run(moving_phase(), spec=REF), "CF4_PHASE")
    detail = error.hits[0].detail
    assert (detail["row"], detail["cell"]) == (0, 0)
    assert detail["early"] == pytest.approx(0.4 * _cells.GAUSS[0] * DT / 0.2, rel=1e-12)
    assert detail["late"] == pytest.approx(0.4 * _cells.GAUSS[1] * DT / 0.2, rel=1e-12)
    assert "fix: a PWC phase on the dt grid, or cells='midpoint'" in str(error)


def test_a_breakpoint_off_the_grid_stays_samples_error() -> None:
    off = schedule(cq.pwl([0.0, 0.006, 0.2], [0.0, 3.0, 3.0]), cq.constant(0.2, 1.0))
    with pytest.raises(FormatError, match=r"amplitude breakpoint 1 \(t = 0.006 µs\) is off"):
        Emulator(cells="cf4").run(off, spec=REF)


def test_a_negative_blended_amplitude_names_its_sub_cell() -> None:
    """Ω from -5 to 10 rad/µs over the first cell: negative at t₋ and in sub-cell a's blend
    (which, for a linear Ω, is Ω at t_j + dt/6: -2.5), though not at the midpoint (2.5), so
    midpoint cells run it and cf4 refuses it (R7's FormatError, not a refusal code)."""
    s = schedule(cq.pwl([0.0, DT, 0.2], [-5.0, 10.0, 10.0]), cq.constant(0.2, 0.0))
    Emulator().run(s, spec=REF)
    pattern = r"Ω is -2\.[0-9]+ rad/µs in sub-cell a of cell 0 \(cells='cf4'\) \(batch row 0\)"
    with pytest.raises(FormatError, match=pattern) as info:
        Emulator(cells="cf4").run(s, spec=REF)
    assert not isinstance(info.value, Refused)


# --- the memory estimate under cf4 (contracts §5) ---------------------------------------------

# A fresh interpreter (as test_memory.py's PROBE): the problem the front end builds under cf4
# (2·n_t sub-cells of dt/2), its evolve and backward under the profiler; the most tensor memory
# live at once (the CPU's max_memory_allocated) against `memory_estimate` for the user's n_t.
PROBE = r"""
import json, os, sys, tempfile
import torch
from torch.profiler import ProfilerActivity, profile
import cosmiq as cq
from cosmiq._schedule import _gauss
from cosmiq.emulator import _cells, _engine, _memory
from cosmiq.emulator._contracts import EngineOptions, Problem

cfg = json.loads(sys.argv[1])
torch.set_num_threads(1)
F64 = torch.float64
atoms, batch, cells, gradient = cfg["atoms"], cfg["batch"], cfg["cells"], cfg["gradient"]
grad = gradient != "none"
duration = round(cells * 0.004, 9)
register = cq.Register.chain(atoms, 7.0)
method = cfg.get("method", "split")
options = EngineOptions(method=method, gradient=gradient, tol=1e-6, cells="cf4")


def problem(atoms, register):
    omega = torch.linspace(8.0, 12.0, batch, dtype=F64).requires_grad_(grad)
    amplitude = cq.pwl([0.0, duration], [omega, 0.5 * omega])
    drive = cq.GlobalDrive(amplitude, cq.pwl([0.0, duration], [-5.0, 5.0]))
    schedule = cq.Schedule.from_drive(register, cq.Drive(drive, None))
    s = _cells.blend(*_gauss(schedule, 0.004))
    positions = torch.tensor(register.positions, dtype=F64)[None]
    return Problem(
        dt=0.002,
        omega=s.amplitude[:, :, None].expand(-1, -1, atoms),
        phase=s.phase,
        detuning=s.detuning[:, :, None].expand(-1, -1, atoms),
        positions=positions,
        c6=5420158.53,
    )


def run(p):
    evolution = _engine.evolve(p, options)
    loss = (evolution.state.abs() ** 2 * torch.arange(evolution.state.shape[1])).sum()
    if grad:
        loss.backward()
    return evolution


run(problem(4, cq.Register.chain(4, 7.0)))
p = problem(atoms, register)
with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
    evolution = run(p)
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "trace.json")
    prof.export_chrome_trace(path)
    with open(path) as f:
        events = json.load(f)["traceEvents"]
records = sorted((e for e in events if e.get("name") == "[memory]"), key=lambda e: e["ts"])
live = top = 0
for record in records:
    live += record["args"]["Bytes"]
    top = max(top, live)
front = _engine.memory_estimate(
    atoms, batch, shared_positions=True, requires_grad=grad, options=options,
    device=torch.device("cpu"), n_cells=cells,
)
dense = _engine._need(p, "dense", "", torch.complex128, grad)  # routing's own check
print(json.dumps({
    "measured": top,
    "estimate": front - _memory.OVERHEAD,
    "dense": dense - _memory.OVERHEAD,
    "sub_cells": p.n_cells,
    "mode": evolution.info.gradient_mode,
    "method": evolution.info.method,
}))
"""


def probe(cfg: dict[str, Any]) -> dict[str, Any]:
    """PROBE's row for `cfg`, in a fresh single-threaded interpreter."""
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    done = subprocess.run(  # noqa: S603 (our own interpreter and code)
        [sys.executable, "-c", PROBE, json.dumps(cfg)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    print(cfg, result)
    return result


@pytest.mark.parametrize("atoms", [8, 10])
def test_the_memory_estimate_bounds_the_measured_peak_under_cf4(atoms: int) -> None:
    for gradient in ("adjoint", "checkpoint", "none"):
        cfg = {"atoms": atoms, "batch": 2, "cells": 100, "gradient": gradient}
        result = probe(cfg)
        assert result["sub_cells"] == 200
        assert result["method"] == "split"
        assert result["mode"] == (None if gradient == "none" else gradient)
        assert 0 < result["measured"] <= result["estimate"], (cfg, result)


# --- cf4 under method="auto" at N <= N_DENSE: routed to dense (0.2.0 B2; code audit m8) -------


def test_cf4_at_three_atoms_on_auto_runs_dense_on_the_sub_cells() -> None:
    """method="auto" at N = 3 runs dense on the 2·n_t sub-cells: the very state of
    method="dense" under cf4, the routing note and the cf4 note, and no estimate."""
    s = schedule(
        cq.pwl([0.0, 0.04, 0.1, 0.16, 0.2], [0.0, 12.0, 8.0, 12.0, 0.0]),
        cq.pwl([0.0, 0.08, 0.2], [-15.0, 5.0, 15.0]),
        atoms=3,
    )
    routed = Emulator(cells="cf4").run(s, spec=REF, keep_state=True)
    dense = Emulator(method="dense", cells="cf4").run(s, spec=REF, keep_state=True)
    assert routed.state is not None
    assert dense.state is not None
    assert torch.equal(routed.state, dense.state)
    (info,) = routed.report.engines
    assert (info.method, info.error_estimate) == ("dense", None)
    assert any(note.startswith("method auto: dense (N <= 4") for note in info.notes)
    assert _api.CF4_NOTE in routed.report.notes
    assert (routed.report.dt, routed.report.n_cells) == (DT, 50)


@pytest.mark.parametrize("gradient", ["auto", "none"])
def test_cf4_routed_to_dense_stays_within_dense_s_need(gradient: str) -> None:
    """The routed run's measured peak, against `_engine._need`'s dense figure for the sub-cell
    problem: the figure routing checks against max_memory (`_engine._routed`)."""
    result = probe({"atoms": 3, "batch": 2, "cells": 100, "gradient": gradient, "method": "auto"})
    assert (result["method"], result["sub_cells"], result["mode"]) == ("dense", 200, None)
    assert 0 < result["measured"] <= result["dense"], result
