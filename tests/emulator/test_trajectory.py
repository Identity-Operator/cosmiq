"""`gradient="trajectory"` (Stage 6a, contracts §A2, experimental): the surface and its
refusals; the record; the replay against the record pass; log p(record) against an independent
computation; gradcheck of the replay; the estimator; the gradient against the density method's
(a small exit A4.5 case; the full one is a separate benchmark script); and the replay's memory
estimate against the measured peak at N = 10 (Stage 6c-2, exit M)."""

import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import typing
from typing import Any

import numpy as np
import pytest
import torch
from torch.autograd.gradcheck import gradcheck

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    NoiseModel,
    _api,
    _contracts,
    _engine,
    _hardware,
    _memory,
    _split,
    _trajectory,
    density,
)
from cosmiq.emulator._contracts import (
    DEPHASING,
    EARLY,
    EARLY_DEPHASING,
    EARLY_RELAXATION,
    MEASURED_G,
    MEASURED_R,
    RELAXATION,
    EngineOptions,
    Problem,
    Record,
)
from cosmiq.formats import _jobs
from emulator.test_density import below
from reference._lindblad import hamiltonian

F64 = torch.float64
REF = get("cosmiq-ref-1")
C6 = REF.species.c6
DT = REF.timing.clock_period
CPU = torch.device("cpu")
T2 = {"coherence.t1_rydberg": 1.5, "coherence.dephasing_rate": 0.5}
RELAX = 1 / 0.2
BOTH = NoiseModel({**T2, "loss.sequence_probability": 0.3}, hardware=True)


def program(atoms: int = 2, duration: float = 0.2) -> cq.AnalogProgram:
    """Untargeted (run with spec=): a constant drive Ω, Δ."""

    def pulse(params: Any) -> cq.GlobalDrive:
        return cq.GlobalDrive(
            cq.constant(duration, params["omega"]), cq.constant(duration, params["delta"])
        )

    register = cq.Register([(8.0 * i, 0.0) for i in range(atoms)])
    return cq.program(register, pulse, {"omega": 2 * math.pi, "delta": 2.0})


def strang(**kw: Any) -> Emulator:
    emulator = Emulator(gradient="trajectory", **kw)
    emulator.options = dataclasses.replace(emulator.options, n_sub=1, order=2)
    return emulator


def recorded(
    rows: int = 64, atoms: int = 2, cells: int = 30, seed: int = 7, n_sub: int = 2
) -> tuple[Problem, _hardware.Trajectories]:
    """An open problem with its record: T2 at high rates, atom 1 lost in every row."""
    rates = _hardware.Rates(RELAX, 2 * 1.0)
    lost = torch.zeros(rows, atoms, dtype=torch.bool)
    lost[:, atoms - 1] = True
    jumps = _hardware.Trajectories(
        range(rows),
        rows,
        seed,
        atoms=atoms,
        cells=cells,
        dt=DT,
        rates=rates,
        lost=lost,
        device=CPU,
        recording=True,
    )
    omega = jumps.masked(torch.full((rows, cells, atoms), 2 * math.pi * 1.5, dtype=F64))
    problem = Problem(
        dt=DT,
        omega=omega.requires_grad_(True),
        phase=torch.zeros(rows, cells, dtype=F64),
        detuning=torch.full((rows, cells, atoms), 1.0, dtype=F64),
        positions=torch.tensor([[(9.0 * i, 0.0) for i in range(atoms)]], dtype=F64),
        c6=C6,
        damping=jumps.damping(CPU),
        boundary=jumps.boundary,
        record=jumps.record,
    )
    return problem, jumps


# --- the surface ------------------------------------------------------------------------------


def test_the_literal_is_in_the_emulators_three_lists_and_not_the_job_format() -> None:
    assert "trajectory" in typing.get_args(_contracts.Gradient)
    assert "trajectory" in _api._GRADIENTS
    assert "trajectory" in _engine._GRADIENTS
    field = _jobs.EmulatorModel.model_fields["gradient"]
    assert "trajectory" not in typing.get_args(field.annotation)
    with pytest.raises(ValueError, match="gradient"):
        _jobs.EmulatorModel(precision="double", gradient="trajectory")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"method": "krylov"}, "runs on method='split'"),
        ({"method": "dense"}, "runs on method='split'"),
        ({"backend": "triton"}, "runs on method='split'"),
        ({"method": "density_matrix"}, "gradient='trajectory' is refused"),
    ],
)
def test_the_emulator_refuses_other_methods_and_triton(kw: dict[str, Any], message: str) -> None:
    with pytest.raises(FormatError, match=message):
        Emulator(gradient="trajectory", **kw)


def test_it_needs_t2_or_loss_under_hardware_and_at_most_max_atoms() -> None:
    prog = program()
    message = "needs noise='hardware'"
    ramps = {k: v.value for k, v in REF.calibration.values.items() if k.startswith("ramp.")}
    for noise in (None, "device"):
        with pytest.raises(FormatError, match=message):
            strang().run(prog(), spec=REF, noise=noise, observables=[density()])
    with pytest.raises(FormatError, match=message):
        strang().run(prog(), spec=REF, noise=NoiseModel(ramps, hardware=True))
    over = _trajectory.MAX_ATOMS + 1
    with pytest.raises(FormatError, match=f"at most {_trajectory.MAX_ATOMS} atoms"):
        strang().run(program(over)(), spec=REF, noise=BOTH, observables=[density()])
    # Forward-only noise="hardware" is unchanged for the other gradients.
    with pytest.raises(FormatError, match="takes gradients only under method='density_matrix'"):
        Emulator().run(prog(), spec=REF, noise=BOTH, observables=[density()], seed=1)
    with pytest.raises(FormatError, match="takes gradients only under method='density_matrix'"):
        Emulator().vjp(prog().to_data(), [density()], {"density": np.ones((1, 2))}, noise=BOTH)


def test_one_chunk_only() -> None:
    need = _engine.memory_estimate(
        2,
        1,
        shared_positions=True,
        requires_grad=True,
        options=EngineOptions(gradient="trajectory"),
        device=CPU,
        n_cells=50,
    )
    emulator = strang(max_memory=need + (1 << 16))
    with pytest.raises(FormatError, match="in one chunk"):
        emulator.run(
            program()(), spec=REF, noise=BOTH, observables=[density()], trajectories=64, seed=1
        )


def test_the_engine_refuses_what_the_trajectory_gradient_doesnt_take() -> None:
    problem, _ = recorded(rows=4)
    options = EngineOptions(gradient="trajectory", n_sub=1, order=2)
    closed = Problem(
        dt=DT,
        omega=problem.omega,
        phase=problem.phase,
        detuning=problem.detuning,
        positions=problem.positions,
        c6=C6,
    )
    with pytest.raises(FormatError, match="this problem has neither"):
        _engine.evolve(closed, options)
    with pytest.raises(FormatError, match="needs the problem's Record"):
        _engine.evolve(dataclasses.replace(problem, record=None), options)
    with pytest.raises(FormatError, match="non-Hermitian"):
        _engine.evolve(
            problem, dataclasses.replace(options, method="dense", n_sub=None, order=None)
        )
    with pytest.raises(FormatError, match="backend='triton' doesn't run damping"):
        _engine.evolve(problem, dataclasses.replace(options, backend="triton"))
    with pytest.raises(FormatError, match="take gradients only under gradient='trajectory'"):
        _engine.evolve(problem, dataclasses.replace(options, gradient="auto"))
    big, _ = recorded(rows=1, atoms=_trajectory.MAX_ATOMS + 1, cells=1)
    with pytest.raises(FormatError, match=f"at most {_trajectory.MAX_ATOMS} atoms"):
        _engine.evolve(big, options)
    with pytest.raises(FormatError, match="record must be a Record"):
        dataclasses.replace(problem, record=object())  # type: ignore[arg-type]
    with pytest.raises(FormatError, match="one list per row"):
        dataclasses.replace(problem, record=Record(1.0, 1.0, [[]]))
    with pytest.raises(FormatError, match="one list per row"):
        dataclasses.replace(problem, boundary=None, damping=None)
    # Room for the record pass (a forward), not for its replay.
    forward = _engine._need(problem, "split", "torch-kron", torch.complex128, False)
    with pytest.raises(MemoryError, match="trajectory replay"):
        _engine.evolve(problem, dataclasses.replace(options, max_memory=forward + (1 << 20)))


def test_a_deferred_jump_is_refused() -> None:
    """5a's deferral rule (a due row with nothing in r keeps its clock): the record notes it,
    and the gradient is refused."""
    problem, jumps = recorded(rows=2, cells=4)
    original = jumps.boundary

    def boundary(k: int, state: torch.Tensor, decay: torch.Tensor | None, rerun: Any) -> None:
        if k == 2:  # all in g, with a clock past its threshold, due at the cell's end
            state.zero_()
            state[:, 0] = 1.0
            jumps.threshold[:] = 0.0
            jumps.kept = jumps.kept[:0]
        original(k, state, decay, rerun)

    problem = dataclasses.replace(problem, boundary=boundary)
    with pytest.raises(FormatError, match="deferral rule"):
        _engine.evolve(problem, EngineOptions(gradient="trajectory", n_sub=1, order=2))
    assert jumps.record is not None
    assert jumps.record.deferred


# --- the record and the replay ----------------------------------------------------------------


def test_the_record_and_the_replay() -> None:
    """The record holds the jumps (at a cell's end or start) and measurements (its counts);
    the replay reproduces the record pass's states; its score is a per-row float64."""
    problem, jumps = recorded()
    evolution = _engine.evolve(problem, EngineOptions(gradient="trajectory", n_sub=2, order=2))
    record = jumps.record
    assert record is not None
    kinds = [kind for events in record.events for _, _, kind in events]
    assert kinds.count(RELAXATION) + kinds.count(EARLY_RELAXATION) == jumps.relaxations > 0
    assert kinds.count(DEPHASING) + kinds.count(EARLY_DEPHASING) == jumps.dephasings > 0
    assert kinds.count(EARLY_RELAXATION) + kinds.count(EARLY_DEPHASING) > 0
    assert kinds.count(MEASURED_R) + kinds.count(MEASURED_G) == 64
    assert {MEASURED_R, MEASURED_G} <= set(kinds)
    for events in record.events:  # at a boundary, the jump first, then the measurements
        boundaries = [k for k, _, _ in events]
        assert boundaries == sorted(boundaries)
    fresh, _ = recorded()
    with torch.no_grad():
        plain = _engine.evolve(
            dataclasses.replace(fresh, omega=fresh.omega.detach(), record=None),
            EngineOptions(n_sub=2, order=2),
        )
    assert float((evolution.state.detach() - plain.state).abs().max()) < 1e-14
    assert evolution.score is not None
    assert evolution.score.dtype == F64
    assert evolution.score.shape == (64,)
    assert any(_trajectory.NOTE in n for n in evolution.info.notes)


def test_the_record_pass_and_the_replay_are_strang(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both run Strang, the order they're tested at (audit M2): with order 4 the only one the
    error control would weigh, the record pass still takes Strang and the replay reproduces it;
    order=4 is refused, and so is precision='single' (tested on CPU only, in complex128)."""
    monkeypatch.setattr(_engine, "ORDERS", (4,))
    problem, _ = recorded()
    evolution = _engine.evolve(problem, EngineOptions(gradient="trajectory"))
    assert evolution.info.order == 2
    assert any("records and replays Strang only" in n for n in evolution.info.notes)
    fresh, _ = recorded()
    with torch.no_grad():
        plain = _engine.evolve(
            dataclasses.replace(fresh, omega=fresh.omega.detach(), record=None),
            EngineOptions(n_sub=int(evolution.info.n_sub or 0), order=2),
        )
    # The replay is Strang's run to rounding: on x86 they were 2.2e-15 apart, on macOS on arm64
    # (whose torch cos and sin round some angles apart from the engine's, tests/emulator/_libm.py)
    # 1.2e-14; an order-4 run of the same problem lands 1.43 away, so 1e-13 still tells them apart.
    assert float((evolution.state.detach() - plain.state).abs().max()) < 1e-13
    with pytest.raises(FormatError, match="order=4 is refused"):
        _engine.evolve(problem, EngineOptions(gradient="trajectory", n_sub=1, order=4))
    with pytest.raises(FormatError, match="tested on CPU only"):
        _engine.evolve(problem, EngineOptions(gradient="trajectory", precision="single"))
    with pytest.raises(FormatError, match="tested on CPU only"):
        Emulator(gradient="trajectory", precision="single")


def _expm(a: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    values, vectors = np.linalg.eig(a)
    out: np.ndarray[Any, Any] = vectors @ np.diag(np.exp(values)) @ np.linalg.inv(vectors)
    return out


def test_the_score_is_the_records_log_probability() -> None:
    """log p(record) against a dense H_eff evolution cell by cell, the clock, the channel and
    the Born terms written out: within the replay's splitting error, which falls as 1/n_sub²."""
    problem, jumps = recorded(rows=8)
    evolution = _engine.evolve(problem, EngineOptions(gradient="trajectory", n_sub=2, order=2))
    record = jumps.record
    assert record is not None
    rates = _hardware.Rates(RELAX, 2 * 1.0)
    atoms = [(0.0, 0.0), (9.0, 0.0)]
    n0, n1 = np.kron(np.diag([0, 1]), np.eye(2)), np.kron(np.eye(2), np.diag([0, 1]))

    def log_p(row: int) -> float:
        psi = np.zeros(4, dtype=np.complex128)
        psi[0] = 1.0
        lam = out = 0.0
        events: dict[int, list[tuple[int, int]]] = {}
        for k, a, kind in record.events[row]:
            events.setdefault(k, []).append((a, kind))

        def jumped(psi: Any, a: int, kind: int) -> Any:
            view = psi.reshape(1 << a, 2, -1).copy()
            if kind in (RELAXATION, MEASURED_R):
                view[:, 0] = view[:, 1]
            if kind == DEPHASING:
                view[:, 0] = 0
            else:
                view[:, 1] = 0
            psi = view.reshape(-1)
            return psi / np.linalg.norm(psi)

        def choice(psi: Any, a: int, kind: int) -> float:
            p = np.abs(psi) ** 2
            n = [p[2] + p[3], p[1] + p[3]]
            rate = rates.relaxation if kind == RELAXATION else rates.dephasing
            return math.log(rate * n[a]) - math.log(rates.total * sum(n))

        for c in range(problem.n_cells):
            omega = problem.omega[row, c].detach().numpy()
            h = hamiltonian(omega, [1.0, 1.0], 0.0, atoms, C6) - 0.5j * rates.total * (n0 + n1)
            step = _expm(-1j * DT * h)

            def run(psi: Any, step: Any = step) -> tuple[Any, float]:
                psi = step @ psi
                squares = float(np.vdot(psi, psi).real)
                return psi / math.sqrt(squares), -math.log(squares)

            end, decay = run(psi)
            for a, kind in events.get(c, []):
                if kind in EARLY:  # placed at this cell's start: E - c in [0, λ/2)
                    out += -lam + math.log(-math.expm1(-decay / 2))
                    out += choice(psi, a, EARLY[kind])
                    psi, lam = jumped(psi, a, EARLY[kind]), 0.0
                    end, decay = run(psi)
            start, psi = psi, end
            before, lam = lam, lam + decay
            for a, kind in events.get(c + 1, []):
                if kind in EARLY:
                    continue
                if kind in (RELAXATION, DEPHASING):
                    p = np.abs(start) ** 2  # the second half, or all of it from nothing in r
                    width = decay / 2 if p[1:].sum() > 0 else decay
                    out += -(before + decay - width) + math.log(-math.expm1(-width))
                    out += choice(psi, a, kind)
                    lam = 0.0
                else:
                    p = np.abs(psi) ** 2
                    n = [p[2] + p[3], p[1] + p[3]]
                    out += math.log(n[a] if kind == MEASURED_R else 1 - n[a])
                psi = jumped(psi, a, kind)
        return out - lam

    assert any(kind in EARLY for events in record.events for _, _, kind in events)
    exact = np.array([log_p(r) for r in range(8)])
    errors = []
    for n_sub in (2, 8, 32):
        info = dataclasses.replace(evolution.info, n_sub=n_sub)
        _, score = _trajectory.replay(problem, info)
        errors.append(float(np.abs(score.detach().numpy() - exact).max()))
    assert errors[-1] < 1e-6, errors
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.1)
    assert errors[1] / errors[2] == pytest.approx(16, rel=0.1)


@pytest.mark.parametrize("backend", ["torch-kron", "torch-ref"])
def test_gradcheck_of_the_replay(backend: str) -> None:
    """The replay is a smooth function of Ω, φ and Δ for a fixed record: torch's gradcheck on
    its state's densities and its score, with jumps and measurements in it."""
    problem, _ = recorded(rows=6, cells=12)
    evolution = _engine.evolve(
        problem,
        EngineOptions(gradient="trajectory", backend=backend, n_sub=1, order=2),  # type: ignore[arg-type]
    )
    info = evolution.info
    assert info.backend == backend
    weights = torch.arange(4, dtype=F64)
    base = problem.omega.detach()  # 0 where a lost atom's drive is off: it stays 0

    def f(
        scale: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        p = dataclasses.replace(problem, omega=base * scale, phase=phase, detuning=detuning)
        state, score = _trajectory.replay(p, info)
        return (state.real**2 + state.imag**2) @ weights, score

    inputs = (
        torch.ones_like(base).requires_grad_(True),
        torch.full_like(problem.phase, 0.3).requires_grad_(True),
        problem.detuning.detach().clone().requires_grad_(True),
    )
    assert gradcheck(f, inputs, eps=1e-6, atol=1e-6)


def test_the_replays_checkpoint_against_plain_autograd(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_Cell` (each cell run without a graph, recomputed in the backward pass) against the
    same cells under plain autograd: the gradient in Ω's scale and in ψ₀'s angle a
    (ψ₀ = cos a|gg⟩ + sin a|rr⟩), and the second order in a (through ψ₀, as
    torch.utils.checkpoint allowed), within 1e-12."""
    problem, _ = recorded(rows=4, cells=10)
    options = EngineOptions(gradient="trajectory", backend="torch-kron", n_sub=1, order=2)
    info = _engine.evolve(problem, options).info
    base = problem.omega.detach()
    weights = torch.arange(4, dtype=F64)

    def gradient(create_graph: bool = False) -> torch.Tensor:
        scale = torch.tensor(1.0, dtype=F64, requires_grad=True)
        a = torch.tensor(0.4, dtype=F64, requires_grad=True)
        initial = torch.zeros(4, 4, dtype=torch.complex128)
        initial = initial + torch.stack([torch.cos(a), 0 * a, 0 * a, torch.sin(a)])
        p = dataclasses.replace(problem, omega=base * scale, initial=initial)
        state, score = _trajectory.replay(p, info)
        loss = ((state.real**2 + state.imag**2) @ weights).sum() + (score**2).sum()
        first = torch.stack(torch.autograd.grad(loss, (scale, a), create_graph=create_graph))
        if create_graph:
            (second,) = torch.autograd.grad(first[1], a)
            return torch.cat([first.detach(), second[None]])
        return first

    checkpointed = gradient()
    checkpointed_second = gradient(create_graph=True)
    monkeypatch.setattr(
        _trajectory._Cell, "apply", lambda x, u, lam, replayed, cell: replayed.cell(x, u, lam, cell)
    )
    plain = gradient()
    torch.testing.assert_close(checkpointed, plain, rtol=0, atol=1e-12)
    torch.testing.assert_close(checkpointed_second, gradient(create_graph=True), rtol=0, atol=1e-12)
    assert float(checkpointed_second.abs().min()) > 0


def test_the_estimator() -> None:
    """Its value is O; its gradient is ∇O + (O - b)·∇log p with b the leave-one-out mean."""
    theta = torch.tensor(0.7, dtype=F64, requires_grad=True)
    o = torch.stack([theta * 1.0, theta * 2.0, theta * 4.0, theta * 8.0]).reshape(4, 1)
    score = torch.stack([theta, 2 * theta, -theta, 0 * theta])
    out = _trajectory.surrogate(o, score, batch=2, k=2)
    assert torch.equal(out.detach(), o.detach())
    (grad,) = torch.autograd.grad(out.sum(), theta, retain_graph=True)
    values = o.detach()[:, 0]
    baseline = torch.tensor([values[1], values[0], values[3], values[2]])
    expected = 15.0 + float(((values - baseline) * torch.tensor([1.0, 2.0, -1.0, 0.0])).sum())
    assert float(grad) == pytest.approx(expected)
    single = _trajectory.surrogate(o, score, batch=4, k=1)  # one trajectory: no baseline
    (grad,) = torch.autograd.grad(single.sum(), theta)
    assert float(grad) == pytest.approx(
        15.0 + float((values * torch.tensor([1.0, 2.0, -1.0, 0.0])).sum())
    )


# --- through the front end --------------------------------------------------------------------


def test_the_front_end_run() -> None:
    """K is 4,096 by default; the report notes the experimental gradient, counts the jumps
    once, and records gradient_mode "trajectory" after backward; the forward is 5a's; vjp runs;
    the ramp filter keeps Ω's graph."""
    prog = program()
    ramps = {k: v.value for k, v in REF.calibration.values.items() if k.startswith("ramp.")}
    model = NoiseModel({**T2, **ramps, "loss.sequence_probability": 0.3}, hardware=True)
    result = strang().run(prog(), spec=REF, noise=model, observables=[density()], seed=3)
    assert result.report.trajectories == _trajectory.TRAJECTORIES
    assert any(n.startswith(_trajectory.NOTE) for n in result.report.notes)
    assert result.report.gradient_mode is None
    torch.autograd.backward(result.expectations["density"].sum())
    assert result.report.gradient_mode == "trajectory"
    grads = [p.grad for p in prog.parameters()]
    assert all(g is not None and bool(torch.isfinite(g)) and float(g) != 0 for g in grads)
    notes = " ".join(result.report.all_notes)
    jumps = re.search(r"(\d+) relaxation and (\d+) dephasing jumps", notes)
    lost = re.search(r"\((\d+) atom\(s\) lost", notes)
    assert jumps is not None
    assert lost is not None
    total = int(jumps.group(1)) + int(jumps.group(2)) + int(lost.group(1))
    assert f"applies its {total} recorded events" in notes  # counted once
    with torch.no_grad():
        plain = Emulator()
        plain.options = dataclasses.replace(plain.options, n_sub=1, order=2)
        forward = plain.run(
            prog(), spec=REF, noise=model, observables=[density()], trajectories=4096, seed=3
        )
    assert torch.allclose(
        result.expectations["density"].detach(), forward.expectations["density"], atol=1e-12, rtol=0
    )
    slots = strang().vjp(
        prog().to_data(),
        [density()],
        {"density": np.ones((1, 2))},
        noise=model,
        spec=REF,
        trajectories=256,
        seed=3,
    )
    assert bool(torch.isfinite(slots).all())
    # Without a gradient it's 5a's run, K = 4,096.
    with torch.no_grad():
        quiet = strang().run(prog(), spec=REF, noise=model, observables=[density()], seed=3)
    assert torch.equal(quiet.expectations["density"], forward.expectations["density"])


def test_the_estimator_is_unbiased_against_the_schemes_exact_gradient() -> None:
    """One atom, T2 at high rates: the scheme's exact expectation (`reference._scheme`, no
    sampling) differentiated by central differences is what the trajectory gradient
    estimates, with no bias budget: 16 groups of 1,024 trajectories, within 4·SE."""
    from reference import _scheme

    duration, omega, delta, relax, dephase = 0.4, 2 * math.pi, 2.0, 1 / 0.8, 1.0
    model = NoiseModel(
        {"coherence.t1_rydberg": 0.8, "coherence.dephasing_rate": dephase}, hardware=True
    )

    def one() -> cq.AnalogProgram:
        def pulse(params: Any) -> cq.GlobalDrive:
            return cq.GlobalDrive(
                cq.constant(duration, params["omega"]), cq.constant(duration, params["delta"])
            )

        return cq.program(cq.Register([(0.0, 0.0)]), pulse, {"omega": omega, "delta": delta})

    grads = []
    for group in range(16):
        prog = one()
        result = strang().run(
            prog(),
            spec=REF,
            noise=model,
            observables=[density()],
            trajectories=1024,
            seed=500 + group,
        )
        torch.autograd.backward(result.expectations["density"].sum())
        named = dict(prog.named_parameters())
        grads.append([float(named["params.omega"].grad), float(named["params.delta"].grad)])  # type: ignore[arg-type]
    g = np.array(grads)
    mean, se = g.mean(0), g.std(0, ddof=1) / 4
    h = 1e-5

    def scheme(o: float, d: float) -> float:
        return _scheme.expected_density(o, d, relax, dephase, duration, DT)

    exact = [
        (scheme(omega + h, delta) - scheme(omega - h, delta)) / (2 * h),
        (scheme(omega, delta + h) - scheme(omega, delta - h)) / (2 * h),
    ]
    assert np.all(np.abs(mean - exact) <= 4 * se), (mean, se, exact)
    assert np.all(se < 0.002)


def test_the_gradient_agrees_with_the_density_method() -> None:
    """A small exit A4.5 case: N = 2, T2 and loss, 16 groups of 256 trajectories (their own
    seeds) against the density method on the same seeds (the same loss configurations): per
    parameter |mean - g_rho| <= 4·SE + b, b = 2x the scheme's one-atom forward bias here
    (5.0e-4: exit 3's budget)."""
    differences = []
    for group in range(16):
        grads = []
        for emulator, k in ((strang(), 256), (Emulator(method="density_matrix"), 256)):
            prog = program()
            result = emulator.run(
                prog(),
                spec=REF,
                noise=BOTH,
                observables=[density()],
                trajectories=k,
                seed=40 + group,
            )
            torch.autograd.backward(torch.nanmean(result.expectations["density"]))
            scaled = []
            for p in prog.parameters():
                assert p.grad is not None
                scaled.append(p.grad * p.detach())
            grads.append(torch.stack(scaled))
        differences.append(grads[0] - grads[1])
    d = torch.stack(differences)
    mean, se = d.mean(0), d.std(0) / 4
    assert bool((mean.abs() <= 4 * se + 1e-3).all()), (mean, se)
    assert bool((se < 0.01).all())


def test_the_memory_term() -> None:
    a = _memory.trajectory(
        4,
        8,
        shared_positions=True,
        backend="torch-kron",
        dtype=torch.complex128,
        n_cells=10,
        steps=2,
        phase_arrays=2,
        rotation_weights=1,
    )
    b = _memory.trajectory(
        4,
        8,
        shared_positions=True,
        backend="torch-kron",
        dtype=torch.complex128,
        n_cells=20,
        steps=2,
        phase_arrays=2,
        rotation_weights=1,
    )
    assert b - a >= 10 * 8 * 16 * 16  # a state per cell
    ref = _memory.trajectory(
        4,
        8,
        shared_positions=False,
        backend="torch-ref",
        dtype=torch.complex64,
        n_cells=10,
        steps=2,
        phase_arrays=2,
        rotation_weights=1,
    )
    assert ref > 0
    front = _engine.memory_estimate(
        4,
        8,
        shared_positions=True,
        requires_grad=True,
        options=EngineOptions(gradient="trajectory"),
        device=CPU,
        n_cells=10,
    )
    assert front >= a
    # The terms (6c-2's follow-up), at 4 atoms, 8 rows, 10 cells, 2 layers a cell: a row is 16
    # amplitudes of 16 bytes; torch-kron's one group of 4 atoms has a 16 x 16 factor a row (16
    # rows' worth) and keeps the 16- and 64-entry products it's built from.
    row = 16 * 16
    state = 8 * row
    kw: dict[str, Any] = {
        "shared_positions": True,
        "dtype": torch.complex128,
        "n_cells": 10,
        "steps": 2,
        "phase_arrays": 2,
        "rotation_weights": 1,
    }
    fixed = (
        _memory.OVERHEAD
        + (16 + 8) * 8  # V
        + 2 * row  # the phases
        + _memory.PIECE_BYTES[1] * _split.U_PIECE
        + 10 * 8 * 4 * (_memory.U_BYTES[1] + _memory.INPUT_BYTES[1])
        + (10 + 1) * state  # kept
        + state  # psi(T)'s cotangent
        + state  # the norm's
    )
    quiet = fixed + 2 * 4 * state + 2 * state  # torch-ref: 4 layers a step; 2 temporaries
    assert _memory.trajectory(4, 8, backend="torch-ref", events=[], **kw) == quiet
    operands = 8 * (256 * 16 + (16 + 64) * 16)
    kron = fixed + 2 * 1 * state + operands
    assert _memory.trajectory(4, 8, backend="torch-kron", events=[], **kw) == kron + 2 * state
    # Events: 2 rows kept per event, 3 states and 2.5 rows per row of the largest group, and
    # per jump at the next cell's start its row's run of the cell again (2 layers, 2 states,
    # its operands), at the boundary where that's most; none known (the front end), one of
    # each in every row.
    events = [(3, 2, 0), (5, 1, 0)]
    worst = max(2 * 3 * row + 5 * 2 * row // 2, 2 * 5 * row + 5 * 1 * row // 2) + 3 * state
    assert _memory.trajectory(4, 8, backend="torch-kron", events=events, **kw) == kron + worst
    again = (2 + 2) * row + operands // 8
    early = [(3, 2, 0), (2, 1, 2)]
    worst = max(2 * 3 * row + 5 * 2 * row // 2, 2 * 2 * row + 5 * 1 * row // 2 + 2 * again)
    assert _memory.trajectory(4, 8, backend="torch-kron", events=early, **kw) == (
        kron + worst + 3 * state
    )
    every = 2 * 8 * row + 3 * state + 5 * 8 * row // 2 + 8 * again
    assert _memory.trajectory(4, 8, backend="torch-kron", **kw) == kron + every == a


def test_the_boundaries_count_each_boundarys_events_and_largest_group() -> None:
    """`_trajectory.boundaries`: per boundary with events, (events, the largest (atom, kind)
    group), as the replay's `_apply` moves them."""
    record = Record(
        1.0,
        1.0,
        [
            [(1, 0, RELAXATION), (2, 3, MEASURED_G), (2, 1, EARLY_RELAXATION)],
            [(1, 3, MEASURED_G), (2, 3, MEASURED_G)],
            [(2, 3, MEASURED_R)],
            [],
        ],
    )
    assert _trajectory.boundaries(record) == [(2, 1, 0), (4, 2, 1)]
    assert _trajectory.boundaries(Record(1.0, 1.0, [[], []])) == []


# --- exit M (6c-2): the replay's estimate at a bypassed size ---------------------------------

PROBE = r"""
import json, math, os, sys, tempfile
import torch
from torch.profiler import ProfilerActivity, profile
from cosmiq._errors import Accepted
from cosmiq.devices import get
from cosmiq.emulator import _engine, _hardware, _memory, _split, _trajectory
from cosmiq.emulator._contracts import EngineOptions, Problem

cfg = json.loads(sys.argv[1])
torch.set_num_threads(1)
F64, CPU = torch.float64, torch.device("cpu")
ref = get("cosmiq-ref-1")
atoms, rows, cells = cfg["atoms"], cfg["rows"], cfg["cells"]
lost = torch.zeros(rows, atoms, dtype=torch.bool)
lost[:, atoms - 1] = True
jumps = _hardware.Trajectories(
    range(rows), rows, 7, atoms=atoms, cells=cells, dt=ref.timing.clock_period,
    rates=_hardware.Rates(1 / 0.2, 2.0), lost=lost, device=CPU, recording=True,
)
omega = jumps.masked(torch.full((rows, cells, atoms), 2 * math.pi * 1.5, dtype=F64))
p = Problem(
    dt=ref.timing.clock_period,
    omega=omega.requires_grad_(True),
    phase=torch.zeros(rows, cells, dtype=F64),
    detuning=torch.full((rows, cells, atoms), 1.0, dtype=F64),
    positions=torch.tensor([[(9.0 * i, 0.0) for i in range(atoms)]], dtype=F64),
    c6=ref.species.c6,
    damping=jumps.damping(CPU),
    boundary=jumps.boundary,
    record=jumps.record,
)
options = EngineOptions(method="split", backend="torch-kron", gradient="trajectory")
class Opened(Accepted):
    # Exit M's probe only (6c-2): opens the codes it holds, held ones included, which
    # `Accepted.hit` itself never does (audit m1), to measure past the held sizes.
    def hit(self, code, **detail):
        if code not in self.codes:
            super().hit(code, **detail)
gate = Opened(frozenset(cfg["accepted"]))  # exit M (6c-2): the bypassed sizes
weights = torch.arange(1 << atoms, dtype=F64)
def run():
    e = _engine.evolve(p, options, gate)
    loss = ((e.state.real ** 2 + e.state.imag ** 2) * weights).sum() + e.score.sum()
    loss.backward()
    return e
with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
    e = run()
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "trace.json")
    prof.export_chrome_trace(path)
    with open(path) as f:
        events = json.load(f)["traceEvents"]
records = sorted((x for x in events if x.get("name") == "[memory]"), key=lambda x: x["ts"])
live = top = 0
for record in records:
    live += record["args"]["Bytes"]
    top = max(top, live)
info = e.info
dtype = torch.complex128 if info.dtype == "complex128" else torch.complex64
strang = _split.STRANG
forward = _engine._need(p, "split", str(info.backend), dtype, False)  # the record pass's
replay = _memory.trajectory(  # the replay's need, as _evolve_trajectory computes it
    atoms, rows, shared_positions=True, backend=str(info.backend), dtype=dtype, n_cells=cells,
    steps=int(info.n_sub or 1) * strang.stages, phase_arrays=len(strang.phase_weights),
    rotation_weights=len(strang.rotation_weights), events=_trajectory.boundaries(jumps.record),
)
front = _engine.memory_estimate(
    atoms, rows, shared_positions=True, requires_grad=True,
    options=EngineOptions(method="split", gradient="trajectory"), device=CPU, n_cells=cells,
)
print(json.dumps({
    "measured": top, "engine": max(forward, replay) - _memory.OVERHEAD,
    "front": front - _memory.OVERHEAD, "forward": forward - _memory.OVERHEAD,
    "replay": replay - _memory.OVERHEAD, "n_sub": info.n_sub, "dtype": info.dtype,
    "backend": info.backend, "events": sum(map(len, jumps.record.events)),
    "boundaries": _trajectory.boundaries(jumps.record),
}))
"""


def test_the_replay_estimate_bounds_the_measured_peak_at_10_atoms() -> None:
    """Exit M (6c-2): N = 10, K = 4,096 rows, batch 1, 2 cells, split on torch-kron in
    complex128, T2 and a loss, with TRAJ_SIZE accepted. At N = 10 a state is 64 MiB, so the
    estimate's array terms dominate its 64 MiB OVERHEAD (left out of both sides, as in
    test_density's probe). The torch allocator's peak (OMP 1, the profiler's memory events, not
    RSS) is at most the engine's estimate (the larger of the record pass's forward and the
    replay's need from the record's events, at the run's n_sub), which is at most the front
    end's when n_sub <= 8. It failed in 6c-2 (1425015102 > 1174974464: the cotangent, the kron
    factors, the norm's state and the events' copies weren't counted); the follow-up counts
    them."""
    cfg = {"atoms": 10, "rows": 4096, "cells": 2, "accepted": ["TRAJ_SIZE"]}
    out = subprocess.run(  # noqa: S603 (our own interpreter and code)
        [sys.executable, "-c", PROBE, json.dumps(cfg)],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        check=True,
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    path = os.environ.get("COSMIQ_EXIT_M_OUT")
    if path:  # the 6c-2 box run's evidence, unrounded
        with open(path, "a", encoding="utf-8") as record:
            record.write(json.dumps({"probe": "trajectory", "cfg": cfg, **result}) + "\n")
    assert (result["dtype"], result["backend"]) == ("complex128", "torch-kron")
    if result["n_sub"] <= _memory.DENSITY_SUBSTEPS:
        assert result["engine"] <= result["front"], result
    below(result, cfg)  # the known failure, alone (6c-2 audit m3)
