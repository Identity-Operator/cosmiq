"""`noise="hardware"` (Stage 5a, contracts §A1-A4): the model's opt-in, scaling and accounting;
forward only and on split; the jumps stream's layout and seeds; the ramp filter against its
closed form; mid-sequence loss against a conditional reference; jump counts within their
binomial (Poisson) bounds; chunking. The physics gate against Lindblad is
`test_hardware_gate.py`."""

import dataclasses
import math
import re
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    NoiseModel,
    _api,
    _engine,
    _hardware,
    _noise,
    _sampling,
    _split,
    correlation,
    density,
    probabilities,
)
from cosmiq.emulator._contracts import EngineOptions, Problem
from cosmiq.emulator._hamiltonian import occupation_diagonal, phase_factor
from cosmiq.emulator._noise import child_seed, ramp_fit, uniforms
from cosmiq.results import LOST, RYDBERG

F64 = torch.float64
REF = get("cosmiq-ref-1")
FUTURE = get("cosmiq-ref-1-future")
IDEAL = get("cosmiq-ref-1-ideal")
C6 = REF.species.c6
DT = REF.timing.clock_period
OMEGA = 2 * math.pi


def constant(atoms: list[tuple[float, float]], duration: float, omega: float = OMEGA) -> Any:
    drive = cq.GlobalDrive(cq.constant(duration, omega), cq.constant(duration, 0.0))
    return cq.Schedule.from_drive(cq.Register(atoms), cq.Drive(drive, None))


def program(atoms: int = 3) -> cq.AnalogProgram:
    def pulse(params: Any) -> cq.GlobalDrive:
        return cq.GlobalDrive(
            amplitude=cq.pwl(
                [0.0, 0.052, 0.348, 0.4], [0.0, params["omega"], params["omega"], 0.0]
            ),
            detuning=cq.pwl([0.0, 0.4], [params["delta"], -params["delta"]]),
        )

    return cq.program(cq.Register.chain(atoms, 7.0), pulse, {"omega": 9.0, "delta": 4.0}).to_target(
        "cosmiq-ref-1"
    )


def strang(**options: Any) -> Emulator:
    emulator = Emulator(**options)
    emulator.options = dataclasses.replace(emulator.options, n_sub=1, order=2)
    return emulator


def jumps_note(result: Any) -> tuple[int, int]:
    note = next(n for n in result.report.notes if "quantum jumps" in n)
    found = re.search(r"(\d+) relaxation and (\d+) dephasing jumps", note)
    assert found is not None
    return int(found.group(1)), int(found.group(2))


# --- the model ------------------------------------------------------------------------------


def test_hardware_reads_coherence_and_ramp_and_device_leaves_them_opt_in() -> None:
    hardware = NoiseModel.from_spec(REF, hardware=True)
    assert hardware.hardware
    assert set(hardware.values) == set(_noise.READS) | set(_noise.HARDWARE_READS)
    assert hardware.unused == {}
    assert hardware.calibration_id == REF.calibration.id
    device = NoiseModel.from_spec(REF)
    assert not device.hardware
    for key in _noise.HARDWARE_READS:
        assert device.unused[key].startswith(_noise.OPT_IN)
    assert "T2 by quantum jumps" in device.unused["coherence.dephasing_rate"]
    assert "ramp filter" in device.unused["ramp.rabi_correction_100ns"]
    # include= still selects among the default groups; hardware reads its groups too.
    laser = NoiseModel.from_spec(REF, include={"laser"}, hardware=True)
    assert {k.split(".")[0] for k in laser.values} == {"laser", "coherence", "ramp"}
    assert set(NoiseModel.from_spec(REF, include={"coherence"}, hardware=True).values) == set(
        _noise.HARDWARE_READS
    )
    for asked in ("coherence", "ramp", "coherence.t1_rydberg", ["ramp.rabi_correction_52ns"]):
        with pytest.raises(FormatError, match="opt-in: noise='hardware' or hardware=True"):
            NoiseModel.from_spec(REF, include=asked)
    with pytest.raises(FormatError, match="hardware must be True or False"):
        NoiseModel.from_spec(REF, hardware=1)  # type: ignore[arg-type]
    assert NoiseModel.from_spec(IDEAL, hardware=True).is_empty


def test_a_model_by_hand_needs_hardware_for_t2_and_ramps() -> None:
    for key, value in (("coherence.dephasing_rate", 0.1), ("ramp.rabi_correction_52ns", 0.9)):
        with pytest.raises(FormatError, match=f"{re.escape(key)}: T2 and the ramp filter"):
            NoiseModel({key: value})
    model = NoiseModel({"coherence.t1_rydberg": 50.0}, hardware=True)
    assert model.hardware
    assert model.active("coherence.t1_rydberg")
    assert model.stochastic(has_local=False)
    assert not model._tabled(has_local=False)  # no T0 or T1 draw: no "noise" stream
    assert repr(model) == (
        "NoiseModel(coherence.t1_rydberg=50, calibration_id=None, hardware=True)"
    )
    with pytest.raises(FormatError, match="hardware must be True or False"):
        NoiseModel({}, hardware="yes")  # type: ignore[arg-type]
    without = NoiseModel.from_spec(REF, hardware=True).without("coherence", "ramp")
    assert without.hardware
    assert without.unused["coherence.t1_rydberg"] == "left out by without()"
    # Loss draws per trajectory only under hardware (it acts during the sequence there).
    loss = {"loss.sequence_probability": 0.1}
    assert not NoiseModel(loss).stochastic(has_local=False)
    assert NoiseModel(loss, hardware=True).stochastic(has_local=False)


def test_scaled_scales_rates_and_the_ramp_time_constant() -> None:
    model = NoiseModel.from_spec(REF, hardware=True)
    half = model.scaled(0.5)
    assert half.hardware
    assert half.values["coherence.t1_rydberg"] == 160.0  # the rate 1/T1 halved
    assert half.values["coherence.dephasing_rate"] == 0.025
    part, tau = model._ramp or (0.0, 0.0)
    assert part == 1.0
    assert tau == pytest.approx(0.0249, abs=2e-4)  # D44's τ ≈ 25 ns
    assert half._ramp == (1.0, tau * 0.5)
    for key, t in _noise.RAMP_TIMES.items():
        assert half.values[key] == pytest.approx(1 - math.exp(-t / (0.5 * tau)))
    assert ramp_fit({k: float(half.values[k]) for k in _noise.RAMP_TIMES}) == pytest.approx(
        (1.0, 0.5 * tau)
    )
    tiny = model.scaled(0.01)  # shortfalls far below rounding: the filter stays exact
    assert tiny._ramp == (1.0, tau * 0.01)
    assert tiny.active("ramp.rabi_correction_52ns")
    off = model.scaled(0)
    assert "coherence.t1_rydberg" not in off.values
    assert off.unused["coherence.t1_rydberg"].startswith("scaled(0)")
    assert not off.active("coherence.dephasing_rate")
    assert all(off.values[key] == 1.0 for key in _noise.RAMP_TIMES)
    assert off._ramp == (1.0, 0.0)
    assert not off.active("ramp.rabi_correction_200ns")
    assert not off.stochastic(has_local=True)
    assert off.values["laser.waist"] == 150.0
    assert off.scaled(3).unused["coherence.t1_rydberg"].startswith("scaled(0)")
    no_ramp = NoiseModel({"coherence.dephasing_rate": 0.2}, hardware=True).scaled(2)
    assert no_ramp.values == {"coherence.dephasing_rate": 0.4}
    assert no_ramp._ramp is None


def test_a_scaled_ramp_keeps_its_shortfall_fraction() -> None:
    """Physics audit F5: the filter of a scaled model is (A, f·τ), whatever its corrections
    round to; rebuilt from its values, it's the same while two corrections fall short of 1."""
    future = NoiseModel.from_spec(FUTURE, hardware=True)
    part, tau = future._ramp or (0.0, 0.0)
    for factor in (0.5, 0.25):
        values = future.scaled(factor).values
        rebuilt = NoiseModel(values, calibration_id="re", hardware=True)._ramp or (0.0, 0.0)
        assert rebuilt[0] == pytest.approx(part, rel=1e-6)
        assert rebuilt[1] == pytest.approx(tau * factor, rel=1e-3)  # long corrections' rounding
    small = future.scaled(0.05)
    assert small.values["ramp.rabi_correction_200ns"] == 1.0  # rounded: no τ left in it
    assert small._ramp == (part, tau * 0.05)
    assert small.without("spam")._ramp == (part, tau * 0.05)
    assert small.without("spam").scaled(2)._ramp == pytest.approx((part, tau * 0.1))
    refit = future.without("ramp.rabi_correction_200ns")._ramp or (0.0, 0.0)
    assert refit[0] == pytest.approx(part, abs=1e-3)  # a changed set of corrections is refitted


def test_the_ramp_fit() -> None:
    ref = {k: v.value for k, v in REF.calibration.values.items() if k.startswith("ramp.")}
    part, tau = ramp_fit(ref)
    assert part == 1.0
    assert 0.0246 < tau < 0.0250  # the τₖ agree within 2% (24.66 to 25.00 ns)
    future = {k: v.value for k, v in FUTURE.calibration.values.items() if k.startswith("ramp.")}
    part, tau = ramp_fit(future)  # "half the shortfall": no single τ at A = 1
    assert part == pytest.approx(0.5, abs=1e-3)
    assert tau == pytest.approx(0.0249, abs=2e-4)
    assert NoiseModel.from_spec(FUTURE, hardware=True)._ramp == (part, tau)
    assert ramp_fit({"ramp.rabi_correction_52ns": 1.0, "ramp.rabi_correction_100ns": 1.0}) == (
        1.0,
        0.0,
    )
    assert ramp_fit({"ramp.rabi_correction_100ns": 0.9}) == pytest.approx(
        (1.0, -0.1 / math.log(0.1))
    )
    # A correction of 1 at the longest ramp says only "no shortfall left".
    assert ramp_fit({**ref, "ramp.rabi_correction_200ns": 1.0})[0] == 1.0
    bad = [
        ({"ramp.rabi_correction_52ns": 0.9, "ramp.rabi_correction_100ns": 0.8}, "fall with"),
        ({"ramp.rabi_correction_52ns": 0.5, "ramp.rabi_correction_100ns": 0.5}, "one first-order"),
        (  # the A that fits the two shortest ramps misses the third
            {**ref, "ramp.rabi_correction_200ns": 0.99},
            "one first-order",
        ),
        (  # a fitted A above 1
            {"ramp.rabi_correction_52ns": 0.1, "ramp.rabi_correction_100ns": 0.99},
            "one first-order",
        ),
        (  # the future device's A, but its longest ramp off it
            {**future, "ramp.rabi_correction_200ns": 0.999},
            "one first-order",
        ),
    ]
    for corrections, message in bad:
        with pytest.raises(FormatError, match=message):
            ramp_fit(corrections)
    with pytest.raises(FormatError, match="don't describe one first-order filter"):
        NoiseModel(bad[1][0], hardware=True)


def test_the_report_lists_the_hardware_keys_and_notes() -> None:
    with torch.no_grad():
        schedule = program()()
    hardware = Emulator().run(
        schedule, observables=[density()], noise="hardware", trajectories=4, seed=1
    )
    report = hardware.report
    assert set(_noise.HARDWARE_READS) <= set(report.noise_used)
    assert not any(key.split(".")[0] in _noise.HARDWARE_GROUPS for key in report.noise_unused)
    notes = " ".join(report.all_notes)
    assert "noise='hardware': T2 by quantum jumps" in notes
    assert "ramp.*: Ω through a first-order low-pass of τ = 24.88 ns" in notes
    assert "during the sequence, at a uniform time" in notes
    assert "error control ran" in notes
    assert "a run of its own at n_sub" in notes
    assert "no effect on expectation values" not in notes
    assert report.method == "split"
    device = Emulator().run(schedule, observables=[density()], noise="device", seed=1)
    assert set(_noise.HARDWARE_READS) <= set(device.report.noise_unused)
    future = Emulator().run(
        schedule, observables=[density()], noise=NoiseModel.from_spec(FUTURE, hardware=True)
    )
    assert "on 0.5002 of it (the rest passes straight)" in " ".join(future.report.notes)
    flat = NoiseModel(
        {
            "ramp.rabi_correction_52ns": 1.0,
            "coherence.dephasing_rate": 0.0,
            "loss.sequence_probability": 0.0,
        },
        hardware=True,
    )
    plain = Emulator().run(schedule, observables=[density()], noise=flat)
    assert plain.report.noise_unused["ramp.rabi_correction_52ns"].startswith("1 in this noise")
    assert plain.report.noise_unused["coherence.dephasing_rate"] == "0 in this noise model"
    assert plain.report.trajectories == 1  # nothing drawn: no jumps stream either
    assert not any("quantum jumps" in n for n in plain.report.notes)


# --- forward only, on split ------------------------------------------------------------------


def test_hardware_is_forward_only() -> None:
    model = program()
    message = (
        r"noise='hardware' \(T2, ramps, mid-sequence loss\) takes gradients only under"
        r" method='density_matrix' \(exact, at most 10 atoms\) or gradient='trajectory'"
    )
    with pytest.raises(FormatError, match=message):
        Emulator().run(model(), observables=[density()], noise="hardware", seed=1)
    sigma = torch.tensor(0.01, dtype=F64, requires_grad=True)
    noisy = NoiseModel(
        {"laser.amplitude_sigma": sigma, "coherence.t1_rydberg": 10.0}, hardware=True
    )
    with torch.no_grad():
        schedule = model()
    with pytest.raises(FormatError, match=message):
        Emulator().run(schedule, observables=[density()], noise=noisy, seed=1)
    # Detached runs take no gradient, so they run: samples-only, gradient="none", no_grad.
    Emulator(samples_only=True).run(model(), shots=2, noise="hardware", seed=1)
    Emulator(gradient="none").run(model(), observables=[density()], noise="hardware", seed=1)
    with torch.no_grad():
        Emulator().run(model(), observables=[density()], noise="hardware", seed=1)
    data = schedule.to_data()
    for noise in ("hardware", NoiseModel.from_spec(REF, hardware=True)):
        with pytest.raises(FormatError, match=message):
            Emulator().vjp(data, [density()], {"density": np.ones((1, 3))}, noise=noise)
    # noise="device" keeps its gradients (D58).
    value = Emulator().run(model(), observables=[density()], noise="device", seed=1)
    assert value.expectations["density"].requires_grad


@pytest.mark.parametrize("method", ["krylov", "dense"])
def test_hardware_runs_on_split_only(method: Any) -> None:
    with torch.no_grad():
        schedule = program()()
    with pytest.raises(FormatError, match=f"noise='hardware' runs on method='split'.*{method}"):
        Emulator(method=method).run(schedule, shots=2, noise="hardware", seed=1)
    assert _api._engine_options(EngineOptions(), NoiseModel()).method == "auto"
    assert _api._engine_options(EngineOptions(), NoiseModel({}, hardware=True)).method == "split"


def test_the_engine_refuses_an_open_problem_off_split_or_with_gradients() -> None:
    omega = torch.full((2, 3, 1), 2.0, dtype=F64)
    base = {
        "dt": 0.01,
        "phase": torch.zeros(2, 3, dtype=F64),
        "detuning": torch.zeros(2, 3, 1, dtype=F64),
        "positions": torch.zeros(1, 1, 2, dtype=F64),
        "c6": C6,
        "damping": torch.ones(1, dtype=F64),
    }
    problem = Problem(omega=omega, **base)  # type: ignore[arg-type]
    assert problem.open
    for options, message in (
        (EngineOptions(method="krylov"), "non-Hermitian"),
        (EngineOptions(method="dense"), "non-Hermitian"),
        (EngineOptions(backend="triton"), "backend='triton' doesn't run damping"),
    ):
        with pytest.raises(FormatError, match=message):
            _engine.evolve(problem, options)
    leaf = omega.clone().requires_grad_(True)
    with pytest.raises(FormatError, match="take gradients only under gradient='trajectory'"):
        _engine.evolve(Problem(omega=leaf, **base), EngineOptions())  # type: ignore[arg-type]
    # auto: split, never krylov, and torch, never Triton.
    evolution = _engine.evolve(problem, EngineOptions())
    assert evolution.info.method == "split"
    assert any("run on torch" in note for note in evolution.info.notes)
    assert evolution.info.estimate_seconds >= 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"damping": torch.ones(2)}, "damping must be a float64 tensor"),
        ({"damping": [1.0]}, "damping must be a float64 tensor"),
        ({"damping": torch.ones(2, dtype=F64)}, r"damping must be \[1\]"),
        ({"damping": torch.ones(1, dtype=F64, requires_grad=True)}, "can't require grad"),
        ({"damping": torch.full((1,), -1.0, dtype=F64)}, "finite and >= 0"),
        ({"damping": torch.full((1,), math.inf, dtype=F64)}, "finite and >= 0"),
        ({"boundary": 3}, "boundary must be a callable"),
    ],
)
def test_the_contracts_extension_is_checked(change: dict[str, Any], message: str) -> None:
    base: dict[str, Any] = {
        "dt": 0.01,
        "omega": torch.zeros(1, 2, 1, dtype=F64),
        "phase": torch.zeros(1, 2, dtype=F64),
        "detuning": torch.zeros(1, 2, 1, dtype=F64),
        "positions": torch.zeros(1, 1, 2, dtype=F64),
        "c6": C6,
    }
    with pytest.raises(FormatError, match=message):
        Problem(**base, **change)
    assert not Problem(**base).open


# --- the engine's open problem ---------------------------------------------------------------


def test_damping_is_a_magnitude_on_the_phase() -> None:
    v = torch.tensor([[0.0, 1.0, 2.0, 5.0]], dtype=F64)
    d = occupation_diagonal(torch.tensor([0.3, 0.7], dtype=F64))
    assert d.tolist() == pytest.approx([0.0, 0.7, 0.3, 1.0])  # atom 0 the top bit
    plain = phase_factor(v, 0.2, torch.complex128)
    damped = phase_factor(v, 0.2, torch.complex128, d)
    torch.testing.assert_close(damped, plain * torch.exp(-0.1 * d))
    torch.testing.assert_close(damped.angle(), plain.angle())


def test_a_boundary_callback_sees_every_cell_and_the_damping_decays_the_norm() -> None:
    """One atom held in r (Ω = 0, from initial=|r⟩) under damping Γ: without renormalisation
    the norm would be exp(-Γt/2); the engine renormalises at every cell, so the callback sees
    norm 1 at every boundary, k = 0..n_t, and each cell's norm decay, Γ·dt."""
    seen: list[tuple[int, float, float | None]] = []

    def boundary(k: int, state: torch.Tensor, decay: torch.Tensor | None, rerun: Any) -> None:
        lost = None if decay is None else float(decay[0])
        seen.append((k, float(torch.linalg.vector_norm(state[0])), lost))

    cells = 5
    problem = Problem(
        dt=0.1,
        omega=torch.zeros(1, cells, 1, dtype=F64),
        phase=torch.zeros(1, cells, dtype=F64),
        detuning=torch.zeros(1, cells, 1, dtype=F64),
        positions=torch.zeros(1, 1, 2, dtype=F64),
        c6=C6,
        initial=torch.tensor([[0.0, 1.0]], dtype=torch.complex128),
        damping=torch.tensor([2.0], dtype=F64),
        boundary=boundary,
    )
    state = _engine.evolve(problem, EngineOptions(n_sub=1, order=2)).state
    assert [k for k, _, _ in seen] == list(range(cells + 1))
    assert all(n == pytest.approx(1.0, abs=1e-15) for _, n, _ in seen)
    assert seen[0][2] is None
    assert all(d == pytest.approx(2.0 * 0.1, rel=1e-12) for _, _, d in seen[1:])
    assert state[0, 1].abs().item() == pytest.approx(1.0)
    # Damping alone (no callback) and a callback alone (no damping) run too.
    lone = dataclasses.replace(problem, boundary=None)
    assert _engine.evolve(lone, EngineOptions(n_sub=1, order=2)).state.shape == (1, 2)
    calls: list[int] = []
    callback = dataclasses.replace(
        problem, damping=None, boundary=lambda k, s, d, r: calls.append(k if d is None else -1)
    )
    assert problem.initial is not None
    assert torch.equal(
        _engine.evolve(callback, EngineOptions(n_sub=1, order=2)).state, problem.initial
    )
    assert calls == list(range(cells + 1))
    single = _engine.evolve(callback, EngineOptions(precision="single", n_sub=1, order=2))
    assert single.state.dtype == torch.complex64


def test_the_per_cell_rescale_keeps_zero_rows() -> None:
    x = torch.tensor([[3.0, 4.0], [0.0, 0.0], [0.6, 0.8]], dtype=torch.complex64)
    decay = _split._rescale(x, torch.ones(3, dtype=F64))
    assert x[0].abs().tolist() == pytest.approx([0.6, 0.8])
    assert x[1].abs().tolist() == [0.0, 0.0]
    assert decay[0] == 0.0  # grew (no damping does that): clamped, the clock never goes back
    assert decay[1] == 0.0
    y = torch.tensor([[0.3, 0.4]], dtype=torch.complex128)
    assert float(_split._rescale(y, torch.ones(1, dtype=F64))[0]) == pytest.approx(-math.log(0.25))


# --- the jumps stream, seeds and chunking -----------------------------------------------------


def trajectories(rows: range, k: int, root: int, **options: Any) -> _hardware.Trajectories:
    settings: dict[str, Any] = {
        "atoms": 2,
        "cells": 10,
        "dt": 0.004,
        "rates": _hardware.Rates(1.0, 2.0),
        "lost": None,
        "device": torch.device("cpu"),
        **options,
    }
    return _hardware.Trajectories(rows, k, root, **settings)


def test_the_jumps_stream_has_its_pinned_layout() -> None:
    """Loss times, loss measurements, then (E, channel) per jump: the head is the stream's
    first 2N + 1 uniforms, and each jump takes the next two, channel first."""
    atoms, root = 2, 7
    jumps = trajectories(range(1, 4), 2, root)
    for row, r in enumerate(range(1, 4)):
        b, k = divmod(r, 2)
        head = uniforms(child_seed(root, b, k, "jumps"), 2 * atoms + 5)
        assert torch.equal(jumps.loss_cell[row], torch.floor(head[:atoms] * 10).long())
        assert torch.equal(jumps.measure[row], head[atoms : 2 * atoms])
        assert jumps.threshold[row] == -math.log(float(head[2 * atoms]))
    # Force a jump in row 0 (in r: the state |rr⟩), then check its draws.
    state = torch.zeros(3, 4, dtype=torch.complex128)
    state[:, 3] = 1.0
    jumps.boundary(0, state, None, None)
    assert jumps.clock.tolist() == [0.0, 0.0, 0.0]
    jumps.boundary(1, state, torch.tensor([1e9, 0.0, 0.0], dtype=F64), None)  # row 0's passes
    stream = uniforms(child_seed(root, 0, 1, "jumps"), 2 * atoms + 3)
    assert jumps.threshold[0] == -math.log(float(stream[2 * atoms + 2]))
    channel = float(stream[2 * atoms + 1])
    weights = np.array([1.0, 1.0, 2.0, 2.0])  # relaxation atom 0, 1, dephasing atom 0, 1
    choice = int(np.searchsorted(np.cumsum(weights), channel * 6.0, side="right"))
    assert jumps.relaxations + jumps.dephasings == 1
    assert jumps.clock[0] == 0.0
    if choice < 2:  # relaxation: that atom's r moved to g
        assert state[0].abs().tolist() == pytest.approx(
            [0.0, 1.0, 0.0, 0.0] if choice == 0 else [0.0, 0.0, 1.0, 0.0]
        )
    else:  # dephasing on |rr⟩ leaves it
        assert state[0, 3].abs().item() == pytest.approx(1.0)


def test_a_row_with_nothing_in_r_postpones_its_jump() -> None:
    jumps = trajectories(range(2), 1, 3)
    state = torch.zeros(2, 4, dtype=torch.complex128)
    state[:, 0] = 1.0
    jumps.boundary(0, state, None, None)
    before = jumps.threshold.clone()
    jumps.boundary(1, state, torch.full((2,), 1e9, dtype=F64), None)
    assert torch.equal(jumps.threshold, before)  # nothing drawn
    assert jumps.relaxations == jumps.dephasings == 0
    assert torch.equal(state[:, 0].real, torch.ones(2, dtype=F64))


def test_a_jump_at_a_cells_start_needs_the_engines_rerun() -> None:
    """A row kept at a cell's start whose clock crosses in the first half of the cell jumps
    there, which only the engine's `rerun` can carry on from: a call without one is refused."""
    jumps = trajectories(range(1), 1, 3)
    state = torch.zeros(1, 4, dtype=torch.complex128)
    state[0, 3] = 1.0
    jumps.threshold[:] = 0.0  # kept: within reach of the threshold
    jumps.boundary(0, state, None, None)
    assert jumps.kept.tolist() == [0]
    with pytest.raises(RuntimeError, match="needs the engine's rerun"):
        jumps.boundary(1, state, torch.full((1,), 0.01, dtype=F64), None)


def test_t2_off_moves_no_other_draw() -> None:
    """The noise and shots streams, the loss decisions and the loss times are the same with
    T2 on and off: switching it off only stops the jumps."""
    model = NoiseModel.from_spec(REF, hardware=True)
    off = model.without("coherence")
    positions = np.array([[0.0, 0.0], [7.0, 0.0], [14.0, 0.0]])
    on_draws = _noise.draw(
        model, positions=positions, weights=None, batch=2, trajectories=3, root=5
    )
    off_draws = _noise.draw(off, positions=positions, weights=None, batch=2, trajectories=3, root=5)
    assert on_draws.seeds == off_draws.seeds
    for field in ("present", "driven", "amplitude", "detuning"):
        assert torch.equal(getattr(on_draws, field), getattr(off_draws, field)), field
    present = on_draws.present
    assert present is not None
    lost = _hardware.lost_atoms(on_draws.seeds, [1] * 6, present, 0.4)
    with_t2 = trajectories(range(6), 3, 5, atoms=3, lost=lost)
    without = trajectories(range(6), 3, 5, atoms=3, lost=lost, rates=None)
    assert torch.equal(with_t2.loss_cell, without.loss_cell)
    assert torch.equal(with_t2.measure, without.measure)
    assert torch.equal(without.damping(torch.device("cpu")), torch.zeros(3, dtype=F64))


def test_hardware_runs_reproduce_across_chunkings(monkeypatch: pytest.MonkeyPatch) -> None:
    with torch.no_grad():
        schedule = program()()
    options: dict[str, Any] = {"shots": 6, "noise": "hardware", "seed": 4}
    whole = strang().run(schedule, observables=[density()], **options)

    def estimate(n_atoms: int, batch: int, **kwargs: Any) -> int:
        return batch * 2**30

    monkeypatch.setattr(_engine, "memory_estimate", estimate)
    chunked = strang(max_memory=2 * 2**30 + 2**20).run(schedule, observables=[density()], **options)
    assert chunked.report.chunks == 3
    assert whole.shots is not None
    assert chunked.shots is not None
    assert np.array_equal(whole.shots[0].labels, chunked.shots[0].labels)
    torch.testing.assert_close(chunked.expectations["density"], whole.expectations["density"])
    assert jumps_note(chunked) == jumps_note(whole)


def test_one_seed_one_run() -> None:
    with torch.no_grad():
        schedule = program()()
    first = Emulator(samples_only=True).run(schedule, shots=40, noise="hardware", seed=9)
    again = Emulator(samples_only=True).run(schedule, shots=40, noise="hardware", seed=9)
    other = Emulator(samples_only=True).run(schedule, shots=40, noise="hardware", seed=10)
    assert first.shots is not None
    assert again.shots is not None
    assert other.shots is not None
    assert np.array_equal(first.shots[0].labels, again.shots[0].labels)
    assert not np.array_equal(first.shots[0].labels, other.shots[0].labels)
    assert first.report.trajectories == 40  # one trajectory per shot


# --- the ramp filter -------------------------------------------------------------------------


def test_the_ramp_filter_against_its_closed_form() -> None:
    """A step Ω₀ from t = 0: y(t) = Ω₀(1 - e^{-t/τ}), so cell k's average is
    Ω₀(1 - A·τ/dt·(1 - e^{-dt/τ})·e^{-k·dt/τ}); then a step down at cell 6."""
    tau, dt, part = 0.025, 0.004, 0.7
    omega = torch.zeros(1, 12, dtype=F64)
    omega[0, :6] = 3.0
    out = _hardware.ramp_filter(omega, dt, part, tau)
    a = math.exp(-dt / tau)
    for k in range(6):
        assert float(out[0, k]) == pytest.approx(3.0 * (1 - part * tau / dt * (1 - a) * a**k))
    y6 = 3.0 * (1 - a**6)  # the low-pass at the step down
    for k in range(6, 12):
        expected = part * y6 * tau / dt * (1 - a) * a ** (k - 6)
        assert float(out[0, k]) == pytest.approx(expected)
    assert _hardware.ramp_filter(omega, dt, part, 0.0) is omega


def test_the_emulator_runs_the_filtered_amplitude() -> None:
    """A run with the ramp filter alone is the engine's run of the filtered cells."""
    model = NoiseModel.from_spec(REF, hardware=True).without(*_noise.GROUPS, "coherence")
    part, tau = model._ramp or (0.0, 0.0)
    duration = 0.2
    atoms = [(0.0, 0.0), (7.0, 0.0)]
    filtered = strang().run(
        constant(atoms, duration), spec=REF, observables=[probabilities()], noise=model
    )
    cells = round(duration / DT)
    omega = _hardware.ramp_filter(torch.full((1, cells), OMEGA, dtype=F64), DT, part, tau)
    problem = Problem(
        dt=DT,
        omega=omega[:, :, None].expand(1, cells, 2).clone(),
        phase=torch.zeros(1, cells, dtype=F64),
        detuning=torch.zeros(1, cells, 2, dtype=F64),
        positions=torch.tensor([atoms], dtype=F64),
        c6=C6,
    )
    state = _engine.evolve(problem, EngineOptions(n_sub=1, order=2)).state
    torch.testing.assert_close(filtered.expectations["probabilities"], state.abs() ** 2)
    unfiltered = strang().run(constant(atoms, duration), spec=REF, observables=[probabilities()])
    gap = filtered.expectations["probabilities"] - unfiltered.expectations["probabilities"]
    assert float(gap.abs().max()) > 1e-3  # the filter does something


# --- loss during the sequence -----------------------------------------------------------------


def _propagator(omega: list[float], positions: list[tuple[float, float]]) -> np.ndarray[Any, Any]:
    from reference._lindblad import hamiltonian

    h = hamiltonian(omega, [0.0] * len(omega), 0.0, positions, C6)
    values, vectors = np.linalg.eigh(h)
    unitary: np.ndarray[Any, Any] = (vectors * np.exp(-1j * values * DT)) @ vectors.conj().T
    return unitary


def test_mid_sequence_loss_against_a_conditional_reference() -> None:
    """Two interacting atoms, each lost with probability p at a uniform time. Atom 0's density,
        over the trajectories where it's kept, is (1 - p)·n₀ (nothing lost) plus p·the average over
        atom 1's loss cell c of the Born-weighted n₀ after measuring atom 1 at the end of cell c,
        putting it in g and masking its drive. Both kept: the closed system's ⟨n₀n₁⟩, in every
    trajectory."""
    p, duration = 0.5, 0.4
    atoms = [(0.0, 0.0), (8.0, 0.0)]
    cells = round(duration / DT)
    full, masked = _propagator([OMEGA, OMEGA], atoms), _propagator([OMEGA, 0.0], atoms)
    psi = np.zeros(4, dtype=np.complex128)
    psi[0] = 1.0
    states = [psi]
    for _ in range(cells):
        states.append(full @ states[-1])

    def n0(s: np.ndarray[Any, Any]) -> float:
        return float(np.abs(s[2]) ** 2 + np.abs(s[3]) ** 2)

    closed = states[-1]
    after: list[float] = []
    for c in range(cells):
        state = states[c + 1]
        weight_r = float(np.abs(state[1]) ** 2 + np.abs(state[3]) ** 2)
        down = np.array([state[1], 0, state[3], 0])  # |g⟩⟨r| on atom 1 (the low bit)
        stay = np.array([state[0], 0, state[2], 0])
        total = 0.0
        for branch, weight in ((down, weight_r), (stay, 1 - weight_r)):
            if weight > 0:
                branch = branch / np.linalg.norm(branch)
                for _ in range(cells - c - 1):
                    branch = masked @ branch
                total += weight * n0(branch)
        after.append(total)
    expected = (1 - p) * n0(closed) + p * float(np.mean(after))
    model = NoiseModel({"loss.sequence_probability": p}, hardware=True)
    result = strang().run(
        constant(atoms, duration),
        spec=REF,
        noise=model,
        observables=[density(), correlation()],
        trajectories=90_000,
        seed=21,
    )
    got = float(result.expectations["density"][0, 0])
    error = float(result.report.standard_error["density"][0, 0])
    assert 4 * error <= 0.005
    assert abs(got - expected) <= 0.005, (got, expected, error)
    both = float(np.abs(closed[3]) ** 2)
    # Strang at one substep a cell against the exact cell propagator: ~1e-5 apart.
    assert float(result.expectations["correlation"][0, 0, 1]) == pytest.approx(both, abs=1e-4)
    assert float(result.report.standard_error["correlation"][0, 0, 1]) < 1e-8
    assert "atom(s) lost over 90000 trajectories" in " ".join(result.report.notes)


def test_lost_atoms_read_as_lost_and_samples_only_reads_them_1() -> None:
    model = NoiseModel({"loss.sequence_probability": 1.0}, hardware=True)
    schedule = constant([(0.0, 0.0), (8.0, 0.0)], 0.2)
    shots = Emulator().run(schedule, spec=REF, shots=5, noise=model, seed=2)
    assert shots.shots is not None
    assert np.all(shots.shots[0].labels == LOST)
    assert np.all(shots.shots[0].pre == 1)
    assert np.all(shots.shots[0].post == 0)
    only = Emulator(samples_only=True).run(schedule, spec=REF, shots=5, noise=model, seed=2)
    assert only.shots is not None
    assert np.all(only.shots[0].labels == RYDBERG)  # D35: push-out reads a lost atom as 1
    gone = Emulator().run(schedule, spec=REF, observables=[density()], noise=model, seed=2)
    assert torch.isnan(gone.expectations["density"]).all()  # every atom lost: no density
    assert any("empty in all" in note for note in gone.report.notes)


def test_hardware_and_device_lose_the_same_atoms_for_one_seed() -> None:
    """With one shot per trajectory, the loss draw is the trajectory's first shot's, as
    `_sampling` reads it: the same atoms read as lost under both modes."""
    with torch.no_grad():
        schedule = program(4)()
    loss = {"loss.sequence_probability": 0.3, "laser.amplitude_sigma": 0.01}
    device = Emulator().run(schedule, shots=50, noise=NoiseModel(loss), seed=8)
    hardware = Emulator().run(schedule, shots=50, noise=NoiseModel(loss, hardware=True), seed=8)
    assert device.shots is not None
    assert hardware.shots is not None
    assert device.report.trajectories == hardware.report.trajectories == 50
    assert np.array_equal(device.shots[0].labels == LOST, hardware.shots[0].labels == LOST)
    assert (device.shots[0].labels == LOST).any()
    # Above one shot per trajectory, a trajectory's shots share its loss.
    shared = Emulator().run(
        schedule, shots=6, trajectories=2, noise=NoiseModel(loss, hardware=True), seed=8
    )
    assert shared.shots is not None
    labels = shared.shots[0].labels
    assert np.array_equal(labels[0] == LOST, labels[1] == LOST)  # trajectory 0's three shots
    assert np.array_equal(labels[0] == LOST, labels[2] == LOST)


def test_sampling_takes_a_trajectorys_lost_atoms() -> None:
    p = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=F64)
    readout = _sampling.Readout(loss=0.0, samples_only=False)
    lost = torch.tensor([True, False])
    labels, _, post = _sampling.sample(p, 3, 1, None, readout, lost)
    assert labels.tolist() == [[LOST, RYDBERG]] * 3
    assert post.tolist() == [[0, 0]] * 3


# --- jump counts ------------------------------------------------------------------------------


def _held_in_r(rates: _hardware.Rates, rows: int, cells: int, dt: float) -> _hardware.Trajectories:
    """`rows` single atoms starting in r, undriven, through `cells` cells of the engine."""
    jumps = _hardware.Trajectories(
        range(rows),
        rows,
        31,
        atoms=1,
        cells=cells,
        dt=dt,
        rates=rates,
        lost=None,
        device=torch.device("cpu"),
    )
    problem = Problem(
        dt=dt,
        omega=torch.zeros(rows, cells, 1, dtype=F64),
        phase=torch.zeros(rows, cells, dtype=F64),
        detuning=torch.zeros(rows, cells, 1, dtype=F64),
        positions=torch.zeros(1, 1, 2, dtype=F64),
        c6=C6,
        initial=torch.tensor([[0.0, 1.0]], dtype=torch.complex128).expand(rows, 2).clone(),
        damping=jumps.damping(torch.device("cpu")),
        boundary=jumps.boundary,
    )
    _engine.evolve(problem, EngineOptions(n_sub=1, order=2))
    return jumps


def _renewals(a: float, cells: int) -> float:
    """The expected jumps of one row whose clock gains exactly `a` every cell, over `cells`
    cells: from each jump (or the start), the next lands at lag round(E/a) boundaries, E ~
    Exp(1), the nearer boundary to its crossing; a lag of 0 (E < a/2) needs a cell after it,
    and at the last boundary only a crossing in the cell's second half lands."""
    lag = [1 - math.exp(-a / 2)]
    lag += [math.exp(-a * (j - 0.5)) - math.exp(-a * (j + 0.5)) for j in range(1, cells + 1)]
    end = [0.0] + [math.exp(-a * (j - 0.5)) - math.exp(-a * j) for j in range(1, cells + 1)]
    arrivals = [0.0] * (cells + 1)
    for c in range(cells + 1):
        hazard = lag if c < cells else end
        base = (1.0 if c == 0 else 0.0) + sum(arrivals[b] * hazard[c - b] for b in range(c))
        arrivals[c] = base / (1 - lag[0]) if c < cells else base
    return sum(arrivals) - 1


def test_dephasing_jump_counts_are_within_their_bounds() -> None:
    """An atom in r stays in r through dephasing jumps, so its clock (the norm's decay) gains
    exactly a = 2Γ₂·dt every cell against Exp(1) thresholds: the jumps are a renewal process
    on the boundaries (`_renewals`, its exact mean), Poisson(2Γ₂·T·K) to second order (the
    first-order rule of 0.2.0 to 0.3.0 lowered the rate by about a/2 relative)."""
    gamma, rows, cells, dt = 1.5, 4000, 100, 0.004
    jumps = _held_in_r(_hardware.Rates(0.0, 2 * gamma), rows, cells, dt)
    a = 2 * gamma * dt
    mean = rows * _renewals(a, cells)
    assert jumps.relaxations == 0
    assert abs(jumps.dephasings - mean) <= 4 * math.sqrt(mean), (jumps.dephasings, mean)
    poisson = 2 * gamma * cells * dt * rows
    assert abs(poisson - mean) < 1e-3 * poisson  # second order: a²/24 relative, and the ends
    assert abs(jumps.dephasings - poisson) <= 4 * math.sqrt(poisson) + abs(poisson - mean)


def test_relaxation_jumps_once_with_the_decay_probability() -> None:
    gamma, rows, cells, dt = 2.0, 4000, 100, 0.004
    jumps = _held_in_r(_hardware.Rates(gamma, 0.0), rows, cells, dt)
    p = 1 - math.exp(-gamma * dt * cells)  # in g after the jump: never again
    assert jumps.dephasings == 0
    assert abs(jumps.relaxations - rows * p) <= 4 * math.sqrt(rows * p * (1 - p))


def test_rates_and_mid_loss_need_hardware() -> None:
    assert _hardware.rates(NoiseModel()) is None
    assert _hardware.rates(NoiseModel({"loss.sequence_probability": 0.1}, hardware=True)) is None
    assert _hardware.rates(NoiseModel({"coherence.t1_rydberg": 4.0}, hardware=True)) == (
        _hardware.Rates(0.25, 0.0)
    )
    assert _hardware.Rates(0.25, 0.1).total == pytest.approx(0.35)
    assert _hardware.mid_loss(NoiseModel({"loss.sequence_probability": 0.1})) == 0.0
    assert _hardware.mid_loss(NoiseModel({"loss.sequence_probability": 0.1}, hardware=True)) == 0.1


def test_every_bundled_device_runs_hardware() -> None:
    for device in ("cosmiq-ref-1", "cosmiq-ref-1-ideal", "cosmiq-ref-1-future"):
        spec = get(device)
        result = Emulator(samples_only=True).run(
            constant([(0.0, 0.0), (7.0, 0.0)], 0.2), spec=spec, shots=3, noise="hardware", seed=1
        )
        assert result.shots is not None
        assert result.shots[0].labels.shape == (3, 2)
