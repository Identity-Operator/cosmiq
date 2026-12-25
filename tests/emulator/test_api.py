"""The emulator's API (WP6; plan §4.1, §4.2, §4.6, §4.9, §5): inputs, results, gradients
through the program, vjp against the document's Jacobian, chunking, samples-only mode."""

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch.autograd.gradcheck import gradgradcheck

import cosmiq as cq
from cosmiq import CapabilityError, FormatError, formats
from cosmiq._errors import STRICT
from cosmiq._wire import ScheduleData
from cosmiq.devices import get
from cosmiq.emulator import (
    EmulationResult,
    Emulator,
    NoiseModel,
    _api,
    _engine,
    _memory,
    _noise,
    _observables,
    _split,
    correlation,
    density,
    diagonal,
    probabilities,
    projector,
)
from cosmiq.emulator._contracts import EngineOptions
from cosmiq.results import RYDBERG
from emulator.test_observables import Readout010
from reference._expm import evolve as reference_evolve
from reference._schedules import spec_with

F64 = torch.float64
REF = get("cosmiq-ref-1")
C6 = REF.species.c6
DENSE = Emulator(method="dense")
T = [0.0, 0.052, 0.148, 0.2]


def pulse(params: Any, x: torch.Tensor | None = None) -> cq.GlobalDrive:
    omega = params["omega"] if x is None else params["omega"] * x
    return cq.GlobalDrive(
        amplitude=cq.pwl(T, [0.0, omega, omega, 0.0]),
        detuning=cq.pwl([0.0, 0.2], [params["delta"], -params["delta"]]),
        phase=cq.pwc([0.0, 0.1, 0.2], [0.0, params["phi"]]),
    )


def program(atoms: int = 2, spacing: float = 7.0) -> cq.AnalogProgram:
    return cq.program(
        cq.Register.chain(atoms, spacing), pulse, {"omega": 9.0, "delta": 4.0, "phi": 0.7}
    ).to_target("cosmiq-ref-1")


def batch_program() -> cq.AnalogProgram:
    return cq.program(
        cq.Register.chain(2, 7.0), pulse, {"omega": 9.0, "delta": 4.0, "phi": 0.7}
    ).to_target("cosmiq-ref-1")


X = torch.tensor([1.0, 0.6], dtype=F64)


def flat(atoms: int = 1, omega: float = 5.0, duration: float = 0.2) -> cq.Schedule:
    drive = cq.GlobalDrive(cq.constant(duration, omega), cq.constant(duration, 0.0))
    return cq.Schedule.from_drive(cq.Register.chain(atoms, 7.0), cq.Drive(drive))


# --- inputs -----------------------------------------------------------------------------------


def test_a_targeted_program_runs_on_its_device_and_matches_the_reference() -> None:
    schedule = program()()
    result = DENSE.run(schedule, observables=[density(), correlation()], keep_state=True)
    report = result.report
    assert (report.device, report.dt, report.n_cells, report.batch_size) == (
        "cosmiq-ref-1@2.0.0",
        0.004,
        50,
        1,
    )
    assert report.trajectories == 1
    assert report.shots is None
    assert report.calibration_id is None
    assert report.seed is None
    assert report.noise_used == ()
    assert report.standard_error == {}
    assert report.method == "dense"
    assert report.torch_device == "cpu"
    # The reference steps on the same 4 ns cells (each breakpoint interval cut at dt).
    expected = reference_evolve(schedule.to_data(), c6=C6, dt=0.004)
    assert result.state is not None
    torch.testing.assert_close(result.state[0], torch.tensor(expected), atol=1e-8, rtol=0)
    assert result.expectations["density"].shape == (1, 2)
    assert result.expectations["correlation"].shape == (1, 2, 2)
    assert repr(result) == "EmulationResult(expectations: density, correlation, state=(1, 4))"


def test_any_schedule_runs_with_a_spec_and_a_dt() -> None:
    untargeted = flat()
    with pytest.raises(FormatError, match=r"no device, so no C6, clock or noise.*fix: target"):
        DENSE.run(untargeted)
    coarse = DENSE.run(untargeted, spec=REF, observables=[density()])
    fine = DENSE.run(untargeted, spec=REF, dt=0.001, observables=[density()])
    assert (coarse.report.n_cells, fine.report.n_cells) == (50, 200)
    exact = math.sin(5.0 * 0.2 / 2) ** 2  # constant Ω: the cells are exact at any dt
    for result in (coarse, fine):
        assert float(result.expectations["density"]) == pytest.approx(exact, abs=1e-10)
    with pytest.raises(
        FormatError, match=r"breakpoint 1 \(t = 0\.052 µs\) is off the dt = 0\.1 µs"
    ):
        DENSE.run(program()(), dt=0.1)
    with pytest.raises(FormatError, match="dt must be positive"):
        DENSE.run(untargeted, spec=REF, dt=-1.0)


def test_a_loaded_document_runs_without_gradients() -> None:
    schedule = program()()
    data = formats.loads(formats.dumps(schedule))
    assert isinstance(data, ScheduleData)
    loaded = DENSE.run(data, observables=[density()]).expectations["density"]
    direct = DENSE.run(schedule, observables=[density()]).expectations["density"]
    torch.testing.assert_close(loaded, direct.detach(), rtol=0, atol=0)
    assert not loaded.requires_grad
    assert direct.requires_grad


def test_the_device_comes_from_the_target_or_spec() -> None:
    custom = spec_with({}, device_id="lab-device")
    targeted = cq.program(
        cq.Register.chain(1, 7.0), pulse, {"omega": 9.0, "delta": 4.0, "phi": 0.7}
    ).to_target(custom)
    schedule = targeted()
    with pytest.raises(FormatError, match="'lab-device', which isn't a bundled device; fix"):
        DENSE.run(schedule)
    assert DENSE.run(schedule, spec=custom).report.device == "lab-device@2.0.0"
    with pytest.raises(FormatError, match="targets 'lab-device', but spec= is 'cosmiq-ref-1'"):
        DENSE.run(schedule, spec=REF)
    with pytest.raises(TypeError, match="spec must be a DeviceSpec, not str"):
        DENSE.run(schedule, spec="lab-device")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"needs a Schedule .* or a ScheduleData, not dict"):
        DENSE.run({})  # type: ignore[arg-type]


def test_a_negative_amplitude_is_refused() -> None:
    with pytest.raises(FormatError, match=r"Ω is -1.0 rad/µs in cell 0 \(batch row 0\).*fix"):
        DENSE.run(flat(omega=-1.0), spec=REF)


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"precision": "half"}, FormatError, "precision must be one of auto, single, double"),
        ({"method": "rk4"}, FormatError, "method must be one of"),
        ({"backend": "cuda"}, FormatError, "backend must be one of"),
        ({"gradient": "spsa"}, FormatError, "gradient must be one of"),
        ({"tol": 0.0}, FormatError, "tol must be positive"),
        ({"tol": "1e-6"}, FormatError, "tol must be a number"),
        ({"samples_only": 1}, FormatError, "samples_only must be True or False"),
        ({"observable": "density"}, TypeError, "observable must be an Observable"),
        ({"max_memory": 0}, FormatError, "max_memory is a number of bytes"),
        ({"max_memory": True}, FormatError, "max_memory is a number of bytes"),
        ({"device": "mps"}, FormatError, "doesn't run on 'mps'.*fix: device='cpu'"),
        ({"device": "nowhere"}, FormatError, "'nowhere' isn't a torch device"),
        ({"device": 3}, TypeError, "device is a torch device or its name"),
        ({"samples_only": True, "observable": density()}, FormatError, "drop observable="),
    ],
)
def test_the_constructor_checks_its_arguments(arguments: Any, error: Any, message: str) -> None:
    with pytest.raises(error, match=message):
        Emulator(**arguments)


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"observables": "density"}, TypeError, "a list of Observables, not str"),
        ({"observables": [density, density()]}, TypeError, "holds Observables"),
        ({"observables": [density(), density()]}, FormatError, "two observables are named"),
        ({"shots": 0}, FormatError, "shots must be a whole number >= 1"),
        ({"shots": 2.0}, FormatError, "shots must be a whole number >= 1"),
        ({"trajectories": True}, FormatError, "trajectories must be a whole number"),
        ({"seed": -1}, FormatError, "seed must be a whole number >= 0"),
        ({"seed": 1.5}, FormatError, "seed must be a whole number >= 0"),
        ({"keep_state": 1}, FormatError, "keep_state must be True or False"),
        (
            {"noise": "lab"},
            FormatError,
            "noise is None, 'device', 'hardware' or a NoiseModel, not 'lab'",
        ),
        ({"noise": "device", "keep_state": True}, FormatError, "keep_state is for noiseless"),
        (
            {"noise": NoiseModel({"spam.false_positive": 0.1}), "keep_state": True},
            FormatError,
            r"readout errors and loss\); fix: drop noise=",
        ),
        (
            {"noise": np.array([1, 2])},
            FormatError,
            r"noise is None, 'device', 'hardware' or a NoiseModel",
        ),
    ],
)
def test_run_checks_its_arguments(arguments: Any, error: Any, message: str) -> None:
    with pytest.raises(error, match=message):
        DENSE.run(flat(), spec=REF, **arguments)


def test_one_observable_needs_no_list() -> None:
    result = DENSE.run(flat(), spec=REF, observables=density())  # type: ignore[arg-type]
    assert list(result.expectations) == ["density"]


def test_every_observable_at_once() -> None:
    observables = [
        density(),
        correlation(),
        probabilities(),
        projector(["00", "11"]),
        diagonal([0.0, 1.0, 1.0, 2.0], name="count"),
    ]
    result = DENSE.run(program()(), observables=observables)
    e = {name: value.detach() for name, value in result.expectations.items()}
    assert set(e) == {"density", "correlation", "probabilities", "projector", "count"}
    p = e["probabilities"][0]
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(e["projector"][0]) == pytest.approx(float(p[0] + p[3]))
    assert float(e["count"][0]) == pytest.approx(float(e["density"].sum()))
    assert float(e["correlation"][0, 0, 1]) == pytest.approx(float(p[3]))
    assert result.probabilities() is result.expectations["probabilities"]


# --- state and probabilities ------------------------------------------------------------------


def test_keep_state_and_lazy_probabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    schedule = batch_program()(X)
    result = DENSE.run(schedule, keep_state=True)
    assert result.state is not None
    assert result.state.shape == (2, 4)
    assert result.state.dtype == torch.complex128
    norms = (result.state.abs() ** 2).sum(1)
    torch.testing.assert_close(norms, torch.ones(2, dtype=F64))
    p = result.probabilities()
    assert p.dtype == F64
    asked = DENSE.run(schedule, observables=[probabilities()]).probabilities()
    torch.testing.assert_close(p, asked)
    with pytest.raises(FormatError, match="kept no state and didn't ask for probabilities"):
        DENSE.run(schedule).probabilities()
    monkeypatch.setattr(_observables, "LARGE_BYTES", 32)
    with pytest.raises(MemoryError, match="allow_large=True"):
        result.probabilities()
    assert result.probabilities(allow_large=True).shape == (2, 4)
    with pytest.raises(MemoryError, match="allow_large=True"):
        DENSE.run(schedule, observables=[probabilities()])
    assert DENSE.run(schedule, observables=[probabilities(allow_large=True)])


def test_a_batch_is_one_row_per_input() -> None:
    result = DENSE.run(batch_program()(X), observables=[density()])
    single = DENSE.run(batch_program()(X[1:]), observables=[density()])
    assert result.report.batch_size == 2
    torch.testing.assert_close(result.expectations["density"][1:], single.expectations["density"])


# --- gradients --------------------------------------------------------------------------------


def test_gradients_reach_the_programs_parameters() -> None:
    # Untargeted, so a finite difference isn't rounded away by the device's grids.
    prog = cq.program(cq.Register.chain(2, 7.0), pulse, {"omega": 9.0, "delta": 4.0, "phi": 0.7})
    weights = torch.tensor([[1.0, -2.0]], dtype=F64)

    def loss() -> torch.Tensor:
        value = DENSE.run(prog(), spec=REF, observables=[density()]).expectations["density"]
        return (value * weights).sum()

    torch.autograd.backward(loss())
    # h = 1e-5: central differences' truncation is O(h²), far under the tolerance, while
    # h = 1e-6 amplifies the forward's rounding (a few ulps, through eigh on the engine's path)
    # into about 1e-9, the tolerance itself.
    h = 1e-5
    for parameter in prog.parameters():
        assert parameter.grad is not None
        with torch.no_grad():
            parameter.add_(h)
            up = float(loss())
            parameter.sub_(2 * h)
            down = float(loss())
            parameter.add_(h)
        assert float(parameter.grad) == pytest.approx((up - down) / (2 * h), rel=1e-6, abs=1e-9)


def test_forward_returns_the_observable_for_sequential() -> None:
    prog = batch_program()
    model = torch.nn.Sequential(prog, Emulator(method="dense", observable=density()))
    value = model(X)
    assert value.shape == (2, 2)
    value.sum().backward()
    assert prog.get_parameter("params.omega").grad is not None
    with pytest.raises(FormatError, match="no observable for forward"):
        DENSE(prog())
    assert "observable='density'" in repr(model[1])


def test_gradient_none_detaches_the_run() -> None:
    emulator = Emulator(method="dense", gradient="none")
    value = emulator.run(program()(), observables=[density()]).expectations["density"]
    assert not value.requires_grad
    with pytest.raises(FormatError, match="gradient='none', so no vjp"):
        emulator.vjp(program()().to_data(), [density()], {"density": np.zeros((1, 2))})


def test_extra_repr() -> None:
    assert repr(DENSE) == (
        "Emulator(device=None, precision='auto', method='dense', backend='auto', gradient='auto')"
    )
    full = Emulator(device="cpu", tol=1e-8, samples_only=True, max_memory=10**9)
    assert "device='cpu'" in repr(full)
    assert "tol=1e-08, samples_only=True, max_memory=1000000000" in repr(full)
    # 0.2.0: cells= and threads= when not their defaults.
    assert "cells" not in repr(DENSE)
    assert "threads" not in repr(DENSE)
    assert repr(Emulator(cells="cf4", threads=2)).endswith(
        "gradient='auto', cells='cf4', threads=2)"
    )
    assert "threads='torch'" in repr(Emulator(threads="torch"))


# --- vjp: server-side gradients (plan §4.9) ----------------------------------------------------


def test_vjp_times_the_jacobian_is_autograd_through_the_program() -> None:
    prog = batch_program()
    schedule = prog(X)
    parameters = dict(prog.named_parameters())
    text = formats.dumps(schedule, jacobian_wrt=parameters)
    data = formats.loads(text)
    assert isinstance(data, ScheduleData)
    cotangent = torch.tensor([[1.0, -0.5], [0.3, 2.0]], dtype=F64)
    slots = DENSE.vjp(data, [density()], {"density": cotangent})
    assert slots.shape == (2, len(json.loads(text)["skeleton"]["slots"]))
    assert slots.dtype == F64
    assert slots.device.type == "cpu"
    jacobian = json.loads(text)["jacobian"]
    client = torch.zeros(len(jacobian["parameters"]), dtype=F64)
    for b, matrix in enumerate(jacobian["per_row"]):
        dense_j = torch.zeros(slots.shape[1], len(jacobian["parameters"]), dtype=F64)
        dense_j[matrix["rows"], matrix["columns"]] = torch.tensor(matrix["values"], dtype=F64)
        client += slots[b] @ dense_j
    value = DENSE.run(schedule, observables=[density()]).expectations["density"]
    grads = torch.autograd.grad((value * cotangent).sum(), list(parameters.values()))
    by_name = dict(zip(parameters, grads, strict=True))
    for i, name in enumerate(jacobian["parameters"]):
        assert float(client[i]) == pytest.approx(float(by_name[name]), rel=1e-9, abs=1e-12)


def test_vjp_differentiates_under_no_grad_too() -> None:
    # A box answers a vjp job from inside the caller's backward pass (cq.remote.local()),
    # where grad is off: the slots must still reach the outputs.
    data = program()().to_data()
    cotangent = {"density": [[1.0, -0.5]]}
    expected = DENSE.vjp(data, [density()], cotangent)
    assert bool(expected.abs().sum() > 0)
    with torch.no_grad():
        torch.testing.assert_close(DENSE.vjp(data, [density()], cotangent), expected)


def test_vjp_takes_several_observables_and_noise() -> None:
    data = program()().to_data()
    noise = NoiseModel({"spam.false_positive": 0.02, "spam.false_negative": 0.05})
    both = DENSE.vjp(
        data,
        [density(), projector("11")],
        {"density": np.ones((1, 2)), "projector": torch.ones(1)},
        noise=noise,
    )
    alone = DENSE.vjp(data, [density()], {"density": [[1.0, 1.0]]}, noise=noise)
    other = DENSE.vjp(data, [projector("11")], {"projector": [1.0]}, noise=noise)
    torch.testing.assert_close(both, alone + other)


def test_vjp_of_a_schedule_without_slots_is_empty() -> None:
    data = flat().to_data()
    assert DENSE.vjp(data, [density()], {"density": [[1.0]]}, spec=REF).shape == (1, 0)


@pytest.mark.parametrize(
    ("observables", "cotangents", "error", "message"),
    [
        ([], {}, FormatError, "at least one observable"),
        ([density()], [1.0], TypeError, "cotangents is a mapping"),
        ([density()], {"x": [[1.0, 1.0]]}, FormatError, r"one entry per observable, \['density'\]"),
        ([density()], {"density": [[1.0]]}, FormatError, r"has shape \(1, 1\), but the value"),
        ([density()], {"density": [["a", "b"]]}, FormatError, "must be an array of numbers"),
        ([density()], {"density": [[1.0], [1.0, 2.0]]}, FormatError, "an array of numbers"),
        ([density()], {"density": [[1j, 0]]}, FormatError, "must be real"),
        ([density()], {"density": torch.ones(1, 2) * 1j}, FormatError, "must be real"),
        ([density()], {"density": [[math.inf, 0.0]]}, FormatError, "must be finite"),
    ],
)
def test_vjp_checks_its_arguments(
    observables: Any, cotangents: Any, error: Any, message: str
) -> None:
    with pytest.raises(error, match=message):
        DENSE.vjp(program()().to_data(), observables, cotangents)


def test_vjp_needs_a_loaded_document() -> None:
    with pytest.raises(TypeError, match="vjp needs a ScheduleData"):
        DENSE.vjp(program()(), [density()], {"density": [[1.0, 1.0]]})


# --- empty sites (M-1) ----------------------------------------------------------------------------


def test_a_site_empty_in_every_trajectory_is_nan_and_nothing_else_is() -> None:
    prog = cq.program(
        cq.Register.chain(4, 7.0),
        lambda p: cq.GlobalDrive(
            cq.pwl([0.0, 0.1, 0.9, 1.0], [0.0, p["omega"], p["omega"], 0.0]),
            cq.constant(1.0, 0.0),
        ),
        {"omega": 9.0},
    ).to_target("cosmiq-ref-1")
    model = NoiseModel({"filling.vacancy_probability": 0.3})
    k, seed = 2, 1
    pattern = _noise.draw(
        model,
        positions=prog.register.positions,
        weights=None,
        batch=1,
        trajectories=k,
        root=seed,
    )
    assert pattern.present is not None
    empty = pattern.present.sum(0) == 0
    assert bool(empty.any())  # this seed leaves at least one site empty throughout
    result = Emulator(method="dense").run(
        prog(), observables=[density(), correlation()], noise=model, trajectories=k, seed=seed
    )
    rho, pairs = result.expectations["density"][0], result.expectations["correlation"][0]
    assert torch.equal(torch.isnan(rho), empty)
    together = (pattern.present.T @ pattern.present) > 0
    assert torch.equal(torch.isnan(pairs), ~together)
    error = result.report.standard_error["density"][0]
    assert torch.equal(torch.isnan(error), empty)
    note = next(n for n in result.report.notes if n.startswith("empty in all 2 trajectories"))
    for i in torch.nonzero(empty).flatten().tolist():
        assert f"q{i} (row 0)" in note
    # A loss over the atoms that were there trains: its gradient is finite.
    loss = rho[~empty].sum() + pairs[together].sum()
    (grad,) = torch.autograd.grad(loss, [prog.get_parameter("params.omega")])
    assert torch.isfinite(grad)
    # Even the whole sum (NaN itself) leaves finite gradients behind.
    again = Emulator(method="dense").run(
        prog(), observables=[density()], noise=model, trajectories=k, seed=seed
    )
    (whole,) = torch.autograd.grad(
        again.expectations["density"].sum(), [prog.get_parameter("params.omega")]
    )
    assert torch.isfinite(whole)
    # One trajectory (the audit's case): an empty site is NaN there, and no error is reported.
    single = Emulator(method="dense").run(
        prog(), observables=[density()], noise=model, trajectories=1, seed=seed
    )
    first = pattern.present[0] == 0
    assert torch.equal(torch.isnan(single.expectations["density"][0]), first)
    assert single.report.standard_error == {}


def test_pairs_never_present_together_are_noted() -> None:
    model = NoiseModel({"filling.vacancy_probability": 0.5})
    positions = np.array([[-7.0, 0.0], [7.0, 0.0]])
    seed = next(
        s
        for s in range(500)
        if (
            p := _noise.draw(
                model, positions=positions, weights=None, batch=1, trajectories=2, root=s
            ).present
        )
        is not None
        and bool((p.sum(0) > 0).all())
        and float((p[:, 0] * p[:, 1]).sum()) == 0
    )
    result = DENSE.run(
        flat(atoms=2),
        spec=REF,
        observables=[correlation()],
        noise=model,
        trajectories=2,
        seed=seed,
    )
    pairs = result.expectations["correlation"][0]
    assert bool(torch.isnan(pairs[0, 1]))
    assert not bool(torch.isnan(pairs[0, 0]))
    assert "1 pair(s) of atoms were never present together" in " ".join(result.report.notes)


# --- shot mode --------------------------------------------------------------------------------


def test_shots_one_per_row_with_their_seed() -> None:
    result = DENSE.run(batch_program()(X), shots=30, seed=4)
    assert result.shots is not None
    assert len(result.shots) == 2
    for row in result.shots:
        assert row.labels.shape == (30, 2)
        assert row.seed == 4
        assert row.device == "cosmiq-ref-1"
        assert row.pre is not None
        assert row.post is not None
    assert result.report.trajectories == 1
    assert result.report.effective_sample_size == 30
    assert result.report.shots_per_trajectory == 30
    again = DENSE.run(batch_program()(X), shots=30, seed=4).shots
    assert again is not None
    assert np.array_equal(again[1].labels, result.shots[1].labels)


def test_shots_spread_over_the_trajectories() -> None:
    noise = NoiseModel({"laser.amplitude_sigma": 0.01})
    result = DENSE.run(
        flat(), spec=REF, shots=7, noise=noise, trajectories=3, seed=1, observables=[density()]
    )
    assert result.shots is not None
    assert result.shots[0].labels.shape == (7, 1)
    report = result.report
    assert (report.trajectories, report.shots_per_trajectory) == (3, 3)
    assert report.effective_sample_size == 3
    assert any("7 shots over 3 trajectories" in note for note in report.notes)
    assert "density" in result.expectations  # exact, over the same trajectories
    default = DENSE.run(flat(), spec=REF, shots=5, noise=noise, seed=1)
    assert default.report.trajectories == 5  # one per shot, up to K_MAX
    assert _api.K_MAX == 1000
    assert _api.K_DEFAULT == 100


def test_trajectories_are_ignored_when_nothing_is_drawn() -> None:
    result = DENSE.run(flat(), spec=REF, observables=[density()], trajectories=50)
    assert result.report.trajectories == 1
    assert any("trajectories=50 ignored" in note for note in result.report.notes)


def test_the_report_accounts_for_the_noise() -> None:
    result = DENSE.run(program()(), observables=[density()], noise="device", trajectories=3, seed=2)
    report = result.report
    assert report.calibration_id == REF.calibration.id
    assert report.noise_unused["local.crosstalk"] == "this schedule has no local detuning"
    assert "laser.waist" in report.noise_used
    assert set(report.standard_error) == {"density"}
    assert report.standard_error["density"].shape == (1, 2)
    assert any("beam propagates along y" in note for note in report.notes)
    zero = NoiseModel({"laser.amplitude_sigma": 0.0, "spam.false_positive": 0.01})
    other = DENSE.run(flat(), spec=REF, observables=[density()], noise=zero).report
    assert other.noise_unused == {"laser.amplitude_sigma": "0 in this noise model"}
    assert other.noise_used == ("spam.false_positive",)


# --- samples-only mode (D35, plan §4.10) ----------------------------------------------------------


def test_samples_only_exposes_shots_read_as_hardware() -> None:
    hardware = Emulator(method="dense", samples_only=True)
    lost = NoiseModel({"loss.sequence_probability": 1.0})
    result = hardware.run(program()(), shots=6, noise=lost, seed=1)
    assert result.shots is not None
    assert result.shots[0].labels.tolist() == [[RYDBERG, RYDBERG]] * 6  # lost reads 1
    assert result.state is None
    assert result.expectations == {}
    with pytest.raises(FormatError, match="exposes shots only"):
        result.probabilities()
    for arguments in (
        {},
        {"shots": 3, "observables": [density()]},
        {"shots": 3, "keep_state": True},
    ):
        with pytest.raises(FormatError, match="samples-only mode"):
            hardware.run(program()(), **arguments)
    with pytest.raises(FormatError, match="samples-only mode exposes no gradient"):
        hardware.vjp(program()().to_data(), [density()], {"density": [[1.0, 1.0]]})
    with pytest.raises(FormatError, match="samples-only mode exposes shots only"):
        hardware(program()())
    # No gradient leaves a samples-only run, even from trainable parameters.
    assert isinstance(hardware.run(program()(), shots=2), EmulationResult)


# --- chunking (memory) --------------------------------------------------------------------------


GIB = 2**30


def big_rows(monkeypatch: pytest.MonkeyPatch, per_row: int = 400 * 2**20) -> list[Any]:
    """Make memory_estimate say each trajectory needs `per_row` bytes, so a budget the
    engine's own check passes (its real estimate is tens of MiB here) forces chunks. Returns
    the keyword arguments of every call."""
    calls: list[Any] = []

    def estimate(n_atoms: int, batch: int, **kwargs: Any) -> int:
        calls.append(kwargs)
        return batch * per_row

    monkeypatch.setattr(_engine, "memory_estimate", estimate)
    return calls


def test_a_batch_that_doesnt_fit_runs_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    noise = NoiseModel.from_spec(REF)
    with torch.no_grad():  # no gradient, so no checkpoints
        schedule = batch_program()(X)
    whole = DENSE.run(
        schedule,
        observables=[density(), correlation()],
        noise=noise,
        trajectories=5,
        seed=3,
        shots=10,
    )
    calls = big_rows(monkeypatch)
    # 400 MiB per trajectory (plus the observables' 3 arrays of 4 float64): 3 fit in 1.25 GiB.
    chunked = Emulator(method="dense", max_memory=5 * GIB // 4).run(
        schedule,
        observables=[density(), correlation()],
        noise=noise,
        trajectories=5,
        seed=3,
        shots=10,
    )
    assert chunked.report.chunks == 4
    assert {call["n_cells"] for call in calls} == {chunked.report.n_cells}  # dense's grad memory
    assert not chunked.report.checkpointed
    assert any("4 chunks of up to 3 trajectories" in note for note in chunked.report.notes)
    for name in ("density", "correlation"):
        torch.testing.assert_close(chunked.expectations[name], whole.expectations[name])
        torch.testing.assert_close(
            chunked.report.standard_error[name], whole.report.standard_error[name]
        )
    assert whole.shots is not None
    assert chunked.shots is not None
    assert np.array_equal(whole.shots[1].labels, chunked.shots[1].labels)
    big_rows(monkeypatch, per_row=GIB)
    states = Emulator(method="dense", max_memory=GIB + 2 * 4 * 16).run(schedule, keep_state=True)
    assert states.report.chunks == 2
    assert states.state is not None
    assert states.state.shape == (2, 4)


def test_a_gradient_run_in_chunks_is_checkpointed(monkeypatch: pytest.MonkeyPatch) -> None:
    prog = batch_program()
    whole = DENSE.run(prog(X), observables=[density()]).expectations["density"]
    expected = torch.autograd.grad(whole.sum(), list(prog.parameters()))
    big_rows(monkeypatch)
    result = Emulator(method="dense", max_memory=GIB // 2).run(prog(X), observables=[density()])
    assert result.report.chunks == 2
    assert result.report.checkpointed
    got = torch.autograd.grad(result.expectations["density"].sum(), list(prog.parameters()))
    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a, b)
    assert len(result.report.engines) == 2
    # On split, each chunk's certificate arrives with the backward pass: the engine fills in
    # the first forward's EngineInfo, which the report keeps through the recomputation.
    # (method="split" named: since 0.2.0 auto runs dense at N <= N_DENSE on the CPU, B2.)
    split = Emulator(method="split", max_memory=GIB // 2).run(prog(X), observables=[density()])
    assert split.report.chunks == 2
    assert split.report.certificate is None
    torch.autograd.grad(split.expectations["density"].sum(), list(prog.parameters()))
    assert all(info.certificate is not None for info in split.report.engines)
    assert split.report.certificate is not None
    assert split.report.certificate < 1e-8
    assert split.report.gradient_mode == "adjoint"


def test_a_checkpointed_chunk_recomputes_with_its_first_forwards_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The backward pass runs each chunk's forward again. Where arithmetic isn't bitwise
    # reproducible (CUDA), a second error control could settle on another n_sub or order, so
    # the recompute takes the first forward's, with no error control (`_engine.repeat`).
    prog = batch_program()
    big_rows(monkeypatch)
    calls: list[tuple[tuple[float, ...], EngineOptions, Any]] = []
    controls: list[int] = []
    evolve, control = _engine.evolve, _split.control

    def evolve_spy(problem: Any, options: Any = None, gate: Any = STRICT) -> Any:
        evolution = evolve(problem, options, gate)
        chunk = tuple(float(t.detach().sum()) for t in (problem.omega, problem.detuning))
        calls.append((chunk, options, evolution.info))
        return evolution

    def control_spy(**kw: Any) -> Any:
        controls.append(kw["start"])
        return control(**kw)

    monkeypatch.setattr(_engine, "evolve", evolve_spy)
    monkeypatch.setattr(_split, "control", control_spy)
    # method="split" named: since 0.2.0 auto runs dense at N <= N_DENSE on the CPU (B2).
    result = Emulator(method="split", max_memory=GIB // 2).run(prog(X), observables=[density()])
    assert result.report.checkpointed
    assert result.report.chunks == 2
    assert [options.n_sub for _, options, _ in calls] == [None, None]
    firsts = {chunk: info for chunk, _, info in calls}
    assert len(firsts) == 2  # two chunks, told apart by their drives
    torch.autograd.grad(result.expectations["density"].sum(), list(prog.parameters()))
    assert len(calls) == 4
    assert len(controls) == 2  # the recomputes ran none
    for chunk, options, _ in calls[2:]:  # each recompute takes its own chunk's steps
        first = firsts[chunk]
        assert (options.n_sub, options.order) == (first.n_sub, first.order)
        assert (options.method, options.precision, options.backend, options.tol) == (
            "split",
            "double",
            first.backend,
            None,
        )
    assert list(result.report.engines) == list(firsts.values())
    assert all(info.error_estimate is not None for info in result.report.engines)


def test_the_sums_footprint() -> None:
    density_entry = ("density", (3,), True)
    probabilities_entry = ("probabilities", (8,), False)
    # K = 1: one accumulator each, plus the weights of a weighted one; no moments.
    assert _api._Sums.footprint([density_entry, probabilities_entry], 2, 1) == (
        2 * 3 * 8 * 2 + 2 * 8 * 8 * 1,
        3 * 8 * 1,
    )
    # K > 1: Σx², and Σw², Σxw with weights.
    assert _api._Sums.footprint([density_entry, probabilities_entry], 2, 5) == (
        2 * 3 * 8 * 5 + 2 * 8 * 8 * 2,
        3 * 8 * 4 + 8 * 8 * 1,
    )


def test_the_budget_counts_what_the_sums_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    # 6 atoms: probabilities() over 5 trajectories keeps 2 [B, 64] float64 sums; with every
    # other cost per trajectory 1 GiB, a budget of 2 GiB plus the per-trajectory arrays fits
    # two trajectories at once only when the sums aren't counted.
    calls = big_rows(monkeypatch, per_row=GIB)
    noise = NoiseModel({"laser.amplitude_sigma": 0.01})
    observables = [probabilities()]
    per_row = 64 * 8 * (_api.FRONT_END_ARRAYS + _api.READ_ARRAYS) + 64 * 8
    budget = 2 * (GIB + per_row) + 10
    with torch.no_grad():
        result = Emulator(method="dense", max_memory=budget).run(
            flat(atoms=6), spec=REF, noise=noise, trajectories=4, seed=1, observables=observables
        )
    held, _ = _api._Sums.footprint([("probabilities", (64,), False)], 1, 4)
    assert held == 64 * 8 * 2
    assert result.report.chunks == 4  # one at a time: the 1 KiB of sums doesn't fit beside two
    assert calls


def test_a_trajectory_that_cant_fit_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    big_rows(monkeypatch, per_row=10**12)
    with pytest.raises(
        MemoryError, match=r"one trajectory of 2 atoms needs about.*fix: raise"
    ) as info:
        Emulator(method="dense", max_memory=10**6).run(program()())
    assert str(info.value).endswith("; fix: raise max_memory=, or emulate fewer atoms")  # m5
    monkeypatch.setattr(_memory, "default_max_memory", lambda device: 2**20)
    with pytest.raises(MemoryError, match=r"needs about 931\.32 GiB, above the 1\.0 MiB"):
        DENSE.run(program()())
    big_rows(monkeypatch, per_row=5 * 2**20)
    with pytest.raises(MemoryError, match=r"needs about 5\.0 MiB, above the 1\.0 MiB budget"):
        DENSE.run(program()())


# --- devices --------------------------------------------------------------------------------------


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks a machine without CUDA")
def test_cuda_without_cuda_is_a_capability_error() -> None:
    with pytest.raises(CapabilityError, match=r"device='cuda', but this torch has no CUDA"):
        Emulator(device="cuda")


def test_a_torch_device_by_name() -> None:
    result = Emulator(device="cpu", method="dense").run(program()(), observables=[density()])
    assert result.report.torch_device == "cpu"
    assert Emulator(device=torch.device("cpu")).device == torch.device("cpu")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_run_moves_to_the_emulators_device() -> None:
    result = Emulator(device="cuda").run(program()(), observables=[density()], shots=10, seed=1)
    assert result.expectations["density"].device.type == "cuda"
    assert result.report.dtype == "complex64"
    cpu = Emulator().run(program()(), observables=[density()])
    torch.testing.assert_close(
        result.expectations["density"].cpu(), cpu.expectations["density"], atol=1e-5, rtol=0
    )


def test_the_guides_first_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    guide = Path(__file__).resolve().parents[2] / "docs" / "emulator.md"
    first = re.findall(r"```python\n(.*?)```", guide.read_text(encoding="utf-8"), re.S)[0]
    exec(compile(first, str(guide), "exec"), {})  # noqa: S102 (our own document)
    assert "emulation on cosmiq-ref-1@2.0.0" in capsys.readouterr().out


# --- 0.1.1: the readout's memory (plan v0.1.1 §2) ----------------------------------------------


def test_a_diagonal_function_is_counted_before_it_is_called() -> None:
    """Plan M3, M4: the [2^N, N] table a function of the bits needs is checked against the
    budget before the function runs; a table that doesn't fit is ENG_MEMORY, and the
    function is never called. With room, it's called once and its value is the weights'."""
    calls: list[tuple[int, ...]] = []

    def energy(bits: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(bits.shape))
        return bits.sum(1).double()

    atoms, size = 4, 16
    table = 8 * atoms * size + 2 * 8 * size  # the weights it keeps are held, not the table's
    schedule = flat(atoms=atoms)
    tight = Emulator(method="dense", max_memory=_memory.OVERHEAD + table)
    with pytest.raises(
        MemoryError,
        match=r"\[ENG_MEMORY\] a diagonal given as a function of the bits needs the \[2\^4, 4\] "
        r"table first, about 64\.0 MiB, above the 64\.0 MiB budget; fix: pass the diagonal's "
        r"2\^N weights instead of a function, raise max_memory=, or emulate fewer atoms$",
    ):
        tight.run(schedule, spec=REF, observables=[diagonal(energy)])
    assert calls == []
    # The table fits, the run doesn't: the run's own refusal, and still never called.
    room = Emulator(method="dense", max_memory=_memory.OVERHEAD + table + 8 * size + 4096)
    with pytest.raises(MemoryError, match=r"\[ENG_MEMORY\] one trajectory of 4 atoms needs"):
        room.run(schedule, spec=REF, observables=[diagonal(energy)])
    assert calls == []
    result = DENSE.run(schedule, spec=REF, observables=[diagonal(energy), density()])
    assert calls == [(size, atoms)]
    index = torch.arange(size, dtype=torch.int64)
    weights = ((index[:, None] >> torch.arange(atoms - 1, -1, -1)) & 1).sum(1).double()
    same = DENSE.run(schedule, spec=REF, observables=[diagonal(weights)])
    assert torch.equal(result.expectations["diagonal"], same.expectations["diagonal"])


def test_second_order_gradients_through_dense_and_density(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan m4: second derivatives through method="dense" and density() at N = 3 (gradgradcheck),
    and the same Hessian-vector product as 0.1.0's readout: its first derivative bit for bit,
    its second within 1e-14 (relative L2)."""
    register = cq.Register.chain(3, 7.0)
    zero = torch.zeros(1, dtype=F64)

    def f(values: torch.Tensor) -> torch.Tensor:
        amplitude = cq.pwl(T, torch.cat([zero, values, zero]))
        drive = cq.GlobalDrive(amplitude, cq.constant(0.2, 1.5))
        schedule = cq.Schedule.from_drive(register, cq.Drive(drive))
        value: torch.Tensor = DENSE.run(schedule, spec=REF, observables=[density()]).expectations[
            "density"
        ]
        return value

    values = torch.tensor([6.0, 9.0], dtype=F64, requires_grad=True)
    assert gradgradcheck(f, (values,))
    w = torch.tensor([[1.0, -2.0, 0.5]], dtype=F64)
    v = torch.tensor([0.3, -0.7], dtype=F64)

    def hvp() -> tuple[torch.Tensor, ...]:
        value = f(values)
        (g,) = torch.autograd.grad((value * w).sum(), values, create_graph=True)
        (h,) = torch.autograd.grad((g * v).sum(), values)
        return value.detach(), g.detach(), h

    new = hvp()
    monkeypatch.setattr(_api, "Readout", Readout010)
    old = hvp()
    assert torch.equal(new[0], old[0])
    assert torch.equal(new[1], old[1])
    assert float((new[2] - old[2]).norm()) <= 1e-14 * float(old[2].norm()), (new[2], old[2])


def test_the_half_memory_hint_only_where_complex64_would_halve() -> None:
    """A1 open item (b): "precision='single' would take about half" is said only when the
    estimate took the run in complex128; a run already in complex64 has no half to gain."""
    schedule = flat(atoms=4)
    for precision, hint in (("double", True), ("auto", True), ("single", False)):
        emulator = Emulator(precision=precision, max_memory=_memory.OVERHEAD + 1000)  # type: ignore[arg-type]
        with pytest.raises(
            MemoryError, match=r"\[ENG_MEMORY\] one trajectory of 4 atoms"
        ) as caught:
            emulator.run(schedule, spec=REF)
        assert ("precision='single' would take about half" in str(caught.value)) is hint, precision


def test_a_single_chunk_keeps_its_bit_blocks_and_a_checkpointed_one_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit §7: a gradient run in one chunk keeps density()'s bit blocks for the backward
    pass; a checkpointed run keeps every chunk's graph until the backward, so its chunks make
    them again there. The gradients are the same either way. On torch-kron: a run the engine
    evolves is read on the engine (`Readout.native`), which builds no bit blocks, so the rule
    is the torch readout's."""
    torch_dense = Emulator(method="dense", backend="torch-kron")
    prog = batch_program()
    seen: list[bool] = []
    reduce = _observables._reduce

    def spy(p: torch.Tensor, n_atoms: int, *, pairs: bool, keep: bool = False) -> torch.Tensor:
        seen.append(keep)
        return reduce(p, n_atoms, pairs=pairs, keep=keep)

    monkeypatch.setattr(_observables, "_reduce", spy)
    whole = torch_dense.run(prog(X), observables=[density()])
    assert not whole.report.checkpointed
    assert seen == [True]
    expected = torch.autograd.grad(whole.expectations["density"].sum(), list(prog.parameters()))
    seen.clear()
    big_rows(monkeypatch)
    chunked = Emulator(method="dense", backend="torch-kron", max_memory=GIB // 2).run(
        prog(X), observables=[density()]
    )
    assert chunked.report.checkpointed
    got = torch.autograd.grad(chunked.expectations["density"].sum(), list(prog.parameters()))
    assert seen  # the forwards and the backward's recomputes
    assert not any(seen)
    for a, b in zip(got, expected, strict=True):  # chunks sum in another order
        torch.testing.assert_close(a, b)


def test_a_spam_rate_that_requires_grad_counts_the_readout_maps_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plan v0.1.1 B1: with a readout rate that requires grad and the read distribution asked
    for, autograd keeps `Readout.mapped`'s per-site [D] arrays, one per atom: the front end's
    `extra` per trajectory counts N more [D] float64 arrays than with a constant rate."""
    seen: list[int] = []
    chunk = _api.Emulator._chunk

    def spy(self: Any, *args: Any, **kwargs: Any) -> int:
        seen.append(args[6])  # extra
        return chunk(self, *args, **kwargs)

    monkeypatch.setattr(_api.Emulator, "_chunk", spy)
    atoms = 3
    for rate in (torch.tensor(0.03, dtype=F64), torch.tensor(0.03, dtype=F64, requires_grad=True)):
        noise = NoiseModel({"spam.false_positive": rate})
        result = DENSE.run(flat(atoms=atoms), spec=REF, observables=[probabilities()], noise=noise)
        assert torch.isfinite(result.expectations["probabilities"]).all()
    assert seen[1] - seen[0] == atoms * 8 * 2**atoms
