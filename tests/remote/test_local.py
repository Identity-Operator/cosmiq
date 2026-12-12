"""`cq.remote.local()` (Stage 4 exits 2 and 3): the same answer as `Emulator.run`, bitwise, on
twenty problems; exact gradients through the autograd bridge, on the Jacobian and the vjp
paths; the size rule; and what 4a doesn't carry, refused."""

import json
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import ConstraintError, FormatError
from cosmiq.emulator import (
    Emulator,
    NoiseModel,
    Observable,
    correlation,
    density,
    diagonal,
    probabilities,
    projector,
)
from cosmiq.formats import _ndarray
from cosmiq.remote import LocalSession, RemoteError, RemoteJob, _build, _session, execute, local
from cosmiq.remote._decode import decode, per_group
from reference._schedules import amplitude, schedule

from ._helpers import request
from ._problems import F64, Problem, make, problems


def same_result(a: Any, b: Any) -> None:
    """Outputs and samples, bitwise."""
    assert set(a.expectations) == set(b.expectations)
    for name, value in a.expectations.items():
        assert torch.equal(value, b.expectations[name]), name
        assert value.dtype == torch.float64
    assert set(a.report.standard_error) == set(b.report.standard_error)
    for name, value in a.report.standard_error.items():
        assert torch.equal(value, b.report.standard_error[name])
    assert (a.shots is None) == (b.shots is None)
    for x, y in zip(a.shots or (), b.shots or (), strict=True):
        assert np.array_equal(x.labels, y.labels)
        assert np.array_equal(x.pre, y.pre)
        assert np.array_equal(x.post, y.post)
        assert (x.seed, x.device) == (y.seed, y.device)
    assert a.report.seed == b.report.seed
    assert a.report.batch_size == b.report.batch_size
    assert a.report.trajectories == b.report.trajectories


@pytest.mark.parametrize("problem", problems(), ids=lambda p: p.name)
def test_local_equals_the_emulator_bitwise(problem: Problem) -> None:
    with torch.no_grad():
        schedule_ = problem.schedule()
        direct = problem.emulator.run(schedule_, **problem.options)
        remote = local(emulator=problem.emulator).run(schedule_, **problem.options)
    same_result(direct, remote)
    assert remote.state is None
    if "probabilities" in direct.expectations:
        assert torch.equal(remote.probabilities(), direct.probabilities())


def test_a_gradient_run_equals_the_emulator_bitwise() -> None:
    program = make(4, "nonaffine")
    direct = Emulator(precision="double").run(program(), observables=[density()])
    remote = local().run(program(), observables=[density()])
    same_result(direct, remote)
    assert remote.expectations["density"].grad_fn is not None


# --- exact gradients (exit 3) ----------------------------------------------------------------


def grads(program: cq.AnalogProgram) -> list[torch.Tensor]:
    out = []
    for p in program.parameters():
        if p.requires_grad:
            assert p.grad is not None
            out.append(p.grad.clone())
            p.grad = None
    return out


def loss_of(result: Any) -> torch.Tensor:
    value: torch.Tensor = (
        result.expectations["density"]
        * torch.tensor([1.0, -0.5, 2.0])[: result.expectations["density"].shape[1]]
    ).sum()
    if "p" in result.expectations:
        value = value + 3.0 * result.expectations["p"].square().sum()
    return value


@pytest.mark.parametrize("drive", ["affine", "nonaffine", "local"])
@pytest.mark.parametrize("gradient", ["auto", "jacobian", "vjp"])
def test_backward_through_local_is_local_autograd(drive: str, gradient: str) -> None:
    program = make(3, drive)
    inputs = (torch.tensor([1.0, 0.75], dtype=F64),)
    observables = [density(), projector(["101", "010"], name="p")]
    # method="split" named: the adjoint's report is what this checks, and since 0.2.0 auto runs
    # dense at N <= N_DENSE on the CPU (B2).
    emulator = Emulator(method="split", precision="double", tol=1e-9)
    loss_of(emulator.run(program(*inputs), observables=observables)).backward()  # type: ignore[no-untyped-call,unused-ignore]
    want = grads(program)
    box = local(emulator=emulator)
    result = box.run(program(*inputs), observables=observables, gradient=gradient)  # type: ignore[arg-type]
    loss_of(result).backward()  # type: ignore[no-untyped-call,unused-ignore]
    got = grads(program)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)
    assert any(float(g.abs().max()) > 1e-3 for g in want)
    assert result.report.gradient_mode == "adjoint"  # filled in by the backward pass, as locally


def test_the_size_rule_picks_the_vjp_path_and_warns_once() -> None:
    program = make(7)
    box = local()
    seen: list[str] = []

    def spy(job: dict[str, Any]) -> dict[str, Any]:
        seen.append("none" if job["gradient"] is None else job["gradient"]["kind"])
        return execute(job)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_session, "execute", spy)
        box.run(program(), observables=[correlation()])  # O = 49: the Jacobian
        with pytest.warns(UserWarning, match="gradients take the vjp path"):
            result = box.run(program(), observables=[probabilities()])  # O = 128
        result.expectations["probabilities"][0, 0].backward()  # type: ignore[no-untyped-call,unused-ignore]
        again = box.run(program(), observables=[probabilities()])  # no second warning
        assert again.expectations["probabilities"].requires_grad
    assert seen == ["jacobian", "vjp", "vjp", "vjp"]  # the forward jobs carry zero cotangents


def test_no_gradient_when_nothing_carries_one() -> None:
    program = make(2)
    box = local()
    with torch.no_grad():
        assert not box.run(program(), observables=[density()]).expectations["density"].requires_grad
    for options in ({"gradient": "none"}, {"shots": 5, "seed": 1}):
        result = box.run(program(), observables=[density()], **options)
        assert not result.expectations["density"].requires_grad
    data = program().to_data()
    assert not box.run(data, observables=[density()]).expectations["density"].requires_grad
    no_gradient = Emulator(gradient="none")
    assert (
        not box.run(program(), observables=[density()], emulator=no_gradient)
        .expectations["density"]
        .requires_grad
    )
    with pytest.raises(FormatError, match="gradient='jacobian': a gradient is for expectation"):
        box.run(program(), observables=[density()], shots=5, gradient="jacobian")
    with pytest.raises(FormatError, match="samples-only mode exposes no gradient"):
        box.run(
            program(), gradient="vjp", emulator=Emulator(samples_only=True), observables=[density()]
        )
    with pytest.raises(FormatError, match="the emulator has gradient='none'"):
        box.run(program(), observables=[density()], gradient="jacobian", emulator=no_gradient)


def test_the_backward_reports_only_when_the_chunks_match() -> None:
    def fewer(job: dict[str, Any]) -> dict[str, Any]:
        answer = execute(job)
        cotangents = job["gradient"]["cotangents"] if job["gradient"] else None
        if cotangents and _ndarray.decode(cotangents["density"]).any():
            answer["reports"][0]["engines"] = []  # the backward job ran in other chunks
        return answer

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_session, "execute", fewer)
        result = local().run(make(2)(), observables=[density()], gradient="vjp")
        result.expectations["density"].sum().backward()  # type: ignore[no-untyped-call,unused-ignore]
    assert result.report.gradient_mode is None


def test_a_vjp_path_gradient_must_be_finite() -> None:
    program = make(2)
    result = local().run(program(), observables=[density()], gradient="vjp")
    with pytest.raises(FormatError, match="isn't finite"):
        (result.expectations["density"] * math.inf).sum().backward()  # type: ignore[no-untyped-call,unused-ignore]


# --- what 4a doesn't carry -------------------------------------------------------------------


class Custom(Observable):
    pass


def test_what_isnt_carried_is_refused_with_the_local_alternative() -> None:
    program = make(2)
    box = local()
    with torch.no_grad():
        schedule_ = program()
    cases: list[tuple[dict[str, Any], str]] = [
        ({"initial": torch.ones(4, dtype=torch.complex128) / 2}, "initial="),
        ({"keep_state": True}, "keep_state="),
        ({"noise": NoiseModel({"laser.amplitude_sigma": 0.01})}, "NoiseModel objects"),
        ({"observables": [diagonal(lambda bits: bits.sum(1).double())]}, r"diagonal\(fn\)"),
        ({"observables": [diagonal(torch.ones(4, dtype=F64, requires_grad=True))]}, "require grad"),
        ({"observables": [Custom("mine")]}, "Custom isn't an observable"),
    ]
    for options, text in cases:
        with pytest.raises(NotImplementedError, match=text):
            box.run(schedule_, **options)
    empty = box.run(schedule_, observables=[density()], noise=NoiseModel.none())  # no noise at all
    assert empty.report.noise_used == ()


def test_arguments_are_checked_before_anything_is_sent() -> None:
    box = local()
    with torch.no_grad():
        schedule_ = make(2)()
    cases: list[tuple[dict[str, Any], type[Exception], str]] = [
        ({"emulator": "fast"}, TypeError, "emulator must be a cq.Emulator"),
        ({"observables": "density"}, TypeError, "list of Observables"),
        ({"observables": [density(), "x"]}, TypeError, "holds Observables"),
        ({"observables": [density(), density()]}, FormatError, "two observables are named"),
        ({"gradient": "forward"}, FormatError, "gradient must be one of"),
        ({"shots": 0}, FormatError, "shots must be a whole number"),
        ({"shots": 10**6 + 1}, FormatError, "at most 1000000"),
        ({"seed": -1}, FormatError, "seed must be a whole number"),
        ({"seed": True}, FormatError, "seed must be a whole number"),
        ({"dt": "0.004"}, FormatError, "dt must be a number"),
        ({"dt": -1.0}, FormatError, "positive and finite"),
        ({"spec": "cosmiq-ref-1"}, TypeError, "spec must be a DeviceSpec"),
        ({"noise": "loud"}, FormatError, "noise is None, 'device', 'hardware' or a NoiseModel"),
        ({"trajectories": 2.5}, FormatError, "trajectories must be a whole number"),
    ]
    for options, kind, text in cases:
        with pytest.raises(kind, match=text):
            box.run(schedule_, **options)
    with pytest.raises(TypeError, match="run needs a Schedule"):
        box.run("schedule")  # type: ignore[arg-type]
    renamed = density()
    renamed.name = "rho"
    with pytest.raises(FormatError, match="always named 'density'"):
        box.run(schedule_, observables=[renamed])
    big = make(1)(torch.ones(11, dtype=F64))
    with pytest.raises(FormatError, match="above the 10000000 shots"):
        box.run(big, shots=10**6)
    with pytest.raises(TypeError, match=r"emulator must be a cq\.Emulator"):
        box.emulator = "fast"  # type: ignore[assignment]
    with pytest.raises(FormatError, match="submit's result is detached"):
        box.submit(schedule_, gradient="jacobian")
    with pytest.raises(TypeError, match=r"emulator must be a cq\.Emulator"):
        request(emulator="fast")  # type: ignore[arg-type]
    single = box.run(schedule_, observables=density())
    assert list(single.expectations) == ["density"]


def test_space_blockade_is_refused_on_every_session_path() -> None:
    """A job carries no space, so a session given Emulator(space="blockade") would run the full
    space without a word (fix audit m8): every session path refuses it first, by its code."""
    blockade = Emulator(space="blockade")
    kings = Emulator(space="blockade", blockade="kings")
    box = local()
    with torch.no_grad():
        schedule_ = make(2)()

    def assign() -> None:
        box.emulator = kings

    attempts: list[Callable[[], object]] = [
        lambda: local(emulator=blockade),
        assign,
        lambda: box.run(schedule_, emulator=blockade),
        lambda: box.submit(schedule_, emulator=kings),
        lambda: request(emulator=blockade),
        lambda: _build.emulator_options(kings, "emu:gpu"),
    ]
    for attempt in attempts:
        with pytest.raises(
            RemoteError, match=r"^space='blockade' runs only in this process"
        ) as info:
            attempt()
        assert info.value.code == "blockade_local_only"
    assert box.emulator.space == "full"  # the refused emulator wasn't kept
    assert box.run(schedule_, observables=[density()]).expectations["density"].shape == (1, 2)


def test_cells_cf4_is_refused_on_every_session_path() -> None:
    """A job carries no cells, so a session given Emulator(cells="cf4") would run midpoint cells
    without a word: every session path refuses it first, by its code."""
    cf4 = Emulator(cells="cf4")
    box = local()
    with torch.no_grad():
        schedule_ = make(2)()

    def assign() -> None:
        box.emulator = cf4

    attempts: list[Callable[[], object]] = [
        lambda: local(emulator=cf4),
        assign,
        lambda: box.run(schedule_, emulator=cf4),
        lambda: box.submit(schedule_, emulator=cf4),
        lambda: request(emulator=cf4),
        lambda: _build.emulator_options(cf4, "emu:gpu"),
    ]
    for attempt in attempts:
        with pytest.raises(RemoteError, match=r"^cells='cf4' runs only in this process") as info:
            attempt()
        assert info.value.code == "cells_local_only"
        assert "fix: run that Emulator here" in str(info.value)
    assert box.emulator.options.cells == "midpoint"  # the refused emulator wasn't kept
    assert box.run(schedule_, observables=[density()]).expectations["density"].shape == (1, 2)


def test_dt_and_trajectories_and_diagonal_weights_are_carried() -> None:
    with torch.no_grad():
        schedule_ = make(2)()
    weights = diagonal(np.array([0.0, 1.0, 1.0, 2.0]), name="e")
    kwargs: dict[str, Any] = {
        "observables": [density(), weights],
        "dt": 0.002,
        "trajectories": 3,
        "noise": "device",
        "seed": 8,
    }
    same_result(
        Emulator(precision="double").run(schedule_, **kwargs), local().run(schedule_, **kwargs)
    )


# --- failures and jobs -----------------------------------------------------------------------


def test_a_refused_program_raises_constraint_error_with_its_violations() -> None:
    import dataclasses

    strong = amplitude(values=[0.0, 40.0, 40.0, 0.0])
    data = dataclasses.replace(schedule(), channels={**schedule().channels, "amplitude": strong})
    with pytest.raises(ConstraintError) as caught:
        local().run(data, observables=[density()])
    assert caught.value.violations[0].rule == "R6"
    assert caught.value.violations[0].field == "analog.rydberg_global.amplitude.max"


def test_a_failed_run_raises_remote_error() -> None:
    with torch.no_grad():
        schedule_ = make(2)()
    with pytest.raises(RemoteError, match="not a whole number of dt") as caught:
        local().run(schedule_, observables=[density()], dt=0.003)
    assert caught.value.code == "run_error"
    assert caught.value.status == "failed"
    assert caught.value.job_id is not None
    assert caught.value.job_id in str(caught.value)


def test_submit_returns_a_finished_job() -> None:
    box = local()
    with torch.no_grad():
        schedule_ = make(2)()
    job = box.submit(schedule_, observables=[density()], shots=5, seed=2)
    assert isinstance(job, RemoteJob)
    assert job.status() == "completed"
    assert job.cancel() == "completed"
    assert repr(job) == f"RemoteJob(id={job.id!r})"
    result = job.result()
    assert result.shots is not None
    assert not result.expectations["density"].requires_grad
    failed = box.submit(schedule_, observables=[density()], dt=0.003)
    assert failed.status() == "failed"
    with pytest.raises(RemoteError):
        failed.result()
    with box as same:
        assert same is box
    assert isinstance(box, LocalSession)
    assert repr(box).startswith("LocalSession(emulator=Emulator(")


def test_a_cuda_emulator_targets_the_gpu() -> None:
    emulator = Emulator()
    emulator.device = torch.device("cuda")  # no CUDA here: the job still says emu:gpu
    req = local(emulator=emulator)._request(
        make(1)().to_data(),
        {
            "observables": None,
            "shots": None,
            "seed": None,
            "emulator": None,
            "noise": None,
            "trajectories": None,
            "dt": None,
            "spec": None,
            "gradient": "auto",
            "initial": None,
            "keep_state": False,
        },
        detached=True,
    )
    assert req.job["target"] == "emu:gpu"
    assert req.job["emulator"]["precision"] == "single"  # the target's "auto"
    assert req.job["session_id"] is None


# --- reading results back --------------------------------------------------------------------


def test_several_groups_make_one_report_by_the_rule() -> None:
    with torch.no_grad():
        whole = make(2)(torch.tensor([1.0, 0.8, 0.6], dtype=F64))
    req = request(whole, noise="device", trajectories=3)
    req.job["groups"] = [
        {"start": 0, "stop": 1, "seed": "1"},
        {"start": 1, "stop": 3, "seed": "2"},
    ]
    doc = execute(req.job)
    report = decode(doc, req).result.report
    assert report.batch_size == 3
    assert report.seed == 1
    assert report.chunks == 2
    assert len(report.engines) == 2
    assert report.standard_error["density"].shape == (3, 2)
    assert any(note.startswith("rows 1-2 ran as their own group: seed 2") for note in report.notes)
    first, second = per_group(doc, req)
    assert first.report.batch_size == 1
    assert second.report.batch_size == 2
    assert second.report.seed == 2
    assert second.expectations["density"].shape == (2, 2)


def test_a_result_that_doesnt_fit_the_request_is_refused() -> None:
    req = request(shots=4, seed=1)
    good = execute(req.job)

    def broken(change: Any) -> dict[str, Any]:
        doc: dict[str, Any] = json.loads(json.dumps(good))
        change(doc)
        return doc

    cases = [
        (lambda d: d["outputs"]["expectations"].pop("density"), "no values for 'density'"),
        (lambda d: d["outputs"].update(shots=None), "should have 1 rows of shots"),
        (lambda d: d["reports"].append(d["reports"][0]), "2 reports for 1 row groups"),
        (
            lambda d: d["outputs"]["expectations"].update(
                density={"dtype": "u1", "shape": [1, 2], "b64": "AAA="}
            ),
            r"is u1 \[1, 2\], not f8 \[1, 2\]",
        ),
    ]
    for change, text in cases:
        with pytest.raises(FormatError, match=text):
            decode(broken(change), req)
    warned = broken(lambda d: d.update(warnings=["your schedule is long"]))
    with pytest.warns(UserWarning, match="the box warned: your schedule is long"):
        decode(warned, req)


def test_missing_derivatives_are_an_error() -> None:
    box = local()

    def strip(job: dict[str, Any]) -> dict[str, Any]:
        answer = execute(job)
        answer["derivatives"] = None
        return answer

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_session, "execute", strip)
        with pytest.raises(RemoteError, match="the box sent no Jacobian"):
            box.run(make(2)(), observables=[density()])
        result = box.run(make(2)(), observables=[density()], gradient="vjp")
        with pytest.raises(RemoteError, match="the box sent no vjp"):
            result.expectations["density"].sum().backward()  # type: ignore[no-untyped-call,unused-ignore]


def test_a_vjp_path_too_large_for_its_backward_job_is_refused_before_anything_runs() -> None:
    program = make(8)
    rows = torch.linspace(1.0, 0.7, 450, dtype=F64)
    sent: list[dict[str, Any]] = []

    def spy(job: dict[str, Any]) -> dict[str, Any]:
        sent.append(job)
        return execute(job)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_session, "execute", spy)
        with (
            pytest.warns(UserWarning, match="vjp path"),
            pytest.raises(FormatError, match="backward job would be about") as caught,
        ):
            local().run(program(rows), observables=[probabilities()])
    assert sent == []
    text = str(caught.value)
    assert "450 rows x the outputs a row (probabilities 256)" in text
    assert "rows at a time" in text
    assert "'probabilities'" in text
    fits = int(text.split("at most about ")[1].split(" rows")[0])
    assert 0 < fits < 450
    with pytest.MonkeyPatch.context() as patch:  # that many rows do fit
        patch.setattr(_session, "execute", spy)
        with pytest.warns(UserWarning, match="vjp path"):
            result = local().run(program(rows[:fits]), observables=[probabilities()])
    assert result.expectations["probabilities"].shape == (fits, 256)
    assert sent[0]["gradient"]["cotangents"]["probabilities"]["dtype"] == "f8"
