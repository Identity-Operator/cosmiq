"""Remote `cq.gradients.estimate` (Stage 4 exit 3): SPSA and finite differences in one job,
equal to the local estimator bitwise; one job per skeleton when drive() moves the skeleton;
several jobs when the points don't fit one; and the exact methods through the bridge."""

from collections.abc import Iterator
from typing import Any

import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.emulator import Emulator, density
from cosmiq.gradients import GradientEstimate, estimate
from cosmiq.remote import _estimate, _http, local, session
from cosmiq.results import RYDBERG

from ._fake import KEY, FakeSite
from ._problems import F64, REF, make

AMPLITUDE_MAX = "analog.rydberg_global.amplitude.max"
WEIGHTS = torch.tensor([1.0, -0.5, 0.25], dtype=F64)


def from_density(result: Any) -> torch.Tensor:
    value: torch.Tensor = (result.expectations["density"][0] * WEIGHTS).sum()
    return value


def from_shots(result: Any) -> float:
    labels = result.shots[0].labels
    return float(((labels == RYDBERG).mean(0) * WEIGHTS.numpy()).sum())


def identical(a: GradientEstimate, b: GradientEstimate) -> None:
    assert set(a.value) == set(b.value)
    for name in a.value:
        assert torch.equal(a.value[name], b.value[name]), name
        assert a.stderr is not None
        assert b.stderr is not None
        assert torch.equal(
            a.stderr[name],
            b.stderr[name],
        ) or (bool(a.stderr[name].isnan().all()) and bool(b.stderr[name].isnan().all()))
    assert (a.shots, a.evaluations, a.method) == (b.shots, b.evaluations, b.method)


class Clamped(cq.AnalogProgram):
    """Ω a clamp-mode bounded value at the device's maximum: its stencil is one-sided."""

    def __init__(self) -> None:
        super().__init__(cq.Register.chain(3, spacing=7.0))
        self.omega = cq.bounded(15.079, low=0.0, high="device", field=AMPLITUDE_MAX, mode="clamp")
        self.delta = torch.nn.Parameter(torch.tensor([6.0, -3.0], dtype=F64))

    def drive(self) -> cq.GlobalDrive:
        omega = self.omega()
        return cq.GlobalDrive(
            cq.pwl([0.0, 0.08, 0.14, 0.22], [0.0, omega, omega, 0.0]),
            cq.pwl([0.0, 0.22], [self.delta[0], self.delta[1]]),
        )


CASES = [
    ("spsa", {"samples": 4}, from_density),
    ("finite-diff", {"samples": 2}, from_density),
    ("spsa", {"samples": 3, "shots": 40, "noise": "device"}, from_shots),
    ("finite-diff", {"shots": 30}, from_shots),
]


@pytest.mark.parametrize(("method", "options", "loss"), CASES)
@pytest.mark.parametrize("clamped", [False, True])
def test_remote_estimate_equals_local_bitwise(
    method: str, options: dict[str, Any], loss: Any, clamped: bool
) -> None:
    program = Clamped().to_target(REF) if clamped else make(3, "nonaffine")
    emulator = Emulator(precision="double", observable=density())
    here = estimate(program, loss, method=method, emulator=emulator, seed=7, **options)  # type: ignore[arg-type]
    calls: list[int] = []
    box = local(emulator=emulator)
    real = box._evaluate

    def counted(jobs: Any) -> Any:
        calls.append(len(jobs))
        return real(jobs)

    box._evaluate = counted  # type: ignore[method-assign]
    there = estimate(program, loss, method=method, emulator=box, seed=7, **options)  # type: ignore[arg-type]
    identical(here, there)
    assert calls == [1]  # every point in one job


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeSite]:
    monkeypatch.setenv("COSMIQ_INSECURE_HTTP_FOR_TESTS", "1")
    monkeypatch.setattr(_http, "_sleep", lambda seconds: None)
    with FakeSite() as fake:
        yield fake


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_through_the_site_it_is_one_job(site: FakeSite) -> None:
    program = make(3, "nonaffine")
    emulator = Emulator(precision="double", observable=density())
    here = estimate(
        program, from_shots, method="spsa", emulator=emulator, seed=3, samples=5, shots=25
    )
    with session("emu:cpu", max_minutes=5, api_key=KEY, url=site.url) as box:
        box.emulator = emulator
        before = len(site.requests)
        there = estimate(
            program, from_shots, method="spsa", emulator=box, seed=3, samples=5, shots=25
        )
        assert site.requests[before:] == [("POST", "/v1/jobs?wait=25")]
    identical(here, there)
    (job,) = site.jobs.values()
    assert len(job["_body"]["groups"]) == 10  # one group per evaluation point


def moving(params: Any) -> cq.GlobalDrive:
    """A drive whose breakpoint time depends on a parameter's value: the skeleton moves."""
    delta = float(params["delta"].detach())
    middle = 0.116 if delta > 4.0 else 0.108 if delta < 4.0 else 0.112
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.052, middle, 0.2], [0.0, params["omega"], params["omega"], 0.0]),
        cq.pwl([0.0, 0.2], [params["delta"], -params["delta"]]),
    )


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_moving_skeleton_takes_one_job_per_skeleton_sent_together(site: FakeSite) -> None:
    program = cq.program(cq.Register.chain(3, 7.0), moving, {"omega": 9.0, "delta": 4.0}).to_target(
        REF
    )
    emulator = Emulator(precision="double", observable=density())
    here = estimate(program, from_density, method="finite-diff", emulator=emulator, seed=1)
    with session("emu:cpu", max_minutes=5, api_key=KEY, url=site.url) as box:
        box.emulator = emulator
        before = len(site.requests)
        there = estimate(program, from_density, method="finite-diff", emulator=box, seed=1)
        sent = site.requests[before:]
    identical(here, there)
    posts = [path for method, path in sent if method == "POST"]
    assert len(posts) == len(site.jobs) == 3
    assert all(path == "/v1/jobs?wait=0" for path in posts)
    first_get = next(i for i, (method, _) in enumerate(sent) if method == "GET")
    assert first_get == 3  # every job was sent before any was waited for


def test_points_that_dont_fit_one_job_take_several(monkeypatch: pytest.MonkeyPatch) -> None:
    program = make(3, "nonaffine")
    emulator = Emulator(precision="double", observable=density())
    here = estimate(program, from_density, method="spsa", emulator=emulator, seed=2, samples=3)
    monkeypatch.setattr(_estimate, "JOB_ROW_BUDGET", 2 * 24 * 5)  # two rows of five slots
    box = local(emulator=emulator)
    sizes: list[int] = []
    real = box._evaluate

    def counted(jobs: Any) -> Any:
        sizes.append(len(jobs))
        return real(jobs)

    box._evaluate = counted  # type: ignore[method-assign]
    there = estimate(program, from_density, method="spsa", emulator=box, seed=2, samples=3)
    identical(here, there)
    assert sizes == [3]  # six points, two to a job


def test_the_exact_methods_go_through_the_bridge() -> None:
    program = make(3, "nonaffine")
    emulator = Emulator(precision="double", tol=1e-9, observable=density())
    for method in ("auto", "adjoint", "checkpoint"):
        here = estimate(program, from_density, method=method, emulator=emulator)
        there = estimate(program, from_density, method=method, emulator=local(emulator=emulator))
        assert there.method == here.method
        for name, value in here.value.items():
            torch.testing.assert_close(there.value[name], value, rtol=0, atol=1e-10)


def test_a_session_needs_something_to_read() -> None:
    program = make(2)
    with pytest.raises(FormatError, match="remote runs keep no state"):
        estimate(program, from_density, method="spsa", emulator=local())
    with pytest.raises(TypeError, match=r"a cq\.Emulator or a cq\.remote session"):
        estimate(program, from_density, emulator="box")  # type: ignore[arg-type]
