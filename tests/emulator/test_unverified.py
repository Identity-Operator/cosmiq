"""`Emulator(..., unverified=...)` in space="blockade" (Stage 6c-1, contracts C3.1, C3.2, C5;
exits 2 and 4): each bypassable refusal warns, runs to a result and is reported; strictly it
raises as before; each continuation of contracts C3.2 runs every observable with no KeyError;
and a tested cell is bitwise the same through an unverified emulator, verified.

The CUDA codes are checked on the CPU with the device check mocked: CUDA execution under the
hatch was not run (contracts m17). Square 4x6's class f (BLK_UNRUN) runs with the engine's
evolution stubbed: its 24 atoms take minutes per run on a CPU."""

from typing import Any

import pytest
import torch

import cosmiq as cq
from cosmiq import CapabilityError, UnverifiedWarning
from cosmiq._errors import CapabilityRefusal, Checks, Refused
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    NoiseModel,
    _blockade_api,
    correlation,
    density,
    probabilities,
    projector,
)
from cosmiq.emulator import _blockade as engine
from cosmiq.emulator import _blockade_envelope as env
from reference._schedules import spec_with

REF = get("cosmiq-ref-1")
OM, DM = env.OMEGA_MAX, env.DELTA_MAX
F64 = torch.float64
EVERY = [density(), correlation(), probabilities(), projector(["1010101010", "0101010101"])]
"""Every observable the blockade path reads (for a 10-atom register), with shots."""
REASON = "a study of cells outside the table"
T3 = NoiseModel({"spam.false_positive": 0.02, "spam.false_negative": 0.05})


def sweep(omega: float = OM, s: float = 1.0, phase: Any = 0.0) -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [0.0, omega, omega, 0.0]),
        cq.pwl([0.0, 4.0], [-40.0 * s, DM * s]),
        phase,
    )


def constant(omega: float = OM, phase: Any = 0.0) -> cq.GlobalDrive:
    return cq.GlobalDrive(cq.constant(4.0, omega), cq.constant(4.0, 0.0), phase)


def layout(theta: Any) -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [0.0, theta[0], theta[1], theta[2], 0.0]),
        cq.pwl([0.0, 2.0, 4.0], list(theta[3:])),
    )


GRADIENT = [OM, 10.0, 7.0, -40.0, 36.5, 113.0]
"""A tested class f pulse (round 4's Q1 sweep layout)."""


def schedule(register: cq.Register, drive: cq.GlobalDrive) -> cq.Schedule:
    return cq.Schedule.from_drive(register, cq.Drive(drive))


def chain(n: int, drive: cq.GlobalDrive) -> cq.Schedule:
    return schedule(cq.Register.chain(n, 4.8), drive)


def hatch(**kwargs: Any) -> Emulator:
    return Emulator(space="blockade", unverified=REASON, **kwargs)


def bypass(emulator: Emulator, sched: cq.Schedule, codes: set[str], **kwargs: Any) -> Any:
    """Runs through the hatch: one warning naming `codes`, a result reporting them."""
    with pytest.warns(UnverifiedWarning) as caught:
        result = emulator.run(sched, **kwargs)
    warnings = [w.message for w in caught if isinstance(w.message, UnverifiedWarning)]
    assert len(warnings) == 1
    assert set(warnings[0].codes) == codes
    report = result.report
    assert not report.verified
    assert set(report.bypassed) == codes
    assert report.reason == REASON
    assert emulator.last_report is report
    assert any("no accuracy claim (unverified)" in note for note in report.notes)
    return result


# --- exit 2: each bypassable code, through the hatch and strictly ----------------------------


@pytest.fixture
def cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CUDA decisions on the CPU: the envelope and the noise check are told the device is
    CUDA, and the run itself stays on the CPU."""
    allowed, noise = env.allowed, _blockade_api._check_noise

    def on_cuda(shape: Any, program: Any, single: bool, _: bool, checks: Any = None) -> str:
        return allowed(shape, program, single, True, checks)

    monkeypatch.setattr(env, "allowed", on_cuda)
    monkeypatch.setattr(_blockade_api, "_check_noise", lambda m, _, c=None: noise(m, True, c))


def run_square_unrun(monkeypatch: pytest.MonkeyPatch) -> None:
    """Square 4x6's evolution stubbed to the initial state (the plumbing, not the physics)."""
    monkeypatch.setattr(engine, "evolve", lambda sub, *a, **k: sub.initial(k["dtype"]))


CASES: list[tuple[str, Any]] = [
    ("BLK_SIZE", lambda: (hatch(), chain(10, sweep()), {})),
    ("BLK_CELL", lambda: (hatch(), schedule(cq.Register.rectangular(3, 4, 4.8), constant()), {})),
    (
        "BLK_FAILED",
        lambda: (hatch(), schedule(cq.Register.triangular(3, 3, 4.8), layout(GRADIENT)), {}),
    ),
    ("BLK_C64", lambda: (hatch(precision="single"), chain(8, sweep()), {})),
    ("BLK_DT", lambda: (hatch(), chain(8, sweep()), {"dt": 0.01})),
    ("BLK_C6", lambda: (hatch(), chain(8, sweep()), {"spec": spec_with({"species.c6": 5.5e6})})),
    (
        "BLK_GRAD_KNOTS",
        lambda: (hatch(), chain(8, layout([OM, 10.0, 7.0, -40.0, 36.5, 120.0])), {}),
    ),
]
"""(code, () -> (emulator, schedule, run kwargs)) for the codes a plain CPU run reaches."""


@pytest.mark.parametrize(("code", "case"), CASES, ids=[c for c, _ in CASES])
def test_a_bypassable_code_warns_runs_and_reports(code: str, case: Any) -> None:
    emulator, sched, kwargs = case()
    kwargs.setdefault("spec", REF)
    result = bypass(emulator, sched, {code}, observables=[density()], **kwargs)
    assert torch.isfinite(result.expectations["density"]).all()
    strict = Emulator(space="blockade", precision=emulator.options.precision)
    with pytest.raises(CapabilityError) as info:
        strict.run(sched, observables=[density()], **kwargs)
    assert isinstance(info.value, Refused)
    assert code in info.value.codes


def test_the_failed_cell_shows_its_measured_value_against_its_rule() -> None:
    sched = schedule(cq.Register.triangular(3, 3, 4.8), layout(GRADIENT))
    with pytest.warns(UnverifiedWarning) as caught:
        hatch().run(sched, spec=REF, observables=[density()])
    text = str(caught[0].message)
    assert "1.0022708198137997e-3" in text
    assert "1e-3" in text
    assert "measured 0.0010022708198137997 against the rule 0.001" in text


def test_the_unrun_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    run_square_unrun(monkeypatch)
    sched = schedule(cq.Register.rectangular(4, 6, 4.8), layout(GRADIENT))
    bypass(hatch(), sched, {"BLK_UNRUN"}, spec=REF, observables=[density()])
    with pytest.raises(CapabilityError, match=r"\[BLK_UNRUN\]"):
        Emulator(space="blockade").run(sched, spec=REF, observables=[density()])


def test_a_density_only_cell_reads_every_observable(monkeypatch: pytest.MonkeyPatch) -> None:
    real = env.allowed
    monkeypatch.setattr(env, "allowed", lambda *a: env.DENSITY if real(*a) == env.ALL else real(*a))
    result = bypass(
        hatch(), chain(8, sweep()), {"BLK_LEVEL"}, spec=REF, observables=EVERY[:3], shots=5
    )
    assert result.shots is not None
    assert "this cell was tested in densities only" in " ".join(result.report.notes)


def test_gradients_outside_class_f_and_of_other_observables() -> None:
    om = torch.tensor(OM, dtype=F64, requires_grad=True)
    swept = cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [0.0, om, om, 0.0]), cq.pwl([0.0, 4.0], [-40.0, DM])
    )
    result = bypass(hatch(), chain(8, swept), {"BLK_GRAD_CLASS"}, spec=REF, observables=[density()])
    (grad,) = torch.autograd.grad(result.expectations["density"].sum(), [om])
    assert torch.isfinite(grad)
    theta = torch.tensor(GRADIENT, dtype=F64, requires_grad=True)
    drive = layout([theta[i] for i in range(6)])
    result = bypass(
        hatch(), chain(8, drive), {"BLK_GRAD_OBS"}, spec=REF, observables=[correlation()]
    )
    (grad,) = torch.autograd.grad(result.expectations["correlation"].sum(), [theta])
    assert torch.isfinite(grad).all()
    loose = layout([theta[i] for i in range(6)])  # its Ω's first knot is 0, not a parameter
    t = torch.tensor(OM, dtype=F64, requires_grad=True)
    pinned = cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [t * 0, t, 10.0, 7.0, 0.0]), loose.detuning
    )
    result = bypass(
        hatch(), chain(8, pinned), {"BLK_GRAD_KNOTS"}, spec=REF, observables=[density()]
    )
    assert result.report.checkpointed


def test_the_cuda_codes_on_the_cpu(cuda: None) -> None:
    """BLK_CUDA and BLK_READOUT_CUDA: the decisions, on the CPU (contracts m17)."""
    result = bypass(hatch(), chain(8, sweep()), {"BLK_CUDA"}, spec=REF, observables=[density()])
    assert result.report.torch_device == "cpu"
    sched = chain(8, sweep())
    shape = env.recognise(sched.register.positions, None)
    checks = Checks(allow_unverified=True)
    assert env.allowed(shape, env.Program("a", drive=env.SWEEP), False, True, checks) == env.NONE
    _blockade_api._check_noise(T3, True, checks)
    assert [hit.code for hit in checks.close()] == ["BLK_CUDA", "BLK_READOUT_CUDA"]
    with pytest.raises(CapabilityError, match=r"\[BLK_READOUT_CUDA\].*\n\[BLK_CUDA\]"):
        Emulator(space="blockade").run(sched, spec=REF, observables=[density()], noise=T3)


def test_two_hits_give_one_warning_or_one_error() -> None:
    sched = chain(10, sweep())
    bypass(hatch(), sched, {"BLK_SIZE", "BLK_DT"}, spec=REF, observables=[density()], dt=0.01)
    with pytest.raises(CapabilityRefusal) as info:
        Emulator(space="blockade").run(sched, spec=REF, observables=[density()], dt=0.01)
    assert info.value.codes == ("BLK_DT", "BLK_SIZE")
    assert len(str(info.value).splitlines()) == 3  # DT, the register, the cell's size


# --- the continuations of contracts C3.2 (audit M4) ------------------------------------------


@pytest.mark.parametrize(
    ("label", "emulator", "register", "drive", "kwargs", "codes"),
    [
        ("a size outside the table", {}, cq.Register.chain(10, 4.8), sweep(), {}, {"BLK_SIZE"}),
        (
            "a cell outside CELLS",
            {},
            cq.Register.rectangular(2, 5, 4.8),
            constant(),
            {},
            {"BLK_SIZE", "BLK_CELL"},
        ),
        (
            "tri 3x3 class f",
            {},
            cq.Register.triangular(3, 3, 4.8),
            layout(GRADIENT),
            {},
            {"BLK_FAILED"},
        ),
        (
            "complex64 on the CPU",
            {"precision": "single"},
            cq.Register.chain(8, 4.8),
            sweep(),
            {},
            {"BLK_C64"},
        ),
        ("dt=0.01", {}, cq.Register.chain(8, 4.8), sweep(), {"dt": 0.01}, {"BLK_DT"}),
        (
            "a step inside a base outside the table",
            {},
            cq.Register.chain(10, 4.8),
            sweep(phase=cq.pwc([0.0, 2.0, 4.0], [0.0, 0.1])),
            {"dt": 0.01},
            {"BLK_SIZE", "BLK_DT"},
        ),
    ],
)
def test_every_continuation_runs_every_observable(
    label: str,
    emulator: dict[str, Any],
    register: cq.Register,
    drive: cq.GlobalDrive,
    kwargs: dict[str, Any],
    codes: set[str],
) -> None:
    n = len(register)
    every = [
        density(),
        correlation(),
        probabilities(),
        projector(["1" + "0" * (n - 1), "0" * n]),
    ]
    result = bypass(
        hatch(**emulator),
        schedule(register, drive),
        codes,
        spec=REF,
        observables=every,
        shots=20,
        seed=3,
        **kwargs,
    )
    got = result.expectations
    assert set(got) == {"density", "correlation", "probabilities", "projector"}
    assert got["density"].shape == (1, n)
    assert got["correlation"].shape == (1, n, n)
    assert got["probabilities"].shape == (1, 2**n)
    assert float(got["probabilities"].sum()) == pytest.approx(1.0, abs=1e-5)
    assert result.shots is not None
    assert result.shots[0].labels.shape == (20, n)
    if "dt" in kwargs:
        assert (result.report.dt, result.report.n_cells) == (0.01, 400)
        assert "10 ns cells (dt=0.01, not the tested 20 ns)" in " ".join(result.report.notes)


def test_a_step_inside_its_base_on_the_dts_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    """dt=0.01 puts class e's kick before cell 200 (2 µs), and the jump rule reads it there."""
    seen: list[dict[int, float]] = []
    real = engine.evolve

    def evolve(*args: Any, **kwargs: Any) -> Any:
        seen.append(dict(kwargs["kicks"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "evolve", evolve)
    stepped = sweep(phase=cq.pwc([0.0, 2.0, 4.0], [0.0, 0.1]))
    bypass(hatch(), chain(12, stepped), {"BLK_DT"}, spec=REF, observables=[density()], dt=0.01)
    assert seen == [{200: pytest.approx(0.1)}]
    with pytest.raises(CapabilityRefusal) as info:  # before the point of record: no warning
        hatch().run(chain(12, stepped), spec=REF, observables=[density()], dt=0.03)
    assert info.value.codes == ("BLK_DT_GRID", "BLK_DT")


def test_recognise_keeps_the_kings_selector() -> None:
    """Kings is tried only with blockade="kings", and then only kings (contracts C3.2)."""
    register = cq.Register.rectangular(2, 4, 4.8)
    for blockade, family in ((None, "square"), ("kings", "kings")):
        checks = Checks(allow_unverified=True)
        shape = env.recognise(register.positions, blockade, checks)
        assert (shape.family, shape.rows, shape.cols) == (family, 2, 4)
        assert [hit.code for hit in checks.close()] == ["BLK_SIZE"]
    tall = cq.Register.rectangular(4, 2, 5.6)
    assert env.recognise(tall.positions, "kings", Checks(allow_unverified=True)).spacing == 5.6
    tri = cq.Register.triangular(4, 3, 4.8)  # 4x3 isn't the tested 3x4
    assert env.recognise(tri.positions, None, Checks(allow_unverified=True)).name == "tri 4x3"
    with pytest.raises(CapabilityError, match=r"^\[BLK_REGISTER\]"):
        env.recognise(cq.Register.chain(1, 4.8).positions, None, Checks(allow_unverified=True))


def test_another_c6_classifies_with_the_tested_one_and_runs_with_its_own() -> None:
    spec = spec_with({"species.c6": 5.5e6})
    result = bypass(hatch(), chain(8, sweep()), {"BLK_C6"}, spec=spec, observables=[density()])
    tested = Emulator(space="blockade").run(chain(8, sweep()), spec=REF, observables=[density()])
    assert not torch.equal(result.expectations["density"], tested.expectations["density"])


def test_readout_errors_on_the_cpu_as_on_cuda(cuda: None) -> None:
    result = bypass(
        hatch(),
        chain(8, sweep()),
        {"BLK_CUDA", "BLK_READOUT_CUDA"},
        spec=REF,
        observables=[density()],
        noise=T3,
    )
    assert result.report.noise_used == ("spam.false_positive", "spam.false_negative")


def test_a_kings_step_inside_the_off_pair() -> None:
    """Class e off kings' first pair: the cell (BLK_CELL) and the base's hits stand, marked."""
    s = env.kings_scale(5.6, 1.4)
    stepped = sweep(1.4, s, cq.pwc([0.0, 2.0, 4.0], [0.0, 0.1]))
    register = cq.Register.rectangular(3, 3, 5.6)
    checks = Checks(allow_unverified=True)
    shape = env.recognise(register.positions, "kings", checks)
    program = env.classify(schedule(register, stepped), 0, shape, False, checks)
    assert env.allowed(shape, program, False, True, checks) == env.NONE
    hits = checks.close()
    assert [h.code for h in hits] == ["BLK_CUDA", "BLK_CELL", "BLK_SIZE", "BLK_CUDA"]
    assert hits[0].detail["inside"] == "class e"
    assert "inside" not in hits[1].detail


# --- exit 4: no change for tested cells ------------------------------------------------------

TESTED = [
    ("chain 8 sweep", None, cq.Register.chain(8, 4.8), sweep()),
    ("chain 8 constant", None, cq.Register.chain(8, 4.8), constant()),
    (
        "chain 12 step",
        None,
        cq.Register.chain(12, 4.8),
        sweep(phase=cq.pwc([0.0, 2.0, 4.0], [0.0, -0.2])),
    ),
    ("tri 3x3 sweep", None, cq.Register.triangular(3, 3, 4.8), sweep()),
    ("tri 3x4 class f", None, cq.Register.triangular(3, 4, 4.8), layout(GRADIENT)),
    ("square 3x4 sweep", None, cq.Register.rectangular(3, 4, 4.8), sweep()),
    ("kings 3x3 at 5.6", "kings", cq.Register.rectangular(3, 3, 5.6), constant(1.4)),
    (
        "kings 3x3 at 5.2",
        "kings",
        cq.Register.rectangular(3, 3, 5.2),
        sweep(2.2, env.kings_scale(5.2, 2.2)),
    ),
]


@pytest.mark.parametrize(
    ("label", "blockade", "register", "drive"), TESTED, ids=[t[0] for t in TESTED]
)
def test_a_tested_cell_is_bitwise_the_same_and_verified(
    label: str, blockade: str | None, register: cq.Register, drive: cq.GlobalDrive
) -> None:
    sched = schedule(register, drive)
    n = len(register)
    every = [density(), correlation(), probabilities(), projector(["1" * n])]
    strict = Emulator(space="blockade", blockade=blockade)
    unverified = Emulator(space="blockade", blockade=blockade, unverified=REASON)
    a = strict.run(sched, spec=REF, observables=every, shots=50, seed=11, noise=T3)
    b = unverified.run(sched, spec=REF, observables=every, shots=50, seed=11, noise=T3)
    for name in a.expectations:
        assert torch.equal(a.expectations[name], b.expectations[name]), name
    assert a.shots is not None
    assert b.shots is not None
    assert (a.shots[0].labels == b.shots[0].labels).all()
    for report in (a.report, b.report):
        assert (report.verified, report.bypassed, report.reason) == (True, (), None)
    assert a.report.notes == b.report.notes
    assert unverified.last_report is b.report


def test_a_tested_gradient_is_bitwise_the_same() -> None:
    def gradient(emulator: Emulator) -> torch.Tensor:
        theta = torch.tensor(GRADIENT, dtype=F64, requires_grad=True)
        drive = layout([theta[i] for i in range(6)])
        value = emulator.run(chain(8, drive), spec=REF, observables=[density()])
        (grad,) = torch.autograd.grad(value.expectations["density"].sum(), [theta])
        return grad

    assert torch.equal(
        gradient(Emulator(space="blockade")), gradient(Emulator(space="blockade", unverified="x"))
    )
