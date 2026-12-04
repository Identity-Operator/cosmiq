"""`Emulator(space="blockade")` (Stage 6b, contracts §B): the options and requests it refuses,
runs on small allowed cells, and the subspace against the full space on them (a slice of exit
B3.3, which runs on the CPU box at every family's N <= 12)."""

import re
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import CapabilityError, FormatError
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    NoiseModel,
    _blockade_api,
    _blockade_envelope,
    correlation,
    density,
    diagonal,
    probabilities,
    projector,
)
from cosmiq.emulator import _blockade as engine
from reference._schedules import spec_with

REF = get("cosmiq-ref-1")
OM, DM = _blockade_envelope.OMEGA_MAX, _blockade_envelope.DELTA_MAX
F64 = torch.float64
BLOCKADE = Emulator(space="blockade")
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


def schedule(register: cq.Register, drive: cq.GlobalDrive) -> cq.Schedule:
    return cq.Schedule.from_drive(register, cq.Drive(drive))


def chain(n: int, drive: cq.GlobalDrive) -> cq.Schedule:
    return schedule(cq.Register.chain(n, 4.8), drive)


def kings(spacing: float, drive: cq.GlobalDrive, rows: int = 3, cols: int = 3) -> cq.Schedule:
    return schedule(cq.Register.rectangular(rows, cols, spacing), drive)


def tvd(p: torch.Tensor, q: torch.Tensor) -> float:
    return 0.5 * float((p - q).abs().sum())


def nn(corr: torch.Tensor, edges: list[tuple[int, int]]) -> torch.Tensor:
    return torch.stack([corr[0, i, j] for i, j in edges])


# --- the options ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"space": "subspace"}, FormatError, "space must be one of full, blockade"),
        ({"blockade": "kings"}, FormatError, "blockade= is for space='blockade'"),
        ({"space": "blockade", "blockade": "diagonal"}, FormatError, "blockade must be None or"),
        ({"space": "blockade", "method": "split"}, CapabilityError, "method must be 'auto'"),
        ({"space": "blockade", "backend": "torch-ref"}, CapabilityError, "backend must be"),
        ({"space": "blockade", "gradient": "adjoint"}, CapabilityError, "gradient must be"),
        ({"space": "blockade", "tol": 1e-9}, CapabilityError, "so no tol="),
        ({"space": "blockade", "samples_only": True}, CapabilityError, "samples-only mode"),
    ],
)
def test_the_options_it_refuses(kwargs: dict[str, Any], error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        Emulator(**kwargs)


def test_max_memory_is_the_memory_guards_budget() -> None:
    """Stage 6c-1 (contracts C7, D75): an unverified blockade emulator takes max_memory=, its
    memory guard's budget; a strict one refuses it, as in 6b (re-check N1)."""
    hatch = Emulator(space="blockade", max_memory=10**9, unverified="a study")
    assert hatch.options.max_memory == 10**9
    with pytest.raises(CapabilityError, match=r"so no max_memory="):
        Emulator(space="blockade", max_memory=10**9)


def test_its_repr() -> None:
    assert "space=" not in repr(Emulator())
    text = repr(Emulator(space="blockade", blockade="kings", gradient="checkpoint"))
    assert "space='blockade'" in text
    assert "blockade='kings'" in text


# --- the requests it refuses ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"keep_state": True}, "keep_state and initial= are refused"),
        ({"initial": torch.zeros(256, dtype=torch.complex128)}, "keep_state and initial="),
        ({"dt": 0.004}, "dt must be None or 0.02"),
        ({"noise": "hardware"}, "noise='hardware' is refused"),
        ({"noise": "device"}, r"this noise also has .*filling.vacancy_probability"),
        ({"observables": [diagonal(lambda b: b.sum(1).double())]}, "diagonal\\(\\) weights"),
    ],
)
def test_requests_it_refuses(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(CapabilityError, match=match):
        BLOCKADE.run(chain(8, sweep()), spec=REF, **kwargs)


def test_t3_readout_is_refused_on_cuda() -> None:
    """The GPU session ran no readout errors, so T3 on CUDA is refused (checked without CUDA)."""
    _blockade_api._check_noise(NoiseModel.none(), True)
    _blockade_api._check_noise(T3, False)
    with pytest.raises(
        CapabilityError,
        match=r"readout errors in space='blockade' were tested on the CPU, not on CUDA",
    ):
        _blockade_api._check_noise(T3, True)


def test_the_cuda_refusals_through_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """The named refusals on CUDA, in complex128 and complex64, through Emulator.run (fix audit
    M1 and m6), on a machine without CUDA: the constructor's device check is mocked, and every
    one of these refusals comes before anything runs on the device."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    double = Emulator(device="cuda", space="blockade")
    single = Emulator(device="cuda", space="blockade", precision="single")
    square = cq.Register.rectangular(4, 6, 4.8)
    with pytest.raises(
        CapabilityError, match=r"^\[BLK_CUDA\] the sweep \(class a\) on square 4x6 is refused on "
    ):
        double.run(schedule(square, sweep()), spec=REF, observables=[density()])
    stepped = sweep(phase=cq.pwc([0.0, 2.0, 4.0], [0.0, 0.1]))
    with pytest.raises(
        CapabilityError, match=r"^\[BLK_CUDA\] one phase step \(class e\) on square 4x6 runs"
    ):
        double.run(schedule(square, stepped), spec=REF, observables=[density()])
    with pytest.raises(
        CapabilityError, match=r"on CUDA it was tested only inside the constant drive \(class b\)"
    ):
        double.run(chain(24, stepped), spec=REF, observables=[density()])
    gradient = layout([OM, 10.0, 7.0, -40.0, 36.5, 113.0])
    tri = cq.Register.triangular(3, 3, 4.8)
    for emulator in (double, single):
        with pytest.raises(
            CapabilityError, match=r"on tri 3x3 is refused: .*densities missed the 1e-3 rule"
        ):
            emulator.run(schedule(tri, gradient), spec=REF, observables=[density()])
        with pytest.raises(CapabilityError, match=r"on square 4x6 is refused: its Jacobians"):
            emulator.run(schedule(square, gradient), spec=REF, observables=[density()])


def test_seeds_and_devices() -> None:
    with pytest.raises(FormatError, match="seed must be a whole number"):
        BLOCKADE.run(chain(8, sweep()), spec=REF, seed=-1)
    with pytest.raises(CapabilityError, match=r"tested with C6 = 5420158\.53"):
        BLOCKADE.run(chain(8, sweep()), spec=spec_with({"species.c6": 862690.0}))


def test_the_regime_check_and_the_jump_rule_refuse() -> None:
    hot = layout([3.4, 3.4, 3.4, -99.0, 25.5, 25.5])
    with pytest.raises(CapabilityError, match=r"regime check fails: min G/\(Ω·w\) = 8.79"):
        Emulator(space="blockade", blockade="kings").run(kings(4.8, hot, 3, 4), spec=REF)
    s = _blockade_envelope.kings_scale(4.8, 3.4)
    stepped = sweep(3.4, s, cq.pwc([0.0, 2.0, 4.0], [0.0, 0.3]))
    with pytest.raises(CapabilityError, match=r"step of \+0.3 rad fails the jump rule"):
        Emulator(space="blockade", blockade="kings").run(kings(4.8, stepped, 3, 4), spec=REF)


def test_every_rows_checks_come_before_any_row_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A batch whose row 1 fails the regime check, or the jump rule, is refused before row 0
    evolves (M5): the checks come first for every row."""
    ran: list[int] = []
    real = engine.evolve

    def evolve(*args: Any, **kwargs: Any) -> Any:
        ran.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "evolve", evolve)  # the module _blockade_api runs
    emulator = Emulator(space="blockade", blockade="kings")
    late = torch.tensor([0.0, 25.5], dtype=F64)
    hot = layout([3.4, 3.4, 3.4, -99.0, late, late])
    with pytest.raises(CapabilityError, match=r"^\[BLK_REGIME\] batch row 1: the regime check"):
        emulator.run(kings(4.8, hot, 3, 4), spec=REF)
    s = _blockade_envelope.kings_scale(4.8, 3.4)
    steps = torch.tensor([[0.0, 0.05], [0.0, 0.3]], dtype=F64)
    stepped = sweep(3.4, s, cq.pwc([0.0, 2.0, 4.0], steps))
    with pytest.raises(
        CapabilityError, match=r"^\[BLK_JUMP\] batch row 1: the phase step of \+0.3"
    ):
        emulator.run(kings(4.8, stepped, 3, 4), spec=REF)
    assert ran == []
    emulator.run(kings(4.8, layout([3.4, 3.4, 3.4, -99.0, 0.0, 0.0]), 3, 4), spec=REF)
    assert ran == [1]


def test_gradients_are_for_class_f_densities_only() -> None:
    om = torch.tensor(OM, dtype=F64, requires_grad=True)
    drive = layout([om, 10.0, 7.0, -40.0, 36.5, 113.0])
    with pytest.raises(CapabilityError, match="tested for final densities only"):
        BLOCKADE.run(chain(8, drive), spec=REF, observables=[correlation()])
    swept = cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [0.0, om, om, 0.0]), cq.pwl([0.0, 4.0], [-40.0, DM])
    )
    with pytest.raises(CapabilityError, match=r"not on the sweep \(class a\)"):
        BLOCKADE.run(chain(8, swept), spec=REF, observables=[density()])
    eps = torch.tensor(0.02, dtype=F64, requires_grad=True)
    noise = NoiseModel({"spam.false_positive": eps})
    with pytest.raises(CapabilityError, match="not the readout errors"):
        BLOCKADE.run(chain(8, sweep()), spec=REF, observables=[density()], noise=noise)
    with torch.no_grad():  # no gradient asked: a forward run of class a
        BLOCKADE.run(chain(8, swept), spec=REF, observables=[density()])


def test_a_density_only_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_blockade_envelope, "allowed", lambda *_: _blockade_envelope.DENSITY)
    with pytest.raises(
        CapabilityError, match=r"tested in densities only \(.*\); fix: ask for density"
    ):
        BLOCKADE.run(chain(8, sweep()), spec=REF, observables=[correlation()])
    with pytest.raises(CapabilityError, match=r"^\[BLK_LEVEL\] shots: this cell"):
        BLOCKADE.run(chain(8, sweep()), spec=REF, observables=[density()], shots=10)
    result = BLOCKADE.run(chain(8, sweep()), spec=REF, observables=[density()])
    assert "this cell was tested in densities only" in " ".join(result.report.notes)


# --- runs, and the full space beside them ----------------------------------------------------


def test_a_chain_sweep_against_the_full_space() -> None:
    wanted = [density(), correlation(), probabilities(), projector(["10101010", "01010101"])]
    sched = chain(8, sweep())
    result = BLOCKADE.run(sched, spec=REF, observables=wanted, noise=T3, shots=500, seed=7)
    full = Emulator().run(sched, spec=REF, observables=wanted, noise=T3)
    got, ref = result.expectations, full.expectations
    assert float((got["density"] - ref["density"]).abs().max()) < 1e-3
    edges = [(i, i + 1) for i in range(7)]
    assert float((nn(got["correlation"], edges) - nn(ref["correlation"], edges)).abs().max()) < 1e-3
    assert tvd(got["probabilities"], ref["probabilities"]) < 1e-2
    assert result.probabilities() is got["probabilities"]
    p = got["probabilities"][0]
    pair = p[int("10101010", 2)] + p[int("01010101", 2)]
    torch.testing.assert_close(got["projector"][0], pair, atol=1e-14, rtol=0)
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-12)
    shots = result.shots
    assert shots is not None
    assert shots[0].labels.shape == (500, 8)
    assert shots[0].seed == 7
    report = result.report
    assert (report.method, report.dtype, report.dt, report.n_cells) == (
        "blockade",
        "complex128",
        0.02,
        200,
    )
    assert report.error_estimate is None
    assert report.noise_used == ("spam.false_positive", "spam.false_negative")
    notes = " ".join(report.notes)
    assert "space='blockade' on chain 8, the sweep (class a)" in notes
    assert _blockade_api.NO_ESTIMATE in notes
    assert "the blockade graph's pairs (diagonals included on kings)" in notes
    assert "the other pairs are not claimed" in notes
    assert "projector(): not claimed" in notes
    assert "interpolation" not in notes
    assert report.seed == 7


def test_kings_and_a_phase_step_against_the_full_space() -> None:
    emulator = Emulator(space="blockade", blockade="kings")
    stepped = constant(3.4, cq.pwc([0.0, 2.0, 4.0], [0.0, -0.3]))
    for sched in (kings(5.6, constant(1.4)), kings(4.8, stepped, 3, 4)):
        got = emulator.run(sched, spec=REF, observables=[density(), probabilities()])
        # Piecewise-constant programs: the full space's 20 ns cells are exact (only its tol).
        full = Emulator().run(sched, spec=REF, dt=0.02, observables=[density(), probabilities()])
        diff = got.expectations["density"] - full.expectations["density"]
        assert float(diff.abs().max()) < 1e-3
        assert tvd(got.expectations["probabilities"], full.expectations["probabilities"]) < 1e-2


def test_a_batch() -> None:
    om = torch.tensor([0.0, OM], dtype=F64)
    de = torch.tensor([-40.0, 0.0], dtype=F64)
    drive = cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [om, OM, OM, om]), cq.pwl([0.0, 4.0], [de, -de * DM / 40.0])
    )
    result = BLOCKADE.run(
        chain(8, drive), spec=REF, observables=[density()], trajectories=5, shots=3
    )
    assert result.expectations["density"].shape == (2, 8)
    assert result.report.seed is not None  # drawn for the shots
    assert result.shots is not None
    assert len(result.shots) == 2
    notes = " ".join(result.report.notes)
    assert "interpolation" not in notes
    assert "20 ns cells (not the device's 4 ns clock)" in notes
    assert "the sweep (class a), the constant drive (class b)" in notes
    assert "trajectories=5 ignored" in notes
    single = BLOCKADE.run(chain(8, constant()), spec=REF, observables=[density()])
    torch.testing.assert_close(single.expectations["density"][0], result.expectations["density"][1])


def test_chains_run_only_at_their_tested_lengths(monkeypatch: pytest.MonkeyPatch) -> None:
    """D67 drops D65's in-between chain sizes: a chain runs only at a length round 5 ran, on the
    CPU, on CUDA and in complex64 (the device check mocked: the refusal comes first)."""
    tested = "takes chains of 8, 12, 16, 20, 24 or 28 atoms (Register.chain; no lengths in between)"
    for n in (9, 26):
        with pytest.raises(CapabilityError, match=re.escape(tested)):
            BLOCKADE.run(chain(n, constant()), spec=REF, observables=[density()])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    double = Emulator(device="cuda", space="blockade")
    for emulator in (double, Emulator(device="cuda", space="blockade", precision="single")):
        with pytest.raises(CapabilityError, match=re.escape(tested)):
            emulator.run(chain(26, constant()), spec=REF, observables=[density()])


def test_a_class_f_gradient_matches_finite_differences() -> None:
    """A slice of exit B3.2 (autograd against finite differences of the production code)."""
    base = [13.0, 10.0, 7.0, -40.0, 36.5, 100.0]
    theta = torch.tensor(base, dtype=F64, requires_grad=True)
    weights = torch.linspace(-1.0, 1.0, 8, dtype=F64)

    def loss(values: Any) -> torch.Tensor:
        drive = layout([values[i] for i in range(6)])
        result = BLOCKADE.run(chain(8, drive), spec=REF, observables=[density()])
        return result.expectations["density"][0] @ weights

    (grad,) = torch.autograd.grad(loss(theta), [theta])
    h = 1e-4
    for i in (0, 4):
        up, down = list(base), list(base)
        up[i] += h
        down[i] -= h
        with torch.no_grad():
            fd = (loss(up) - loss(down)) / (2 * h)
        assert float(grad[i]) == pytest.approx(float(fd), rel=1e-5, abs=1e-9)
    checked = BLOCKADE.run(chain(8, layout(list(theta))), spec=REF, observables=[density()])
    assert checked.report.checkpointed
    assert checked.report.gradient_mode == "checkpoint"
    frozen = Emulator(space="blockade", gradient="none")
    run = frozen.run(chain(8, layout(list(theta))), spec=REF, observables=[density()])
    assert not run.expectations["density"].requires_grad
    assert np.isfinite(run.expectations["density"].numpy()).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_complex64_on_cuda_at_its_smallest_cell() -> None:
    """chain 24 sweep, complex64 against complex128 on CUDA (round 5: 1.4e-6; rule 1e-4)."""
    sched = chain(24, sweep())
    single = Emulator(device="cuda", space="blockade", precision="single")
    double = Emulator(device="cuda", space="blockade")
    a = single.run(sched, spec=REF, observables=[density()])
    b = double.run(sched, spec=REF, observables=[density()])
    assert a.report.dtype == "complex64"
    assert a.report.peak_memory is not None
    diff = (a.expectations["density"] - b.expectations["density"]).abs().max()
    assert float(diff) < 1e-4
