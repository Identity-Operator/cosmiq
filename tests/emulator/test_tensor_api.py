"""`Emulator(space="tensor")` (Stage 8.2, contracts B2-B3, exit E7): every TN_* code raised at
its site, the cells as data, the report, and one real run against the full space."""

import dataclasses
import pickle
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError
from cosmiq._errors import Refused
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    _tensor,
    _tensor_api,
    _tensor_tdvp,
    correlation,
    density,
    diagonal,
    probabilities,
    projector,
)
from cosmiq.emulator import _tensor_cells as cells
from cosmiq.emulator._report import TensorReport

F64 = torch.float64
REF = get("cosmiq-ref-1")
OM, DM = cells.OMEGA_MAX, cells.DELTA_MAX
TENSOR = Emulator(space="tensor")


def layout(theta: Any, phase: Any = 0.0) -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [0.0, theta[0], theta[1], theta[2], 0.0]),
        cq.pwl([0.0, 2.0, 4.0], list(theta[3:])),
        phase,
    )


def sweep(omega: Any = OM) -> cq.GlobalDrive:
    """Blockade class a's layout (4 Ω and 2 Δ knots): the same function of time as SWEEP."""
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [0.0, omega, omega, 0.0]), cq.pwl([0.0, 4.0], [-40.0, DM])
    )


def constant(omega: Any = OM) -> cq.GlobalDrive:
    return cq.GlobalDrive(cq.constant(4.0, omega), cq.constant(4.0, 0.0))


def chain(n: int, drive: cq.GlobalDrive, spacing: float = 4.8) -> cq.Schedule:
    return cq.Schedule.from_drive(cq.Register.chain(n, spacing), cq.Drive(drive))


def refused(code: str, call: Any, match: str | None = None) -> Refused:
    with pytest.raises(Refused) as info:
        call()
    assert info.value.codes == (code,)
    if match is not None:
        assert match in str(info.value), str(info.value)
    return info.value


def run(schedule: cq.Schedule, emulator: Emulator = TENSOR, **kw: Any) -> Any:
    kw.setdefault("observables", [density()])
    return emulator.run(schedule, spec=REF, **kw)


@dataclasses.dataclass
class Fake:
    """`_tensor_tdvp.evolve` stubbed: |g…g⟩, differentiable in Ω, with chosen diagnostics."""

    residual: float = 0.0
    calls: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def __call__(self, mpo: Any, omega: torch.Tensor, delta: torch.Tensor, **kw: Any) -> Any:
        self.calls.append(kw)
        mps = _tensor.product(len(mpo.sites))
        mps[0] = mps[0] * (1.0 + 0.0 * omega.sum() + 0.0 * delta.sum())
        stats = _tensor_tdvp.Stats(discarded=1e-9, max_bond=7, residual=self.residual)
        return mps, _tensor_tdvp.Trace([]), stats


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Fake:
    stub = Fake()
    monkeypatch.setattr(_tensor_tdvp, "evolve", stub)
    return stub


# --- the cells as data ------------------------------------------------------------------------


def test_the_cells_are_the_contracts() -> None:
    assert cells.SIZES == (8, 12, 16)  # 20-32 tripped the guard at χ = 32; B at 8 missed E1
    assert set(cells.GRADIENT) == set(cells.SIZES)
    assert cells.reach(20) == 19
    assert ("B", 8) not in cells.FORWARD
    assert cells.SWEEP[4] == pytest.approx(36.548667764616276, abs=1e-12)
    assert not cells.in_envelope(cells.SWEEP)  # Δ(4) = 113.097 > 113: a tested program instead
    assert all(cells.in_envelope(cells.TESTED[name]) for name in ("r1", "r2", "r3"))
    assert cells.tested_name(tuple(x + 5e-10 for x in cells.TESTED["r2"])) == "r2"
    assert cells.tested_name(tuple(x + 2e-9 for x in cells.TESTED["r2"])) is None
    assert cells.allows(cells.ENVELOPE, None, cells.TESTED["r3"])
    assert not cells.allows(cells.ENVELOPE, None, None)
    assert not cells.allows(frozenset({"sweep"}), None, cells.TESTED["r3"])
    assert "sweep" in cells.listed(frozenset({"sweep"}))
    assert "rad/µs" in cells.listed(cells.ENVELOPE)
    assert cells.knots_layout((0.0, 2.0, 4.0 + 1e-10), cells.DELTA_TIMES)
    assert not cells.knots_layout((0.0, 4.0), cells.DELTA_TIMES)


@pytest.mark.parametrize("program", ["r1", "sweep", None])
def test_the_drive_is_the_schedules_samples(program: str | None) -> None:
    theta = None if program is None else cells.TESTED[program]
    s = chain(8, constant() if theta is None else layout(theta)).sample(0.02)
    omega, delta = cells.drive(theta)
    assert torch.allclose(omega, s.amplitude[0], atol=1e-12, rtol=0)
    assert torch.allclose(delta, s.detuning[0], atol=1e-12, rtol=0)
    knots = torch.tensor(cells.TESTED["r2"], dtype=F64, requires_grad=True)
    om, _ = cells.drive(tuple(knots))
    assert om.requires_grad


def test_the_held_out_draws_are_fixed_and_in_range() -> None:
    draws = [cells.held_out(seed) for seed in cells.HELD_OUT_SEEDS]
    assert cells.HELD_OUT_SEEDS == (828001, 828002)
    assert draws[0] != draws[1]
    assert draws[0] == cells.held_out(828001)
    assert all(len(d) == 6 and cells.in_envelope(d) for d in draws)


# --- construction -----------------------------------------------------------------------------


def test_the_constructor_takes_the_tested_options_only(fake: Fake) -> None:
    assert Emulator(space="tensor", bond_dim=32).bond_dim == 32
    assert run(chain(8, sweep()), Emulator(space="tensor", bond_dim=32)) is not None
    for bad in (16, 128, True, "32"):
        refused("TN_BOND", lambda bad=bad: Emulator(space="tensor", bond_dim=bad))
    wide = Emulator(space="tensor", bond_dim=64)  # χ = 64 is N = 16's (revision 2, D95)
    refused("TN_BOND", lambda: run(chain(8, sweep()), wide), "bond_dim 32 at N = 8, not 64")
    tensor = run(chain(16, sweep()), wide).report.tensor
    assert tensor is not None
    assert tensor.bond_dim == 64
    assert (cells.bond(12), cells.bond(16)) == (32, 64)
    with pytest.raises(FormatError, match="bond_dim= is for space='tensor'"):
        Emulator(bond_dim=32)
    refused("TN_PRECISION", lambda: Emulator(space="tensor", precision="single"))
    for kw in (
        {"method": "split"},
        {"backend": "torch-kron"},
        {"tol": 1e-6},
        {"max_memory": 1 << 30},
        {"gradient": "adjoint"},
        {"samples_only": True},
    ):
        refused("TN_OPTIONS", lambda kw=kw: Emulator(space="tensor", **kw))
    emulator = Emulator(space="tensor", bond_dim=32, gradient="checkpoint")
    assert "space='tensor'" in repr(emulator)
    assert "bond_dim=32" in repr(emulator)
    copy = pickle.loads(pickle.dumps(emulator))  # noqa: S301 (our own object)
    assert (copy.space, copy.bond_dim) == ("tensor", 32)
    state = emulator.__getstate__()
    del state["bond_dim"]  # a pickle from before space="tensor"
    old = Emulator.__new__(Emulator)
    old.__setstate__(state)
    assert old.bond_dim is None


# --- the request ------------------------------------------------------------------------------


def test_the_request_is_density_and_correlation_in_expectation_only() -> None:
    s = chain(8, sweep())
    refused("TN_OPTIONS", lambda: run(s, keep_state=True), "no keep_state")
    refused("TN_OPTIONS", lambda: run(s, initial=torch.ones(256, dtype=torch.complex128)))
    refused("TN_LEVEL", lambda: run(s, shots=10), "not shots")
    for o in (probabilities(), diagonal([1.0] * 256), projector("10101010")):
        refused("TN_LEVEL", lambda o=o: run(s, observables=[o]))
    refused("TN_NOISE", lambda: run(s, noise="device"), "noise='device'")
    refused("TN_NOISE", lambda: run(s, trajectories=5), "trajectories=")
    refused("TN_DT", lambda: run(s, dt=0.004), "not 0.004")
    with pytest.raises(FormatError, match="seed must be"):
        run(s, seed=-1)


def test_the_cpu_only() -> None:
    s = chain(8, sweep())
    emulator = Emulator(space="tensor")
    emulator.device = torch.device("cuda")
    refused("TN_DEVICE", lambda: run(s, emulator), "not on cuda")
    emulator.device = torch.device("mps")
    refused("API_MPS", lambda: run(s, emulator))


def test_the_register_is_a_tested_chain() -> None:
    refused("TN_REGISTER", lambda: run(chain(8, sweep(), 5.0)), "µm from it")
    tri = cq.Schedule.from_drive(cq.Register.triangular(3, 4, 4.8), cq.Drive(sweep()))
    refused("TN_REGISTER", lambda: run(tri))
    positions = np.stack([4.8 * np.arange(8.0), np.zeros(8)], 1)
    refused("TN_REGISTER", lambda: _tensor_api.check_register(positions, 1.0), "C6 is 1.0")
    assert _tensor_api.check_register(positions + 0.004, cells.C6) == 8
    for n in (10, 20, 24, 28, 32, 48):
        refused("TN_SIZE", lambda n=n: run(chain(n, sweep())), f"has {n} atoms")


# --- the programs and their cells -------------------------------------------------------------


def test_the_drive_is_global_with_no_phase() -> None:
    local = cq.LocalDetuning([1.0] * 8, cq.constant(4.0, -10.0))
    s = cq.Schedule.from_drive(cq.Register.chain(8, 4.8), cq.Drive(sweep(), local))
    refused("TN_DRIVE", lambda: run(s), "local detuning")
    refused("TN_DRIVE", lambda: run(chain(8, layout(cells.TESTED["r1"], 0.1))), "phase isn't 0")


def test_the_programs_are_classes_a_and_b() -> None:
    schedule = chain(8, layout(cells.TESTED["r1"]))
    amplitude = schedule.channels["amplitude"]
    stairs = dataclasses.replace(amplitude, kind="pwc", values=amplitude.values[:, :4])
    pwc = dataclasses.replace(schedule, channels={**schedule.channels, "amplitude": stairs})
    refused("TN_PROGRAM", lambda: _tensor_api.classify(pwc, 0), "piecewise linear")
    short = cq.GlobalDrive(cq.constant(3.0, OM), cq.constant(3.0, 0.0))
    refused("TN_PROGRAM", lambda: run(chain(8, short)), "lasts 3 µs")
    other = cq.GlobalDrive(cq.constant(4.0, 10.0), cq.constant(4.0, 0.0))
    refused("TN_PROGRAM", lambda: run(chain(8, other)), "isn't class A or B")
    swept = _tensor_api.classify(chain(8, sweep()), 0)
    assert (swept.kind, swept.name) == ("A", "sweep")
    assert swept.theta == pytest.approx(cells.SWEEP)
    assert _tensor_api.classify(chain(8, constant()), 0) == _tensor_api.Program(
        "B", "constant", None
    )
    point = (12.0, 9.0, 7.0, -40.0, 30.0, 100.0)
    assert _tensor_api.classify(chain(8, layout(point)), 0).name is None


def test_each_program_runs_only_in_its_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cells, "FORWARD", {("A", 8): frozenset({"sweep"})})
    refused("TN_PROGRAM", lambda: run(chain(8, constant())), "class B is claimed at N = , not 8")
    refused("TN_PROGRAM", lambda: run(chain(8, layout(cells.TESTED["r1"]))), "for sweep")
    monkeypatch.undo()
    outside = (OM, OM, 16.0, -40.0, 36.5, 113.0)
    refused("TN_PROGRAM", lambda: run(chain(8, layout(outside))), "any knots in Ω")
    two = cq.Schedule.from_drive(
        cq.Register.chain(8, 4.8),
        cq.Drive(layout(torch.tensor([cells.TESTED["r1"], outside], dtype=F64).T)),
    )
    refused("TN_PROGRAM", lambda: run(two), "batch row 1: ")


def grad_theta(base: tuple[float, ...]) -> torch.Tensor:
    return torch.tensor(base, dtype=F64, requires_grad=True)


def test_gradients_only_in_the_gradient_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    om = torch.tensor(OM, dtype=F64, requires_grad=True)
    refused("TN_GRAD", lambda: run(chain(12, constant(om))), "class A only")
    theta = grad_theta(cells.SWEEP)
    monkeypatch.setattr(cells, "GRADIENT", {8: cells.ENVELOPE})
    refused("TN_GRAD", lambda: run(chain(12, layout(theta))), "claimed at N = 8")
    monkeypatch.undo()
    theta = grad_theta(cells.TESTED["r1"])
    refused("TN_GRAD", lambda: run(chain(8, layout(theta)), observables=[correlation()]))
    zero = torch.tensor(0.0, dtype=F64, requires_grad=True)
    refused("TN_GRAD", lambda: run(chain(8, layout(theta, zero))), "the phase")
    refused("TN_GRAD", lambda: run(chain(8, sweep(om))), "layout itself")
    loose = layout([theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]])
    loose = cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [zero, theta[0], theta[1], theta[2], 0.0]),
        loose.detuning,
    )
    refused("TN_GRAD", lambda: run(chain(8, loose)), "knot(s) [0]")
    monkeypatch.setattr(cells, "GRADIENT", {8: frozenset({"sweep"})})
    refused("TN_GRAD", lambda: run(chain(8, layout(theta))), "gradients are claimed for sweep")


# --- runs, with the engine stubbed ------------------------------------------------------------


def test_a_forward_run_reports_its_cell(fake: Fake) -> None:
    result = run(chain(12, sweep()), observables=[density(), correlation()], seed=3)
    assert result.expectations["density"].shape == (1, 12)
    assert result.expectations["correlation"].shape == (1, 12, 12)
    report = result.report
    tensor = report.tensor
    assert isinstance(tensor, TensorReport)
    assert (tensor.space, tensor.bond_dim, tensor.interaction_range) == ("tensor", 32, 11)
    assert (tensor.max_bond_used, tensor.discarded_weight) == (7, (1e-9,))
    assert tensor.cells == ((12, "A", "sweep"),)
    assert tensor.n_sub == _tensor_tdvp.N_SUB == report.n_sub
    assert tensor.dropped_tail_rad_per_us == 0.0
    assert (report.method, report.dtype, report.n_cells, report.dt) == (
        "tdvp",
        "complex128",
        200,
        0.02,
    )
    assert (report.seed, report.verified, report.checkpointed, report.gradient_mode) == (
        3,
        True,
        False,
        None,
    )
    assert _tensor_api.DIAGNOSTIC in report.notes
    assert "tensor: bond_dim 32 (largest used 7)" in str(report)
    assert fake.calls[0] == {"dt": 0.02, "chi": 32, "checkpointed": False}
    assert TENSOR.last_report is report


def test_a_batch_runs_row_by_row(fake: Fake) -> None:
    thetas = torch.tensor([cells.TESTED["r1"], cells.TESTED["r3"]], dtype=F64).T
    s = cq.Schedule.from_drive(cq.Register.chain(12, 4.8), cq.Drive(layout(thetas)))
    report = run(s).report
    assert report.tensor is not None
    assert report.tensor.cells == ((12, "A", "r1"), (12, "A", "r3"))
    assert len(fake.calls) == 2


def test_a_gradient_run_is_checkpointed(fake: Fake) -> None:
    theta = grad_theta(cells.TESTED["r2"])
    result = run(chain(12, layout(theta)))
    assert result.expectations["density"].requires_grad
    assert fake.calls[0]["checkpointed"] is True
    assert (result.report.checkpointed, result.report.gradient_mode) == (True, "checkpoint")
    with torch.no_grad():
        assert not run(chain(12, layout(theta))).expectations["density"].requires_grad
    none = Emulator(space="tensor", gradient="none")
    assert not run(chain(12, layout(theta)), none).expectations["density"].requires_grad


def test_a_lanczos_stop_above_its_residual_is_noted(fake: Fake) -> None:
    fake.residual = 1e-9
    report = run(chain(8, sweep())).report
    assert report.tensor is not None
    assert report.tensor.lanczos_residual == 1e-9
    assert any("stopped at m = 40" in note for note in report.notes)


# --- the paths that refuse it -----------------------------------------------------------------


def test_the_paths_refuse_it() -> None:
    from cosmiq.remote._build import refuse_blockade

    data: Any = None  # refused before the document is read
    refused("TN_PATH", lambda: TENSOR.vjp(data, [density()], {}), "Emulator.vjp")
    refused("TN_PATH", lambda: refuse_blockade(TENSOR), "a session's job")


def test_the_pennylane_device_refuses_it() -> None:
    pytest.importorskip("pennylane")
    from cosmiq.pennylane import _device

    refused("TN_PATH", lambda: _device._emulator(TENSOR), "the PennyLane device")


# --- one real run -----------------------------------------------------------------------------


def test_a_real_run_agrees_with_the_full_space() -> None:
    """A wiring check at N = 8 on the sweep (exit E1 is the record): densities and
    correlations against the full space's Krylov on the same 20 ns cells."""
    s = chain(8, sweep())
    ours = run(s, observables=[density(), correlation()])
    full = Emulator(method="krylov", tol=1e-10).run(
        s, spec=REF, dt=0.02, observables=[density(), correlation()]
    )
    for name in ("density", "correlation"):
        gap = float((ours.expectations[name] - full.expectations[name]).abs().max())
        assert gap <= 1e-5, (name, gap)
    report = ours.report
    assert report.tensor is not None
    assert report.tensor.discarded_weight[0] < 1e-6
    assert 1 < report.tensor.max_bond_used <= 16
