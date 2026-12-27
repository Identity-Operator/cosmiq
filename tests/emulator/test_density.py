"""`method="density_matrix"` (Stage 6a, contracts §A1): the surface and its refusals; rho against
the dense Lindblad reference (exit A4.1) and against |ψ⟩⟨ψ| from `split` (A4.2); the channels,
the losses, the classical rows and the readout; error control and memory; gradients (A4.4), by
the engine's adjoint on `rust` (backend "auto") and by autograd on torch-kron and torch-ref. The
trajectories comparison (A4.3) is a separate benchmark script, too heavy for the gate; its small
case is `test_density_matches_5a_trajectories_at_n3`."""

import dataclasses
import json
import math
import os
import subprocess
import sys
import typing
from pathlib import Path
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
    _density,
    _engine,
    _hardware,
    _kron,
    _memory,
    _split,
    correlation,
    density,
    probabilities,
)
from cosmiq.emulator._contracts import Channels, EngineOptions, Problem
from cosmiq.emulator._noise import draw
from cosmiq.formats import _jobs
from cosmiq.results import LOST
from reference import _lindblad

F64, C128 = torch.float64, torch.complex128
REF = get("cosmiq-ref-1")
C6 = REF.species.c6
_TORCH = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
EXIT_M_HEAVY = pytest.mark.skipif(
    os.environ.get("COSMIQ_EXIT_M") != "1",
    reason="exit M's N = 13 cell (6c-2; about 6.4 GB): opt in with COSMIQ_EXIT_M=1, which the "
    "gate box sets (6c-2 audit m2)",
)
"""The two N = 13 cells (this file's exit M probe and test_unverified_full's 2a DM_SIZE row) run
only when COSMIQ_EXIT_M=1: the gate box sets it, so every gate still runs them."""
DT = REF.timing.clock_period
OMEGA = 2 * math.pi
T2 = {"coherence.t1_rydberg": 1.5, "coherence.dephasing_rate": 0.5}


def chain(atoms: int, spacing: float = 8.0) -> list[tuple[float, float]]:
    return [(spacing * i, 0.0) for i in range(atoms)]


def constant(atoms: list[tuple[float, float]], duration: float, omega: float = OMEGA) -> Any:
    drive = cq.GlobalDrive(cq.constant(duration, omega), cq.constant(duration, 0.0))
    return cq.Schedule.from_drive(cq.Register(atoms), cq.Drive(drive, None))


def program(atoms: int = 3, spacing: float = 8.0, *, targeted: bool = True) -> cq.AnalogProgram:
    """A program the device accepts: Ω ramped up and down, Δ swept, 0.4 µs. Untargeted (run
    with spec=), a finite difference isn't rounded away by the device's grids."""

    def pulse(params: Any) -> cq.GlobalDrive:
        return cq.GlobalDrive(
            amplitude=cq.pwl(
                [0.0, 0.052, 0.348, 0.4], [0.0, params["omega"], params["omega"], 0.0]
            ),
            detuning=cq.pwl([0.0, 0.4], [params["delta"], -params["delta"]]),
        )

    built = cq.program(cq.Register.chain(atoms, spacing), pulse, {"omega": 9.0, "delta": 4.0})
    return built.to_target("cosmiq-ref-1") if targeted else built


def problem(
    atoms: int,
    cells: int,
    *,
    batch: int = 1,
    seed: int = 1,
    relaxation: float = 0.0,
    dephasing: float = 0.0,
    loss_cell: torch.Tensor | None = None,
    spacing: float = 8.0,
    dt: float = DT,
    initial: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> Problem:
    """Random drives (Ω up to 2π rad/µs, Δ in ±2, a phase per cell) on a chain."""
    g = torch.Generator().manual_seed(seed)
    channels = None
    if relaxation or dephasing or loss_cell is not None:
        channels = Channels(
            torch.full((atoms,), relaxation, dtype=F64),
            torch.full((atoms,), dephasing, dtype=F64),
            loss_cell,
        )
    where = torch.tensor([chain(atoms, spacing)], dtype=F64) if positions is None else positions
    return Problem(
        dt=dt,
        omega=OMEGA * torch.rand(batch, cells, atoms, generator=g, dtype=F64),
        phase=torch.rand(batch, cells, generator=g, dtype=F64),
        detuning=4 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 2,
        positions=where,
        c6=C6,
        initial=initial,
        channels=channels,
    )


def options(**kw: Any) -> EngineOptions:
    return EngineOptions(method="density_matrix", **kw)


def matrix(state: torch.Tensor, row: int = 0) -> np.ndarray[Any, Any]:
    size = 1 << ((state.shape[1].bit_length() - 1) // 2)
    out: np.ndarray[Any, Any] = state[row].detach().reshape(size, size).numpy()
    return out


def lindblad(p: Problem, row: int = 0) -> np.ndarray[Any, Any]:
    channels = p.channels
    relax = 0.0 if channels is None else float(channels.relaxation[0])
    dephase = 0.0 if channels is None else float(channels.dephasing[0])
    cells = [
        (p.omega[row, k].numpy(), p.detuning[row, k].numpy(), float(p.phase[row, k]))
        for k in range(p.n_cells)
    ]
    rho: np.ndarray[Any, Any] = _lindblad.evolve(
        cells, p.dt, p.positions[0].numpy(), p.c6, relax, dephase
    )
    return rho


def trace_norm(a: np.ndarray[Any, Any]) -> float:
    return float(np.abs(np.linalg.eigvalsh(a)).sum())


# --- the surface ------------------------------------------------------------------------------


def test_the_literal_is_in_the_emulators_three_lists_and_not_the_job_format() -> None:
    assert "density_matrix" in typing.get_args(_contracts.Method)
    assert "density_matrix" in _api._METHODS
    assert "density_matrix" in _engine._METHODS
    field = _jobs.EmulatorModel.model_fields["method"]
    assert "density_matrix" not in typing.get_args(field.annotation)
    schema = Path(__file__).parents[2] / "schemas" / "job-1.json"
    assert "density_matrix" not in schema.read_text(encoding="utf-8")
    # So the job format refuses it, unchanged.
    with pytest.raises(ValueError, match="method"):
        _jobs.EmulatorModel(precision="double", method="density_matrix")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"backend": "triton"}, "backend='triton' is refused"),
        ({"precision": "single"}, "complex128 only"),
        ({"gradient": "adjoint"}, "gradient='adjoint' is refused"),
        ({"gradient": "checkpoint"}, "gradient='checkpoint' is refused"),
    ],
)
def test_the_emulator_refuses_what_density_matrix_doesnt_take(
    kw: dict[str, Any], message: str
) -> None:
    with pytest.raises(FormatError, match=message):
        Emulator(method="density_matrix", **kw)
    with pytest.raises(FormatError, match=message):
        _engine.evolve(problem(2, 2), options(**kw))


def test_the_engine_refuses_order_4_channels_off_density_and_the_state_vectors_forms() -> None:
    with pytest.raises(FormatError, match="Strang only"):
        _engine.evolve(problem(2, 2), options(n_sub=2, order=4))
    lossy = problem(2, 2, relaxation=1.0)
    methods: tuple[_contracts.Method, ...] = ("split", "dense", "krylov", "auto")
    for method in methods:
        with pytest.raises(FormatError, match=r"Problem\.channels are method='density_matrix''s"):
            _engine.evolve(lossy, EngineOptions(method=method))
    damped = dataclasses.replace(problem(2, 2), damping=torch.ones(2, dtype=F64))
    with pytest.raises(FormatError, match="not damping or a per-cell callback"):
        _engine.evolve(damped, options())
    with pytest.raises(FormatError, match="tol must be at least"):
        _engine.evolve(problem(2, 2), options(tol=1e-17))
    leaf = problem(2, 2)
    leaf = dataclasses.replace(leaf, omega=leaf.omega.clone().requires_grad_(True))
    with pytest.raises(FormatError, match="gradient='none'"):
        _engine.evolve(leaf, options(gradient="none"))


def test_the_size_limits_name_themselves() -> None:
    with pytest.raises(FormatError, match="at most 12 atoms"):
        _density.check_problem(problem(13, 1), grad=False)
    with pytest.raises(FormatError, match="gradients for at most 10 atoms"):
        _density.check_problem(problem(11, 1), grad=True)
    _density.check_problem(problem(11, 1), grad=False)
    data = constant(chain(11), 0.04).to_data()
    with pytest.raises(FormatError, match="gradients for at most 10 atoms, so no vjp"):
        Emulator(method="density_matrix").vjp(data, [density()], {"density": np.ones((1, 11))})


def test_the_front_end_names_the_limits_before_it_sizes_a_chunk() -> None:
    """Above a limit, `run` and `memory_estimate` raise the FormatError that names it,
    whatever the memory budget: a budget too small for one row would otherwise raise a
    MemoryError first (audit M1). Within the limits, that MemoryError doesn't advise
    precision='single', which density_matrix refuses."""
    tiny = Emulator(method="density_matrix", max_memory=1)
    with pytest.raises(FormatError, match="at most 12 atoms"):
        tiny.run(constant(chain(13), 0.004), spec=REF, observables=[density()])
    with pytest.raises(FormatError, match="gradients for at most 10 atoms"):
        tiny.run(program(11, targeted=False)(), spec=REF, observables=[density()])
    for atoms, grad in ((13, False), (11, True)):
        with pytest.raises(FormatError, match="at most"):
            _engine.memory_estimate(
                atoms,
                1,
                shared_positions=True,
                requires_grad=grad,
                options=options(),
                device=torch.device("cpu"),
            )
    with pytest.raises(MemoryError, match="budget") as refused:
        tiny.run(constant(chain(2), 0.004), spec=REF, observables=[density()])
    assert "precision='single'" not in str(refused.value)


def test_it_is_tested_on_cpu_only() -> None:
    """density_matrix and the trajectory gradient ran only on CPUs, in complex128 (audit
    m2): another device is refused, by name."""
    _engine.check_cpu(torch.device("cpu"), "method='density_matrix'")
    with pytest.raises(FormatError, match="method='density_matrix' is tested on CPU only"):
        _engine.check_cpu(torch.device("cuda"), "method='density_matrix'")


def test_the_contracts_extension_is_checked() -> None:
    base = problem(2, 3)
    good = Channels(torch.zeros(2, dtype=F64), torch.zeros(2, dtype=F64))
    cases: list[tuple[Any, str]] = [
        (object(), "channels must be a Channels"),
        (dataclasses.replace(good, relaxation=torch.zeros(2)), "relaxation must be a float64"),
        (
            dataclasses.replace(good, dephasing=torch.zeros(3, dtype=F64)),
            r"dephasing must be \[2\]",
        ),
        (
            dataclasses.replace(good, relaxation=torch.zeros(2, dtype=F64, requires_grad=True)),
            "can't require grad",
        ),
        (dataclasses.replace(good, dephasing=torch.full((2,), -1.0, dtype=F64)), "finite and >= 0"),
        (dataclasses.replace(good, loss_cell=torch.zeros(1, 2)), "loss_cell must be an int64"),
        (
            dataclasses.replace(good, loss_cell=torch.zeros(2, 2, dtype=torch.int64)),
            r"loss_cell must be \(1, 2\)",
        ),
        (
            dataclasses.replace(good, loss_cell=torch.full((1, 2), 3, dtype=torch.int64)),
            r"-1 or a cell in \[0, 3\)",
        ),
        (
            dataclasses.replace(good, loss_cell=torch.full((1, 2), -2, dtype=torch.int64)),
            r"-1 or a cell in \[0, 3\)",
        ),
    ]
    for channels, message in cases:
        with pytest.raises(FormatError, match=message):
            dataclasses.replace(base, channels=channels)
    assert not dataclasses.replace(base, channels=good).open


def test_keep_state_is_refused_and_initial_is_a_pure_state() -> None:
    schedule = constant(chain(2), 0.04)
    emulator = Emulator(method="density_matrix")
    with pytest.raises(FormatError, match="keep_state is refused under method='density_matrix'"):
        emulator.run(schedule, spec=REF, keep_state=True)
    psi = torch.tensor([0.6, 0.0, 0.8j, 0.0], dtype=C128)
    got = emulator.run(schedule, spec=REF, initial=psi, observables=[density()])
    split = Emulator().run(schedule, spec=REF, initial=psi, observables=[density()])
    assert torch.allclose(got.expectations["density"], split.expectations["density"], atol=2e-6)
    assert got.state is None


# --- the reference: exits A4.1 and A4.2 -------------------------------------------------------


@pytest.mark.parametrize(
    ("atoms", "cells", "relaxation", "dephasing"),
    [
        (1, 6, 1 / 0.8, 0.0),
        (2, 4, 0.0, 1.0),
        (3, 3, 1 / 1.5, 0.5),
        (4, 2, 1 / 1.5, 0.5),
        (6, 1, 1 / 1.5, 0.5),
    ],
)
def test_density_matrix_equals_lindblad(
    atoms: int, cells: int, relaxation: float, dephasing: float
) -> None:
    """Exit A4.1 (N ≤ 4), and N = 6 for the trace-norm diagnostic (contracts §A1): rho(T)
    within 1e-10 of the dense Lindblad reference at tol 1e-11, in the Hilbert-Schmidt norm and
    the trace norm; trace 1 and positive."""
    p = problem(atoms, cells, relaxation=relaxation, dephasing=dephasing, seed=atoms)
    evolution = _engine.evolve(p, options(tol=1e-11))
    rho, ref = matrix(evolution.state), lindblad(p)
    error = float(np.linalg.norm(rho - ref))
    assert error <= 1e-10, error
    assert evolution.info.error_estimate is not None
    assert error <= evolution.info.error_estimate  # the estimate is honest here
    assert trace_norm(rho - ref) <= 1e-10
    assert abs(np.trace(rho) - 1) < 1e-12  # rounding over thousands of substeps
    assert float(np.linalg.eigvalsh(rho).min()) > -1e-12
    assert np.abs(rho - rho.conj().T).max() < 1e-13


def test_density_matrix_with_ramps_equals_lindblad_through_the_front_end() -> None:
    """Exit A4.1 with the ramp filter, T2 and a local detuning, through `Emulator.run`: the read
    distribution diag(rho) within 1e-10 of the reference on the filtered amplitude (its own
    quadrature, `_lindblad.ramp_filtered`)."""
    duration, atoms = 0.064, chain(2, 9.0)
    drive = cq.GlobalDrive(
        amplitude=cq.pwl([0.0, 0.024, duration], [0.0, 1.5 * OMEGA, 1.5 * OMEGA]),
        detuning=cq.pwl([0.0, duration], [-OMEGA, 1.5 * OMEGA]),
        phase=cq.pwc([0.0, duration / 2, duration], [0.0, 1.0]),
    )
    local = cq.LocalDetuning([1.0, 0.5], cq.pwl([0.0, duration], [0.0, -4.0]))
    built = cq.Schedule.from_drive(cq.Register(atoms), cq.Drive(drive, local))
    ramps = {k: v.value for k, v in REF.calibration.values.items() if k.startswith("ramp.")}
    model = NoiseModel({**T2, **ramps}, hardware=True)
    result = Emulator(method="density_matrix", tol=1e-11).run(
        built, spec=REF, noise=model, observables=[probabilities()]
    )
    assert result.report.trajectories == 1
    assert result.report.error_estimate is not None
    assert result.report.error_estimate <= 1e-11
    samples = built.sample(DT)
    assert samples.local_detuning is not None
    times = {0.052: ramps["ramp.rabi_correction_52ns"], 0.1: ramps["ramp.rabi_correction_100ns"]}
    times[0.2] = ramps["ramp.rabi_correction_200ns"]
    amplitude = _lindblad.ramp_filtered(samples.amplitude[0].numpy(), DT, times, substeps=4000)
    weights = np.array([1.0, 0.5])
    cells = [
        (
            [float(amplitude[k])] * 2,
            list(float(samples.detuning[0, k]) + weights * float(samples.local_detuning[0, k])),
            float(samples.phase[0, k]),
        )
        for k in range(len(amplitude))
    ]
    rho = _lindblad.evolve(cells, DT, atoms, C6, 1 / 1.5, 0.5)
    got = result.expectations["probabilities"][0].numpy()
    assert np.abs(got - np.real(np.diag(rho))).max() <= 1e-10
    plain = _lindblad.evolve(cells, DT, atoms, C6, 0.0, 0.0)
    assert np.abs(got - np.real(np.diag(plain))).max() > 1e-4  # T2's effect, for scale


@pytest.mark.parametrize(("atoms", "cells", "n_sub"), [(2, 30, 3), (6, 12, 2), (10, 3, 2)])
def test_without_channels_it_is_the_split_state(atoms: int, cells: int, n_sub: int) -> None:
    """Exit A4.2: with no T2 or loss and n_sub fixed, rho(T) = |ψ⟩⟨ψ| of split (torch-kron) at
    the same n_sub, to 1e-12; from a given ψ₀ too."""
    g = torch.Generator().manual_seed(atoms)
    psi0 = torch.randn(2, 1 << atoms, generator=g, dtype=C128)
    psi0 = psi0 / psi0.norm(dim=1, keepdim=True)
    for initial in (None, psi0):
        batch = 1 if initial is None else 2
        p = problem(atoms, cells, batch=batch, seed=atoms, initial=initial)
        rho = _engine.evolve(p, options(n_sub=n_sub, order=2)).state
        split = EngineOptions(method="split", backend="torch-kron", n_sub=n_sub, order=2)
        psi = _engine.evolve(p, split).state
        pure = (psi[:, :, None] * psi.conj()[:, None, :]).reshape(batch, -1)
        assert float((rho - pure).abs().max()) <= 1e-12


def test_torch_ref_and_torch_kron_agree() -> None:
    p = problem(3, 4, relaxation=0.5, dephasing=0.25, loss_cell=torch.tensor([[-1, 2, 0]]))
    fixed = options(n_sub=3, order=2, backend="torch-kron")
    kron = _engine.evolve(p, fixed)
    ref = _engine.evolve(p, dataclasses.replace(fixed, backend="torch-ref"))
    assert kron.info.backend == "torch-kron"
    assert ref.info.backend == "torch-ref"
    assert float((kron.state - ref.state).abs().max()) < 1e-14


# --- the channels and the losses ---------------------------------------------------------------


def test_a_lone_atom_decays_at_the_channels_rates() -> None:
    """Ω = 0: rho_rr falls as e^{-Γ₁t}, the coherence as e^{-(Γ₁/2 + Γ_φ)t}; trace kept."""
    relax, dephase, cells = 0.9, 0.4, 25
    plus = torch.tensor([[1.0, 1.0]], dtype=C128) / math.sqrt(2)
    p = Problem(
        dt=DT,
        omega=torch.zeros(1, cells, 1, dtype=F64),
        phase=torch.zeros(1, cells, dtype=F64),
        detuning=torch.zeros(1, cells, 1, dtype=F64),
        positions=torch.zeros(1, 1, 2, dtype=F64),
        c6=C6,
        initial=plus,
        channels=Channels(torch.tensor([relax], dtype=F64), torch.tensor([dephase], dtype=F64)),
    )
    rho = matrix(_engine.evolve(p, options()).state)
    t = cells * DT
    assert rho[1, 1].real == pytest.approx(0.5 * math.exp(-relax * t), abs=1e-14)
    assert rho[0, 0].real == pytest.approx(1 - 0.5 * math.exp(-relax * t), abs=1e-14)
    assert abs(rho[0, 1]) == pytest.approx(0.5 * math.exp(-(relax / 2 + dephase) * t), abs=1e-14)


def test_the_tabled_channel_is_the_atom_by_atom_one() -> None:
    """`Channel` (one table, then the transfers) against `damp_` atom by atom, in place and out
    of place; an underflowing relaxation goes atom by atom (`EXPLICIT`)."""
    atoms, t = 3, 0.3
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 1 << (2 * atoms), generator=g, dtype=C128)
    relax = torch.tensor([0.7, 0.0, 3000.0], dtype=F64)
    dephase = torch.tensor([0.2, 0.5, 0.0], dtype=F64)
    p = problem(atoms, 1, batch=2)
    p = dataclasses.replace(p, channels=Channels(relax, dephase))
    channel = _density.Channel(p, t)
    assert [i for i, *_ in channel.explicit] == [2]
    assert [i for i, _ in channel.transfers] == [0]
    factors = [
        (
            i,
            math.exp(-float(relax[i]) * t),
            math.exp(-(float(relax[i]) / 2 + float(dephase[i])) * t),
        )
        for i in range(atoms)
    ]
    expected = x.clone()
    _density.damp_(expected, atoms, factors)
    inplace = x.clone()
    channel.apply_(inplace)
    assert float((inplace - expected).abs().max()) < 1e-15
    assert float((channel.apply(x) - expected).abs().max()) < 1e-15
    assert float((_density.damp(x, atoms, factors) - expected).abs().max()) < 1e-15
    none = _density.Channel(problem(atoms, 1), t)
    assert none.mask is None
    assert not none.transfers
    assert not none.explicit
    assert torch.equal(none.apply(x), x)


def test_the_tables_product_doesnt_underflow() -> None:
    """Two atoms at Γ₁t = 400 each: tabled together, the rr…rr entry would be e^{-800} = 0 in
    float64, and the transfers couldn't move rho_rr,rr into gg (the trace would drop by it). The
    second atom goes atom by atom instead, and the trace stays 1 (audit m1)."""
    atoms, t = 2, 1.0
    relax = torch.full((atoms,), 400.0, dtype=F64)
    p = dataclasses.replace(
        problem(atoms, 1), channels=Channels(relax, torch.zeros(atoms, dtype=F64))
    )
    channel = _density.Channel(p, t)
    assert [i for i, _ in channel.transfers] == [0]
    assert [i for i, *_ in channel.explicit] == [1]
    x = torch.full((1, 16), 0.25, dtype=C128)  # |++⟩⟨++|, rho_rr,rr = 1/4
    factors = [(i, math.exp(-400.0), math.exp(-200.0)) for i in range(atoms)]
    expected = x.clone()
    _density.damp_(expected, atoms, factors)
    inplace = x.clone()
    channel.apply_(inplace)
    for got in (inplace, channel.apply(x)):
        rho = matrix(got)
        assert abs(np.trace(rho) - 1) < 1e-15
        assert rho[0, 0].real == pytest.approx(1.0, abs=1e-15)
        assert float((got - expected).abs().max()) < 1e-15


def _propagator(omega: list[float], atoms: list[tuple[float, float]]) -> np.ndarray[Any, Any]:
    h = _lindblad.hamiltonian(omega, [0.0] * len(omega), 0.0, atoms, C6)
    values, vectors = np.linalg.eigh(h)
    unitary: np.ndarray[Any, Any] = (vectors * np.exp(-1j * values * DT)) @ vectors.conj().T
    return unitary


def test_a_loss_is_the_measurement_channel_then_a_masked_drive() -> None:
    """Two interacting atoms, atom 1 lost at the end of cell c: rho is the closed evolution to
    there, then |g⟩⟨g|rho|g⟩⟨g| + |g⟩⟨r|rho|r⟩⟨g| on atom 1, then the masked drive (Ω₁ = 0 from
    cell c + 1, as the front end writes it)."""
    atoms, cells, lost_at = chain(2), 8, 3
    omega = torch.full((1, cells, 2), OMEGA, dtype=F64)
    omega[0, lost_at + 1 :, 1] = 0.0
    p = Problem(
        dt=DT,
        omega=omega,
        phase=torch.zeros(1, cells, dtype=F64),
        detuning=torch.zeros(1, cells, 2, dtype=F64),
        positions=torch.tensor([atoms], dtype=F64),
        c6=C6,
        channels=Channels(
            torch.zeros(2, dtype=F64), torch.zeros(2, dtype=F64), torch.tensor([[-1, lost_at]])
        ),
    )
    rho = matrix(_engine.evolve(p, options(tol=1e-10)).state)
    full, masked = _propagator([OMEGA, OMEGA], atoms), _propagator([OMEGA, 0.0], atoms)
    psi = np.zeros(4, dtype=np.complex128)
    psi[0] = 1.0
    for _ in range(lost_at + 1):
        psi = full @ psi
    state = np.outer(psi, psi.conj())
    k0 = np.kron(np.eye(2), np.array([[1, 0], [0, 0]]))  # atom 1 is the low bit
    k1 = np.kron(np.eye(2), np.array([[0, 1], [0, 0]]))
    state = k0 @ state @ k0.T + k1 @ state @ k1.T
    for _ in range(cells - lost_at - 1):
        state = masked @ state @ masked.conj().T
    assert np.abs(rho - state).max() < 1e-9


def test_losses_are_atom_by_atom_per_row() -> None:
    """Two rows with different losses (one atom twice in a row, both atoms of the other at
    one boundary) in one batch, against each row alone; and with per-row positions."""
    lost = torch.tensor([[2, -1, 0], [1, 1, -1]])
    batch = problem(3, 4, batch=2, relaxation=0.3, loss_cell=lost)
    together = _engine.evolve(batch, options(n_sub=2, order=2)).state
    rates = batch.channels
    assert rates is not None
    for row in range(2):
        alone = dataclasses.replace(
            batch,
            omega=batch.omega[row : row + 1],
            phase=batch.phase[row : row + 1],
            detuning=batch.detuning[row : row + 1],
            channels=Channels(rates.relaxation, rates.dephasing, lost[row : row + 1]),
        )
        single = _engine.evolve(alone, options(n_sub=2, order=2)).state
        assert float((together[row] - single[0]).abs().max()) < 1e-14
    where = torch.tensor([chain(3)] * 2, dtype=F64)
    where[1, :, 1] += 0.5
    jittered = dataclasses.replace(batch, positions=where)
    rows = _engine.evolve(jittered, options(n_sub=2, order=2)).state
    second = dataclasses.replace(
        jittered,
        omega=batch.omega[1:],
        phase=batch.phase[1:],
        detuning=batch.detuning[1:],
        positions=where[1:],
        channels=Channels(rates.relaxation, rates.dephasing, lost[1:]),
    )
    assert (
        float((rows[1] - _engine.evolve(second, options(n_sub=2, order=2)).state[0]).abs().max())
        < 1e-14
    )
    assert float((rows[0] - together[0]).abs().max()) < 1e-14


# --- the front end ----------------------------------------------------------------------------


def test_t2_alone_is_one_row_and_t0_t1_and_losses_draw_rows() -> None:
    schedule = constant(chain(2), 0.08)
    emulator = Emulator(method="density_matrix")
    t2 = emulator.run(
        schedule,
        spec=REF,
        noise=NoiseModel(T2, hardware=True),
        observables=[density()],
        trajectories=50,
    )
    assert t2.report.trajectories == 1
    assert any("trajectories=50 ignored" in n for n in t2.report.notes)
    assert any("T2 exact, as channels on rho" in n for n in t2.report.notes)
    assert t2.report.method == "density_matrix"
    assert not t2.report.standard_error
    vacancy = NoiseModel({**T2, "filling.vacancy_probability": 0.1}, hardware=True)
    assert (
        emulator.run(
            schedule, spec=REF, noise=vacancy, observables=[density()], seed=1
        ).report.trajectories
        == 100
    )
    loss = NoiseModel({**T2, "loss.sequence_probability": 0.2}, hardware=True)
    lossy = emulator.run(schedule, spec=REF, noise=loss, observables=[density()], seed=1)
    assert lossy.report.trajectories == 100
    assert any("measured exactly" in n for n in lossy.report.notes)
    assert lossy.report.standard_error["density"].shape == (1, 2)
    shots = emulator.run(schedule, spec=REF, noise=NoiseModel(T2, hardware=True), shots=64, seed=3)
    assert shots.report.trajectories == 1
    assert shots.report.effective_sample_size == 64
    assert shots.shots is not None
    assert shots.shots[0].labels.shape == (64, 2)
    # noise="device" works too: T0 and T1 rows, each rho.
    device = emulator.run(schedule, spec=REF, noise="device", observables=[density()], seed=1)
    assert device.report.trajectories == 100


def test_the_lost_atoms_are_expectation_modes_whatever_the_shots() -> None:
    """Contracts §A1: `lost_atoms` with counts = 1 and the loss cells from the jumps head, so
    shot mode loses the atoms expectation mode does (5a's shot mode reads them per shot
    count)."""
    with torch.no_grad():
        schedule = constant(chain(4), 0.08)
    model = NoiseModel({"loss.sequence_probability": 0.4}, hardware=True)
    shots = Emulator(method="density_matrix").run(
        schedule, spec=REF, noise=model, shots=6, trajectories=3, seed=4
    )
    assert shots.shots is not None
    k, rows = 3, 3
    draws = draw(
        model, positions=np.asarray(chain(4)), weights=None, batch=1, trajectories=k, root=4
    )
    lost = _hardware.lost_atoms(draws.seeds, [1] * rows, torch.ones(rows, 4, dtype=F64), 0.4)
    labels = shots.shots[0].labels
    for t in range(k):  # trajectory t gave shots 2t and 2t + 1
        for shot in (2 * t, 2 * t + 1):
            assert np.array_equal(labels[shot] == LOST, lost[t].numpy())
    assert lost.any()


def test_the_observables_read_the_diagonal() -> None:
    """Noiseless, at one n_sub: density, correlation and probabilities read diag(rho) as split
    reads |ψ|², with T3's readout map; the shots sample it."""
    schedule = constant(chain(3, 7.0), 0.1)
    rho_emulator = Emulator(method="density_matrix")
    rho_emulator.options = dataclasses.replace(rho_emulator.options, n_sub=4, order=2)
    psi_emulator = Emulator(method="split")
    psi_emulator.options = dataclasses.replace(psi_emulator.options, n_sub=4, order=2)
    model = NoiseModel({"spam.false_positive": 0.02, "spam.false_negative": 0.05})
    seen = [density(), correlation(), probabilities()]
    a = rho_emulator.run(schedule, spec=REF, noise=model, observables=seen)
    b = psi_emulator.run(schedule, spec=REF, noise=model, observables=seen)
    for name in ("density", "correlation", "probabilities"):
        assert torch.allclose(a.expectations[name], b.expectations[name], atol=1e-13, rtol=0)
    sa = rho_emulator.run(schedule, spec=REF, shots=50, seed=9)
    sb = psi_emulator.run(schedule, spec=REF, shots=50, seed=9)
    assert sa.shots is not None
    assert sb.shots is not None
    assert np.array_equal(sa.shots[0].labels, sb.shots[0].labels)


def test_density_matches_5a_trajectories_at_n3() -> None:
    """A small exit A4.3 case: T2 on three interacting atoms, 5a's trajectories (K = 20,000,
    Strang n_sub = 1) against the exact rho: within 4·SE plus 5a's first-order bias budget at
    this dt (0.0026 in a density, `test_hardware_gate`)."""
    schedule = constant(chain(3), 0.4)
    model = NoiseModel(T2, hardware=True)
    exact = Emulator(method="density_matrix").run(
        schedule, spec=REF, noise=model, observables=[density()]
    )
    strang = Emulator()
    strang.options = dataclasses.replace(strang.options, n_sub=1, order=2)
    traj = strang.run(
        schedule, spec=REF, noise=model, observables=[density()], trajectories=20_000, seed=3
    )
    se = traj.report.standard_error["density"]
    diff = (exact.expectations["density"] - traj.expectations["density"]).abs()
    assert bool((diff <= 4 * se + 0.0026).all()), (diff, se)


def test_chunks_and_repeat() -> None:
    """A run in several chunks equals one chunk; `repeat` replays density's n_sub; a gradient
    in several chunks (each checkpointed by the front end, cells checkpointed inside) equals
    the one-chunk gradient."""
    model = NoiseModel({**T2, "filling.vacancy_probability": 0.2}, hardware=True)
    schedule = constant(chain(3), 0.04)
    whole = Emulator(method="density_matrix").run(
        schedule, spec=REF, noise=model, observables=[density()], trajectories=6, seed=2
    )
    need = _engine.memory_estimate(
        3,
        2,
        shared_positions=True,
        requires_grad=False,
        options=options(),
        device=torch.device("cpu"),
        n_cells=10,
    )
    pieces = Emulator(method="density_matrix", max_memory=need + 4096).run(
        schedule, spec=REF, noise=model, observables=[density()], trajectories=6, seed=2
    )
    assert pieces.report.chunks > 1
    assert torch.equal(whole.expectations["density"], pieces.expectations["density"])
    info = whole.report.engines[0]
    again = _engine.repeat(options(), info)
    assert (again.n_sub, again.order, again.tol, again.backend) == (
        info.n_sub,
        2,
        None,
        "rust",
    )

    grad_need = _engine.memory_estimate(
        3,
        2,
        shared_positions=True,
        requires_grad=True,
        options=options(),
        device=torch.device("cpu"),
        n_cells=100,
    )
    grads = []
    for memory in (None, grad_need + (1 << 16)):
        prog = program()
        emulator = Emulator(method="density_matrix", max_memory=memory)
        result = emulator.run(prog(), noise=model, observables=[density()], trajectories=4, seed=2)
        torch.autograd.backward(result.expectations["density"].sum())
        grads.append(torch.stack([p.grad for p in prog.parameters()]))  # type: ignore[misc]
        # "adjoint" since rust step 1: backend "auto" differentiates by the engine's adjoint
        assert result.report.gradient_mode == "adjoint"
        assert result.report.checkpointed == (memory is not None)
    assert torch.allclose(grads[0], grads[1], atol=1e-13, rtol=0)


def test_the_report() -> None:
    p = problem(2, 3, relaxation=0.5)
    evolution = _engine.evolve(p, options())
    info = evolution.info
    assert (info.method, info.backend, info.dtype, info.order) == (
        "density_matrix",
        "rust",
        "complex128",
        2,
    )
    assert info.re_estimated
    assert info.error_estimate is not None
    assert info.probes
    assert info.estimate_seconds >= 0
    assert info.gradient_mode is None
    assert any("precision auto: complex128" in n for n in info.notes)
    assert any("Hilbert-Schmidt" in n for n in info.notes)
    given = _engine.evolve(p, options(n_sub=2, order=2, precision="double"))
    assert given.info.error_estimate is None
    assert not given.info.re_estimated
    assert any("n_sub 2 given: no error control" in n for n in given.info.notes)
    assert not any("precision auto" in n for n in given.info.notes)
    # A tol that rounding can't reach: the best run, with a note, and since 0.1.1 a warning
    # (plan §5a: complex128 at its rounding floor warns too).
    with pytest.warns(
        UserWarning, match=r"is above tol \(3e-15\): complex128's rounding"
    ) as caught:
        missed = _engine.evolve(problem(1, 20, relaxation=0.5), options(tol=3e-15))
    assert len(caught) == 1
    assert any("keeps the error estimate" in n for n in missed.info.notes)


# --- memory -------------------------------------------------------------------------------------


def test_the_density_term() -> None:
    m = 16 << 8  # N = 4
    kron = _split.KronBackend(8)
    blocks = kron.buffer_bytes(2, C128, 1, _split.block_cells(kron, 2), backward=False)
    piece = _memory.PIECE_BYTES[0] * _split.U_PIECE
    forward = 2 * _memory.DENSITY_ARRAYS * m + 2 * m + m // 2 + blocks
    assert _memory.density(4, 2, requires_grad=False, backend="torch-kron") == forward + piece
    assert (
        _memory.estimate(
            4,
            2,
            shared_positions=True,
            requires_grad=False,
            method="density_matrix",
            backend="torch-kron",
            dtype=C128,
        )
        == _memory.OVERHEAD + forward + piece
    )
    grad = _memory.density(4, 2, requires_grad=True, backend="torch-kron", n_cells=10, n_sub=3)
    # With a gradient (6c-2's follow-up): the n_t + 1 kept, rho(T)'s cotangent, n_sub layers of
    # inputs and the temporaries, the phase and the tables, and the loss channel's quarter row
    # (issue #4); the per-cell arrays and a piece.
    layers = len(_kron.groups(8))
    ten = kron.buffer_bytes(2, C128, 1, 10, backward=False)  # a block of the 10 cells
    backward = (11 + 1 + 3 * layers + _memory.DENSITY_ARRAYS) * 2 * m + 2 * m + ten
    backward += 2 * m // _memory.DENSITY_LOSS_GRAD
    per_cell = 10 * 2 * 8 * _memory.U_BYTES[1] + 10 * 2 * 4 * _memory.INPUT_BYTES[1]
    assert grad == backward + per_cell + _memory.PIECE_BYTES[1] * 2 * 4 * 10
    assert grad > _memory.density(
        4, 2, requires_grad=True, backend="torch-kron", n_cells=10, n_sub=2
    )
    assert _memory.density(
        4, 2, requires_grad=True, backend="torch-ref", n_cells=10
    ) > _memory.density(4, 2, requires_grad=True, backend="torch-kron", n_cells=10)
    front = _engine.memory_estimate(
        4,
        2,
        shared_positions=True,
        requires_grad=False,
        options=options(precision="auto"),
        device=torch.device("cpu"),
    )
    # backend="auto" on the CPU is rust: the engine's own count (rust step 2), below torch's
    native = _memory.native_density(4, 2, requires_grad=False)
    threads = torch.get_num_threads()
    tables = (5 * min(2, threads) + threads) * (16 << 8)
    assert native == 2 * _memory.NATIVE_ARRAYS[0] * m + tables + piece
    assert front == _memory.OVERHEAD + native < _memory.OVERHEAD + forward + piece
    # The budget refuses: forward, and a gradient run's own n_sub (torch-kron's), and on rust.
    with pytest.raises(MemoryError, match="density_matrix"):
        _engine.evolve(problem(4, 2), options(max_memory=1 << 20))
    leaf = problem(4, 2)
    leaf = dataclasses.replace(leaf, omega=leaf.omega.clone().requires_grad_(True))
    budget = _engine._need(leaf, "density_matrix", "torch-kron", C128, True) + 1
    with pytest.raises(MemoryError):
        _engine.evolve(leaf, options(max_memory=budget, n_sub=40, order=2, backend="torch-kron"))
    budget = _engine._need(leaf, "density_matrix", "rust", C128, True) - 1
    with pytest.raises(MemoryError):
        _engine.evolve(leaf, options(max_memory=budget, n_sub=40, order=2))


class EstimateBelowPeakError(AssertionError):
    """Exit M's rule broken (6c-2): the measured peak above the engine's estimate. Its own type,
    so a failure says which rule it was (6c-2 audit m3)."""


def below(result: dict[str, Any], cfg: object) -> None:
    """Raises `EstimateBelowPeakError` when the measured peak is above the engine's estimate."""
    if result["measured"] > result["engine"]:
        raise EstimateBelowPeakError((cfg, result))


PROBE = r"""
import json, os, sys, tempfile
import torch
from torch.profiler import ProfilerActivity, profile
from cosmiq._errors import Accepted
from cosmiq.emulator import _density, _engine, _memory
from cosmiq.emulator._contracts import Channels, EngineOptions, Problem

cfg = json.loads(sys.argv[1])
torch.set_num_threads(1)
F64 = torch.float64
atoms, cells, batch, grad = cfg["atoms"], cfg["cells"], cfg["batch"], cfg["grad"]
g = torch.Generator().manual_seed(0)
rows = 1 if cfg["shared"] else batch
grid = torch.stack([8.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
lost = torch.full((batch, atoms), -1, dtype=torch.int64)
lost[0, 0] = cells // 2
p = Problem(
    dt=0.004,
    omega=(6 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)).requires_grad_(grad),
    phase=torch.zeros(batch, cells, dtype=F64),
    detuning=torch.rand(batch, cells, atoms, generator=g, dtype=F64),
    positions=grid[None] + 0.05 * torch.randn(rows, atoms, 2, generator=g, dtype=F64),
    c6=5420158.53,
    channels=Channels(
        torch.full((atoms,), 0.7, dtype=F64), torch.full((atoms,), 0.3, dtype=F64), lost
    ),
)
options = EngineOptions(method="density_matrix", backend=cfg["backend"])
class Opened(Accepted):
    # Exit M's probe only (6c-2): opens the codes it holds, held ones included, which
    # `Accepted.hit` itself never does (audit m1), to measure past the held sizes.
    def hit(self, code, **detail):
        if code not in self.codes:
            super().hit(code, **detail)
gate = Opened(frozenset(cfg.get("accepted", [])))  # exit M (6c-2): the bypassed sizes
def run():
    e = _engine.evolve(p, options, gate)
    loss = (_density.populations(e.state) * torch.arange(1 << atoms)).sum()
    if grad:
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
sizes = dict(shared_positions=cfg["shared"], requires_grad=grad, n_cells=cells)
engine = _memory.estimate(
    atoms, batch, method="density_matrix", backend=cfg["backend"], dtype=torch.complex128,
    n_steps=e.info.n_sub, **sizes,
)
front = _engine.memory_estimate(
    atoms, batch, options=options, device=torch.device("cpu"), gate=gate, **sizes
)
print(json.dumps({
    "measured": top, "engine": engine - _memory.OVERHEAD, "front": front - _memory.OVERHEAD,
    "n_sub": e.info.n_sub,
}))
"""


@pytest.mark.parametrize(
    "cfg",
    [
        {
            "atoms": 6,
            "cells": 6,
            "batch": 2,
            "grad": False,
            "shared": True,
            "backend": "torch-kron",
        },
        {
            "atoms": 6,
            "cells": 6,
            "batch": 2,
            "grad": False,
            "shared": False,
            "backend": "torch-kron",
        },
        {"atoms": 6, "cells": 6, "batch": 2, "grad": True, "shared": True, "backend": "torch-kron"},
        {"atoms": 5, "cells": 6, "batch": 2, "grad": True, "shared": False, "backend": "torch-ref"},
        # Exit M (6c-2): at the bypassed sizes, the engine called with the code accepted.
        pytest.param(
            {
                "atoms": 13,
                "cells": 2,
                "batch": 1,
                "grad": False,
                "shared": True,
                "backend": "torch-kron",
                "accepted": ["DM_SIZE"],
                "timeout": 1200,
            },
            marks=EXIT_M_HEAVY,
        ),
        # 6c-2 measured it above the estimate (1677800536 > 1610833088: rho(T)'s cotangent
        # wasn't counted); the follow-up counts it. On torch 2.5.1 and 2.8.0 the peak was still
        # about 1% above the estimate (issue #4); 0.1.1 counts what was missing, measured on
        # 2.5.1, 2.8.0, 2.14 and 2.15. Below 2.5 (Intel macOS's torch 2.2) it isn't measured.
        pytest.param(
            {
                "atoms": 11,
                "cells": 2,
                "batch": 1,
                "grad": True,
                "shared": True,
                "backend": "torch-kron",
                "accepted": ["DM_GRAD_SIZE"],
            },
            marks=pytest.mark.skipif(
                _TORCH < (2, 5), reason="not measured: torch 2.2 (Intel macOS)"
            ),
        ),
    ],
)
def test_the_estimate_bounds_the_measured_peak(cfg: dict[str, Any]) -> None:
    """The torch allocator's peak (the profiler's memory events, OMP 1, not RSS) against the
    engine's estimate and the front end's. The last two cells are exit M of 6c-2: N = 13 forward
    (DM_SIZE) and N = 11 with a gradient (DM_GRAD_SIZE: failed in 6c-2, passed since
    the follow-up counts rho(T)'s cotangent), 2 cells, batch 1; the N = 13 cell may take twice
    its 10-minute estimate before it's stopped, and runs only with COSMIQ_EXIT_M=1 (6c-2 audit
    m2: the gate box sets it)."""
    out = subprocess.run(  # noqa: S603 (our own interpreter and code)
        [sys.executable, "-c", PROBE, json.dumps(cfg)],
        capture_output=True,
        text=True,
        timeout=cfg.get("timeout", 600),
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        check=True,
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    exit_m(cfg, result)
    if not cfg["grad"] or result["n_sub"] <= _memory.DENSITY_SUBSTEPS:
        assert result["engine"] <= result["front"], (cfg, result)
    below(result, cfg)


def exit_m(cfg: dict[str, Any], result: dict[str, Any]) -> None:
    """With COSMIQ_EXIT_M_OUT set (the 6c-2 box run), each probe's numbers, unrounded, as one
    JSON line in that file: the gate's evidence, written by the gate's own run."""
    path = os.environ.get("COSMIQ_EXIT_M_OUT")
    if path:
        with open(path, "a", encoding="utf-8") as out:
            out.write(json.dumps({"probe": "density", "cfg": cfg, **result}) + "\n")


# --- gradients: exit A4.4 -------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["auto", "torch-kron", "torch-ref"])
def test_gradcheck(backend: str) -> None:
    """Exit A4.4: torch's gradcheck in double, through every input autograd reaches (Ω, φ, Δ
    and ψ₀), with T2, a loss in each row and per-row positions."""
    atoms, cells, batch = 3, 3, 2
    g = torch.Generator().manual_seed(3)
    psi = torch.randn(batch, 1 << atoms, generator=g, dtype=C128)
    psi = psi / psi.norm(dim=1, keepdim=True)
    base = problem(
        atoms,
        cells,
        batch=batch,
        relaxation=0.7,
        dephasing=0.4,
        loss_cell=torch.tensor([[-1, 1, -1], [0, -1, -1]]),
        dt=0.05,
    )
    where = torch.tensor([chain(atoms, 7.0)] * 2, dtype=F64)
    where[1, 2, 1] = 0.3
    weights = torch.arange(1 << atoms, dtype=F64)
    fixed = options(backend=backend, n_sub=2, order=2)

    def f(
        omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor, initial: torch.Tensor
    ) -> torch.Tensor:
        p = dataclasses.replace(
            base, omega=omega, phase=phase, detuning=detuning, initial=initial, positions=where
        )
        return _density.populations(_engine.evolve(p, fixed).state) @ weights

    inputs = tuple(
        t.detach().clone().requires_grad_(True)
        for t in (base.omega / 2, base.phase, base.detuning, psi)
    )
    assert gradcheck(f, inputs, eps=1e-6, atol=1e-7)


def test_gradcheck_at_six_atoms() -> None:
    """Exit A4.4 at N = 6: Ω and Δ of two cells, with T2 and a loss."""
    base = problem(
        6,
        2,
        relaxation=0.5,
        dephasing=0.3,
        loss_cell=torch.tensor([[-1, -1, 0, -1, -1, -1]]),
        dt=0.02,
    )

    def f(omega: torch.Tensor, detuning: torch.Tensor) -> torch.Tensor:
        p = dataclasses.replace(base, omega=omega, detuning=detuning)
        return _density.populations(_engine.evolve(p, options(n_sub=1, order=2)).state)[:, ::7]

    inputs = (base.omega.clone().requires_grad_(True), base.detuning.clone().requires_grad_(True))
    assert gradcheck(f, inputs, eps=1e-6, atol=1e-8)


def test_the_gradient_records_its_mode_and_matches_finite_differences_with_ramps() -> None:
    """Through the front end under noise="hardware" (T2, a loss, the ramp filter, which keeps
    Ω's graph here): the error-controlled run's gradient against central differences, and the
    report's gradient_mode after backward ("adjoint": backend "auto" is rust, whose gradient is
    the engine's adjoint since rust step 1). vjp runs too."""
    ramps = {k: v.value for k, v in REF.calibration.values.items() if k.startswith("ramp.")}
    model = NoiseModel({**T2, **ramps, "loss.sequence_probability": 0.3}, hardware=True)

    emulator = Emulator(method="density_matrix")
    prog = program(targeted=False)
    result = emulator.run(
        prog(), spec=REF, noise=model, observables=[density()], trajectories=3, seed=6
    )
    assert result.report.gradient_mode is None
    torch.autograd.backward(result.expectations["density"].sum())
    assert result.report.gradient_mode == "adjoint"
    n_sub = result.report.n_sub
    fixed = Emulator(method="density_matrix")
    fixed.options = dataclasses.replace(fixed.options, n_sub=n_sub, order=2)
    for name, parameter in prog.named_parameters():
        h = 1e-5
        values = []
        for sign in (1, -1):
            with torch.no_grad():
                parameter.add_(sign * h)
                values.append(
                    float(
                        fixed.run(
                            prog(),
                            spec=REF,
                            noise=model,
                            observables=[density()],
                            trajectories=3,
                            seed=6,
                        )
                        .expectations["density"]
                        .sum()
                    )
                )
                parameter.sub_(sign * h)
        assert parameter.grad is not None
        assert float(parameter.grad) == pytest.approx(
            (values[0] - values[1]) / (2 * h), abs=1e-7
        ), name
    data = prog().to_data()
    slots = emulator.vjp(
        data,
        [density()],
        {"density": np.ones((1, 3))},
        noise=model,
        trajectories=3,
        seed=6,
        spec=REF,
    )
    assert slots.shape[0] == 1
    assert bool(torch.isfinite(slots).all())


def test_finite_differences_at_ten_atoms() -> None:
    """Exit A4.4 at N = 10: one Ω and one Δ entry's gradient, autograd against central
    differences, with T2."""
    base = problem(10, 2, relaxation=0.6, dephasing=0.4, dt=0.01)
    fixed = options(n_sub=1, order=2)
    weights = torch.linspace(0, 1, 1 << 10, dtype=F64)

    def value(omega: torch.Tensor, detuning: torch.Tensor) -> torch.Tensor:
        p = dataclasses.replace(base, omega=omega, detuning=detuning)
        return _density.populations(_engine.evolve(p, fixed).state)[0] @ weights

    omega = base.omega.clone().requires_grad_(True)
    detuning = base.detuning.clone().requires_grad_(True)
    torch.autograd.backward(value(omega, detuning))
    assert omega.grad is not None
    assert detuning.grad is not None
    h = 1e-5
    for tensor, grad, index in (
        (base.omega, omega.grad, (0, 1, 3)),
        (base.detuning, detuning.grad, (0, 0, 7)),
    ):
        shifted = []
        for sign in (1, -1):
            moved = tensor.clone()
            moved[index] += sign * h
            args = (moved, base.detuning) if tensor is base.omega else (base.omega, moved)
            with torch.no_grad():
                shifted.append(float(value(*args)))
        assert float(grad[index]) == pytest.approx((shifted[0] - shifted[1]) / (2 * h), abs=1e-8)
