"""`Emulator.run(initial=)` (Stage 3 WP0; plan M4): a run starts from a given state, noiseless
runs only, and its gradient reaches that state, so runs and gates chain into one torch graph."""

import itertools
import math
from typing import Any

import numpy as np
import pytest
import torch
from torch.autograd.gradcheck import gradcheck

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.devices import get
from cosmiq.emulator import Emulator, _engine, density
from cosmiq.emulator._contracts import Method
from cosmiq.results import RYDBERG
from reference._expm import hamiltonian

F64 = torch.float64
C128 = torch.complex128
REF = get("cosmiq-ref-1")
C6 = REF.species.c6
DT = REF.timing.clock_period
DENSE = Emulator(method="dense")
T = [0.0, 0.052, 0.148, 0.2]
X = torch.tensor([1.0, 0.6], dtype=F64)
GIB = 2**30


def pulse(params: Any, x: torch.Tensor | None = None) -> cq.GlobalDrive:
    omega = params["omega"] if x is None else params["omega"] * x
    return cq.GlobalDrive(
        amplitude=cq.pwl(T, [0.0, omega, omega, 0.0]),
        detuning=cq.pwl([0.0, 0.2], [params["delta"], -params["delta"]]),
        phase=cq.pwc([0.0, 0.1, 0.2], [0.0, params["phi"]]),
    )


def program() -> cq.AnalogProgram:
    return cq.program(
        cq.Register.chain(2, 7.0), pulse, {"omega": 9.0, "delta": 4.0, "phi": 0.7}
    ).to_target("cosmiq-ref-1")


def state(batch: int, seed: int, atoms: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    re, im = torch.randn(2, batch, 2**atoms, generator=g, dtype=F64)
    z = torch.complex(re, im)
    normalised: torch.Tensor = z / z.norm(dim=1, keepdim=True)
    return normalised


def reference(schedule: cq.Schedule, start: torch.Tensor, row: int = 0) -> torch.Tensor:
    """The reference's own stepping (tests/reference/_expm.py), from `start` instead of
    |g…g⟩: each breakpoint interval cut at the device clock, the Hamiltonian at each cell's
    midpoint, which is the emulator's cell model for these pulses."""
    data = schedule.to_data()
    edges = sorted({float(t) for channel in data.channels.values() for t in channel.times})
    psi = start.detach().numpy().astype(np.complex128)
    for begin, end in itertools.pairwise(edges):
        steps = max(1, math.ceil((end - begin) / DT - 1e-9))
        step = (end - begin) / steps
        for k in range(steps):
            values, vectors = np.linalg.eigh(hamiltonian(data, begin + (k + 0.5) * step, C6, row))
            psi = vectors @ (np.exp(-1j * values * step) * (vectors.conj().T @ psi))
    return torch.from_numpy(psi)


def big_rows(monkeypatch: pytest.MonkeyPatch, per_row: int = 400 * 2**20) -> None:
    """memory_estimate says each trajectory needs `per_row` bytes, so a small budget chunks."""
    monkeypatch.setattr(_engine, "memory_estimate", lambda n_atoms, batch, **kw: batch * per_row)


def test_starting_in_the_ground_state_is_the_default_run() -> None:
    schedule = program()()
    ground = torch.zeros(4, dtype=C128)
    ground[0] = 1.0
    default = DENSE.run(schedule, keep_state=True).state
    given = DENSE.run(schedule, keep_state=True, initial=ground).state
    assert default is not None
    assert given is not None
    torch.testing.assert_close(given, default, atol=1e-14, rtol=0)


@pytest.mark.parametrize("method", ["dense", "split", "krylov"])
def test_a_run_from_a_given_state_matches_the_reference(method: Method) -> None:
    with torch.no_grad():  # krylov is forward-only (D36)
        schedule = program()()
    start = state(1, seed=1)
    result = Emulator(method=method, tol=1e-9).run(
        schedule, observables=[density()], keep_state=True, initial=start
    )
    assert result.state is not None
    torch.testing.assert_close(result.state[0], reference(schedule, start[0]), atol=1e-8, rtol=0)
    assert "the run started from the given state (initial=), not |g…g⟩" in result.report.notes


def test_one_state_starts_every_row_and_rows_can_differ() -> None:
    with torch.no_grad():
        schedule = cq.program(
            cq.Register.chain(2, 7.0), pulse, {"omega": 9.0, "delta": 4.0, "phi": 0.7}
        ).to_target("cosmiq-ref-1")(X)
    start = state(2, seed=2)
    shared = DENSE.run(schedule, keep_state=True, initial=start[0]).state
    rows = DENSE.run(schedule, keep_state=True, initial=start).state
    assert shared is not None
    assert rows is not None
    assert rows.shape == (2, 4)
    for row in range(2):
        torch.testing.assert_close(
            rows[row], reference(schedule, start[row], row=row), atol=1e-8, rtol=0
        )
    torch.testing.assert_close(shared[1], reference(schedule, start[0], row=1), atol=1e-8, rtol=0)


def run_density(emulator: Emulator, schedule: cq.Schedule, z: torch.Tensor) -> torch.Tensor:
    start = z / z.norm(dim=-1, keepdim=True)
    return emulator.run(schedule, observables=[density()], initial=start).expectations["density"]


def test_the_gradient_reaches_the_initial_state() -> None:
    with torch.no_grad():
        schedule = program()()
    z = state(1, seed=3).requires_grad_(True)
    assert gradcheck(lambda v: run_density(DENSE, schedule, v), (z,))
    # The split adjoint returns the same cotangent of the initial state as dense autograd.
    (dense,) = torch.autograd.grad(run_density(DENSE, schedule, z).sum(), [z])
    split = Emulator(method="split", tol=1e-10)
    (adjoint,) = torch.autograd.grad(run_density(split, schedule, z).sum(), [z])
    torch.testing.assert_close(adjoint, dense, atol=1e-7, rtol=1e-6)


def test_a_gradient_reaches_the_state_and_the_program_together() -> None:
    prog = program()
    z = state(1, seed=4).requires_grad_(True)
    loss = run_density(Emulator(method="split", tol=1e-10), prog(), z).sum()
    grads = torch.autograd.grad(loss, [z, *prog.parameters()])
    assert all(bool(torch.isfinite(g).all()) and bool((g != 0).any()) for g in grads)


def test_chunks_take_their_rows_of_the_initial_state(monkeypatch: pytest.MonkeyPatch) -> None:
    prog = program()
    z = state(2, seed=5).requires_grad_(True)
    whole = run_density(DENSE, prog(X), z)
    expected = torch.autograd.grad(whole.sum(), [z, *prog.parameters()])
    big_rows(monkeypatch)
    chunked = Emulator(method="dense", max_memory=GIB // 2)
    result = chunked.run(prog(X), observables=[density()], initial=z / z.norm(dim=1, keepdim=True))
    assert (result.report.chunks, result.report.checkpointed) == (2, True)
    torch.testing.assert_close(result.expectations["density"], whole)
    got = torch.autograd.grad(result.expectations["density"].sum(), [z, *prog.parameters()])
    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a, b)


def test_shots_are_read_from_the_evolved_state() -> None:
    idle = cq.Schedule.from_drive(
        cq.Register.chain(1, 7.0),
        cq.Drive(cq.GlobalDrive(cq.constant(0.2, 0.0), cq.constant(0.2, 0.0))),
    )
    excited = torch.tensor([0.0, 1.0], dtype=C128)
    result = DENSE.run(idle, spec=REF, shots=50, seed=1, initial=excited)
    assert result.shots is not None
    assert bool((result.shots[0].labels == RYDBERG).all())


def test_a_complex64_state_is_accepted_and_moved_to_the_run() -> None:
    schedule = program()()
    start = state(1, seed=6).to(torch.complex64)
    result = DENSE.run(schedule, keep_state=True, initial=start)
    assert result.state is not None
    torch.testing.assert_close(
        result.state[0], reference(schedule, start[0].to(C128)), atol=1e-6, rtol=0
    )


def unnormalised() -> torch.Tensor:
    return torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=C128)


def nan_state() -> torch.Tensor:
    return torch.tensor([complex(math.nan, 0.0), 0, 0, 0], dtype=C128)


@pytest.mark.parametrize(
    ("initial", "message"),
    [
        (torch.ones(4, dtype=F64) / 2, "initial must be a complex torch tensor, not torch.float64"),
        ([1, 0, 0, 0], "initial must be a complex torch tensor, not list"),
        (torch.ones(8, dtype=C128), r"initial must be \[4\] or \[1, 4\].*got \[8\]"),
        (torch.ones(2, 4, dtype=C128) / 2, r"initial must be \[4\] or \[1, 4\].*got \[2, 4\]"),
        (nan_state(), "initial must be finite"),
        (unnormalised(), r"row 0's is off by 4\.14e-01; fix: divide it by its norm"),
    ],
)
def test_a_bad_initial_state_is_refused(initial: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        DENSE.run(program()(), initial=initial)


def test_initial_is_for_noiseless_runs_only() -> None:
    schedule = program()()
    start = state(1, seed=7)
    with pytest.raises(FormatError, match=r"initial= is for noiseless runs.*fix: drop noise="):
        DENSE.run(schedule, noise="device", observables=[density()], initial=start)
    with pytest.raises(FormatError, match="samples-only mode reads like the hardware"):
        Emulator(samples_only=True).run(schedule, shots=10, initial=start)
