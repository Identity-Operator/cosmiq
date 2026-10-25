"""`split`: the merged step sequence, its two torch backends, and the error control."""

from collections.abc import Callable

import pytest
import torch

from cosmiq._errors import FormatError
from cosmiq.emulator import _split
from cosmiq.emulator._contracts import EngineOptions, Problem
from cosmiq.emulator._dense import evolve_dense, initial_state
from cosmiq.emulator._engine import evolve
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_u
from cosmiq.emulator._split import (
    Choice,
    KronBackend,
    Phases,
    RefBackend,
    Steps,
    choose_n_sub,
    drive_bound,
    integrate,
    ref_rotate,
)

F64, C64, C128 = torch.float64, torch.complex64, torch.complex128
C6 = 5420158.53


def random_problem(atoms: int, cells: int, batch: int, *, per_row: bool, seed: int) -> Problem:
    g = torch.Generator().manual_seed(seed)
    grid = torch.stack([7.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    rows = batch if per_row else 1
    return Problem(
        dt=0.004,
        omega=4.0 + 8.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64),
        phase=2.0 * torch.rand(batch, cells, generator=g, dtype=F64) - 1.0,
        detuning=20.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 10.0,
        positions=grid.expand(rows, atoms, 2)
        + 0.2 * torch.randn(rows, atoms, 2, generator=g, dtype=F64),
        c6=C6,
    )


def run(p: Problem, backend: _split.Backend, n_sub: int, dtype: torch.dtype) -> torch.Tensor:
    v = interaction_diagonal(p.positions, p.c6)
    u = single_atom_u(p.omega, p.phase, p.detuning, p.dt / n_sub)
    phases = Phases.build(v, p.dt / n_sub, dtype)
    return integrate(backend, u, initial_state(p, dtype), phases, n_sub)


def by_hand(p: Problem, n_sub: int) -> torch.Tensor:
    """The unmerged Strang product, one substep at a time, out of place."""
    tau = p.dt / n_sub
    v = interaction_diagonal(p.positions, p.c6)
    half = torch.exp(-0.5j * tau * v)
    u = single_atom_u(p.omega, p.phase, p.detuning, tau)
    x = initial_state(p, C128)
    for k in range(p.n_cells):
        for _ in range(n_sub):
            x = half * ref_rotate(half * x, u[:, k])
    return x


@pytest.mark.parametrize("atoms", [1, 3, 6, 11])
@pytest.mark.parametrize("per_row", [False, True])
def test_both_backends_are_the_strang_product(atoms: int, per_row: bool) -> None:
    p = random_problem(atoms, 3, 2, per_row=per_row, seed=atoms)
    expected = by_hand(p, 2)
    for backend in (RefBackend(atoms), KronBackend(atoms)):
        assert torch.allclose(run(p, backend, 2, C128), expected, atol=1e-12)
        single = run(p, backend, 2, C64)
        assert single.dtype == C64
        assert torch.allclose(single.to(C128), expected, atol=2e-6)


def test_strang_converges_at_second_order_and_richardson_sees_it() -> None:
    p = random_problem(3, 6, 1, per_row=False, seed=1)
    exact = evolve_dense(p)
    backend = KronBackend(3)
    states = [run(p, backend, n, C128) for n in (2, 4)]
    errors = [float((s - exact).norm()) for s in states]
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.02)
    estimate = 4.0 / 3.0 * float((states[0] - states[1]).norm())
    assert estimate == pytest.approx(errors[0], rel=0.02)


def test_steps_resume_anywhere_and_build_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_split, "BLOCK", 2)
    p = random_problem(4, 5, 2, per_row=False, seed=2)
    v = interaction_diagonal(p.positions, p.c6)
    u = single_atom_u(p.omega, p.phase, p.detuning, p.dt / 3)
    steps = Steps(KronBackend(4), u, Phases.build(v, p.dt / 3, C128), 3, C128)
    whole = steps.forward(initial_state(p, C128).clone(), 0, steps.count)
    seen: list[int] = []
    x = steps.forward(initial_state(p, C128).clone(), 0, 7, lambda j, s: seen.append(j))
    x = steps.forward(x.clone(), 7, steps.count)
    assert seen == list(range(7))
    assert torch.allclose(x, whole, atol=1e-13)


def test_the_phases_and_the_bound() -> None:
    v = torch.tensor([[0.0, 3.0, 50.0, 1e4]], dtype=F64)
    phases = Phases.build(v, 0.01, C128)
    assert torch.allclose(phases.full, phases.half**2)
    assert torch.allclose(phases.conj().half, phases.half.conj())
    omega = torch.tensor([[[1.0, 3.0]]], dtype=F64)
    detuning = torch.tensor([[[-7.0, 2.0]]], dtype=F64)
    assert drive_bound(omega, detuning, 40.0) == (3.0, 7.0, 40.0)


def synthetic(scale: float, calls: list[int]) -> Callable[[int], torch.Tensor]:
    """ψ_n = 1 + scale/n², whose estimate (4/3)|ψ_n - ψ_2n| is exactly scale/n²."""

    def run_n(n: int) -> torch.Tensor:
        calls.append(n)
        return torch.full((2, 1), 1.0 + scale / n**2, dtype=C128)

    return run_n


def choose(
    scale: float,
    tol: float,
    calls: list[int],
    bound: tuple[float, float, float] = (1.0, 1.0, 0.0),
    rounding: float = 1e-30,
) -> Choice:
    return choose_n_sub(
        bound=bound, dt=0.004, tol=tol, rounding=rounding, run=synthetic(scale, calls)
    )


def test_the_probe_sizes_n_sub_to_tol_on_every_call() -> None:
    calls: list[int] = []
    first = choose(1.1e-4, 1e-8, calls)
    assert calls == [1, 2]
    assert (first.n_sub, first.probe) == (105, 1)
    assert first.error == pytest.approx(1.1e-4 / 105**2)
    assert first.error <= 1e-8
    assert first.state is None
    assert first.seconds >= 0.0
    again = choose(1.1e-4, 1e-8, calls)  # nothing is remembered: the same work, the same answer
    assert calls == [1, 2, 1, 2]
    assert (again.n_sub, again.error) == (first.n_sub, first.error)


def test_rounding_moves_n_sub_up_to_meet_tol() -> None:
    # Truncation alone needs 11 (1.1e-4/11² < tol); with 1e-8 of rounding a substep, 11
    # misses, and 12 is the smallest that meets it.
    choice = choose(1.1e-4, 1e-6, [], rounding=1e-8)
    assert choice.meets
    assert choice.n_sub == 12
    assert choice.error == pytest.approx(1.1e-4 / 144 + 12e-8)


def test_when_rounding_wins_the_smallest_estimate_is_chosen() -> None:
    # 1e-4/n² + 1e-8·n is smallest near (2e-4/1e-8)^(1/3) ≈ 27.1, at 4.07e-7: above tol.
    choice = choose(1e-4, 1e-7, [], rounding=1e-8)
    assert not choice.meets
    assert choice.n_sub == 27
    assert choice.error == pytest.approx(1e-4 / 27**2 + 27e-8)
    assert choice.error > 1e-7
    exact = choose(0.0, 1e-7, [], rounding=1e-6)  # nothing to truncate: one substep
    assert (exact.n_sub, exact.meets) == (1, False)
    assert exact.error == pytest.approx(1e-6)


def test_the_rounding_rate_is_the_precision_model() -> None:
    assert _split.rounding_rate(4, 3000, C64) == pytest.approx(
        0.5 * 2 * torch.finfo(torch.float32).eps * 3000
    )
    assert _split.rounding_rate(4, 3000, C128) < 1e-11


def test_the_probe_pair_is_reused_when_it_is_the_answer() -> None:
    calls: list[int] = []
    assert choose(1e-9, 1e-8, calls).state is not None  # n_sub 1: the coarse run
    fine = choose(3e-8, 1e-8, calls)  # n_sub = 2: the fine run
    assert fine.n_sub == 2
    assert fine.state is not None
    assert float(fine.state[0, 0].real) == pytest.approx(1.0 + 3e-8 / 4)


def test_a_probe_far_from_the_asymptotic_range_grows_by_four() -> None:
    calls: list[int] = []
    choice = choose(1.0, 1.1e-6, calls)
    assert calls == [1, 2, 4, 8, 16, 32]
    assert (choice.n_sub, choice.probe) == (954, 16)


def test_the_probe_starts_from_the_largest_frequency() -> None:
    calls: list[int] = []
    choose(1e-9, 1.0, calls, bound=(10.0, 600.0, 900.0))
    assert calls[0] == 4  # 900 rad/µs · 4 ns = 3.6 rad, at most 1 rad a substep


def test_an_unreachable_tol_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FormatError, match="substeps per cell"):
        choose(1.0, 1e-15, [])
    monkeypatch.setattr(_split, "N_SUB_LIMIT", 64)

    def stuck(n: int) -> torch.Tensor:  # an estimate that never falls
        return torch.full((1, 1), float(n), dtype=C128)

    with pytest.raises(FormatError, match="loosen tol"):
        choose_n_sub(bound=(1.0, 1.0, 0.0), dt=0.004, tol=1e-6, rounding=1e-30, run=stuck)


def drive(seed: int, *, cells: int, scale: float, spacing: float, jitter: float) -> Problem:
    g = torch.Generator().manual_seed(seed)
    grid = torch.stack([spacing * torch.arange(4, dtype=F64), torch.zeros(4, dtype=F64)], 1)
    return Problem(
        dt=0.004,
        omega=scale * (4 + 8 * torch.rand(1, cells, 4, generator=g, dtype=F64)),
        phase=2 * torch.rand(1, cells, generator=g, dtype=F64) - 1,
        detuning=scale * (40 * torch.rand(1, cells, 4, generator=g, dtype=F64) - 20),
        positions=grid[None] + jitter * torch.randn(1, 4, 2, generator=g, dtype=F64),
        c6=C6,
    )


def test_random_drives_on_one_structure_meet_tol_and_their_estimates() -> None:
    # The lead's check in miniature: random drives and jittered positions on one structure,
    # each against dense.
    tol = 1e-6
    for seed in range(4):
        p = drive(seed, cells=30, scale=1.0, spacing=5.0, jitter=0.1)
        evolution = evolve(p, EngineOptions(method="split", precision="double", tol=tol))
        assert evolution.info.re_estimated
        assert evolution.info.error_estimate is not None
        actual = float((evolution.state - evolve_dense(p)).norm())
        assert actual <= tol
        assert actual <= 1.1 * evolution.info.error_estimate


@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize(("cells", "scale"), [(2, 0.1), (5, 0.5), (60, 1.0)])
def test_a_result_does_not_depend_on_what_ran_before(
    precision: str, cells: int, scale: float
) -> None:
    options = EngineOptions(method="split", backend="torch-kron", precision=precision)  # type: ignore[arg-type]
    target = drive(1, cells=cells, scale=scale, spacing=6.0, jitter=0.0)
    first = evolve(target, options)
    evolve(drive(2, cells=cells, scale=0.9 * scale, spacing=6.0, jitter=0.0), options)
    second = evolve(target, options)
    assert torch.equal(first.state, second.state)
    assert (first.info.n_sub, first.info.error_estimate) == (
        second.info.n_sub,
        second.info.error_estimate,
    )
