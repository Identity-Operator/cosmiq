"""`split`: the merged step sequence, its two torch backends, and the error control."""

import itertools
import math
import re
import subprocess
import sys
import warnings
from collections.abc import Callable
from typing import Any

import pytest
import torch

from cosmiq._errors import FormatError
from cosmiq.emulator import _kron, _precision, _split, _triton
from cosmiq.emulator._contracts import EngineOptions, Evolution, Problem
from cosmiq.emulator._dense import evolve_dense, hamiltonians, initial_state
from cosmiq.emulator._engine import evolve
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_h, single_atom_u
from cosmiq.emulator._split import (
    Choice,
    KronBackend,
    Phases,
    RefBackend,
    Steps,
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


def evolve_noted(p: Problem, options: EngineOptions) -> Evolution:
    """`evolve`, where the run may end with its estimate above tol (complex64 on a hard
    problem): since 0.1.1 such a run warns (plan §5a), so this checks the warning instead of
    ignoring it. The run warns exactly once when its note says the estimate ended above tol,
    and never otherwise; any other warning still fails the test."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        evolution = evolve(p, options)
    # The run kept a result above tol ("... above tol (1e-04)"), not moved on ("...; using
    # double"), which warns.
    above = [
        n for n in evolution.info.notes if re.search(r"rounding over .* above tol \([^)]*\)$", n)
    ]
    messages = [str(w.message) for w in caught]
    assert len(messages) == len(above), (messages, above)
    assert all(" is above tol (" in m for m in messages), messages
    assert all(issubclass(w.category, UserWarning | FutureWarning) for w in caught)
    return evolution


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


def synthetic(scale: float, calls: list[int], order: int = 2) -> Callable[[int], torch.Tensor]:
    """ψ_n = 1 + scale/n^p, whose fine-run estimate on any pair is exactly scale/n^p."""

    def run_n(n: int) -> torch.Tensor:
        calls.append(n)
        return torch.full((2, 1), 1.0 + scale / n**order, dtype=C128)

    return run_n


def control(
    scale: float,
    tol: float,
    calls: list[int],
    *,
    start: int = 2,
    rounding: float = 1e-30,
    order: int = 2,
    **kw: object,
) -> Choice:
    return _split.control(
        run=synthetic(scale, calls, order),
        order=order,
        tol=tol,
        rounding=rounding,
        start=start,
        **kw,  # type: ignore[arg-type]
    )


def test_the_first_pair_keeps_its_fine_run_when_it_meets_tol() -> None:
    calls: list[int] = []
    first = control(1e-6, 1e-6, calls)
    assert calls == [2, 3]
    assert (first.n_sub, first.pair, first.meets, first.capped) == (3, (2, 3), True, False)
    assert first.error == pytest.approx(_split.TRUNCATION_MARGIN[2] * 1e-6 / 9)
    assert first.state is not None
    assert float(first.state[0, 0].real) == pytest.approx(1.0 + 1e-6 / 9)
    assert first.seconds >= 0.0
    again = control(1e-6, 1e-6, calls)  # nothing is remembered: the same work, the same answer
    assert calls == [2, 3, 2, 3]
    assert (again.n_sub, again.error) == (first.n_sub, first.error)


def test_a_pair_that_misses_grows_to_the_predicted_n() -> None:
    # 1.2e-4/n² meets 1e-8 from n = 110; from the pair at 2 and 3, n grows at most 8x.
    calls: list[int] = []
    choice = control(1e-4, 1e-8, calls)
    assert calls == [2, 3, 12, 24, 55, 110]
    assert (choice.n_sub, choice.pair) == (110, (55, 110))
    assert choice.error == pytest.approx(1.2e-4 / 110**2)


def test_a_pair_that_just_misses_reuses_its_fine_run() -> None:
    calls: list[int] = []
    choice = control(2.9e-5, 1e-6, calls, start=4)  # 3.48e-5/n² meets 1e-6 from n = 6
    assert calls == [2, 4, 6]
    assert (choice.n_sub, choice.pair) == (6, (4, 6))
    assert choice.error == pytest.approx(1.2 * 2.9e-5 / 36)  # Richardson for r = 1.5
    calls.clear()
    choice = control(6e-5, 1e-6, calls, start=8)  # 9 would do: at least REUSE times 8
    assert calls == [4, 8, 10]
    assert choice.pair == (8, 10)


def test_an_untrusted_pair_doubles_n_and_reuses_its_fine_run() -> None:
    calls: list[int] = []
    choice = control(1.0, 1.3e-6, calls)  # the coarse run's estimate is 1/4, 1/9, 1/36
    assert calls == [2, 3, 6, 12, 48, 96, 384, 768, 961]
    assert (choice.n_sub, choice.pair) == (961, (768, 961))


def test_rounding_moves_n_up_to_meet_tol() -> None:
    # Truncation alone (with its 1.2 margin) needs 11; with 1e-8 of rounding a substep, 11
    # misses, and 12 is the fewest that meets it.
    choice = control(1e-4, 1e-6, [], rounding=1e-8)
    assert choice.meets
    assert choice.n_sub == 12
    assert choice.error == pytest.approx(1.2e-4 / 144 + 12e-8)


def test_when_rounding_wins_the_smallest_estimate_is_kept() -> None:
    # 1.2e-4/n² + 1e-8·n is smallest at 29, 4.3e-7: above tol. The growth to it is capped at
    # 8x (24), and from there 29 is under REUSE times 24: more steps barely help.
    calls: list[int] = []
    choice = control(1e-4, 1e-7, calls, rounding=1e-8)
    assert calls == [2, 3, 12, 24]
    assert (choice.n_sub, choice.pair, choice.meets) == (24, (12, 24), False)
    assert choice.error == pytest.approx(1.2e-4 / 24**2 + 24e-8)
    calls.clear()
    there = control(1e-4, 1e-7, calls, rounding=1e-8, start=28)
    assert calls == [14, 28]
    assert (there.n_sub, there.meets) == (28, False)
    exact = control(0.0, 1e-7, [], rounding=1e-6, start=1)  # nothing to truncate: one substep
    assert (exact.n_sub, exact.meets) == (1, False)
    assert exact.error == pytest.approx(1e-6)


def test_a_settled_control_reports_only_a_trusted_pair() -> None:
    # Rounding wins at 62 substeps, where the control settles, but the run there is off: the
    # pairs at 31 and 62, and 62 and 124, aren't trusted, so it doubles on until a pair is.
    calls: list[int] = []

    def run(m: int) -> torch.Tensor:
        calls.append(m)
        return torch.full((2, 1), 1.0 + 1e-4 / m**2 + (0.2 if m == 62 else 0.0), dtype=C128)

    choice = _split.control(run=run, order=2, tol=5e-8, rounding=1e-9, start=2)
    assert calls == [2, 3, 12, 24, 31, 62, 124, 248]
    assert (choice.pair, choice.n_sub, choice.meets) == ((124, 248), 124, False)
    assert choice.error == pytest.approx(1.2e-4 / 124**2 + 124e-9)


def test_a_pair_above_the_window_shrinks_once() -> None:
    # Rounding dominates at 10 and 20; 2 substeps meet tol: one fresh pair there.
    calls: list[int] = []
    choice = control(1e-6, 1e-5, calls, rounding=1e-6, start=20)
    assert calls == [10, 20, 2, 3]
    assert (choice.n_sub, choice.meets) == (2, True)  # the more accurate of the pair


def test_a_gradient_run_keeps_the_fewest_substeps() -> None:
    assert control(1e-9, 1e-8, [], start=4).n_sub == 4  # the more accurate
    assert control(1e-9, 1e-8, [], start=4, smallest=True).n_sub == 2  # the cheaper backward


def test_both_runs_of_a_pair_have_at_least_least_substeps() -> None:
    # A coarse run below least_n can sit before Richardson's asymptotic range, where the fine
    # run's estimate comes out low: the pair moves up, its fine run at least REUSE times it.
    calls: list[int] = []
    choice = control(1e-9, 1e-8, calls, start=4, smallest=True, least=3)
    assert calls == [3, 4]
    assert (choice.pair, choice.n_sub) == ((3, 4), 3)
    assert _split.pair_for(4, 3) == (3, 4)
    assert _split.pair_for(2, 5) == (5, 7)
    assert _split.pair_for(9, 1) == (5, 9)
    # The fourth-order scheme's fine run is reported only with its coarse run at 2 substeps or
    # more (FEWEST): at one it's often short of its asymptotic range. A kept run of 1 substep
    # is the coarse run of (1, 2), whose own estimate holds.
    assert _split.pair_for(2, 1) == (2, 3)
    assert _split.pair_for(1, 1) == (1, 2)
    assert _split.pair_for(1, 2) == (2, 3)
    calls.clear()
    strang = control(1e-9, 1e-6, calls, start=1)  # Strang's too (an audit's sweep, 37/118)
    assert (calls, strang.pair, strang.n_sub) == ([1, 2], (1, 2), 1)
    calls.clear()
    both = control(1e-9, 1e-6, calls, start=1, order=4)  # both runs meet tol
    assert (calls, both.pair, both.n_sub) == ([1, 2], (1, 2), 1)  # the coarse run's estimate
    assert both.error == pytest.approx(1.25 * 16 * 1e-9 * (1 - 1 / 16) / 15)


def test_a_capped_control_stops_before_the_run_past_the_cap() -> None:
    calls: list[int] = []
    first = control(1e-4, 1e-8, calls, start=10, cap=8)
    assert calls == []
    assert (first.n_sub, first.state, first.capped, first.meets) == (10, None, True, False)
    assert first.pair == (5, 10)
    grown = control(1e-4, 1e-8, calls, cap=10)
    assert calls == [2, 3]
    assert (grown.n_sub, grown.pair, grown.capped) == (24, (12, 24), True)
    assert grown.error == pytest.approx(1.2e-4 / 9)


def test_without_rounding_the_next_n_is_the_truncations() -> None:
    assert _split._next(1.0, 1, 2, 0.0, 1e-4, 2) == (100, False)  # 1/n² ≤ 1e-4 from n = 100
    assert _split._next(1.0, 1, 2, 0.0, 1e-4, 200) == (200, False)  # at least `least`


def test_a_pair_one_ulp_above_tol_does_not_predict_itself() -> None:
    # The pair at 52 and 103 estimates 2.262230276604002e-11; (trunc·n²)/n², as `_next` once
    # recomputed it, is 2.2622302766040016e-11. With tol between the two, the pair missed tol,
    # predicted its own n, and ran again for ever (the audit's case, in numbers of our own).
    calls: list[int] = []

    def run(m: int) -> torch.Tensor:
        calls.append(m)
        assert len(calls) < 40, "the control loops"
        return torch.full((1, 1), 1.0 + 2e-7 / m**2, dtype=C128)

    choice = _split.control(run=run, order=2, tol=2.2622302766040016e-11, rounding=0.0, start=103)
    assert calls[:2] == [52, 103]
    assert (choice.n_sub > 103, choice.meets) == (True, True)


def test_order_four_richardson() -> None:
    calls: list[int] = []
    choice = control(3e-6, 1e-9, calls, order=4)  # 3.75e-6/n⁴ meets 1e-9 from n = 8
    assert calls == [2, 3, 4, 8]  # its coarse run at 2 substeps or more (FEWEST)
    assert choice.n_sub == 8
    assert choice.error == pytest.approx(1.25 * 3e-6 / 8**4)


def test_an_unreachable_tol_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FormatError, match="substeps per cell"):
        control(1.0, 1e-15, [])
    monkeypatch.setattr(_split, "N_SUB_LIMIT", 64)

    def stuck(n: int) -> torch.Tensor:  # an estimate that never falls
        return torch.full((1, 1), float(n), dtype=C128)

    with pytest.raises(FormatError, match="loosen tol"):
        _split.control(run=stuck, order=2, tol=1e-6, rounding=1e-30, start=2)


def test_the_rounding_rate_is_the_precision_model() -> None:
    eps = torch.finfo(torch.float32).eps
    # torch-kron rounds one Kronecker factor per group of at most five atoms.
    rate = _split.rounding_rate(4, 3000, C64, backend="torch-kron")
    assert rate == pytest.approx(_precision.ROUNDING * 2 * eps * 3000)
    fourth = _split.rounding_rate(4, 3000, C64, _split.FOURTH, backend="torch-kron")
    assert fourth == pytest.approx(_precision.ROUNDING_FOURTH * 2 * eps * 3000 * 6)  # 6 layers
    # torch-ref and Triton's forward round each atom's complex64 factor, and add up more.
    assert (_split.RefBackend.name, _triton.TritonBackend.name, "rust") == _split.PER_ATOM_BACKENDS
    for backend in _split.PER_ATOM_BACKENDS:
        rate = _split.rounding_rate(4, 3000, C64, backend=backend)
        assert rate == pytest.approx(_precision.PER_ATOM_ROUNDING * 2 * eps * 3000)
        fourth = _split.rounding_rate(4, 3000, C64, _split.FOURTH, backend=backend)
        assert fourth == pytest.approx(_precision.PER_ATOM_ROUNDING_FOURTH * 2 * eps * 3000 * 6)
    assert (_precision.PER_ATOM_ROUNDING, _precision.PER_ATOM_ROUNDING_FOURTH) == (0.3, 0.2)
    assert (_precision.ROUNDING, _precision.ROUNDING_FOURTH) == (0.1, 0.05)
    assert _split.rounding_rate(4, 3000, C128, backend="torch-ref") < 1e-11


def test_a_pair_keeps_its_substeps_within_one_radian() -> None:
    # Ω and Δ over the whole substep, the local field over the scheme's largest stage.
    bound = (10.0, 600.0, 900.0)
    assert _split.least_n(_split.STRANG, 0.004, bound) == 4  # 900 rad/µs · 4 ns = 3.6 rad
    assert _split.least_n(_split.FOURTH, 0.004, bound) == 3  # Δ: 2.4 rad (0.43·L: 1.6)
    assert _split.least_n(_split.FOURTH, 0.004, (10.0, 100.0, 900.0)) == 2  # 0.43·L: 1.6 rad
    assert _split.least_n(_split.STRANG, 0.004, (0.0, 0.0, 0.0)) == 1


def test_the_guess_is_the_truncation_model() -> None:
    bound = (12.0, 10.0, 236.4)  # a 6 µm chain under the profile's drive
    for scheme in (_split.STRANG, _split.FOURTH):
        p = scheme.order
        a = _split.CONSTANTS[p] * 25 * 20 * 0.004 ** (p + 1) * 12.0**2 * 236.4 ** (p - 1)
        expected = math.ceil((1.1 * a / 1e-4) ** (1 / p))
        got = _split.guess(scheme, dt=0.004, cells=25, atoms=20, bound=bound, tol=1e-4)
        assert got == expected
    lone = _split.guess(
        _split.STRANG, dt=0.004, cells=25, atoms=1, bound=(12.0, 10.0, 0.0), tol=1e-4
    )
    assert lone == 1  # no interaction: nothing to split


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
    first = evolve_noted(target, options)
    evolve_noted(drive(2, cells=cells, scale=0.9 * scale, spacing=6.0, jitter=0.0), options)
    second = evolve_noted(target, options)
    assert torch.equal(first.state, second.state)
    assert (first.info.n_sub, first.info.error_estimate) == (
        second.info.n_sub,
        second.info.error_estimate,
    )


# --- the schemes -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scheme", [_split.STRANG, _split.YOSHIDA, _split.SUZUKI, _split.BLANES_MOAN]
)
def test_every_scheme_is_a_symmetric_splitting_of_one_substep(scheme: _split.Scheme) -> None:
    assert sum(scheme.rotations) == pytest.approx(1.0)
    assert sum(scheme.phases) == pytest.approx(1.0)
    assert scheme.rotations == scheme.rotations[::-1]
    assert scheme.phases == scheme.phases[::-1]
    assert len(scheme.phases) == scheme.stages + 1
    assert scheme.merged == pytest.approx(2 * scheme.phases[0])
    assert len(set(scheme.phase_weights)) == len(scheme.phase_weights)
    assert scheme.reach == max(abs(b) for b in scheme.rotations)


def scheme_errors(scheme: _split.Scheme, p: Problem, ns: tuple[int, ...]) -> list[float]:
    exact = evolve_dense(p)
    v = interaction_diagonal(p.positions, p.c6)
    out = []
    for n in ns:
        tau = p.dt / n
        u = _split.scheme_u(p.omega, p.phase, p.detuning, tau, scheme)
        phases = Phases.build(v, tau, C128, scheme)
        state = integrate(KronBackend(p.n_atoms), u, initial_state(p, C128), phases, n, scheme)
        out.append(float((state - exact).norm()))
    return out


def test_the_fourth_order_schemes_are_fourth_order_and_blanes_moan_is_cheapest() -> None:
    p = drive(4, cells=20, scale=1.0, spacing=5.0, jitter=0.0)
    layers = {}
    for scheme in (_split.YOSHIDA, _split.SUZUKI, _split.BLANES_MOAN):
        coarse, fine = scheme_errors(scheme, p, (2, 4))
        assert coarse / fine == pytest.approx(16.0, rel=0.1)  # order 3 or 5 would be 8 or 32
        layers[scheme.name] = (fine * 4**4 / 1e-8) ** 0.25 * scheme.stages  # layers for 1e-8
    # On the benchmark's P-a sweep and most random drives Blanes-Moan needs the fewest layers
    # (about 0.7x Suzuki's, 0.4x Yoshida's); on a single random drive it's within 20% of Suzuki.
    assert _split.FOURTH is _split.BLANES_MOAN
    assert layers["Blanes-Moan S6"] < layers["Yoshida"]
    assert layers["Blanes-Moan S6"] < 1.2 * layers["Suzuki"]
    coarse, fine = scheme_errors(_split.STRANG, p, (2, 4))
    assert coarse / fine == pytest.approx(4.0, rel=0.05)


def test_u_comes_per_rotation_weight_and_phases_per_phase_weight() -> None:
    p = random_problem(3, 2, 2, per_row=True, seed=5)
    scheme = _split.BLANES_MOAN
    u = _split.scheme_u(p.omega, p.phase, p.detuning, 0.001, scheme)
    assert u.shape == (3, 2, 2, 3, 2, 2)
    for w, b in enumerate(scheme.rotation_weights):
        assert torch.allclose(u[w], single_atom_u(p.omega, p.phase, p.detuning, 0.001 * b))
    v = interaction_diagonal(p.positions, p.c6)
    phases = Phases.build(v, 0.001, C128, scheme)
    assert set(phases.arrays) == set(scheme.phase_weights)
    assert torch.allclose(phases[scheme.merged], torch.exp(-1j * 0.001 * scheme.merged * v))
    assert phases.to(C64)[scheme.merged].dtype == C64
    assert torch.equal(phases.conj()[scheme.merged], phases[scheme.merged].conj())


def test_a_fourth_order_run_resumes_anywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_split, "BLOCK", 2)
    p = random_problem(4, 5, 2, per_row=False, seed=6)
    scheme = _split.BLANES_MOAN
    v = interaction_diagonal(p.positions, p.c6)
    u = _split.scheme_u(p.omega, p.phase, p.detuning, p.dt / 2, scheme)
    steps = Steps(RefBackend(4), u, Phases.build(v, p.dt / 2, C128, scheme), 2, C128, scheme)
    assert steps.count == 5 * 2 * 6
    whole = steps.forward(initial_state(p, C128).clone(), 0, steps.count)
    x = steps.forward(initial_state(p, C128).clone(), 0, 17)
    assert torch.allclose(steps.forward(x.clone(), 17, steps.count), whole, atol=1e-13)


def test_u_is_built_in_pieces_and_its_tracked_version_matches_bitwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = random_problem(3, 7, 2, per_row=False, seed=31)
    tau, scheme = p.dt / 2, _split.FOURTH
    whole = _split.scheme_u(p.omega, p.phase, p.detuning, tau, scheme)
    assert len(_split.u_pieces(p.omega, scheme)) == 1
    monkeypatch.setattr(_split, "U_PIECE", 40)  # 3 weights x 2 rows x 3 atoms: 2 cells a piece
    assert [s.start for s in _split.u_pieces(p.omega, scheme)] == [0, 2, 4, 6]
    pieces = _split.scheme_u(p.omega, p.phase, p.detuning, tau, scheme)
    assert whole.shape == (3, 2, 7, 3, 2, 2)
    assert torch.allclose(pieces, whole, rtol=0, atol=1e-15)
    leaves = [x.clone().requires_grad_() for x in (p.omega, p.phase, p.detuning)]
    tracked = _split.tracked_scheme_u(leaves[0], leaves[1], leaves[2], tau, scheme)
    assert torch.equal(tracked, pieces)  # the same pieces: the gradient run's u is the probe's
    weights = torch.randn(tracked.shape, dtype=C128, generator=torch.Generator().manual_seed(1))
    got = torch.autograd.grad((tracked * weights).real.sum(), leaves)
    plain = [x.clone().requires_grad_() for x in (p.omega, p.phase, p.detuning)]
    taus = tau * torch.tensor(scheme.rotation_weights, dtype=F64)[:, None, None, None]
    direct = single_atom_u(plain[0], plain[1], plain[2], taus)
    expected = torch.autograd.grad((direct * weights).real.sum(), plain)
    for a, b in zip(got, expected, strict=True):
        assert torch.allclose(a, b, rtol=0, atol=1e-12)
    monkeypatch.setattr(_split, "U_PIECE", 1)  # one cell a piece, whatever its size
    assert len(_split.u_pieces(p.omega, scheme)) == 7


def test_a_block_holds_fewer_cells_when_a_cell_is_large() -> None:
    kron = KronBackend(10)  # two groups of 5 atoms: 2 x 32 x 32 entries a row
    assert kron.cell_entries(3) == 3 * 2 * 1024
    assert _split.block_cells(kron, 1) == min(_split.BLOCK, _split.BLOCK_BYTES // (16 * 2 * 2048))
    assert _split.block_cells(kron, 64) == 1  # a cell's pair alone is above BLOCK_BYTES
    assert _split.block_cells(RefBackend(4), 2) == _split.BLOCK
    assert RefBackend(4).cell_entries(2) == 2 * 4 * 4


def test_the_buffers_each_backend_counts() -> None:
    kron, ref = KronBackend(16), RefBackend(16)
    entries, build = kron.cell_entries(2), _split.BUILD_BYTES
    # complex128: every weight's block built at once (C1-c), each at BUILD_BYTES an entry;
    # complex64 builds a weight at a time: the other weights' blocks, and the one being built.
    assert kron.buffer_bytes(2, C128, 3, 5, backward=False) == 5 * entries * 3 * build
    assert kron.buffer_bytes(2, C64, 3, 5, backward=False) == 5 * entries * (2 * 8 + build)
    assert kron.buffer_bytes(2, C128, 1, 5, backward=False) == 5 * entries * build
    pair = kron.buffer_bytes(2, C128, 1, 5, backward=True)
    assert pair == 5 * 2 * entries * build + 16 * entries  # the inverse block, G_g
    # complex64 adds each group's float32 runs (4 groups of 4 atoms: 4096 rows, 4 runs).
    single = kron.buffer_bytes(2, C64, 2, 5, backward=True)
    runs = 4 * 2 * 2 * 4 * 8 * 256
    assert single == 5 * 2 * entries * (8 + build) + 2 * 16 * entries + runs
    pieces = 64 * 2 * min(1 << 16, _split.REF_CHUNK)
    assert ref.buffer_bytes(2, C128, 1, 5, backward=True) == (
        5 * ref.cell_entries(4) * build + 2 * 16 * 64 + pieces
    )


def test_steps_hand_their_tensors_over_and_take_them_back() -> None:
    p = random_problem(3, 4, 2, per_row=False, seed=32)
    v = interaction_diagonal(p.positions, p.c6)
    u = single_atom_u(p.omega, p.phase, p.detuning, p.dt / 2)
    phases = Phases.build(v, p.dt / 2, C128)
    steps = Steps(KronBackend(3), u, phases, 2, C128)
    expected = steps.forward(initial_state(p, C128), 0, steps.count)
    tensors = steps.pack()
    assert tensors[0].shape == (1, *u.shape)
    assert len(tensors) == 3
    assert not hasattr(steps, "u")
    assert not hasattr(steps, "phases")
    with pytest.raises(AttributeError):
        steps.op(0, 0)
    steps.unpack(tensors)
    assert torch.equal(steps.forward(initial_state(p, C128), 0, steps.count), expected)
    steps.release()
    assert not hasattr(steps, "post")


def test_torch_ref_reduces_a_piece_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(33)
    lam = torch.randn(2, 4, 2, 8, dtype=C128, generator=g)  # [B, A, 2, M]
    psi_bar = torch.randn(2, 4, 2, 8, dtype=C128, generator=g)
    expected = torch.einsum("bajm,bakm->bjk", lam, psi_bar)
    for chunk, single in ((1 << 14, False), (6, False), (40, True)):  # one piece, 1 x 3, 2 x 8
        monkeypatch.setattr(_split, "REF_CHUNK", chunk)
        acc = torch.zeros(2, 2, 2, dtype=C128)
        if single:
            _split._ref_reduce(acc, lam.to(C64), psi_bar.to(C64))
            reference = torch.einsum(
                "bajm,bakm->bjk", lam.to(C64).to(C128), psi_bar.to(C64).to(C128)
            )
            assert torch.allclose(acc, reference, rtol=0, atol=1e-12)
        else:
            _split._ref_reduce(acc, lam, psi_bar)
            assert torch.allclose(acc, expected, rtol=0, atol=1e-12)


# --- hard problems (the Stage 2 benchmark's adversarial set) --------------------------------


# The bench's adversarial bounds: cosmiq-ref-1's limits before D44 (2π·2.5 and 2π·20 MHz),
# above today's 2π·2.4 and 2π·18 MHz, so the engine is held to harder problems than a device
# allows.
OMEGA_MAX, DELTA_MAX = 2 * math.pi * 2.5, 2 * math.pi * 20.0


def exact(p: Problem) -> torch.Tensor:
    """ψ(T) from each cell's exp(-i·dt·H) by H's eigendecomposition: accurate to rounding,
    where dense's matrix_exp is about 4e-13 off a cell at the device's limits."""
    v = interaction_diagonal(p.positions, p.c6)
    h = single_atom_h(p.omega.detach(), p.phase.detach(), p.detuning.detach())
    psi = initial_state(p, C128)
    for k in range(p.n_cells):
        values, vectors = torch.linalg.eigh(hamiltonians(h[:, k], v))
        phases = torch.polar(torch.ones_like(values), -p.dt * values)
        psi = (vectors @ (phases * (vectors.mH @ psi[..., None])[..., 0])[..., None])[..., 0]
    return psi


def hard(name: str, grad: bool = False) -> Problem:
    g = torch.Generator().manual_seed(len(name))
    atoms, cells, batch = {"strong": (4, 40, 1), "lone": (1, 100, 1), "jumps": (3, 40, 1)}.get(
        name, (3, 20, 2)
    )
    omega = OMEGA_MAX * (0.3 + 0.7 * torch.rand(batch, cells, atoms, generator=g, dtype=F64))
    phase = 2 * torch.rand(batch, cells, generator=g, dtype=F64) - 1
    detuning = 20 * (2 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 1)
    spacing = torch.tensor([3.0 if name == "strong" else 5.5] * batch, dtype=F64)
    if name == "lone":
        detuning = detuning * DELTA_MAX / 20
    if name == "jumps":
        phase = math.pi * (torch.arange(cells, dtype=F64) % 2)[None]
    if name == "rows":  # an easy row at 9 µm, a hard one at 3.5 µm
        omega[0] *= 0.05
        spacing = torch.tensor([9.0, 3.5], dtype=F64)
    xs = spacing[:, None] * torch.arange(atoms, dtype=F64)
    positions = torch.stack([xs, torch.zeros_like(xs)], -1)
    return Problem(0.004, omega.requires_grad_(grad), phase, detuning, positions, C6)


@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("name", ["strong", "lone", "jumps", "rows"])
def test_hard_problems_keep_their_estimates_honest(name: str, precision: str) -> None:
    p = hard(name)
    evolution = evolve_noted(p, EngineOptions(method="split", precision=precision))  # type: ignore[arg-type]
    assert evolution.info.error_estimate is not None
    actual = float((evolution.state.to(C128) - exact(p)).norm(dim=-1).max())
    assert actual <= evolution.info.error_estimate


@pytest.mark.parametrize("name", ["strong", "rows"])
def test_a_gradient_run_on_hard_problems_keeps_an_honest_estimate(name: str) -> None:
    # The baseline extrapolated these below their probe pair (strong: n_sub 17 from a pair at
    # 27 and 54) and was under the actual error, by 15% and 2.8%: the kept run is now one of
    # the pair, at no fewer substeps than the angle's floor allows.
    p = hard(name, grad=True)
    evolution = evolve(p, EngineOptions(method="split", precision="double"))
    info = evolution.info
    assert info.error_estimate is not None
    actual = float((evolution.state.detach() - exact(p)).norm(dim=-1).max())
    assert actual <= info.error_estimate


def test_a_gradient_run_imports_neither_dynamo_nor_sympy() -> None:
    # torch.utils.checkpoint imports torch._dynamo on its first call (about 1 s with torch 2.2
    # here), and autograd.grad's grad_outputs torch.fx's symbolic shapes with sympy (0.6 s):
    # uᵢ's pieces rebuild their graphs without either. Printed at each stage: after `import
    # torch`, after a plain autograd.grad (what any torch user's backward loads), after
    # cosmiq's imports and after the run; cosmiq's imports and its run add neither.
    code = (
        "import sys, torch\n"
        "names = ('torch._dynamo', 'sympy')\n"
        "def show(): print(*(name in sys.modules for name in names))\n"
        "show()\n"
        "x = torch.ones(2, dtype=torch.float64, requires_grad=True)\n"
        "torch.autograd.grad((x * x).sum(), [x])\n"
        "show()\n"
        "from cosmiq.emulator._contracts import EngineOptions, Problem\n"
        "from cosmiq.emulator._engine import evolve\n"
        "show()\n"
        "omega = torch.full((1, 3, 2), 5.0, dtype=torch.float64, requires_grad=True)\n"
        "zero = torch.zeros(1, 3, 2, dtype=torch.float64)\n"
        "p = Problem(0.004, omega, torch.zeros(1, 3, dtype=torch.float64), zero,"
        " torch.tensor([[[0.0, 0.0], [6.0, 0.0]]], dtype=torch.float64), 5420158.53)\n"
        "torch.autograd.grad(evolve(p, EngineOptions()).state.abs().sum(), [omega])\n"
        "show()\n"
    )
    out = subprocess.run(  # noqa: S603 (our own interpreter and code)
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )
    stages = out.stdout.strip().splitlines()
    assert len(stages) == 4, stages
    assert stages[1:] == [stages[1]] * 3, stages  # cosmiq's imports and run: nothing more
    assert stages[1].split()[0] == "False", stages  # and torch itself no dynamo


def sweep_problem(seed: int, k: int) -> Problem:
    """The k-th problem of an engine audit's sweep with `seed` (N = 2-4, 3-32 cells of 5-50
    ns, a = 3-9 µm, Ω up to 2π·2.5 MHz and Δ up to ±2π·20 MHz per cell and atom)."""
    g = torch.Generator().manual_seed(seed)
    for _ in range(k + 1):
        r = torch.rand(6, generator=g, dtype=F64).tolist()
        atoms, cells = 2 + int(r[0] * 3), 3 + int(r[1] * 30)
        dt, a = [0.005, 0.01, 0.02, 0.05][int(r[2] * 4)], 3.0 + 6 * r[3]
        omega = OMEGA_MAX * torch.rand(1, cells, atoms, generator=g, dtype=F64)
        detuning = DELTA_MAX * (2 * torch.rand(1, cells, atoms, generator=g, dtype=F64) - 1)
        phase = (2 * math.pi * torch.rand(1, cells, generator=g, dtype=F64)) * (r[4] > 0.5)
    positions = torch.tensor([[(a * i, 0.5 * a * (i % 2)) for i in range(atoms)]], dtype=F64)
    return Problem(dt, omega, phase, detuning, positions, C6)


@pytest.mark.parametrize(
    ("seed", "k", "tol"),
    [(5, 47, 1e-4), (7, 71, 1e-4), (8, 49, 1e-5), (37, 118, 1e-3), (111, 114, 1e-6)],
)
def test_the_audits_worst_problems_keep_their_estimates_honest(
    seed: int, k: int, tol: float
) -> None:
    # Each was under its estimate (1.02-1.16x): a pair's coarse run below the angle's floor, at
    # one substep, or (111/114) with only the fourth-order scheme's largest stage held to it.
    p = sweep_problem(seed, k)
    evolution = evolve(p, EngineOptions(method="split", precision="double", tol=tol))
    assert evolution.info.error_estimate is not None
    actual = float((evolution.state - exact(p)).norm(dim=-1).max())
    assert actual <= evolution.info.error_estimate


# --- 0.2.0 C1-c and C1-d: the batched operands and the flat loop are 0.1.0's steps, bitwise ----


def base_ops(plan: list[tuple[int, int]], u: torch.Tensor, dtype: torch.dtype) -> list[object]:
    """`KronBackend.ops` as 0.1.0 (and v020-base) wrote it."""
    mats = [m.to(dtype) for m in _kron.kron_factors(u, plan)]
    return [[m[:, c] for m in mats] for c in range(u.shape[1])]


def base_inverse_ops(
    plan: list[tuple[int, int]], u: torch.Tensor, dtype: torch.dtype
) -> list[object]:
    """`KronBackend.inverse_ops` as 0.1.0 wrote it."""
    mats = []
    for m in _kron.kron_factors(_split.inverse_pair(u), plan):
        k = m.shape[-1]
        mats.append(m.to(dtype).permute(2, 0, 1, 3, 4).reshape(u.shape[1], -1, k, k))
    return [[m[c] for m in mats] for c in range(u.shape[1])]


def stepwise(
    steps: Steps, x: torch.Tensor, start: int, stop: int, *, cells: bool = False
) -> torch.Tensor:
    """0.1.0's `Steps.forward` (or, `cells`, its `Steps.cell` over every cell) on torch-kron:
    a step at a time, each block's operands built per weight with `base_ops`."""
    assert isinstance(steps.backend, KronBackend)
    runner, size = steps.backend.runner(x), steps.block
    built: dict[int, tuple[int, list[object]]] = {}
    for j in range(start, stop):
        cell, stage = j // steps.per_cell, j % steps.stages
        weight, block = steps.weight[stage], cell // size
        if weight not in built or built[weight][0] != block:
            u = steps.u[weight, :, block * size : (block + 1) * size]
            built[weight] = (block, base_ops(steps.backend.plan, u, steps.dtype))
        op = built[weight][1][cell % size]
        if cells:
            first, last = j % steps.per_cell == 0, j % steps.per_cell == steps.per_cell - 1
            runner.step(
                op, steps.start if first else None, steps.end if last else steps.post[stage]
            )
        else:
            runner.step(op, steps.start if j == 0 else None, steps.after(j))
    return runner.state


def flat_steps(
    atoms: int, cells: int, batch: int, n_sub: int, scheme: _split.Scheme, dtype: torch.dtype
) -> tuple[Steps, torch.Tensor]:
    p = random_problem(atoms, cells, batch, per_row=batch > 1, seed=7 * atoms + n_sub)
    tau = p.dt / n_sub
    u = _split.scheme_u(p.omega, p.phase, p.detuning, tau, scheme)
    phases = Phases.build(interaction_diagonal(p.positions, p.c6), tau, dtype, scheme)
    psi = torch.randn(batch, 1 << atoms, dtype=C128, generator=torch.Generator().manual_seed(3))
    return Steps(KronBackend(atoms), u, phases, n_sub, dtype, scheme), psi.to(dtype)


@pytest.mark.parametrize("atoms", [2, 4, 7, 11])  # one, one, two and three groups
@pytest.mark.parametrize("scheme", [_split.STRANG, _split.FOURTH], ids=["strang", "order4"])
@pytest.mark.parametrize("n_sub", [1, 3])
@pytest.mark.parametrize("dtype", [C128, C64])
def test_the_flat_forward_is_the_step_by_step_one_bitwise(
    monkeypatch: pytest.MonkeyPatch,
    atoms: int,
    scheme: _split.Scheme,
    n_sub: int,
    dtype: torch.dtype,
) -> None:
    monkeypatch.setattr(_split, "BLOCK", 2)  # blocks end inside the run, and inside a range
    steps, psi = flat_steps(atoms, 5, 2, n_sub, scheme, dtype)
    expected = stepwise(steps, psi.clone(), 0, steps.count)
    whole = steps.forward(psi.clone(), 0, steps.count)
    assert torch.equal(whole, expected)
    # Resumed anywhere: mid-cell, at a cell's edge, mid-block, and the last step alone.
    per_cell = steps.per_cell
    for cuts in ((1, per_cell + 2), (per_cell, 3 * per_cell + 1), (steps.count - 1,)):
        x = psi.clone()
        edges = (0, *cuts, steps.count)
        for a, b in itertools.pairwise(edges):
            x = steps.forward(x, a, b)
        assert torch.equal(x, expected), cuts
    piece = stepwise(steps, psi.clone(), 0, per_cell + 2)
    assert torch.equal(steps.forward(psi.clone(), 0, per_cell + 2), piece)


@pytest.mark.parametrize("atoms", [3, 7])
@pytest.mark.parametrize("scheme", [_split.STRANG, _split.FOURTH], ids=["strang", "order4"])
@pytest.mark.parametrize("n_sub", [1, 2])
def test_a_cell_alone_is_its_steps_bitwise(atoms: int, scheme: _split.Scheme, n_sub: int) -> None:
    steps, psi = flat_steps(atoms, 4, 1, n_sub, scheme, C128)
    expected = stepwise(steps, psi.clone(), 0, steps.count, cells=True)
    runner = steps.backend.runner(psi.clone())
    for cell in range(steps.n_cells):
        steps.cell(runner, cell)
    assert torch.equal(runner.state, expected)


def test_a_one_step_run_has_both_its_phases() -> None:
    steps, psi = flat_steps(3, 1, 1, 1, _split.STRANG, C128)
    assert steps.count == 1
    expected = stepwise(steps, psi.clone(), 0, 1)
    assert torch.equal(steps.forward(psi.clone(), 0, 1), expected)
    runner = steps.backend.runner(psi.clone())
    steps.cell(runner, 0)
    assert torch.equal(runner.state, expected)
    # torch-ref's runner takes `Runner.layers` as written: the first phase alone, then the step.
    ref = Steps(RefBackend(3), steps.u, steps.phases, 1, C128)
    by_step = ref.backend.runner(psi.clone())
    by_step.step(ref.op(0, 0), ref.start, ref.end)
    assert torch.equal(ref.forward(psi.clone(), 0, 1), by_step.state)
    runner = ref.backend.runner(psi.clone())
    ref.cell(runner, 0)
    assert torch.equal(runner.state, by_step.state)


@pytest.mark.parametrize("atoms", [1, 2, 5, 6, 10, 13, 14])
@pytest.mark.parametrize("dtype", [C128, C64])
def test_the_operands_are_0_1_0s_bitwise_in_the_same_layout(atoms: int, dtype: torch.dtype) -> None:
    backend = KronBackend(atoms)
    g = torch.Generator().manual_seed(atoms)
    u = torch.randn(3, 2, 4, atoms, 2, 2, dtype=C128, generator=g)  # [W, B, c, N, 2, 2]
    by_weight = backend.weight_ops(u, dtype)
    for w in range(3):
        for got in (backend.ops(u[w], dtype), by_weight[w]):
            want = base_ops(backend.plan, u[w], dtype)
            for a, b in zip(got, want, strict=True):
                for x, y in zip(_split._tensors(a), _split._tensors(b), strict=True):
                    assert x.stride() == y.stride()
                    assert torch.equal(x, y)
        inverse = backend.inverse_ops(u[w], dtype)
        for a, b in zip(inverse, base_inverse_ops(backend.plan, u[w], dtype), strict=True):
            for x, y in zip(_split._tensors(a), _split._tensors(b), strict=True):
                assert x.is_contiguous()
                assert torch.equal(x, y)


def test_every_weight_is_built_at_once_in_double_and_in_turn_in_single(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = KronBackend(6)
    u = torch.randn(3, 1, 2, 6, 2, 2, dtype=C128, generator=torch.Generator().manual_seed(5))
    calls: list[int] = []
    real = _kron.kron_blocks

    def spy(u: torch.Tensor, *args: Any, **kw: Any) -> list[torch.Tensor]:
        calls.append(u.dim())
        return real(u, *args, **kw)

    monkeypatch.setattr(_kron, "kron_blocks", spy)
    backend.weight_ops(u, C128)
    assert calls == [6]  # one build, [W, B, c, N, 2, 2]
    calls.clear()
    backend.weight_ops(u, C64)
    assert calls == [5, 5, 5]  # a weight at a time, each cast before the next
    calls.clear()
    triton = _triton.TritonBackend(6)  # operands of its own: its `ops`, a weight at a time
    got = triton.weight_ops(u, C128)
    assert calls == []
    for w in range(3):
        for x, y in zip(got[w], triton.ops(u[w], C128), strict=True):
            assert torch.equal(_split._tensor(x), _split._tensor(y))


def test_a_forward_block_lets_go_of_the_last_before_it_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_split, "BLOCK", 2)
    steps, psi = flat_steps(4, 5, 1, 1, _split.FOURTH, C128)
    held: list[list[tuple[bool, int]]] = []
    real = steps.backend.weight_ops

    def spy(u: torch.Tensor, dtype: torch.dtype) -> list[list[object]]:
        held.append(list(steps._blocks))
        return real(u, dtype)

    monkeypatch.setattr(steps.backend, "weight_ops", spy)
    steps.forward(psi.clone(), 0, steps.count)
    assert held == [[], [], []]  # blocks 0, 1, 2 of 5 cells: nothing forward held at each build
    steps.op(4, 1, inverse=True)
    steps.op(0, 0)  # an inverse block stays while a forward one is rebuilt
    assert held[-1] == [(True, 1)]


# --- 0.2.0 C1-a: fine-at-one ---------------------------------------------------------------


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("smallest", [False, True])
def test_fine_at_one_keeps_the_fine_run_when_its_coarse_run_misses(
    order: int, smallest: bool
) -> None:
    m, rounding = _split.FINE_AT_ONE[order], 1e-12
    calls: list[int] = []
    # ψ_n = 1 + 1e-6/n^p: the coarse run's estimate is TRUNCATION_MARGIN times 1e-6, above
    # tol; the fine run's m·1e-6/2^p (1.07e-7 for order 4, 3.4e-7 for Strang), below it.
    choice = control(
        1e-6,
        5e-7,
        calls,
        start=1,
        order=order,
        rounding=rounding,
        smallest=smallest,
        fine_at_one=m,
    )
    assert calls == [1, 2]
    assert (choice.n_sub, choice.pair, choice.meets, choice.fine_at_one) == (2, (1, 2), True, True)
    gap = float(
        _precision.row_norms(synthetic(1e-6, [], order)(1) - synthetic(1e-6, [], order)(2)).max()
    )
    assert choice.error == m * gap / (2**order - 1) + 2 * rounding  # to the last bit
    assert choice.state is not None
    assert float(choice.state[0, 0].real) == 1.0 + 1e-6 / 2**order
    without = control(1e-6, 5e-7, calls, start=1, order=order, rounding=rounding, smallest=smallest)
    assert without.pair != (1, 2)  # 0.1.0 walks on to the next pair
    assert not without.fine_at_one


@pytest.mark.parametrize("order", [2, 4])
def test_fine_at_one_changes_nothing_else(order: int) -> None:
    m = _split.FINE_AT_ONE[order]
    cases = [
        (1e-6, 1e-5, {}),  # the coarse run meets tol: it's kept, as in 0.1.0
        (1e-6, 1e-9, {}),  # the fine run misses with the margin too: 0.1.0's next pair
        (0.2, 1e-3, {}),  # an untrusted pair (the coarse run's estimate above ASYMPTOTIC)
        (1e-6, 2e-7, {"start": 4}),  # a pair other than (1, 2)
        (1e-6, 2e-7, {"start": 1, "least": 2}),  # a pair other than (1, 2)
        (1e-6, 2e-7, {"cap": 1}),  # capped before it runs
    ]
    for scale, tol, kw in cases:
        options = {"start": 1, "order": order, "rounding": 1e-12, **kw}
        calls: list[int] = []
        got = control(scale, tol, calls, fine_at_one=m, **options)  # type: ignore[arg-type]
        plain: list[int] = []
        want = control(scale, tol, plain, **options)  # type: ignore[arg-type]
        assert calls == plain, (scale, tol, kw)
        assert not got.fine_at_one
        assert (got.n_sub, got.error, got.pair, got.meets, got.capped) == (
            want.n_sub,
            want.error,
            want.pair,
            want.meets,
            want.capped,
        )
        if want.state is not None:
            assert got.state is not None
            assert torch.equal(got.state, want.state)
    assert _split.FINE_AT_ONE == {2: 1.35, 4: 1.71}  # the frozen margins (contracts, S19)


def test_fine_at_one_is_only_for_the_pair_one_two(monkeypatch: pytest.MonkeyPatch) -> None:
    # The margin was measured for (1, 2) only (code audit m6): a pair (1, 3) at the same
    # numbers, which would meet tol with it, walks on as 0.1.0 does.
    monkeypatch.setattr(_split, "pair_for", lambda start, least: (1, 3))
    options: dict[str, Any] = {"start": 1, "order": 4, "rounding": 1e-12}
    calls: list[int] = []
    got = control(1e-6, 5e-7, calls, fine_at_one=_split.FINE_AT_ONE[4], **options)
    plain: list[int] = []
    want = control(1e-6, 5e-7, plain, **options)
    assert calls == plain
    assert calls[:2] == [1, 3]
    assert not got.fine_at_one
    assert (got.n_sub, got.error, got.pair) == (want.n_sub, want.error, want.pair)
