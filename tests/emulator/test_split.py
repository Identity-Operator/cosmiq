"""`split`: the merged step sequence, its two torch backends, and the error control."""

import math
from collections.abc import Callable

import pytest
import torch

from cosmiq._errors import FormatError
from cosmiq.emulator import _precision, _split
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
    first = choose(1e-4, 1e-8, calls)
    assert calls == [1, 2]
    assert (first.n_sub, first.probe, first.minimal) == (105, 1, 105)
    assert first.error == pytest.approx(_split.TRUNCATION_MARGIN * 1e-4 / 105**2)
    assert first.error <= 1e-8
    assert first.state is None
    assert first.seconds >= 0.0
    again = choose(1e-4, 1e-8, calls)  # nothing is remembered: the same work, the same answer
    assert calls == [1, 2, 1, 2]
    assert (again.n_sub, again.error) == (first.n_sub, first.error)


def test_rounding_moves_n_sub_up_to_meet_tol() -> None:
    # Truncation alone (with its 1.1 margin) needs 11; with 1e-8 of rounding a substep, 11
    # misses, and 12 is the smallest that meets it.
    choice = choose(1e-4, 1e-6, [], rounding=1e-8)
    assert choice.meets
    assert choice.n_sub == 12
    assert choice.error == pytest.approx(1.1e-4 / 144 + 12e-8)


def test_when_rounding_wins_the_smallest_estimate_is_chosen() -> None:
    # 1.1e-4/n² + 1e-8·n is smallest near (2.2e-4/1e-8)^(1/3) ≈ 28, at 4.2e-7: above tol.
    choice = choose(1e-4, 1e-7, [], rounding=1e-8)
    assert not choice.meets
    assert choice.n_sub == 28
    assert choice.error == pytest.approx(1.1e-4 / 28**2 + 28e-8)
    assert choice.error > 1e-7
    exact = choose(0.0, 1e-7, [], rounding=1e-6)  # nothing to truncate: one substep
    assert (exact.n_sub, exact.meets) == (1, False)
    assert exact.error == pytest.approx(1e-6)


def test_the_rounding_rate_is_the_precision_model() -> None:
    eps = torch.finfo(torch.float32).eps
    rate = _split.rounding_rate(4, 3000, C64)
    assert rate == pytest.approx(_precision.ROUNDING * 2 * eps * 3000)
    fourth = _split.rounding_rate(4, 3000, C64, _split.FOURTH)
    assert fourth == pytest.approx(_precision.ROUNDING_FOURTH * 2 * eps * 3000 * 6)  # 6 layers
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
    choice = choose(1.0, 1.2e-6, calls)
    assert calls == [1, 2, 4, 8, 16, 32]
    assert (choice.n_sub, choice.probe) == (958, 16)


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


def test_order_four_richardson() -> None:
    calls: list[int] = []

    def run_n(n: int) -> torch.Tensor:  # ψ_n = 1 + scale/n⁴: the estimate is exactly scale/n⁴
        calls.append(n)
        return torch.full((1, 1), 1.0 + 3e-6 / n**4, dtype=C128)

    choice = choose_n_sub(
        bound=(1.0, 1.0, 0.0), dt=0.004, tol=1e-9, rounding=1e-30, run=run_n, order=4
    )
    assert calls == [1, 2]
    assert choice.n_sub == math.ceil((1.1 * 3e-6 / 1e-9) ** 0.25)  # 8
    assert choice.error == pytest.approx(1.1 * 3e-6 / 8**4)


def test_a_probe_run_that_already_meets_tol_is_used() -> None:
    # n_sub 3 is enough; the probe's fine run (4) is there and meets tol too.
    up = choose(5e-6, 1e-6, [], bound=(500.0, 0.0, 0.0))  # probe at 2 and 4
    assert (up.probe, up.minimal, up.n_sub) == (2, 3, 4)
    assert up.state is not None
    assert up.error == pytest.approx(1.1 * 5e-6 / 16)
    # n_sub 1 is enough; the probe's coarse run (2) is the cheapest one there.
    down = choose(1e-7, 1e-6, [], bound=(500.0, 0.0, 0.0))
    assert (down.n_sub, down.state is not None) == (2, True)
    # With heavy rounding the fine run would miss tol at 4: n_sub 3, run afresh.
    fresh = choose(2e-6, 1e-6, [], bound=(500.0, 0.0, 0.0), rounding=2.3e-7)
    assert (fresh.n_sub, fresh.state) == (3, None)
    # A gradient run doesn't take the larger probe run either: its backward would pay for it.
    exact = choose_n_sub(
        bound=(500.0, 0.0, 0.0),
        dt=0.004,
        tol=1e-6,
        rounding=1e-30,
        run=synthetic(5e-6, []),
        inflate=False,
    )
    assert (exact.minimal, exact.n_sub, exact.state) == (3, 3, None)


def test_a_quick_look_does_not_grow() -> None:
    calls: list[int] = []
    quick = choose_n_sub(
        bound=(1.0, 1.0, 0.0),
        dt=0.004,
        tol=1e-6,
        rounding=1e-30,
        run=synthetic(1.0, calls),
        grow=False,
    )
    assert calls == [1, 2]
    assert not quick.settled
    assert choose(1e-4, 1e-6, []).settled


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
    # The other weights' blocks, and the one being built.
    assert kron.buffer_bytes(2, C128, 3, 5, backward=False) == 5 * entries * (2 * 16 + build)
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
