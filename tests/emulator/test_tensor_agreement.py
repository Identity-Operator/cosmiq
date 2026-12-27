"""space="tensor"'s local steps after Rust step 5 (brief tn §1) against today's path
(`tensor_reference`: rust-core 9c8e091's pieces), at thresholds written before the first run:

- a forward run's densities within `RESULT_REL` of today's (‖Δ‖∞/‖today‖∞), and the
  gradient of a loss of them with respect to every cell's Ω and Δ within `GRADIENT_REL`;
- each changed piece against its own reference: the Lanczos tail is the engine's tridiagonal
  exponential (`_rs.kry_tri_exp`) with the same bits at 1 and 4 threads; the in-place Lanczos
  of a forward run against the autograd one, within `PIECE_REL`; H_eff's products (plain
  and by physical blocks) and the environments against today's einsums on the chain's own
  MPO, within `PIECE_REL`; the MPO structure the blocks rest on.

The run is N = 8 on the tested chain and the sweep (wl.py's tensor-fwd), its first `CELLS`
cells, with the products as the rule picks them and by blocks throughout.
"""

import math
from collections.abc import Iterator

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import _rs
from cosmiq.emulator import _tensor, _tensor_mpo, _tensor_tdvp
from cosmiq.emulator import _tensor_cells as cells
from emulator import tensor_reference
from emulator.test_tensor_api import sweep
from emulator.test_tensor_engine import hermitian, random_state

F64, C128 = torch.float64, torch.complex128
RESULT_REL = 1e-12
"""Densities: ‖Δ‖∞/‖today's‖∞ (brief tn §1)."""
GRADIENT_REL = 1e-10
"""Gradients: ‖Δ‖∞/‖today's‖∞ (brief tn §1)."""
PIECE_REL = 1e-13
"""One local piece (a Lanczos exponential, an H_eff product, an environment) against its
reference on the same inputs: ‖Δ‖∞/‖reference‖∞, rounding only (a few hundred eps)."""
CELLS = 40
N = 8


def program() -> tuple[_tensor_mpo.Static, torch.Tensor, torch.Tensor]:
    schedule = cq.Schedule.from_drive(cq.Register.chain(N, cells.SPACING), cq.Drive(sweep()))
    samples = schedule.sample(cells.DT)
    mpo = _tensor_mpo.static(
        np.asarray(schedule.register.positions, dtype=np.float64), cells.C6, cells.reach(N)
    )
    omega = samples.amplitude[0, :CELLS].to(F64)
    delta = samples.detuning[0, :CELLS].to(F64)
    return mpo, omega, delta


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


def densities() -> tuple[torch.Tensor, _tensor_tdvp.Trace, _tensor_tdvp.Stats]:
    mpo, omega, delta = program()
    with torch.no_grad():  # as a forward run (`_tensor_api.run`)
        mps, trace, stats = _tensor_tdvp.evolve(
            mpo, omega, delta, dt=cells.DT, chi=cells.bond(N), checkpointed=False
        )
        return _tensor.measure(mps, False)[0], trace, stats


def gradient() -> torch.Tensor:
    mpo, omega, delta = program()
    om, de = omega.clone().requires_grad_(True), delta.clone().requires_grad_(True)
    mps, _, _ = _tensor_tdvp.evolve(mpo, om, de, dt=cells.DT, chi=cells.bond(N), checkpointed=True)
    # Not antisymmetric (run 1 took linspace(-1, 1)): the chain and the drive are symmetric
    # under reflection, so the densities are too, an antisymmetric loss is 0 and its gradient
    # rounding (about 1e-10), which the relative rule then compared (6.9e-6 and 1.3e-5).
    weights = (torch.arange(N, dtype=F64) + 1.0) ** 2 / N**2
    (_tensor.measure(mps, False)[0] @ weights).backward()  # type: ignore[no-untyped-call,unused-ignore]
    assert om.grad is not None
    assert de.grad is not None
    return torch.cat([om.grad, de.grad])


BLOCKS = [_tensor_tdvp.BLOCKS, 0]
"""The run's own rule (N = 8: the plain products throughout), and the physical blocks at every
product (`_tensor_tdvp.blocks`), the chain's ends included."""


@pytest.mark.parametrize("blocks", BLOCKS)
def test_a_forward_run_agrees_with_todays_path(
    blocks: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_tensor_tdvp, "BLOCKS", blocks)
    ours, trace, stats = densities()
    with monkeypatch.context() as m:
        tensor_reference.patch(m)
        today, today_trace, today_stats = densities()
    assert rel(ours, today) <= RESULT_REL, rel(ours, today)
    assert [c.ranks for c in trace.cells] == [c.ranks for c in today_trace.cells]
    assert stats.max_bond == today_stats.max_bond > 4


@pytest.mark.parametrize("blocks", BLOCKS)
def test_a_gradient_agrees_with_todays_path(blocks: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_tensor_tdvp, "BLOCKS", blocks)
    ours = gradient()
    with monkeypatch.context() as m:
        tensor_reference.patch(m)
        today = gradient()
    assert rel(ours, today) <= GRADIENT_REL, rel(ours, today)


# --- the pieces -------------------------------------------------------------------------------


@pytest.fixture
def threads() -> Iterator[None]:
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)
    _rs.set_threads(before)


@pytest.mark.usefixtures("threads")
def test_the_tail_is_the_engines_exponential_at_any_thread_count() -> None:
    g = np.random.default_rng(3)
    for m in (1, 2, 9, 40):
        alpha = g.normal(0.0, 300.0, m).tolist()
        beta = np.abs(g.normal(0.0, 100.0, m - 1)).tolist()
        out = []
        for k in (1, 4):
            torch.set_num_threads(k)
            _rs.set_threads(k)
            out.append(_tensor_tdvp._tail(alpha, beta, 0.01))
        assert out[0] == out[1] == _rs.kry_tri_exp(alpha, beta, 0.01)


@pytest.mark.parametrize("step", [0.01, -0.01])
def test_the_plain_lanczos_is_the_autograd_one(step: float) -> None:
    h = hermitian(64, 30.0, 7)
    v = random_state(6, 8).reshape(4, 4, 4)

    def apply(x: torch.Tensor) -> torch.Tensor:
        return (h @ x.reshape(-1)).reshape(x.shape)

    runs = []
    for grad in (True, False):
        trace, stats = _tensor_tdvp.CellTrace(), _tensor_tdvp.Stats()
        with torch.set_grad_enabled(grad):
            out = _tensor_tdvp.expm(apply, v, step, _tensor_tdvp._Cursor(trace, stats))
        runs.append((out, trace.lengths, stats.residual))
        trace.done = True
        with torch.set_grad_enabled(grad):  # a replay: the recorded length, the same result
            again = _tensor_tdvp.expm(apply, v, step, _tensor_tdvp._Cursor(trace, None))
        assert torch.equal(again, out)
    (auto, lengths, residual), (plain, plain_lengths, plain_residual) = runs
    assert lengths == plain_lengths
    assert 1 < lengths[0] < _tensor_tdvp.LANCZOS_MAX
    assert math.isclose(residual, plain_residual, rel_tol=1e-9)
    assert rel(plain, auto) <= PIECE_REL
    want = torch.linalg.matrix_exp(-1j * step * h) @ v.reshape(-1)
    assert torch.allclose(plain.reshape(-1), want, atol=1e-11, rtol=0)


def mpo_at(n: int) -> list[torch.Tensor]:
    positions = np.stack([cells.SPACING * np.arange(n, dtype=np.float64), np.zeros(n)], 1)
    static = _tensor_mpo.static(positions, cells.C6, cells.reach(n))
    return _tensor_mpo.at(static, torch.tensor(13.1, dtype=F64), torch.tensor(-41.5, dtype=F64))


def test_the_mpos_blocks_are_diagonal_but_one() -> None:
    """What `_tensor_tdvp._left` and `_right` rest on, at every site of the tested sizes: the
    only block off the physical diagonal is the single-atom term, in the first row and the last
    column."""
    for n in cells.SIZES:
        for w in mpo_at(n):
            for t, s in ((0, 1), (1, 0)):
                off = w[:, :, t, s].clone()
                assert off[0, -1] != 0
                off[0, -1] = 0
                assert torch.count_nonzero(off) == 0


def tensors(seed: int, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=C128)


SHAPES = [
    (8, 0, 4),
    (8, 3, 16),
    (12, 5, 16),
    (12, 5, 32),
    (16, 7, 32),
    (16, 7, 64),
    (16, 14, 8),
    (16, 14, 64),
]
"""(N, j, χ): the pair (j, j + 1) and the site j + 1 of the chain's MPO at bonds χ (at j = 0
the left bond is 1): the start of the chain, the middle at N = 8, 12 and 16, the end."""


@pytest.mark.parametrize(("n", "j", "chi"), SHAPES)
def test_the_products_and_environments_are_todays(n: int, j: int, chi: int) -> None:
    mpo = mpo_at(n)
    x = 1 if j == 0 else chi
    left = tensors(1, x, mpo[j].shape[0], x)
    right = tensors(2, chi, mpo[j + 1].shape[1], chi)
    theta = tensors(3, x, 2, 2, chi)
    want = tensor_reference.two_site(left, mpo[j], mpo[j + 1], right)(theta)
    assert rel(_tensor_tdvp.two_site(left, mpo[j], mpo[j + 1], right)(theta), want) <= PIECE_REL
    middle = tensors(4, chi, mpo[j + 1].shape[0], chi)
    site = tensors(5, chi, 2, chi)
    right1 = tensors(6, chi, mpo[j + 1].shape[1], chi)
    want = tensor_reference.one_site(middle, mpo[j + 1], right1)(site)
    assert rel(_tensor_tdvp.one_site(middle, mpo[j + 1], right1)(site), want) <= PIECE_REL
    grown = _tensor_tdvp.grow_left(middle, site, mpo[j + 1])
    assert rel(grown, tensor_reference.grow_left(middle, site, mpo[j + 1])) <= PIECE_REL
    grown = _tensor_tdvp.grow_right(right1, site, mpo[j + 1])
    assert rel(grown, tensor_reference.grow_right(right1, site, mpo[j + 1])) <= PIECE_REL
    big = _tensor_tdvp.blocks(x, mpo[j].shape[1], x, chi)
    assert big == (chi >= 32)  # SHAPES runs both forms


def test_the_blocks_rule() -> None:
    assert _tensor_tdvp.blocks(32, 13, 32, 32)  # N = 12's middle at χ = 32
    assert not _tensor_tdvp.blocks(16, 13, 16, 16)  # χ = 16: the plain products
    assert not _tensor_tdvp.blocks(1, 17, 1, 64)  # the chain's first pair
