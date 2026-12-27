"""The readouts on the engine (`_rust_obs`, `cosmiq._rs.obs_*`): `density()`, `correlation()`
and a diagonal over |ψ|², dense and sparse, against the torch readout (0.1.0's arithmetic) to
rounding, the same bits at every thread count, gradients of any order, the boundary's checks,
and which runs take them (the chunks the engine evolved)."""

from typing import Any, Literal

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import _rs
from cosmiq.devices import get
from cosmiq.emulator import _observables, _rust_obs, correlation, density, diagonal
from cosmiq.emulator._blockade_api import SparseReadout
from cosmiq.emulator._observables import Readout

F64 = torch.float64
REL = 1e-13
"""Agreement with the torch readout, relative to the largest value: sums of at most 2^16 terms
of [0, 1], each order's rounding about 2^16·2^-53 relative at worst; written before the run."""


def _p(rows: int, atoms: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    p = torch.rand(rows, 1 << atoms, dtype=F64)
    return p / p.sum(1, keepdim=True)


def _close(a: torch.Tensor, b: torch.Tensor, rel: float = REL) -> None:
    scale = float(b.abs().max()) or 1.0
    assert float((a - b).abs().max()) <= rel * scale, (a - b).abs().max()


@pytest.mark.parametrize("atoms", [1, 2, 5, 8, 12, 14, 16])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("pairs", [False, True])
def test_sums_match_the_torch_readout(atoms: int, rows: int, pairs: bool) -> None:
    """[R, N] and [R, N, N] against `_reduce`, N up to 16 (several chunks a row from 14)."""
    p = _p(rows, atoms, seed=atoms)
    _close(_rust_obs.sums(p, atoms, pairs), _observables._reduce(p, atoms, pairs=pairs))


@pytest.mark.parametrize("pairs", [False, True])
def test_sums_are_the_same_bits_at_every_thread_count(pairs: bool) -> None:
    p = _p(3, 15, seed=7)
    g = torch.rand((3, 15, 15) if pairs else (3, 15), dtype=F64)
    outs = []
    for k in (1, 2, 3, 4, 7):
        _rs.set_threads(k)
        spread = _rust_obs._Spread.apply(g, 15, pairs, None, 1 << 15)  # type: ignore[no-untyped-call,unused-ignore]
        outs.append((_rust_obs.sums(p, 15, pairs), spread))
    _rs.set_threads(0)
    for s, t in outs[1:]:
        assert torch.equal(s, outs[0][0])
        assert torch.equal(t, outs[0][1])


@pytest.mark.parametrize("pairs", [False, True])
def test_gradients_match_the_torch_readout_to_second_order(pairs: bool) -> None:
    """d/dp of ⟨c, sums(p)⟩ (the transpose) and a second-order term through the cotangent."""
    atoms = 6
    p0 = _p(2, atoms, seed=3)
    shape = (2, atoms, atoms) if pairs else (2, atoms)
    c0 = torch.rand(shape, dtype=F64)
    results = []
    for native in (True, False):
        p = p0.clone().requires_grad_()
        c = c0.clone().requires_grad_()
        out = (
            _rust_obs.sums(p, atoms, pairs)
            if native
            else _observables._reduce(p, atoms, pairs=pairs)
        )
        (g,) = torch.autograd.grad((out * c).sum(), p, create_graph=True)
        (gc,) = torch.autograd.grad((g * p0).sum(), c)
        results.append((g.detach(), gc))
    _close(results[0][0], results[1][0])
    _close(results[0][1], results[1][1])


def test_gradcheck_and_gradgradcheck() -> None:
    p = _p(2, 4, seed=1).requires_grad_()
    for pairs in (False, True):
        assert torch.autograd.gradcheck(lambda x, pairs=pairs: _rust_obs.sums(x, 4, pairs), (p,))
        assert torch.autograd.gradgradcheck(
            lambda x, pairs=pairs: _rust_obs.sums(x, 4, pairs), (p,)
        )
    w = torch.rand(16, dtype=F64)
    assert torch.autograd.gradcheck(lambda x: _rust_obs.dot(x, w), (p,))
    assert torch.autograd.gradgradcheck(lambda x: _rust_obs.dot(x, w), (p,))


@pytest.mark.parametrize("pairs", [False, True])
def test_sparse_sums_match_the_torch_readout(pairs: bool) -> None:
    """Keys (bit q = atom q) against SparseReadout's torch sums, and their gradient."""
    n = 10
    torch.manual_seed(5)
    keys = torch.randperm(1 << n)[:300].to(torch.int64)
    dist = torch.rand(300, dtype=F64)
    outs = []
    for native in (True, False):
        p = dist.clone().requires_grad_()
        reading = SparseReadout(keys, p, n, 0.0, 0.0, native=native)
        assert reading.native is native
        value = reading.raw_pairs if pairs else reading.raw_density
        (g,) = torch.autograd.grad(value.sum(), p)
        outs.append((value.detach(), g))
    _close(outs[0][0], outs[1][0])
    _close(outs[0][1], outs[1][1])


def test_dot_matches_the_torch_readout_and_falls_back() -> None:
    p = _p(3, 9, seed=2)
    w = torch.randn(1 << 9, dtype=F64)
    reading = Readout(p, 9, native=True)
    _close(reading.weighted(w), p @ w)
    wg = w.clone().requires_grad_()  # weights that require grad stay on torch
    assert torch.equal(reading.weighted(wg).detach(), p @ w)
    assert torch.equal(Readout(p, 9).weighted(w), p @ w)  # not native: torch


def test_native_needs_float64_contiguous_cpu() -> None:
    p = _p(2, 4, seed=0)
    assert Readout(p, 4, native=True).native
    assert not Readout(p, 4).native
    assert not Readout(p.float(), 4, native=True).native
    assert not Readout(p.t().contiguous().t(), 4, native=True).native
    assert not _rust_obs.fits(p[0])


def test_boundary_checks() -> None:
    p = np.zeros(2 * 8)
    out = np.zeros(2 * 3)
    _rs.obs_sums(p, 2, 8, 3, False, None, out)
    with pytest.raises(ValueError, match="2\\^n"):
        _rs.obs_sums(p, 2, 8, 4, False, None, np.zeros(8))
    with pytest.raises(ValueError, match="1 <= n <= 30"):
        _rs.obs_sums(p, 2, 8, 0, False, None, out)
    with pytest.raises(ValueError, match="p has"):
        _rs.obs_sums(p[:15], 2, 8, 3, False, None, out)
    with pytest.raises(ValueError, match="out has"):
        _rs.obs_sums(p, 2, 8, 3, True, None, out)
    with pytest.raises(ValueError, match="rows"):
        _rs.obs_sums(p, 0, 8, 3, False, None, out)
    keys = np.array([0, 1, 2, 9], dtype=np.int64)
    with pytest.raises(ValueError, match="in \\[0, 2\\^n\\)"):
        _rs.obs_sums(np.zeros(4), 1, 4, 3, False, keys, np.zeros(3))
    with pytest.raises(ValueError, match="1 <= n <= 63"):
        _rs.obs_sums(np.zeros(4), 1, 4, 64, False, keys, np.zeros(64))
    with pytest.raises(ValueError, match="keys has"):
        _rs.obs_sums(np.zeros(4), 1, 4, 4, False, keys[:3], np.zeros(4))
    with pytest.raises(ValueError, match="not C-contiguous"):
        _rs.obs_sums(np.zeros(32)[::2], 2, 8, 3, False, None, out)
    with pytest.raises(ValueError, match="g has"):
        _rs.obs_spread(np.zeros(5), 2, 8, 3, False, None, p)
    with pytest.raises(ValueError, match="rows"):
        _rs.obs_spread(np.zeros(0), 0, 8, 3, False, None, p)
    with pytest.raises(ValueError, match="w has"):
        _rs.obs_dot(p, 2, 8, np.zeros(7), np.zeros(2))
    with pytest.raises(ValueError, match="rows"):
        _rs.obs_dot(p, 0, 8, np.zeros(8), np.zeros(2))
    with pytest.raises(ValueError, match="len"):
        _rs.obs_dot(p, 2, 0, np.zeros(0), np.zeros(2))


def _schedule(atoms: int, grad: bool) -> tuple[Any, torch.Tensor]:
    det = torch.tensor([-12.0, -3.0, 8.0, 14.0], dtype=F64, requires_grad=grad)
    drive = cq.GlobalDrive(
        cq.pwl([0.0, 0.1, 0.4, 0.5], [0.0, 9.0, 9.0, 0.0]), cq.pwl([0.0, 0.2, 0.3, 0.5], det)
    )
    return cq.Schedule.from_drive(cq.Register.chain(atoms, 6.0), drive), det


@pytest.mark.parametrize("method", ["split", "dense", "density_matrix"])
def test_runs_on_the_engine_read_on_the_engine(
    method: Literal["split", "dense", "density_matrix"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run the engine evolved reads its density, correlation and diagonal there; the same
    run on torch-kron reads them on torch; the values and the gradient agree."""
    calls: list[str] = []
    real_sums, real_dot = _rust_obs.sums, _rust_obs.dot

    def spy_sums(*a: Any, **k: Any) -> torch.Tensor:
        calls.append("sums")
        return real_sums(*a, **k)

    def spy_dot(*a: Any, **k: Any) -> torch.Tensor:
        calls.append("dot")
        return real_dot(*a, **k)

    monkeypatch.setattr(_rust_obs, "sums", spy_sums)
    monkeypatch.setattr(_rust_obs, "dot", spy_dot)
    atoms = 4
    weights = torch.arange(1 << atoms, dtype=F64)
    out = {}
    for backend in ("auto", "torch-kron"):
        calls.clear()
        schedule, det = _schedule(atoms, True)
        dm = method == "density_matrix"
        r = cq.Emulator(method=method, backend=backend).run(
            schedule,
            observables=[density(), correlation(), diagonal(weights)],
            spec=get("cosmiq-ref-1"),
            noise="device" if dm else None,
            trajectories=3 if dm else None,
            seed=1 if dm else None,
        )
        e = r.expectations
        total = e["density"].sum() + e["correlation"].sum() + e["diagonal"].sum()
        (grad,) = torch.autograd.grad(total, det)
        out[backend] = (
            e["density"].detach(),
            e["correlation"].detach(),
            e["diagonal"].detach(),
            grad,
        )
        assert ("sums" in calls and "dot" in calls) is (backend == "auto"), (backend, calls)
    for a, b in zip(out["auto"], out["torch-kron"], strict=True):
        assert a is not None
        assert b is not None
        _close(a, b, 1e-10)


def test_blockade_reads_on_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """The blockade fast mode's sparse readout runs on the engine when its cells do."""
    from emulator import test_blockade_api as tb

    seen: list[bool] = []
    real = SparseReadout.__init__

    def spy(self: SparseReadout, *a: Any, **k: Any) -> None:
        real(self, *a, **k)
        seen.append(self.native)

    monkeypatch.setattr(SparseReadout, "__init__", spy)
    r = tb.BLOCKADE.run(
        tb.chain(8, tb.sweep()), observables=[density(), correlation()], spec=tb.REF
    )
    assert seen
    assert all(seen)
    assert r.expectations["density"].shape[-1] == 8
