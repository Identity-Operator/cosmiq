"""space="tensor"'s engine (Stage 8.2, contracts B1): the MPO against a dense H, the SVD's
backward against torch's, Lanczos against matrix_exp, a TDVP sweep pair at full bond dimension
against the exact propagator, measurements against a dense state, the gradient against finite
differences of the frozen map, the trace's replay, the guard and the Lanczos warning."""

import math
from typing import Any

import numpy as np
import pytest
import torch
from torch.autograd.gradcheck import gradcheck

from cosmiq._errors import Refused
from cosmiq.emulator import _tensor, _tensor_mpo, _tensor_svd, _tensor_tdvp
from cosmiq.emulator import _tensor_cells as cells

F64, C128 = torch.float64, torch.complex128
C6 = cells.C6


def chain(n: int, spacing: float = 6.0, jitter: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(5)
    grid = np.stack([spacing * np.arange(n, dtype=np.float64), np.zeros(n)], 1)
    return grid + jitter * rng.standard_normal((n, 2))


def site_op(single: torch.Tensor, i: int, n: int) -> torch.Tensor:
    """`single` on atom i of n (atom 0 the most significant), dense."""
    out = torch.ones(1, 1, dtype=C128)
    for j in range(n):
        out = torch.kron(out, single if j == i else torch.eye(2, dtype=C128))
    return out


def dense_h(positions: np.ndarray, omega: float, delta: float, reach: int) -> torch.Tensor:
    n = positions.shape[0]
    v = _tensor_mpo.couplings(positions, C6)
    x = torch.tensor([[0.0, 0.5], [0.5, 0.0]], dtype=C128)
    occ = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=C128)
    h = torch.zeros(1 << n, 1 << n, dtype=C128)
    for i in range(n):
        h = h + omega * site_op(x, i, n) - delta * site_op(occ, i, n)
        for j in range(i + 1, min(n, i + reach + 1)):
            h = h + float(v[i, j]) * site_op(occ, i, n) @ site_op(occ, j, n)
    return h


def mpo_dense(sites: list[torch.Tensor]) -> torch.Tensor:
    m = sites[0][0]  # [v, s', s]
    for w in sites[1:]:
        m = torch.einsum("vab,vutc->uatbc", m, w)
        m = m.reshape(m.shape[0], m.shape[1] * 2, m.shape[3] * 2)
    return m[0]


def mps_dense(mps: list[torch.Tensor]) -> torch.Tensor:
    out = mps[0].reshape(2, -1)
    for site in mps[1:]:
        out = (out @ site.reshape(site.shape[0], -1)).reshape(-1, site.shape[2])
    return out.reshape(-1)


def to_mps(psi: torch.Tensor, n: int) -> list[torch.Tensor]:
    """A state as a right-canonical MPS with its centre at site 0, at full bond dimension."""
    sites: list[torch.Tensor] = []
    right = 1
    cur = psi.reshape(-1, 2)
    for _ in range(n - 1, 0, -1):
        u, s, vh = torch.linalg.svd(cur, full_matrices=False)
        sites.insert(0, vh.reshape(-1, 2, right))
        right = vh.shape[0]
        cur = (u * s).reshape(-1, 2 * right)
    sites.insert(0, cur.reshape(1, 2, right))
    return sites


def random_state(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    psi = torch.randn(1 << n, generator=g, dtype=C128)
    out: torch.Tensor = psi / torch.linalg.vector_norm(psi)
    return out


def exact_measure(psi: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    p = (psi.abs() ** 2).real
    bits = torch.tensor([[(x >> (n - 1 - i)) & 1 for i in range(n)] for x in range(1 << n)])
    bits = bits.to(F64)
    return p @ bits, (bits * p[:, None]).T @ bits


# --- the MPO ----------------------------------------------------------------------------------


@pytest.mark.parametrize("reach", [2, 4])
def test_the_mpo_is_the_dense_hamiltonian(reach: int) -> None:
    positions = chain(5, 4.8, jitter=0.004)
    mpo = _tensor_mpo.static(positions, C6, reach)
    sites = _tensor_mpo.at(mpo, torch.tensor(1.3, dtype=F64), torch.tensor(-0.7, dtype=F64))
    assert [tuple(w.shape[:2]) for w in sites] == [(1, reach + 2)] + [(reach + 2,) * 2] * 3 + [
        (reach + 2, 1)
    ]
    want = dense_h(positions, 1.3, -0.7, reach)
    assert torch.allclose(mpo_dense(sites), want, atol=1e-9, rtol=0)
    v = _tensor_mpo.couplings(positions, C6)
    tail = sum(v[i, j] for i in range(5) for j in range(i + reach + 1, 5))
    assert mpo.tail == pytest.approx(tail, rel=1e-12)
    assert mpo.reach == reach
    assert (mpo.tail == 0.0) == (reach == 4)


# --- the SVD ----------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(6, 4), (4, 6), (5, 5)])
def test_the_svd_backward_is_torchs_for_the_truncated_forward(shape: tuple[int, int]) -> None:
    g = torch.Generator().manual_seed(1)
    a = torch.randn(*shape, generator=g, dtype=C128)
    weight = torch.randn(*shape, generator=g, dtype=C128)
    k = 3

    def loss(svd: Any, x: torch.Tensor) -> torch.Tensor:
        u, s, vh = svd(x)
        approx = (u[:, :k] * s[:k]) @ vh[:k]
        out: torch.Tensor = (weight.conj() * approx).real.sum() + (s[:k] ** 2).sum()
        return out

    x = a.clone().requires_grad_(True)
    (ours,) = torch.autograd.grad(loss(_tensor_svd.svd, x), [x])
    (theirs,) = torch.autograd.grad(
        loss(lambda y: torch.linalg.svd(y, full_matrices=False), x), [x]
    )
    assert torch.allclose(ours, theirs, atol=1e-10, rtol=0)


def test_the_svd_backward_moves_the_relative_phase() -> None:
    """The named case of the lead's B1 correction: dA = i·ε·u_1·v_1^H changes the state (A_k
    moves by the same), so the derivative along it isn't 0, and it is torch's."""
    g = torch.Generator().manual_seed(6)
    a = torch.randn(5, 4, generator=g, dtype=C128)
    weight = torch.randn(5, 4, generator=g, dtype=C128)
    u, _, vh = torch.linalg.svd(a, full_matrices=False)
    direction = 1j * torch.outer(u[:, 0], vh[0])
    exact = float((weight.conj() * direction).real.sum())  # d/dε of Re tr(W^H A_2)
    assert abs(exact) > 1e-3
    for svd in (_tensor_svd.svd, lambda y: torch.linalg.svd(y, full_matrices=False)):
        x = a.clone().requires_grad_(True)
        uu, s, vv = svd(x)
        loss = (weight.conj() * ((uu[:, :2] * s[:2]) @ vv[:2])).real.sum()
        (grad,) = torch.autograd.grad(loss, [x])
        assert float((grad.conj() * direction).real.sum()) == pytest.approx(exact, rel=1e-9)


def test_the_svd_backward_is_finite_on_degenerate_values() -> None:
    u = torch.linalg.qr(torch.randn(4, 4, dtype=C128))[0]
    a = (u * torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=C128)) @ u.mH
    x = a.clone().requires_grad_(True)
    uu, s, vh = _tensor_svd.svd(x)
    ((uu[:, :2] * s[:2]) @ vh[:2]).abs().sum().backward()  # type: ignore[no-untyped-call,unused-ignore]
    assert x.grad is not None
    assert bool(torch.isfinite(x.grad).all())


def test_the_rule_keeps_and_reports() -> None:
    s = torch.tensor([1.0, 0.5, 1e-9, 1e-11, 0.0], dtype=F64)
    assert _tensor_svd.keep(s, 32) == 3
    assert _tensor_svd.keep(s, 2) == 2
    assert _tensor_svd.keep(torch.tensor([0.0, 0.0], dtype=F64), 4) == 2  # 0 >= 0: kept
    total = float((s**2).sum())
    assert _tensor_svd.discarded(s, 2) == pytest.approx((1e-18 + 1e-22) / total, rel=1e-12)


# --- Lanczos ----------------------------------------------------------------------------------


def hermitian(dim: int, scale: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    m = torch.randn(dim, dim, generator=g, dtype=C128)
    return scale * (m + m.mH) / 2


@pytest.mark.parametrize("step", [0.05, -0.05])
def test_lanczos_is_the_exponential(step: float) -> None:
    h = hermitian(64, 3.0, 2)
    v = random_state(6, 3).reshape(4, 4, 4)
    trace = _tensor_tdvp.CellTrace()
    stats = _tensor_tdvp.Stats()
    out = _tensor_tdvp.expm(
        lambda x: (h @ x.reshape(-1)).reshape(x.shape), v, step, _tensor_tdvp._Cursor(trace, stats)
    )
    want = torch.linalg.matrix_exp(-1j * step * h) @ v.reshape(-1)
    assert torch.allclose(out.reshape(-1), want, atol=1e-11, rtol=0)
    assert stats.residual <= _tensor_tdvp.LANCZOS_TOL
    assert trace.lengths
    assert stats.lanczos == 1
    assert stats.matvecs == trace.lengths[0]
    trace.done = True  # a replay takes the same length, with no tolerance stop
    again = _tensor_tdvp.expm(
        lambda x: (h @ x.reshape(-1)).reshape(x.shape), v, step, _tensor_tdvp._Cursor(trace, None)
    )
    assert torch.equal(again, out)


def test_lanczos_stops_at_40_and_reports_its_residual() -> None:
    h = hermitian(64, 300.0, 4)
    v = random_state(6, 5)
    trace, stats = _tensor_tdvp.CellTrace(), _tensor_tdvp.Stats()
    with pytest.raises(Refused) as info:  # far above the limit: refused (8.2 audit m2)
        _tensor_tdvp.expm(lambda x: h @ x, v, 1.0, _tensor_tdvp._Cursor(trace, stats))
    assert info.value.codes == ("TN_LANCZOS",)
    assert trace.lengths == [_tensor_tdvp.LANCZOS_MAX]
    assert stats.residual > _tensor_tdvp.LANCZOS_REFUSE


def test_lanczos_stops_on_an_invariant_subspace() -> None:
    h = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=C128))
    v = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=C128) / math.sqrt(2)
    trace = _tensor_tdvp.CellTrace()
    out = _tensor_tdvp.expm(lambda x: h @ x, v, 0.3, _tensor_tdvp._Cursor(trace, None))
    assert trace.lengths == [2]
    assert torch.allclose(out, torch.linalg.matrix_exp(-0.3j * h) @ v, atol=1e-13, rtol=0)
    e1 = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=C128)  # an eigenvector: m = 1
    out = _tensor_tdvp.expm(lambda x: h @ x, e1, 0.3, _tensor_tdvp._Cursor(trace, None))
    assert trace.lengths == [2, 1]
    assert torch.allclose(out, torch.exp(torch.tensor(-0.9j, dtype=C128)) * e1, atol=1e-14, rtol=0)


# --- a sweep pair, measurements ---------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 4, 5])
def test_a_sweep_pair_at_full_bond_dimension_is_exact(n: int) -> None:
    """With every environment complete, each local step is the full propagator, so a substep
    is e^{-iHτ} (Lanczos aside)."""
    positions = chain(n, 6.0)
    mpo = _tensor_mpo.static(positions, C6, n - 1)
    om, de = torch.tensor(2.1, dtype=F64), torch.tensor(-1.4, dtype=F64)
    psi = random_state(n, 7)
    cell = _tensor_tdvp._Cell(mpo, 2, 0.01, 64, _tensor_tdvp.CellTrace(), _tensor_tdvp.Stats())
    out = cell(*to_mps(psi, n), om, de)
    want = torch.linalg.matrix_exp(-0.02j * dense_h(positions, 2.1, -1.4, n - 1)) @ psi
    assert torch.allclose(mps_dense(list(out)), want, atol=1e-10, rtol=0)
    assert cell.trace.done
    assert cell.calls == 1


def test_measure_is_the_dense_states() -> None:
    psi = random_state(5, 8)
    mps = to_mps(psi, 5)
    dens, corr = _tensor.measure(mps, True)
    want_d, want_c = exact_measure(psi, 5)
    assert torch.allclose(dens, want_d, atol=1e-13, rtol=0)
    assert corr is not None
    assert torch.allclose(corr, want_c, atol=1e-13, rtol=0)
    assert torch.allclose(torch.diagonal(corr), dens, atol=0, rtol=0)
    assert _tensor.measure(mps, False)[1] is None
    assert float(_tensor.norm2(mps)) == pytest.approx(1.0, abs=1e-13)
    assert _tensor.bonds(mps) == 4
    product = _tensor.product(3)
    assert _tensor.bonds(product) == 1
    assert torch.equal(_tensor.measure(product, False)[0], torch.zeros(3, dtype=F64))


# --- evolve: against the exact cells, the gradient, the trace, the guard ----------------------


def exact_run(positions: np.ndarray, omega: torch.Tensor, delta: torch.Tensor, dt: float) -> Any:
    n = positions.shape[0]
    psi = torch.zeros(1 << n, dtype=C128)
    psi[0] = 1.0
    for om, de in zip(omega.tolist(), delta.tolist(), strict=True):
        psi = torch.linalg.matrix_exp(-1j * dt * dense_h(positions, om, de, n - 1)) @ psi
    return exact_measure(psi, n)


def drive(cells_: int) -> tuple[torch.Tensor, torch.Tensor]:
    t = (torch.arange(cells_, dtype=F64) + 0.5) / cells_
    return 3.0 * torch.sin(math.pi * t), -2.0 + 4.0 * t


def test_evolve_follows_the_exact_cells() -> None:
    positions = chain(4, 6.0)
    mpo = _tensor_mpo.static(positions, C6, 3)
    omega, delta = drive(6)
    want_d, want_c = exact_run(positions, omega, delta, 0.02)
    errors = []
    for n_sub in (1, 4):
        mps, trace, stats = _tensor_tdvp.evolve(
            mpo, omega, delta, dt=0.02, n_sub=n_sub, chi=16, checkpointed=False
        )
        dens, corr = _tensor.measure(mps, True)
        assert corr is not None
        errors.append(max(float((dens - want_d).abs().max()), float((corr - want_c).abs().max())))
        assert len(trace.cells) == 6
        assert all(c.done for c in trace.cells)
        assert stats.max_bond <= 4
        assert stats.discarded < 1e-12
    assert max(errors) < 1e-3, errors  # a sanity bound: exit E1 is the record


def test_the_gradient_is_the_frozen_maps() -> None:
    """gradcheck in double through every cell (checkpointed), replaying one trace, so the
    finite differences see the same Lanczos lengths and ranks as autograd."""
    mpo = _tensor_mpo.static(chain(3, 6.0), C6, 2)
    omega, delta = drive(2)
    _, trace, _ = _tensor_tdvp.evolve(mpo, omega, delta, dt=0.02, chi=8, checkpointed=False)
    weights = torch.tensor([0.3, -1.0, 0.7], dtype=F64)

    def f(om: torch.Tensor, de: torch.Tensor) -> torch.Tensor:
        for cell in trace.cells:
            cell.done = True
        mps, _, _ = _tensor_tdvp.evolve(mpo, om, de, dt=0.02, chi=8, checkpointed=True, trace=trace)
        return _tensor.measure(mps, False)[0] @ weights

    inputs = (omega.clone().requires_grad_(True), delta.clone().requires_grad_(True))
    assert gradcheck(f, inputs, eps=1e-6, atol=1e-7, rtol=1e-5)


def test_a_replay_is_the_central_run() -> None:
    mpo = _tensor_mpo.static(chain(4, 6.0), C6, 3)
    omega, delta = drive(3)
    first, trace, stats = _tensor_tdvp.evolve(mpo, omega, delta, dt=0.02, chi=3, checkpointed=False)
    again, same, stats2 = _tensor_tdvp.evolve(
        mpo, omega, delta, dt=0.02, chi=3, checkpointed=False, trace=trace
    )
    assert same is trace
    assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))
    assert stats2.discarded == stats.discarded
    assert stats2.residual == 0.0
    assert stats.max_bond <= 3


def test_the_guard_trips_on_the_summed_discarded_weight() -> None:
    mpo = _tensor_mpo.static(chain(4, 6.0), C6, 3)
    omega, delta = drive(3)
    with pytest.raises(Refused) as info:
        _tensor_tdvp.evolve(mpo, omega * 5, delta, dt=0.02, chi=1, checkpointed=False)
    assert info.value.codes == ("TN_TRUNCATION",)
    assert "a diagnostic, not an error bound or estimate" in str(info.value)


def test_a_lanczos_stop_above_its_residual_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_tensor_tdvp, "LANCZOS_MAX", 2)
    monkeypatch.setattr(_tensor_tdvp, "LANCZOS_REFUSE", 1e6)  # the warning's band only
    mpo = _tensor_mpo.static(chain(3, 6.0), C6, 2)
    omega, delta = drive(1)
    with pytest.warns(RuntimeWarning, match="stopped at m = 2"):
        _, trace, stats = _tensor_tdvp.evolve(mpo, omega, delta, dt=0.02, chi=8, checkpointed=False)
    assert stats.residual > _tensor_tdvp.LANCZOS_TOL
    assert set(trace.cells[0].lengths) <= {1, 2}
