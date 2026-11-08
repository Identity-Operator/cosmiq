"""The blockade fast mode's engine (Stage 6b, contracts §B1): local SW3 at r_c = 2 in the
subspace, its gradients (exit B3.2's gradcheck at N <= 6), its frame and its checks. The
registers here are below the envelope's: the engine runs whatever it is given."""

import math
from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import CapabilityError
from cosmiq.emulator import _blockade as engine

F64, C128 = torch.float64, torch.complex128
C6 = 5420158.53


def geometry(
    n: int = 4, weights: Any = None, dloc: Any = None, kings: bool = False
) -> engine.Geometry:
    side = 2 if kings else n
    pos = np.array([(4.8 * (i % side), 4.8 * (i // side)) for i in range(n)], dtype=np.float64)
    radius = 4.8 * (math.sqrt(2) if kings else 1.0)
    return engine.Geometry(pos, pos, 4.8, radius, C6, dloc=dloc, weights=weights)


def dense(sub: engine.Subspace, om: float, de: float) -> torch.Tensor:
    d, w = sub.coefficients(om, de)
    apply = sub.matvec(om / 2, d, w)
    columns = []
    for j in range(sub.d1):
        e = torch.zeros(sub.d1, dtype=C128)
        e[j] = 1
        columns.append(apply(e))
    return torch.stack(columns, 1)[: sub.dp, : sub.dp]


def test_the_subspace_counts_and_keys() -> None:
    sub = engine.Subspace(geometry(6))
    assert sub.dp == 21  # Fibonacci: independent sets of a 6-chain
    assert sub.keys_p[0] == 0
    assert bool((sub.keys_p[1:] > sub.keys_p[:-1]).all())
    assert bool((sub.keys_q[1:] > sub.keys_q[:-1]).all())
    assert sub.geometry.edges == [(i, i + 1) for i in range(5)]
    assert not sub.geometry.allowed[0, 3]
    assert sub.geometry.allowed[0, 2]
    keys = torch.tensor([0b000001, 0b100000, 0b000110], dtype=torch.int64)
    assert engine.cosmiq_index(keys, 6).tolist() == [0b100000, 0b000001, 0b011000]


@pytest.mark.parametrize(
    ("weights", "dloc", "kings"),
    [
        (None, None, False),
        ([1.0, 0.4, 0.9, 0.0], [0.0, -30.0, 0.0, -5.0], False),
        (None, None, True),
    ],
)
def test_the_effective_hamiltonian_is_hermitian(weights: Any, dloc: Any, kings: bool) -> None:
    sub = engine.Subspace(geometry(4, weights, dloc, kings))
    h = dense(sub, 7.0, 12.0)
    torch.testing.assert_close(h, h.conj().T, atol=1e-12, rtol=0)
    assert float(h.imag.abs().max()) == 0.0


def test_a_kick_and_the_reverse_step() -> None:
    sub = engine.Subspace(geometry(5, [1.0, 0.5, 1.0, 0.7, 1.0], [0.0, -10.0, 0.0, 0.0, -2.0]))
    om = torch.tensor([2.0, 6.0, 4.0], dtype=F64)
    de = torch.tensor([-20.0, 5.0, 30.0], dtype=F64)
    seen: list[int] = []
    chi = engine.evolve(sub, om, de, 0.02, kicks={1: 0.25}, watch=lambda k, _: seen.append(k))
    assert seen == [0, 1, 2]
    back = chi
    for k in (2, 1):
        back = sub.step(back, float(om[k]), float(de[k]), 0.02, sign=-1.0)
    back = sub.kick(back, -0.25)
    back = sub.step(back, float(om[0]), float(de[0]), 0.02, sign=-1.0)
    torch.testing.assert_close(back, sub.initial(), atol=1e-13, rtol=0)
    single = engine.evolve(sub, om, de, 0.02, kicks={1: 0.25}, dtype=engine.C64)
    assert single.dtype == engine.C64
    torch.testing.assert_close(single.to(C128), chi, atol=1e-6, rtol=0)


def test_the_frame() -> None:
    sub = engine.Subspace(geometry(4))
    chi = engine.evolve(sub, torch.full((5,), 5.0, dtype=F64), torch.zeros(5, dtype=F64), 0.02)
    keys, p = sub.distribution(chi, 0.0, 0.0)  # no drive: the frame is the identity
    assert float(p[sub.dp :].abs().max()) == 0.0
    torch.testing.assert_close(p[: sub.dp], (chi[: sub.dp].abs() ** 2), atol=1e-15, rtol=0)
    keys, p = sub.distribution(chi, 5.0, 0.0)
    assert len(keys) == sub.dp + sub.dq
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-13)
    assert float(p[sub.dp :].sum()) > 1e-6  # the dressing reaches Q1


def test_the_frame_series_must_converge(monkeypatch: pytest.MonkeyPatch) -> None:
    sub = engine.Subspace(geometry(4))
    chi = torch.ones(sub.d1, dtype=C128)  # weight on configurations with blocked flips
    chi[-1] = 0
    monkeypatch.setattr(engine, "FRAME_TERMS", 2)
    with pytest.raises(RuntimeError, match="didn't converge"):
        sub.lab(chi, 5.0, 0.0)


def test_the_regime_and_the_jump_rule() -> None:
    g = geometry(3, dloc=[0.0, -10.0, 0.0], weights=[1.0, 0.5, 1.0])
    v = C6 / 4.8**6
    gap = engine.regime(g, [0.0, 2.0, 4.0], [0.0, 10.0, 20.0])
    assert gap == pytest.approx((v - 20.0) / 4.0)
    assert engine.regime(g, [0.0, 0.0], [0.0, 1.0]) == math.inf
    assert engine.regime(geometry(1), [1.0], [0.0]) == math.inf
    expected = (4.0 / (2 * (v - 20.0))) ** 2 * 4 * math.sin(0.15) ** 2
    assert engine.jump(g, 4.0, 20.0, 0.3) == pytest.approx(expected)


def run(
    sub: engine.Subspace, om: torch.Tensor, de: torch.Tensor, checkpointed: bool
) -> torch.Tensor:
    chi = engine.evolve(sub, om, de, 0.02, kicks={2: 0.2}, checkpointed=checkpointed)
    keys, p = sub.distribution(chi, om[-1], de[-1])
    return p @ engine.bits(keys, sub.geometry.n)


@pytest.mark.parametrize("checkpointed", [False, True])
def test_gradcheck_at_six_atoms_and_below(checkpointed: bool) -> None:
    """Exit B3.2: autograd through the cells (and the frame) passes gradcheck at N <= 6."""
    for g in (
        geometry(6),
        geometry(4, [1.0, 0.3, 0.8, 1.0], [0.0, -15.0, -3.0, 0.0], kings=True),
    ):
        sub = engine.Subspace(g)
        om = torch.tensor([1.0, 4.0, 6.0, 3.0], dtype=F64, requires_grad=True)
        de = torch.tensor([-12.0, 0.0, 9.0, 18.0], dtype=F64, requires_grad=True)
        assert torch.autograd.gradcheck(lambda a, b, s=sub: run(s, a, b, checkpointed), (om, de))


def test_a_gradient_through_the_state_alone() -> None:
    sub = engine.Subspace(geometry(4))
    chi = sub.initial().clone().requires_grad_(True)
    out = sub.step(chi, 3.0, 2.0, 0.02)
    (grad,) = torch.autograd.grad(out.real.sum() + out.imag.sum(), [chi])
    assert grad.shape == chi.shape
    assert bool(torch.isfinite(torch.view_as_real(grad)).all())


def test_complex64_refuses_a_gradient_with_respect_to_omega() -> None:
    """complex64 takes Ω's drive term as a constant, so a gradient through it would be silently
    wrong: refused (the API has no complex64 gradient cell; this is the engine's own guard)."""
    sub = engine.Subspace(geometry(4))
    om = torch.tensor(3.0, dtype=F64, requires_grad=True)
    with pytest.raises(CapabilityError, match="no gradient with respect to Ω in complex64"):
        sub.step(sub.initial(engine.C64), om, 2.0, 0.02)
    de = torch.tensor(2.0, dtype=F64, requires_grad=True)
    out = sub.step(sub.initial(engine.C64), 3.0, de, 0.02)  # Δ alone is fine
    assert out.dtype == engine.C64
    assert out.requires_grad


def test_bessel_coefficients() -> None:
    j = engine.bessel_j(30, 3.0)
    assert j[0] == pytest.approx(-0.2600519549019334, abs=1e-14)
    assert j[1] == pytest.approx(0.3390589585259365, abs=1e-14)
    assert j[0] + 2 * j[2::2].sum() == pytest.approx(1.0, abs=1e-15)
