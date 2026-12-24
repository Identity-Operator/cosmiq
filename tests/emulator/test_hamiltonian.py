"""The cell model's pieces: V by doubling, the closed-form uᵢ, the interaction phases."""

import math

import pytest
import torch

from cosmiq._errors import FormatError
from cosmiq.emulator import _precision
from cosmiq.emulator._hamiltonian import (
    bit_sum,
    couplings,
    interaction_diagonal,
    local_field,
    phase_factor,
    single_atom_h,
    single_atom_u,
)

F64 = torch.float64
C6 = 5420158.53


def bits(atoms: int) -> torch.Tensor:
    """[D, N]: sᵢ of every basis index, atom 0 the most significant bit."""
    index = torch.arange(1 << atoms)
    return torch.stack([(index >> (atoms - 1 - i)) & 1 for i in range(atoms)], 1).to(F64)


def brute_v(positions: torch.Tensor, c6: float) -> torch.Tensor:
    atoms = positions.shape[1]
    s = bits(atoms)
    out = torch.zeros(positions.shape[0], 1 << atoms, dtype=F64)
    for p in range(positions.shape[0]):
        for i in range(atoms):
            for j in range(i + 1, atoms):
                r = float((positions[p, i] - positions[p, j]).norm())
                out[p] += c6 / r**6 * s[:, i] * s[:, j]
    return out


def random_positions(rows: int, atoms: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return 6.0 * torch.rand(rows, atoms, 2, generator=g, dtype=F64) * atoms


@pytest.mark.parametrize("atoms", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("rows", [1, 3])
def test_v_by_doubling_matches_the_pair_sum(atoms: int, rows: int) -> None:
    positions = random_positions(rows, atoms, seed=atoms + rows)
    assert torch.allclose(interaction_diagonal(positions, C6), brute_v(positions, C6), rtol=1e-13)


def test_couplings_and_the_local_field() -> None:
    positions = torch.tensor([[[0.0, 0.0], [5.0, 0.0], [0.0, 10.0]]], dtype=F64)
    j = couplings(positions, C6)
    assert float(j[0, 0, 1]) == pytest.approx(C6 / 5**6)
    assert float(j[0, 1, 2]) == pytest.approx(C6 / 125**3)
    assert float(j[0, 2, 2]) == 0.0
    assert local_field(positions, C6) == pytest.approx(C6 / 5**6 + C6 / 10**6)


def test_coincident_atoms_are_refused() -> None:
    with pytest.raises(FormatError, match="share a position"):
        couplings(torch.zeros(1, 2, 2, dtype=F64), C6)


def test_bit_sum_weights_atom_zero_on_the_top_bit() -> None:
    weights = torch.tensor([[1.0, 10.0, 100.0], [2.0, 0.0, -1.0]], dtype=F64)
    out = bit_sum(weights, torch.empty(2, 8, dtype=F64))
    assert torch.equal(out, weights @ bits(3).T)


def drive(shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    omega = 12.0 * torch.rand(*shape, generator=g, dtype=F64)
    phase = 4.0 * torch.rand(*shape[:-1], generator=g, dtype=F64) - 2.0
    detuning = 30.0 * torch.rand(*shape, generator=g, dtype=F64) - 15.0
    return omega, phase, detuning


def test_h_is_the_contract_matrix() -> None:
    omega, phase, detuning = drive((2, 3, 4), seed=1)
    h = single_atom_h(omega, phase, detuning)
    assert torch.allclose(h, h.mH)
    b, k, i = 1, 2, 3
    expected = torch.tensor(
        [
            [0.0, omega[b, k, i] / 2 * complex(math.cos(phase[b, k]), -math.sin(phase[b, k]))],
            [omega[b, k, i] / 2 * complex(math.cos(phase[b, k]), math.sin(phase[b, k])), 0.0],
        ],
        dtype=torch.complex128,
    )
    expected[1, 1] = -detuning[b, k, i]
    assert torch.allclose(h[b, k, i], expected, atol=1e-15)


@pytest.mark.parametrize("tau", [1e-4, 0.004, 0.5])
def test_u_is_the_exponential_of_h(tau: float) -> None:
    omega, phase, detuning = drive((3, 5, 4), seed=2)
    omega[0, 0, 0], detuning[0, 0, 0] = 0.0, 0.0  # w = 0
    omega[0, 1, 0], detuning[0, 1, 0] = 1e-3, 0.0  # the series branch
    u = single_atom_u(omega, phase, detuning, tau)
    expected = torch.linalg.matrix_exp(-1j * tau * single_atom_h(omega, phase, detuning))
    assert torch.allclose(u, expected, atol=1e-14)
    assert torch.allclose(u @ u.mH, torch.eye(2, dtype=torch.complex128).expand_as(u), atol=1e-14)


@pytest.mark.parametrize(("seed", "scale"), [(3, 1.0), (4, 1e-3)])  # (w·τ)² far above, far below
def test_u_differentiates_like_the_matrix_exponential(seed: int, scale: float) -> None:
    tau = 0.004
    omega, phase, detuning = ((t * scale).requires_grad_() for t in drive((2, 3, 2), seed=seed))
    g = torch.Generator().manual_seed(seed)
    probe = torch.randn(2, 3, 2, 2, 2, dtype=torch.complex128, generator=g)
    inputs = [omega, phase, detuning]
    closed = torch.autograd.grad(
        (single_atom_u(omega, phase, detuning, tau) * probe).real.sum(), inputs
    )
    h = single_atom_h(omega, phase, detuning)
    exact = torch.autograd.grad((torch.linalg.matrix_exp(-1j * tau * h) * probe).real.sum(), inputs)
    for a, b in zip(closed, exact, strict=True):
        assert torch.allclose(a, b, atol=1e-13)


def test_u_has_a_finite_gradient_at_zero_drive() -> None:
    omega = torch.zeros(1, 1, 1, dtype=F64, requires_grad=True)
    detuning = torch.zeros(1, 1, 1, dtype=F64, requires_grad=True)
    phase = torch.zeros(1, 1, dtype=F64, requires_grad=True)
    u = single_atom_u(omega, phase, detuning, 0.01)
    grads = torch.autograd.grad(u.real.sum() + u.imag.sum(), [omega, phase, detuning])
    assert all(bool(torch.isfinite(g).all()) for g in grads)
    # d/dΩ of u01 = -i·τ·e^{-iφ}/2 at Ω = 0: real part 0, imaginary part -τ/2; u10 the same.
    assert float(grads[0]) == pytest.approx(2 * -0.005)


def test_phases_are_reduced_in_float64_then_cast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_precision, "CHUNK", 6)  # two rows: 3 columns a chunk
    v = torch.tensor([[0.0, 1e4, 3.3e4, 7.7e5, 12.5, 2.0e6, 1.0, 4.4e4]], dtype=F64)
    v = torch.cat([v, v.flip(-1) * 1.7])
    for dtype in (torch.complex128, torch.complex64):
        out = phase_factor(v, 0.002, dtype)
        assert out.dtype == dtype
        theta = torch.remainder(v * 0.002, 2 * math.pi)
        expected = torch.polar(torch.ones_like(theta), -theta).to(dtype)
        assert torch.equal(out, expected)
        assert torch.allclose(out.to(torch.complex128), torch.exp(-0.002j * v), atol=1e-6)


def test_single_atom_h_differentiates_at_zero_omega() -> None:
    """dhᵢ/dΩ = [[0, e^{-iφ}/2], [e^{iφ}/2, 0]] at Ω = 0 too (torch.polar's gradient in its
    modulus is 0 there, so hᵢ isn't built with it)."""
    omega = torch.zeros(1, 1, 1, dtype=torch.float64, requires_grad=True)
    phase = torch.full((1, 1), 0.7, dtype=torch.float64)
    detuning = torch.zeros(1, 1, 1, dtype=torch.float64)
    h = single_atom_h(omega, phase, detuning)[0, 0, 0]
    (h[1, 0].real + 2 * h[1, 0].imag + 3 * h[0, 1].imag).backward()  # type: ignore[no-untyped-call]
    assert omega.grad is not None
    want = (math.cos(0.7) + 2 * math.sin(0.7) - 3 * math.sin(0.7)) / 2
    assert abs(float(omega.grad) - want) < 1e-15
