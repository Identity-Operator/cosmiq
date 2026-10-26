"""`dense`: the exact reference."""

import math

import pytest
import torch

from cosmiq._errors import FormatError
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._dense import evolve_dense, hamiltonians, initial_state
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_h

F64, C128 = torch.float64, torch.complex128
C6 = 5420158.53


def chain(atoms: int, cells: int, batch: int = 1, seed: int = 0) -> Problem:
    g = torch.Generator().manual_seed(seed)
    positions = torch.stack(
        [6.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1
    )
    return Problem(
        dt=0.004,
        omega=5.0 + 5.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64),
        phase=torch.rand(batch, cells, generator=g, dtype=F64),
        detuning=10.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 5.0,
        positions=positions[None],
        c6=C6,
    )


def test_h_matches_the_kronecker_sum() -> None:
    p = chain(3, 1, batch=2)
    h = single_atom_h(p.omega, p.phase, p.detuning)[:, 0]
    v = interaction_diagonal(p.positions, C6)
    eye = torch.eye(2, dtype=C128)
    for b in range(2):
        expected = torch.diag(v[0].to(C128))
        for i in range(3):
            factors = [eye] * 3
            factors[i] = h[b, i]
            expected = expected + torch.kron(torch.kron(factors[0], factors[1]), factors[2])
        assert torch.allclose(hamiltonians(h, v)[b], expected)


def test_runs_of_identical_cells_share_one_exponential() -> None:
    # A constant drive: without grad, 40 cells are one matrix power.
    p = chain(2, 1)
    many = Problem(
        p.dt,
        p.omega.expand(1, 40, 2),
        p.phase.expand(1, 40),
        p.detuning.expand(1, 40, 2),
        p.positions,
        C6,
    )
    single = torch.linalg.matrix_exp(
        -1j
        * 40
        * p.dt
        * hamiltonians(
            single_atom_h(p.omega, p.phase, p.detuning)[:, 0], interaction_diagonal(p.positions, C6)
        )
    )
    assert torch.allclose(evolve_dense(many), single[:, :, 0], atol=1e-12)
    tracked = Problem(
        p.dt,
        p.omega.expand(1, 40, 2).clone().requires_grad_(),
        p.phase.expand(1, 40),
        p.detuning.expand(1, 40, 2),
        p.positions,
        C6,
    )
    assert torch.allclose(evolve_dense(tracked), single[:, :, 0], atol=1e-12)


def test_the_initial_state_is_used_and_defaults_to_all_ground() -> None:
    p = chain(2, 3)
    assert torch.equal(initial_state(p, C128), torch.tensor([[1, 0, 0, 0]], dtype=C128))
    plus = torch.full((1, 4), 0.5, dtype=torch.complex64)
    q = Problem(p.dt, p.omega, p.phase, p.detuning, p.positions, C6, plus)
    assert initial_state(q, C128).dtype == C128
    norm = float(evolve_dense(q).abs().pow(2).sum())
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_dense_is_refused_above_twelve_atoms() -> None:
    p = chain(13, 1)
    with pytest.raises(FormatError, match="above 12 atoms"):
        evolve_dense(p)


def test_a_pi_pulse_on_a_batch() -> None:
    omega = torch.tensor([[[2 * math.pi]] * 125, [[math.pi]] * 125], dtype=F64)
    p = Problem(
        0.004,
        omega,
        torch.zeros(2, 125, dtype=F64),
        torch.zeros(2, 125, 1, dtype=F64),
        torch.zeros(1, 1, 2, dtype=F64),
        C6,
    )
    populations = evolve_dense(p).abs() ** 2
    assert populations[0, 1] == pytest.approx(1.0, abs=1e-12)
    assert populations[1, 1] == pytest.approx(0.5, abs=1e-12)
