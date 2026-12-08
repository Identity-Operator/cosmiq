"""The engine's acceptance tests (Stage 2, WP0). Agent A's work is done when these pass,
unchanged. They pin the physics of the cell model (the phase sign, the detuning sign, the
interaction, the basis order) on `dense`, then hold every other method to `dense`, and every
gradient to `dense` autograd and to finite differences.

0.2.0 (B2): `method="auto"` runs `dense` on the CPU up to `_engine.N_DENSE` atoms, so the
tests of the split's adjoint name `method="split"` (TIGHT), and auto's choice for a gradient
is checked on both sides of N_DENSE.
"""

import math
from collections.abc import Callable

import pytest
import torch

from cosmiq._errors import FormatError
from cosmiq.emulator import _engine
from cosmiq.emulator._contracts import EngineOptions, Gradient, Problem
from cosmiq.emulator._engine import evolve

C6 = 5420158.53
TIGHT = EngineOptions(method="split", precision="double", tol=1e-10)
METHODS = [
    EngineOptions(method="split", backend="torch-ref", precision="double", tol=1e-10),
    EngineOptions(method="split", backend="torch-kron", precision="double", tol=1e-10),
    EngineOptions(method="krylov", precision="double", tol=1e-10),
]
F64 = torch.float64


def problem(
    omega: list[list[float]] | torch.Tensor,
    phase: list[float] | torch.Tensor,
    detuning: list[list[float]] | torch.Tensor,
    positions: list[list[float]],
    *,
    dt: float = 0.004,
    initial: torch.Tensor | None = None,
) -> Problem:
    """One batch row, from [n_t, N] lists."""
    return Problem(
        dt=dt,
        omega=torch.as_tensor(omega, dtype=F64).reshape(1, len(phase), -1),
        phase=torch.as_tensor(phase, dtype=F64).reshape(1, -1),
        detuning=torch.as_tensor(detuning, dtype=F64).reshape(1, len(phase), -1),
        positions=torch.tensor([positions], dtype=F64),
        c6=C6,
        initial=initial,
    )


def dense(p: Problem) -> torch.Tensor:
    return evolve(p, EngineOptions(method="dense", precision="double")).state


def random_problem(
    atoms: int, cells: int, batch: int, *, per_row_positions: bool, seed: int, grad: bool = False
) -> Problem:
    g = torch.Generator().manual_seed(seed)
    omega = 4.0 + 8.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)
    phase = 2.0 * torch.rand(batch, cells, generator=g, dtype=F64) - 1.0
    detuning = 20.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 10.0
    grid = torch.stack([7.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    rows = batch if per_row_positions else 1
    positions = grid.expand(rows, atoms, 2) + 0.2 * torch.randn(
        rows, atoms, 2, generator=g, dtype=F64
    )
    return Problem(
        dt=0.004,
        omega=omega.requires_grad_(grad),
        phase=phase.requires_grad_(grad),
        detuning=detuning.requires_grad_(grad),
        positions=positions,
        c6=C6,
    )


# --- the physics of the cell model, on dense ------------------------------------------------


def test_a_resonant_pulse_of_area_pi_flips_one_atom() -> None:
    omega, cells = 2 * math.pi, 125  # area Ω·t = 2π·0.5 = π
    psi = dense(problem([[omega]] * cells, [0.0] * cells, [[0.0]] * cells, [[0.0, 0.0]]))
    assert abs(psi[0, 1]) ** 2 == pytest.approx(1.0, abs=1e-12)


def test_the_phase_sits_on_r_g_with_a_plus_sign() -> None:
    # A π/2 pulse at φ = π/2 from |g⟩: U|g⟩ = cos(π/4)|g⟩ - i·sin(π/4)·e^{iφ}|r⟩ = (|g⟩ + |r⟩)/√2.
    # 125 cells of 2 ns at Ω = 2π: Ω·t = π/2. With e^{-iφ} instead, |r⟩ would get -1/√2.
    omega, cells = 2 * math.pi, 125
    psi = dense(
        problem([[omega]] * cells, [math.pi / 2] * cells, [[0.0]] * cells, [[0.0, 0.0]], dt=0.002)
    )
    expected = torch.tensor([1.0, 1.0], dtype=torch.complex128) / math.sqrt(2)
    assert torch.allclose(psi[0], expected, atol=1e-12)


def test_the_detuning_enters_as_minus_delta_n() -> None:
    # Free evolution of (|g⟩ + |r⟩)/√2 under -Δ·n: the r amplitude picks up e^{+iΔt}.
    delta, cells = 3.0, 50
    initial = torch.tensor([[1.0, 1.0]], dtype=torch.complex128) / math.sqrt(2)
    psi = dense(
        problem([[0.0]] * cells, [0.0] * cells, [[delta]] * cells, [[0.0, 0.0]], initial=initial)
    )
    t = cells * 0.004
    assert torch.allclose(
        psi[0, 1] / psi[0, 0],
        torch.tensor(complex(math.cos(delta * t), math.sin(delta * t)), dtype=torch.complex128),
        atol=1e-12,
    )


def test_two_rydberg_atoms_pick_up_the_interaction_phase() -> None:
    r, cells = 9.0, 25
    initial = torch.zeros(1, 4, dtype=torch.complex128)
    initial[0, 3] = 1.0  # |rr⟩
    psi = dense(
        problem(
            [[0.0, 0.0]] * cells,
            [0.0] * cells,
            [[0.0, 0.0]] * cells,
            [[0.0, 0.0], [r, 0.0]],
            initial=initial,
        )
    )
    phase = -C6 / r**6 * cells * 0.004
    assert torch.allclose(
        psi[0, 3],
        torch.tensor(complex(math.cos(phase), math.sin(phase)), dtype=torch.complex128),
        atol=1e-12,
    )


def test_atom_zero_is_the_most_significant_bit() -> None:
    omega, cells = 2 * math.pi, 125  # a π pulse on atom 0 only
    psi = dense(
        problem(
            [[omega, 0.0]] * cells, [0.0] * cells, [[0.0, 0.0]] * cells, [[0.0, 0.0], [40.0, 0.0]]
        )
    )
    assert abs(psi[0, 2]) ** 2 == pytest.approx(1.0, abs=1e-12)  # |r g⟩ is index 0b10


def test_the_two_photon_resonance_sits_at_plus_v_over_2() -> None:
    # Under -Δ·n the |gg⟩ → |rr⟩ resonance is at Δ = +V/2; at -V/2 it's far off.
    r = 8.0
    v = C6 / r**6
    cells = 500
    rr = []
    for delta in (v / 2, -v / 2):
        psi = dense(
            problem(
                [[1.0, 1.0]] * cells,
                [0.0] * cells,
                [[delta, delta]] * cells,
                [[0.0, 0.0], [r, 0.0]],
            )
        )
        rr.append(float(abs(psi[0, 3]) ** 2))
    assert rr[0] > 10 * rr[1]


# --- every method against dense ---------------------------------------------------------------


@pytest.mark.parametrize("options", METHODS, ids=lambda o: f"{o.method}-{o.backend}")
@pytest.mark.parametrize("per_row_positions", [False, True])
def test_every_method_matches_dense(options: EngineOptions, per_row_positions: bool) -> None:
    p = random_problem(4, 30, 2, per_row_positions=per_row_positions, seed=1)
    assert torch.allclose(evolve(p, options).state, dense(p), atol=1e-9)


# --- gradients --------------------------------------------------------------------------------


def loss_of(state: torch.Tensor) -> torch.Tensor:
    """A real loss that reads populations and phases."""
    weights = torch.linspace(0.0, 1.0, state.shape[1], dtype=F64)
    probe = torch.ones(state.shape[1], dtype=state.dtype) / math.sqrt(state.shape[1])
    loss: torch.Tensor = (state.abs() ** 2 @ weights).sum() + (state @ probe).real.sum()
    return loss


def gradients(p: Problem, run: Callable[[Problem], torch.Tensor]) -> list[torch.Tensor]:
    inputs = [p.omega, p.phase, p.detuning]
    return list(torch.autograd.grad(loss_of(run(p)), inputs))


def test_the_adjoint_matches_dense_autograd() -> None:
    p = random_problem(3, 20, 2, per_row_positions=False, seed=2, grad=True)
    adjoint = gradients(
        p,
        lambda q: (
            evolve(
                q, EngineOptions(method="split", precision="double", tol=1e-10, gradient="adjoint")
            ).state
        ),
    )
    reference = gradients(p, dense)
    for a, r in zip(adjoint, reference, strict=True):
        assert torch.allclose(a, r, rtol=1e-6, atol=1e-9)


def test_checkpointing_matches_the_adjoint() -> None:
    p = random_problem(3, 20, 1, per_row_positions=False, seed=3, grad=True)

    def run(mode: Gradient) -> Callable[[Problem], torch.Tensor]:
        options = EngineOptions(method="split", precision="double", tol=1e-10, gradient=mode)
        return lambda q: evolve(q, options).state

    for a, c in zip(gradients(p, run("adjoint")), gradients(p, run("checkpoint")), strict=True):
        assert torch.allclose(a, c, rtol=1e-8, atol=1e-10)


def test_dense_autograd_matches_finite_differences() -> None:
    p = random_problem(2, 10, 1, per_row_positions=False, seed=4, grad=True)
    analytic = gradients(p, dense)
    h = 1e-6
    for tensor, grad in zip([p.omega, p.phase, p.detuning], analytic, strict=True):
        index = (0,) * tensor.dim()
        with torch.no_grad():
            tensor[index] += h
            up = float(loss_of(dense(p)))
            tensor[index] -= 2 * h
            down = float(loss_of(dense(p)))
            tensor[index] += h
        assert float(grad[index]) == pytest.approx((up - down) / (2 * h), rel=1e-6, abs=1e-8)


def test_the_gradient_reaches_the_initial_state() -> None:
    p = random_problem(2, 10, 1, per_row_positions=False, seed=5)
    initial = torch.zeros(1, 4, dtype=torch.complex128)
    initial[0, 0] = 1.0
    initial.requires_grad_(True)
    q = Problem(p.dt, p.omega, p.phase, p.detuning, p.positions, p.c6, initial)
    (adjoint,) = torch.autograd.grad(loss_of(evolve(q, TIGHT).state), [initial])
    (reference,) = torch.autograd.grad(loss_of(dense(q)), [initial])
    assert torch.allclose(adjoint, reference, atol=1e-9)


def test_a_backward_pass_fills_in_the_certificate() -> None:
    p = random_problem(3, 20, 1, per_row_positions=False, seed=6, grad=True)
    evolution = evolve(p, TIGHT)
    assert evolution.info.certificate is None
    torch.autograd.grad(loss_of(evolution.state), [p.omega])
    assert evolution.info.gradient_mode == "adjoint"
    assert evolution.info.certificate is not None
    assert evolution.info.certificate < 1e-8


def test_auto_never_picks_krylov_for_a_gradient() -> None:
    p = random_problem(3, 5, 1, per_row_positions=False, seed=7, grad=True)
    assert evolve(p, EngineOptions(precision="double")).info.method == "dense"  # N <= N_DENSE
    atoms = _engine.N_DENSE + 1
    q = random_problem(atoms, 5, 1, per_row_positions=False, seed=7, grad=True)
    assert evolve(q, EngineOptions(precision="double")).info.method == "split"


def test_krylov_refuses_inputs_that_require_grad() -> None:
    p = random_problem(2, 5, 1, per_row_positions=False, seed=8, grad=True)
    with pytest.raises(FormatError, match="krylov"):
        evolve(p, EngineOptions(method="krylov"))


# --- the contract's own validation -------------------------------------------------------------


def test_problem_rejects_broken_shapes() -> None:
    good = random_problem(2, 3, 2, per_row_positions=False, seed=9)
    with pytest.raises(FormatError, match="phase"):
        Problem(good.dt, good.omega, good.phase[:, :2], good.detuning, good.positions, good.c6)
    with pytest.raises(FormatError, match="positions"):
        Problem(
            good.dt, good.omega, good.phase, good.detuning, good.positions.expand(3, 2, 2), good.c6
        )
    with pytest.raises(FormatError, match="float64"):
        Problem(good.dt, good.omega.float(), good.phase, good.detuning, good.positions, good.c6)
    with pytest.raises(FormatError, match=">= 0"):
        Problem(good.dt, -good.omega, good.phase, good.detuning, good.positions, good.c6)
