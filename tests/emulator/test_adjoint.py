"""The reversible adjoint: its cotangents of uᵢ against plain autograd through `torch-ref`,
the certificate, and the √n checkpoint path it falls back to."""

import math
from collections.abc import Callable

import pytest
import torch

from cosmiq.emulator import _adjoint, _engine, _precision, _split
from cosmiq.emulator._adjoint import Run, SplitFunction
from cosmiq.emulator._contracts import EngineInfo, EngineOptions, Problem
from cosmiq.emulator._engine import evolve
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_u
from cosmiq.emulator._precision import row_norms
from cosmiq.emulator._split import BackRunner, KronBackend, Phases, RefBackend, Steps, ref_rotate

F64, C64, C128 = torch.float64, torch.complex64, torch.complex128
C6 = 5420158.53
N_SUB = 3


def setup(
    atoms: int, cells: int, batch: int, *, per_row: bool, seed: int
) -> tuple[torch.Tensor, torch.Tensor, Phases]:
    """u [B, n_t, N, 2, 2] for τ = dt/N_SUB, a random normalised ψ₀, and the phases."""
    g = torch.Generator().manual_seed(seed)
    omega = 4.0 + 8.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)
    phase = 2.0 * torch.rand(batch, cells, generator=g, dtype=F64) - 1.0
    detuning = 20.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 10.0
    grid = torch.stack([7.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    rows = batch if per_row else 1
    positions = grid.expand(rows, atoms, 2) + 0.2 * torch.randn(
        rows, atoms, 2, generator=g, dtype=F64
    )
    tau = 0.004 / N_SUB
    psi0 = torch.randn(batch, 1 << atoms, dtype=C128, generator=g)
    psi0 = psi0 / psi0.norm(dim=-1, keepdim=True)
    phases = Phases.build(interaction_diagonal(positions, C6), tau, C128)
    return single_atom_u(omega, phase, detuning, tau), psi0, phases


def loss_of(state: torch.Tensor) -> torch.Tensor:
    weights = torch.linspace(0.0, 1.0, state.shape[1], dtype=F64)
    probe = torch.ones(state.shape[1], dtype=state.dtype) / math.sqrt(state.shape[1])
    loss: torch.Tensor = (state.abs() ** 2 @ weights).sum() + (state @ probe).real.sum()
    return loss


def autograd_split(u: torch.Tensor, psi0: torch.Tensor, phases: Phases) -> torch.Tensor:
    """The same merged step sequence, out of place, for plain autograd."""
    x = psi0 * phases.half
    count = u.shape[1] * N_SUB
    for j in range(count):
        x = ref_rotate(x, u[:, j // N_SUB]) * (phases.half if j == count - 1 else phases.full)
    return x


def info() -> EngineInfo:
    return EngineInfo("split", "torch-kron", "complex128", N_SUB, None, False, 0.0, 0.0, None)


def function_split(
    u: torch.Tensor,
    psi0: torch.Tensor | None,
    phases: Phases,
    backend: _split.Backend,
    *,
    mode: str = "adjoint",
    dtype: torch.dtype = C128,
    record: EngineInfo | None = None,
    max_memory: int = 1 << 40,
    scheme: _split.Scheme = _split.STRANG,
) -> torch.Tensor:
    steps = Steps(backend, u.detach(), phases, N_SUB, dtype, scheme)
    initial = None if psi0 is None else psi0.to(dtype)
    run = Run(
        steps, initial, record or info(), mode, 1e-8 if dtype == C128 else 1e-4, 1 << 20, max_memory
    )
    state: torch.Tensor = SplitFunction.apply(u, initial, run)  # type: ignore[no-untyped-call,unused-ignore]
    return state


@pytest.mark.parametrize("atoms", [1, 2, 4])
@pytest.mark.parametrize("make", [RefBackend, KronBackend])
@pytest.mark.parametrize("mode", ["adjoint", "checkpoint"])
def test_the_cotangents_of_u_are_autograds(
    atoms: int, make: Callable[[int], _split.Backend], mode: str
) -> None:
    u, psi0, phases = setup(atoms, 4, 2, per_row=atoms == 2, seed=atoms)
    leaves = [u.detach().requires_grad_(), psi0.clone().requires_grad_()]
    expected = torch.autograd.grad(loss_of(autograd_split(leaves[0], leaves[1], phases)), leaves)
    record = info()
    state = function_split(leaves[0], leaves[1], phases, make(atoms), mode=mode, record=record)
    assert torch.allclose(state, autograd_split(leaves[0], leaves[1], phases).detach(), atol=1e-13)
    got = torch.autograd.grad(loss_of(state), leaves)
    for a, b in zip(got, expected, strict=True):
        assert torch.allclose(a, b, atol=1e-12)
    assert record.gradient_mode == mode
    if mode == "adjoint":
        assert record.certificate is not None
        assert record.certificate < 1e-13
    else:
        assert record.certificate is None


def test_complex64_storage_keeps_the_gradient_to_single_precision() -> None:
    u, psi0, phases = setup(3, 6, 1, per_row=False, seed=5)
    leaf = u.detach().requires_grad_()
    (double,) = torch.autograd.grad(
        loss_of(function_split(leaf, psi0, phases, KronBackend(3))), [leaf]
    )
    single_phases = phases.to(C64)
    record = info()
    state = function_split(leaf, psi0, single_phases, KronBackend(3), dtype=C64, record=record)
    assert state.dtype == C64
    (single,) = torch.autograd.grad(loss_of(state.to(C128)), [leaf])  # read out in float64
    assert single.dtype == C128
    assert torch.allclose(single, double, atol=1e-5)
    assert record.certificate is not None
    assert record.certificate < 1e-5


@pytest.mark.parametrize("make", [RefBackend, KronBackend])
def test_only_the_initial_state_requires_grad(make: Callable[[int], _split.Backend]) -> None:
    u, psi0, phases = setup(2, 3, 1, per_row=False, seed=6)
    leaf = psi0.clone().requires_grad_()
    (expected,) = torch.autograd.grad(loss_of(autograd_split(u, leaf, phases)), [leaf])
    (got,) = torch.autograd.grad(loss_of(function_split(u, leaf, phases, make(2))), [leaf])
    assert torch.allclose(got, expected, atol=1e-12)


def test_all_ground_by_default_and_a_precomputed_state() -> None:
    u, _, phases = setup(2, 3, 1, per_row=False, seed=7)
    ground = torch.zeros(1, 4, dtype=C128)
    ground[0, 0] = 1.0
    leaf = u.detach().requires_grad_()
    (expected,) = torch.autograd.grad(loss_of(autograd_split(leaf, ground, phases)), [leaf])
    record = info()
    steps = Steps(KronBackend(2), u.detach(), phases, N_SUB, C128)
    done = _split.integrate(KronBackend(2), u.detach(), ground, phases, N_SUB)
    run = Run(steps, None, record, "auto", 1e-8, 1 << 20, 1 << 40, precomputed=done)
    state = SplitFunction.apply(leaf, None, run)  # type: ignore[no-untyped-call,unused-ignore]
    assert state is done
    (got,) = torch.autograd.grad(loss_of(state), [leaf])
    assert torch.allclose(got, expected, atol=1e-12)
    assert record.gradient_mode == "adjoint"


class _Drifting(BackRunner):
    """Kron's backward runner, with an error injected into the rebuilt ψ after every step."""

    def __init__(self, inner: BackRunner) -> None:
        self.inner = inner

    @property
    def state(self) -> torch.Tensor:
        return self.inner.state

    def back(self, op: object, acc: object | None) -> None:
        self.inner.back(op, acc)
        self.inner.state[0].mul_(1 + 1e-6)  # ψ̄, the rebuilt state


class _DriftingKron(KronBackend):
    def back_runner(self, pair: torch.Tensor) -> BackRunner:
        return _Drifting(super().back_runner(pair))


def test_the_certificate_catches_an_injected_error_and_checkpointing_fixes_it() -> None:
    u, psi0, phases = setup(3, 8, 1, per_row=False, seed=8)
    leaf = u.detach().requires_grad_()
    (clean,) = torch.autograd.grad(
        loss_of(function_split(leaf, psi0, phases, KronBackend(3))), [leaf]
    )
    record = info()
    state = function_split(leaf, psi0, phases, _DriftingKron(3), mode="auto", record=record)
    (fixed,) = torch.autograd.grad(loss_of(state), [leaf])
    assert record.certificate is not None
    assert record.certificate > 1e-8
    assert record.gradient_mode == "checkpoint"
    assert "recomputed by checkpointing" in record.notes[-1]
    assert torch.allclose(fixed, clean, atol=1e-12)
    record = info()
    state = function_split(leaf, psi0, phases, _DriftingKron(3), mode="adjoint", record=record)
    (kept,) = torch.autograd.grad(loss_of(state), [leaf])
    assert record.gradient_mode == "adjoint"
    assert "keeps the adjoint's gradient" in record.notes[-1]
    assert not torch.allclose(kept, clean, atol=1e-9)


def test_the_fallback_refuses_when_checkpoints_cannot_fit() -> None:
    u, psi0, phases = setup(2, 4, 1, per_row=False, seed=9)
    leaf = u.detach().requires_grad_()
    state = function_split(leaf, psi0, phases, _DriftingKron(2), mode="auto", max_memory=1000)
    with pytest.raises(MemoryError, match="checkpoint fallback"):
        torch.autograd.grad(loss_of(state), [leaf])


def test_checkpointing_handles_runs_that_are_not_a_square() -> None:
    u, psi0, phases = setup(2, 5, 2, per_row=True, seed=10)  # 15 steps: blocks of 4
    leaves = [u.detach().requires_grad_(), psi0.clone().requires_grad_()]
    expected = torch.autograd.grad(loss_of(autograd_split(leaves[0], leaves[1], phases)), leaves)
    got = torch.autograd.grad(
        loss_of(function_split(leaves[0], leaves[1], phases, KronBackend(2), mode="checkpoint")),
        leaves,
    )
    for a, b in zip(got, expected, strict=True):
        assert torch.allclose(a, b, atol=1e-12)


def test_the_start_state_is_its_own_tensor_and_all_ground_by_default() -> None:
    u, psi0, phases = setup(1, 1, 1, per_row=False, seed=11)
    run = Run(Steps(KronBackend(1), u, phases, N_SUB, C128), None, info(), "auto", 1e-8, 0, 0)
    assert torch.equal(run.start_state(), torch.tensor([[1.0, 0.0]], dtype=C128))
    given = Run(Steps(KronBackend(1), u, phases, N_SUB, C128), psi0, info(), "auto", 1e-8, 0, 0)
    start = given.start_state()
    assert torch.equal(start, psi0)
    assert start.data_ptr() != psi0.data_ptr()


def test_the_certificate_is_taken_a_chunk_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_precision, "CHUNK", 6)  # 2 rows: 3 columns a chunk
    g = torch.Generator().manual_seed(14)
    initial = torch.randn(2, 8, dtype=C128, generator=g)
    rebuilt = initial + 1e-6 * torch.randn(2, 8, dtype=C128, generator=g)
    expected = float((rebuilt - initial).norm(dim=-1).max())
    assert _adjoint.rebuild_error(rebuilt.conj(), initial) == pytest.approx(expected, rel=1e-12)
    ground = torch.zeros(2, 8, dtype=C128)
    ground[:, 0] = 1.0
    near = ground + 1e-7 * torch.randn(2, 8, dtype=C128, generator=g)
    assert _adjoint.rebuild_error(near.conj(), None) == pytest.approx(
        float((near - ground).norm(dim=-1).max()), rel=1e-9
    )


@pytest.mark.parametrize("slots", [4, 6, 64])
def test_checkpointing_with_few_slots_gives_the_same_gradient(slots: int) -> None:
    u, psi0, phases = setup(2, 9, 1, per_row=False, seed=15)  # 27 steps: 1 to 3 levels
    leaves = [u.detach().requires_grad_(), psi0.clone().requires_grad_()]
    expected = torch.autograd.grad(loss_of(autograd_split(leaves[0], leaves[1], phases)), leaves)
    steps = Steps(KronBackend(2), u.detach(), phases, N_SUB, C128)
    run = Run(steps, leaves[1], info(), "checkpoint", 1e-8, 1 << 20, 1 << 40, slots=slots)
    state = SplitFunction.apply(leaves[0], leaves[1], run)  # type: ignore[no-untyped-call,unused-ignore]
    got = torch.autograd.grad(loss_of(state), leaves)
    for a, b in zip(got, expected, strict=True):
        assert torch.allclose(a, b, atol=1e-12)


def test_a_second_order_gradient_is_refused() -> None:
    u, psi0, phases = setup(2, 2, 1, per_row=False, seed=12)
    leaf = u.detach().requires_grad_()
    state = function_split(leaf, psi0, phases, KronBackend(2))
    (first,) = torch.autograd.grad(loss_of(state), [leaf], create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        torch.autograd.backward(first.abs().sum())


def autograd_scheme(
    u: torch.Tensor, psi0: torch.Tensor, phases: Phases, scheme: _split.Scheme
) -> torch.Tensor:
    """A scheme's step sequence, unmerged and out of place, for plain autograd: u is
    [W, B, n_t, N, 2, 2], one set per rotation weight."""
    weights = scheme.rotation_weights
    x = psi0
    for k in range(u.shape[2]):
        for _ in range(N_SUB):
            x = x * phases[scheme.phases[0]]
            for b, c in zip(scheme.rotations, scheme.phases[1:], strict=True):
                x = ref_rotate(x, u[weights.index(b), :, k]) * phases[c]
    return x


@pytest.mark.parametrize("make", [RefBackend, KronBackend])
@pytest.mark.parametrize("mode", ["adjoint", "checkpoint"])
def test_fourth_order_cotangents_are_autograds(
    make: Callable[[int], _split.Backend], mode: str
) -> None:
    scheme = _split.FOURTH
    g = torch.Generator().manual_seed(13)
    omega = 4.0 + 8.0 * torch.rand(2, 3, 3, generator=g, dtype=F64)
    phase = torch.rand(2, 3, generator=g, dtype=F64)
    detuning = 20.0 * torch.rand(2, 3, 3, generator=g, dtype=F64) - 10.0
    positions = torch.tensor([[[0.0, 0.0], [6.0, 0.0], [12.0, 0.5]]], dtype=F64)
    tau = 0.004 / N_SUB
    u = _split.scheme_u(omega, phase, detuning, tau, scheme)
    phases = Phases.build(interaction_diagonal(positions, C6), tau, C128, scheme)
    psi0 = torch.randn(2, 8, dtype=C128, generator=g)
    leaves = [
        u.detach().requires_grad_(),
        (psi0 / psi0.norm(dim=-1, keepdim=True)).requires_grad_(),
    ]
    expected = torch.autograd.grad(
        loss_of(autograd_scheme(leaves[0], leaves[1], phases, scheme)), leaves
    )
    record = info()
    state = function_split(
        leaves[0], leaves[1], phases, make(3), mode=mode, record=record, scheme=scheme
    )
    assert torch.allclose(
        state, autograd_scheme(leaves[0], leaves[1], phases, scheme).detach(), atol=1e-13
    )
    got = torch.autograd.grad(loss_of(state), leaves)
    for a, b in zip(got, expected, strict=True):
        assert torch.allclose(a, b, atol=1e-12)
    assert record.gradient_mode == mode


@pytest.mark.parametrize("mode", ["adjoint", "checkpoint"])
def test_the_run_holds_no_tensors_after_the_backward_and_a_retained_graph_repeats(
    mode: str,
) -> None:
    u, psi0, phases = setup(2, 5, 2, per_row=False, seed=16)
    leaves = [u.detach().requires_grad_(), psi0.clone().requires_grad_()]
    steps = Steps(KronBackend(2), leaves[0].detach(), phases, N_SUB, C128)
    run = Run(steps, leaves[1], info(), mode, 1e-8, 1 << 20, 1 << 40)
    state = SplitFunction.apply(leaves[0], leaves[1], run)  # type: ignore[no-untyped-call,unused-ignore]
    # Autograd holds ψ(T), ψ₀, u and the phases; the run, which the graph keeps, holds none.
    assert run.initial is None
    assert not hasattr(steps, "u")
    assert not hasattr(steps, "phases")
    loss = loss_of(state)
    first = torch.autograd.grad(loss, leaves, retain_graph=True)
    assert run.initial is None
    assert not hasattr(steps, "u")
    second = torch.autograd.grad(loss, leaves)  # the saved tensors are still there
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)
    with pytest.raises(RuntimeError, match=r"freed|backward through the graph a second time"):
        torch.autograd.grad(loss, leaves)


def test_complex64_backward_rescales_the_pair_after_every_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    u, psi0, phases = setup(3, 6, 2, per_row=False, seed=17)
    seen: list[int] = []
    real = _precision.renormalize

    def spy(x: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        seen.append(x.shape[0])
        return real(x, norms)

    monkeypatch.setattr(_adjoint, "renormalize", spy)
    steps = Steps(KronBackend(3), u, phases.to(C64), N_SUB, C64)
    state = _split.integrate(KronBackend(3), u, psi0.to(C64), phases.to(C64), N_SUB)
    grad = torch.randn(state.shape, dtype=C64, generator=torch.Generator().manual_seed(1))
    _, pair = _adjoint.adjoint_backward(steps, state, grad, need_u=True)
    assert seen == [2] * 12  # ψ̄ and λ, after each of the 6 cells
    assert torch.allclose(row_norms(pair[0]), row_norms(psi0), rtol=1e-6)
    assert torch.allclose(row_norms(pair[1]), row_norms(grad), rtol=1e-6)
    seen.clear()
    _adjoint.adjoint_backward(
        Steps(KronBackend(3), u, phases, N_SUB, C128), state.to(C128), grad, True
    )
    assert seen == []  # complex128 isn't rescaled


def fine_at_one_problem(*, grad: bool) -> Problem:
    """N = 3, 6 cells of 20 ns: a substep's angle stays under PROBE_ANGLE at one substep, so the
    first probe pair can be (1, 2)."""
    g = torch.Generator().manual_seed(41)
    atoms, cells = 3, 6
    omega = 4.0 + 8.0 * torch.rand(1, cells, atoms, generator=g, dtype=F64)
    detuning = 20.0 * torch.rand(1, cells, atoms, generator=g, dtype=F64) - 10.0
    positions = torch.tensor([[(8.0 * i, 0.0) for i in range(atoms)]], dtype=F64)
    phase = torch.zeros(1, cells, dtype=F64)
    return Problem(0.02, omega, phase, detuning.requires_grad_(grad), positions, C6)


def test_adjoint_and_checkpoint_agree_at_a_fine_at_one_keep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 0.2.0 C1-a's gate: the pair (1, 2) of order 4, a tol between its coarse run's estimate and
    # its fine run's with FINE_AT_ONE's margin, so the gradient run keeps the fine run.
    monkeypatch.setattr(_engine, "ORDERS", (4,))
    monkeypatch.setattr(_split, "guess", lambda *args, **kw: 1)
    plain = fine_at_one_problem(grad=False)
    states = [
        evolve(plain, EngineOptions(method="split", precision="double", n_sub=n, order=4)).state
        for n in (1, 2)
    ]
    gap = float(row_norms(states[0] - states[1]).max())
    assert gap * 16 / 15 <= _split.ASYMPTOTIC  # a trusted pair
    rounding = _split.rounding_rate(3, 6, C128, _split.FOURTH, backend="torch-kron")
    coarse = _split.TRUNCATION_MARGIN[4] * gap * 16 / 15 + rounding
    fine = _split.FINE_AT_ONE[4] * gap / 15 + 2 * rounding
    tol = math.sqrt(coarse * fine)
    assert fine < tol < coarse
    grads = {}
    for mode in ("adjoint", "checkpoint"):
        p = fine_at_one_problem(grad=True)
        evolution = evolve(
            p, EngineOptions(method="split", precision="double", gradient=mode, tol=tol)
        )
        info = evolution.info
        assert (info.n_sub, info.order, info.error_estimate) == (2, 4, fine)
        assert any("reported with the margin 1.71" in note for note in info.notes)
        loss_of(evolution.state).backward()
        assert p.detuning.grad is not None
        grads[mode] = p.detuning.grad
    error = float((grads["adjoint"] - grads["checkpoint"]).norm() / grads["checkpoint"].norm())
    assert error <= 1e-7
