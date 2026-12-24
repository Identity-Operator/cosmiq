"""`dense` in the engine (`_rust_dense`, `cosmiq._rs`): its own eigensolver, the whole cell loop,
runs of identical cells as one exponent, the same bits at every thread count.

References: torch.linalg.eigvalsh and matrix_exp for the eigensolver, torch's dense path
(`_dense.torch_evolve`: batched matrix_exp, plain autograd) for the states and gradients.
Thresholds, fixed before the runs: eigenpairs ‖HQ - QΛ‖_F ≤ 1e-13·‖H‖_F, ‖Q^H Q - I‖_F ≤ 1e-13,
eigenvalues within 1e-13·‖H‖₂ of eigvalsh's; U and states ≤ 1e-12 (largest entry's error);
gradients ≤ 1e-10 relative (largest error over the largest entry, per input)."""

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import _rs
from cosmiq.emulator import _rust_dense
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._dense import evolve_dense, hamiltonians, initial_state, torch_evolve
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_h

F64, C128 = torch.float64, torch.complex128
C6 = 5420158.53
EIG_TOL, STATE_TOL, GRAD_TOL = 1e-13, 1e-12, 1e-10


def chain(
    atoms: int,
    cells: int,
    batch: int = 1,
    seed: int = 0,
    *,
    per_row: bool = False,
    spacing: float = 6.0,
    dt: float = 0.004,
) -> Problem:
    g = torch.Generator().manual_seed(seed)
    positions = torch.stack(
        [spacing * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1
    )
    rows = batch if per_row else 1
    return Problem(
        dt=dt,
        omega=5.0 + 5.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64),
        phase=2 * math.pi * torch.rand(batch, cells, generator=g, dtype=F64),
        detuning=10.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 5.0,
        positions=positions.expand(rows, atoms, 2)
        + 0.3 * torch.randn(rows, atoms, 2, generator=g, dtype=F64),
        c6=C6,
    )


def plateaus(p: Problem, length: int) -> Problem:
    """`p` with every cell but the first repeated `length` times: runs of identical cells."""

    def repeat(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x[:, :1], x[:, 1:].repeat_interleave(length, dim=1)], dim=1)

    return dataclasses.replace(
        p, omega=repeat(p.omega), phase=repeat(p.phase), detuning=repeat(p.detuning)
    )


def start(atoms: int, batch: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    psi = torch.randn(batch, 1 << atoms, generator=g, dtype=C128)
    unit: torch.Tensor = psi / psi.norm(dim=-1, keepdim=True)
    return unit


def loss(state: torch.Tensor) -> torch.Tensor:
    """Σ w·|ψ|² and Re(Σ c·ψ): populations and phases both."""
    size = state.shape[1]
    g = torch.Generator().manual_seed(size)
    c = torch.randn(size, generator=g, dtype=C128)
    weights = torch.linspace(0.0, 1.0, size, dtype=F64)
    value: torch.Tensor = (state.abs() ** 2 @ weights).sum() + (state @ c).real.sum()
    return value


def native(p: Problem) -> torch.Tensor:
    return evolve_dense(p, native=True)


def grads(p: Problem, run: Callable[[Problem], torch.Tensor]) -> list[torch.Tensor]:
    """ψ(T) by `run` and the loss's gradients in Ω, φ, Δ and ψ₀ (if `p` has one)."""
    inputs = [p.omega.clone().requires_grad_(), p.phase.clone(), p.detuning.clone()]
    inputs[1].requires_grad_()
    inputs[2].requires_grad_()
    initial = None if p.initial is None else p.initial.clone().requires_grad_()
    q = dataclasses.replace(
        p, omega=inputs[0], phase=inputs[1], detuning=inputs[2], initial=initial
    )
    state = run(q)
    wanted = inputs + ([] if initial is None else [initial])
    return [state.detach(), *torch.autograd.grad(loss(state), wanted)]


def smooth(p: Problem) -> torch.Tensor:
    """torch's dense product, a matrix_exp per cell, with hᵢ's coupling built as Ω/2·(cos φ +
    i sin φ). The reference where a cell has Ω = 0: there torch.polar (`single_atom_h`) has a
    zero gradient in its modulus (its backward goes through the result's sign, 0 at 0), so
    torch's path gives ∂L/∂Ω = 0 where the true derivative isn't
    (`test_the_gradient_at_zero_omega`)."""
    phi = p.phase[..., None].expand_as(p.omega)
    x = torch.complex(p.omega / 2 * torch.cos(phi), p.omega / 2 * torch.sin(phi))
    zero = torch.zeros_like(x)
    minus = torch.complex(-p.detuning, torch.zeros_like(p.detuning))
    h = torch.stack([torch.stack([zero, x.conj()], -1), torch.stack([x, minus], -1)], -2)
    v = interaction_diagonal(p.positions, p.c6)
    psi = initial_state(p, C128)
    for k in range(p.n_cells):
        u = torch.linalg.matrix_exp(-1j * p.dt * hamiltonians(h[:, k], v))
        psi = (u @ psi[..., None])[..., 0]
    return psi


def assert_matches_torch(
    p: Problem, reference: Callable[[Problem], torch.Tensor] = torch_evolve
) -> None:
    """Native against torch's path: the state ≤ STATE_TOL, each gradient ≤ GRAD_TOL relative."""
    ours, exact = grads(p, native), grads(p, reference)
    assert float((ours[0] - exact[0]).abs().max()) <= STATE_TOL
    for a, b in zip(ours[1:], exact[1:], strict=True):
        assert float((a - b).abs().max()) <= GRAD_TOL * float(b.abs().max())


# --- the eigensolver --------------------------------------------------------------------------


def check_pairs(h: torch.Tensor, lam: torch.Tensor, q: torch.Tensor) -> None:
    """‖HQ - QΛ‖_F ≤ EIG_TOL·‖H‖_F, ‖Q^H Q - I‖_F ≤ EIG_TOL, λ within EIG_TOL·‖H‖₂ of
    eigvalsh's (sorted), for each matrix of the batch."""
    eye = torch.eye(h.shape[-1], dtype=h.dtype)
    residual = h @ q - q * lam[..., None, :].to(q.dtype)
    norm = torch.linalg.matrix_norm(h)
    assert bool((torch.linalg.matrix_norm(residual) <= EIG_TOL * norm).all())
    assert bool((torch.linalg.matrix_norm(q.mH @ q - eye) <= EIG_TOL).all())
    exact = torch.linalg.eigvalsh(h)
    spectral = exact.abs().max(-1).values
    gap = (lam.sort(-1).values - exact).abs().max(-1).values
    assert bool((gap <= EIG_TOL * spectral).all())


def symmetric(m: int, d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(m, d, d, generator=g, dtype=F64)
    return (a + a.mT) / 2


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 8, 16, 31, 64])
def test_random_symmetric_matrices(d: int) -> None:
    a = symmetric(8, d, seed=d)
    lam, r = _rust_dense.eigh(a)
    check_pairs(a, lam, r)


def degenerate(d: int) -> list[torch.Tensor]:
    """Exactly repeated eigenvalues (an orthogonal Q around a repeated diagonal), a multiple
    of the identity, zero, a diagonal matrix, a tridiagonal one with zero couplings, and a
    graded one (entries from 1e-6 to 1e6)."""
    q, _ = torch.linalg.qr(symmetric(1, d, seed=7)[0])
    values = torch.tensor([float(k // 3) for k in range(d)], dtype=F64)
    repeated = q @ torch.diag(values) @ q.T
    repeated = (repeated + repeated.T) / 2
    tri = torch.diag(torch.arange(d, dtype=F64)) + torch.diag(torch.ones(d - 1, dtype=F64), 1)
    tri = tri + tri.T - torch.diag(torch.arange(d, dtype=F64))
    tri[d // 2, d // 2 - 1] = tri[d // 2 - 1, d // 2] = 0.0
    scale = torch.logspace(-3, 3, d, dtype=F64)
    graded = scale[:, None] * symmetric(1, d, seed=9)[0] * scale[None, :]
    return [
        repeated,
        2.5 * torch.eye(d, dtype=F64),
        torch.zeros(d, d, dtype=F64),
        torch.diag(torch.linspace(-1.0, 1.0, d, dtype=F64)),
        tri,
        graded,
    ]


@pytest.mark.parametrize("d", [4, 16, 64])
def test_degenerate_and_structured_matrices(d: int) -> None:
    for a in degenerate(d):
        lam, r = _rust_dense.eigh(a[None])
        if bool((a == 0).all()):  # zero: λ = 0, R orthogonal
            assert bool((lam == 0).all())
            eye = torch.eye(d, dtype=F64)
            assert float(torch.linalg.matrix_norm(r[0].T @ r[0] - eye)) <= EIG_TOL
            continue
        check_pairs(a[None], lam, r)


def cosmiq_cells(atoms: int, seed: int) -> Problem:
    """Cells as cosmiq makes them: random Ω, φ, Δ, per-row positions; some cells with Ω = 0
    (H diagonal), and a row of far-apart atoms with Ω = Δ = 0 (H = V ≈ 0: λ = 0 many times)."""
    p = chain(atoms, 6, batch=3, seed=seed, per_row=True)
    omega, detuning = p.omega.clone(), p.detuning.clone()
    omega[:, 1] = 0.0
    omega[2], detuning[2] = 0.0, 0.0
    positions = p.positions.clone()
    positions[2] = 1000.0 * positions[2]
    return dataclasses.replace(p, omega=omega, detuning=detuning, positions=positions)


def cell_h(p: Problem) -> torch.Tensor:
    """H [B, n_t, D, D] from `_dense.hamiltonians` (torch's own build)."""
    batch, cells, atoms = p.batch_size, p.n_cells, p.n_atoms
    h = single_atom_h(p.omega, p.phase, p.detuning)
    v = interaction_diagonal(p.positions, p.c6)
    vv = v if v.shape[0] == 1 else v.repeat_interleave(cells, dim=0)
    big = hamiltonians(h.reshape(batch * cells, atoms, 2, 2), vv)
    return big.view(batch, cells, 1 << atoms, 1 << atoms)


@pytest.mark.parametrize("atoms", [1, 2, 3, 4, 5, 6])
def test_cosmiq_hamiltonians(atoms: int) -> None:
    """The engine's H = P·R·Λ·Rᵀ·P^H against torch's H, and U = Q e^{-iΛdt} Q^H against
    matrix_exp."""
    p = cosmiq_cells(atoms, seed=atoms)
    lam, q = _rust_dense.cell_eigh(p)
    h = cell_h(p)
    check_pairs(h.flatten(0, 1), lam.flatten(0, 1), q.flatten(0, 1))
    u = q @ (torch.exp(-1j * p.dt * lam)[..., None] * q.mH)
    exact = torch.linalg.matrix_exp(-1j * p.dt * h)
    assert float((u - exact).abs().max()) <= STATE_TOL


def test_the_eigensolver_has_the_same_bits_at_every_thread_count() -> None:
    a = symmetric(40, 64, seed=3)
    p = cosmiq_cells(6, seed=11)
    saved = torch.get_num_threads()
    out = []
    try:
        for k in (1, 4, 8):
            torch.set_num_threads(k)
            out.append((*_rust_dense.eigh(a), *_rust_dense.cell_eigh(p)))
    finally:
        torch.set_num_threads(saved)
    for other in out[1:]:
        for x, y in zip(out[0], other, strict=True):
            assert torch.equal(x, y)


# --- the cell loop against torch's path -------------------------------------------------------

CASES = [  # (atoms, cells, batch, per-row positions, an initial state, plateau length)
    (1, 9, 2, False, True, 1),
    (2, 60, 1, False, False, 1),
    (2, 30, 3, True, True, 4),
    (3, 25, 3, True, False, 1),
    (4, 20, 2, False, True, 3),
    (5, 12, 2, True, True, 2),
    (6, 10, 2, True, True, 1),
    (6, 8, 1, False, False, 5),
]


@pytest.mark.parametrize(("atoms", "cells", "batch", "per_row", "initial", "runs"), CASES)
def test_states_and_gradients_match_torch(
    atoms: int, cells: int, batch: int, per_row: bool, initial: bool, runs: int
) -> None:
    p = plateaus(chain(atoms, cells, batch, seed=atoms, per_row=per_row), runs)
    if initial:
        p = dataclasses.replace(p, initial=start(atoms, batch, seed=atoms))
    with torch.no_grad():
        reference = torch_evolve(p)
        assert float((evolve_dense(p, native=True) - reference).abs().max()) <= STATE_TOL
    assert_matches_torch(p)


@pytest.mark.parametrize("atoms", [2, 4, 6])
def test_degenerate_cells(atoms: int) -> None:
    """Ω = 0 cells (H diagonal), and a row of far-apart atoms with Ω = Δ = 0 between driven
    cells: exactly repeated eigenvalues, where Daleckii-Krein takes its limit f'(λ)."""
    p = chain(atoms, 12, batch=2, seed=5, per_row=True)
    omega, detuning = p.omega.clone(), p.detuning.clone()
    omega[:, :3] = 0.0
    omega[1, 5:9] = 0.0
    detuning[1, 5:9] = 0.0
    positions = p.positions.clone()
    positions[1] = 1000.0 * positions[1]
    p = dataclasses.replace(p, omega=omega, detuning=detuning, positions=positions)
    p = dataclasses.replace(p, initial=start(atoms, 2, seed=1))
    assert_matches_torch(p, smooth)


def test_the_gradient_at_zero_omega() -> None:
    """Why `smooth` is the reference at Ω = 0: one atom, cell 2 undriven. The engine's ∂L/∂Ω
    there agrees with a one-sided second-order finite difference (h = 1e-7, so within 1e-8);
    torch's path gives 0."""
    p = chain(1, 5, seed=1)
    omega = p.omega.clone()
    omega[:, 2] = 0.0
    p = dataclasses.replace(p, omega=omega)
    ours, exact, torch_path = grads(p, native), grads(p, smooth), grads(p, torch_evolve)
    h = 1e-7
    with torch.no_grad():
        values = []
        for step in (0.0, h, 2 * h):
            moved = omega.clone()
            moved[0, 2, 0] += step
            values.append(float(loss(native(dataclasses.replace(p, omega=moved)))))
    difference = (-3 * values[0] + 4 * values[1] - values[2]) / (2 * h)
    assert abs(float(ours[1][0, 2, 0]) - difference) <= 1e-8
    assert abs(float(ours[1][0, 2, 0])) > 1e-4
    assert float(torch_path[1][0, 2, 0]) == 0.0
    for a, b in zip(ours[1:], exact[1:], strict=True):
        assert float((a - b).abs().max()) <= GRAD_TOL * float(b.abs().max())


def test_a_degenerate_spectrum_with_drive() -> None:
    """Two identical, uncoupled atoms (far apart), the same Ω and Δ: H = h⊗I + I⊗h has λ₁+λ₂
    twice, exactly, in every cell, and both Ω and Δ are nonzero."""
    p = chain(2, 15, seed=2, spacing=1e4)
    p = dataclasses.replace(
        p,
        omega=p.omega[..., :1].expand(1, 15, 2).contiguous(),
        detuning=p.detuning[..., :1].expand(1, 15, 2).contiguous(),
        initial=start(2, 1, seed=4),
    )
    lam, _ = _rust_dense.cell_eigh(p)
    pair = lam.sort(-1).values[..., 1:3]
    assert float((pair[..., 0] - pair[..., 1]).abs().max()) <= 1e-12
    assert_matches_torch(p)


def test_runs_are_one_exponent() -> None:
    """A constant drive of 40 cells is one decomposition and e^{-i·40·dt·Λ}: the same bits as
    one cell of 40·dt, and matrix_exp's single exponential within STATE_TOL."""
    p = chain(3, 1, seed=1)
    many = dataclasses.replace(
        p,
        omega=p.omega.expand(1, 40, 3),
        phase=p.phase.expand(1, 40),
        detuning=p.detuning.expand(1, 40, 3),
    )
    once = dataclasses.replace(p, dt=p.dt * 40)
    with torch.no_grad():
        state = evolve_dense(many, native=True)
        assert torch.equal(state, evolve_dense(once, native=True))
        h = cell_h(p)[:, 0]
        exact = torch.linalg.matrix_exp(-1j * 40 * p.dt * h)[:, :, 0]
        assert float((state - exact).abs().max()) <= STATE_TOL


def test_runs_differ_by_row() -> None:
    """Row 0 constant, row 1 changing every cell, row 2 in plateaus of 4: each row's own runs,
    and every cell's own gradient."""
    p = chain(3, 24, batch=3, seed=8, per_row=True)
    q = plateaus(chain(3, 7, batch=3, seed=9), 4)  # 1 + 6·4 = 25 cells

    def rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.stack([x[0, :1].expand_as(x[0, :24]), x[1, :24], y[2, :24]])

    p = dataclasses.replace(
        p,
        omega=rows(p.omega, q.omega),
        phase=rows(p.phase, q.phase),
        detuning=rows(p.detuning, q.detuning),
        initial=start(3, 3, seed=2),
    )
    assert_matches_torch(p)


@pytest.mark.parametrize("chunk", [1, 3, 7])
def test_chunks_cut_runs_and_cells(monkeypatch: pytest.MonkeyPatch, chunk: int) -> None:
    """The engine's chunks of `chunk` cells (runs cut at their edges): the same results."""
    atoms, batch = 4, 2
    monkeypatch.setattr(_rust_dense, "CHUNK_BYTES", chunk * batch * _rust_dense.cell_bytes(atoms))
    assert _rust_dense.chunk_cells(atoms, batch) == chunk
    p = plateaus(chain(atoms, 6, batch, seed=3, per_row=True), 3)
    p = dataclasses.replace(p, initial=start(atoms, batch, seed=3))
    assert_matches_torch(p)


def test_chunk_cells() -> None:
    assert _rust_dense.cell_bytes(6) == 48 * 4096 + 16 * 13 * 64
    assert _rust_dense.chunk_cells(6, 1) == (16 << 20) // (48 * 4096 + 16 * 13 * 64)
    assert _rust_dense.chunk_cells(2, 4) == (16 << 20) // (4 * (48 * 16 + 16 * 5 * 4))
    assert _rust_dense.chunk_cells(6, 1 << 20) == 1


@pytest.mark.parametrize("which", [0, 1, 2, 3])
def test_one_input_at_a_time(which: int) -> None:
    """Only Ω, only φ, only Δ or only ψ₀ needs a gradient."""
    p = chain(3, 10, batch=2, seed=4)
    p = dataclasses.replace(p, initial=start(3, 2, seed=4))
    name = ("omega", "phase", "detuning", "initial")[which]
    value = getattr(p, name)
    assert isinstance(value, torch.Tensor)
    results = []
    for engine in (True, False):
        wanted = value.clone().requires_grad_()
        q = dataclasses.replace(p, **{name: wanted})  # type: ignore[arg-type]
        (g,) = torch.autograd.grad(loss(evolve_dense(q, native=engine)), [wanted])
        results.append(g)
    assert float((results[0] - results[1]).abs().max()) <= GRAD_TOL * float(results[1].abs().max())


def test_second_order_gradients() -> None:
    """create_graph: the backward takes torch's path, so a Hessian-vector product is torch's."""
    p = chain(3, 8, seed=6)
    out = []
    for engine in (True, False):
        omega = p.omega.clone().requires_grad_()
        q = dataclasses.replace(p, omega=omega)
        state = evolve_dense(q, native=engine)
        (g,) = torch.autograd.grad(loss(state), [omega], create_graph=True)
        (h,) = torch.autograd.grad((g * torch.arange(g.numel()).view_as(g)).sum(), [omega])
        out.append((g.detach(), h))
    for a, b in zip(out[0], out[1], strict=True):
        assert float((a - b).abs().max()) <= GRAD_TOL * float(b.abs().max())


# --- the same bits: thread counts, ISA paths ---------------------------------------------------


def bits(p: Problem) -> list[torch.Tensor]:
    with torch.no_grad():
        forward = evolve_dense(p, native=True)
    return [forward, *grads(p, native)]


def test_the_same_bits_at_1_4_and_8_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    atoms, batch = 6, 3
    cell = _rust_dense.cell_bytes(atoms)
    monkeypatch.setattr(_rust_dense, "CHUNK_BYTES", 7 * batch * cell)  # several chunks
    p = plateaus(chain(atoms, 8, batch, seed=12, per_row=True), 3)
    p = dataclasses.replace(p, initial=start(atoms, batch, seed=12))
    saved = torch.get_num_threads()
    out = []
    try:
        for k in (1, 4, 8):
            torch.set_num_threads(k)
            out.append(bits(p))
    finally:
        torch.set_num_threads(saved)
    for other in out[1:]:
        for x, y in zip(out[0], other, strict=True):
            assert torch.equal(x, y)


def test_the_portable_path_has_the_same_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    """COSMIQ_RUST_SCALAR=1 (the baseline build of every work unit) against the CPU's own (AVX2
    where it has it): no FMA contraction and no reordered sums, so the same bits."""
    p = plateaus(chain(5, 6, 2, seed=13, per_row=True), 2)
    p = dataclasses.replace(p, initial=start(5, 2, seed=13))
    a = symmetric(4, 64, seed=13)
    out = []
    for scalar in ("1", "0"):
        monkeypatch.setenv("COSMIQ_RUST_SCALAR", scalar)
        out.append([*bits(p), *_rust_dense.eigh(a)])
    for x, y in zip(out[0], out[1], strict=True):
        assert torch.equal(x, y)


# --- the boundary -----------------------------------------------------------------------------


def test_malformed_arrays_are_refused() -> None:
    b, t, n = 2, 3, 2
    d = 1 << n
    om, de = np.ones(b * t * n), np.zeros(b * t * n)
    ph, v = np.zeros(b * t), np.zeros(d)
    x = np.zeros(b * d, dtype=np.complex128)
    x[::d] = 1.0
    states = np.zeros(b * t * d, dtype=np.complex128)
    _rs.dense_forward(om, ph, de, v, b, t, n, 0.01, 2, x, states)
    _rs.dense_forward(om, ph, de, np.zeros(b * d), b, t, n, 0.01, 2, x.copy(), None)
    bad: list[tuple[tuple[Any, ...], str]] = [
        ((om[:-1], ph, de, v, b, t, n, 0.01, 2, x, None), "omega has 11 elements, expected 12"),
        ((om, ph[:-1], de, v, b, t, n, 0.01, 2, x, None), "phase has 5 elements"),
        ((om, ph, de[:-1], v, b, t, n, 0.01, 2, x, None), "detuning has 11"),
        ((om, ph, de, v[:-1], b, t, n, 0.01, 2, x, None), r"v: \[1 or b, 2\^n\]"),
        ((om, ph, de, v, b, t, n, 0.01, 0, x, None), "chunk must be at least 1"),
        ((om, ph, de, v, b, t, n, math.inf, 2, x, None), "dt must be finite"),
        ((om, ph, de, v, b, t, n, 0.01, 2, x[:-1], None), "x has 7"),
        ((om, ph, de, v, b, t, n, 0.01, 2, x, states[:-1]), "states has 23"),
        ((om, ph, de, v, b, t, n, 0.01, 2, np.zeros(2 * b * d, complex)[::2], None), "C-contig"),
        ((np.ones(b * t * 9), ph, de, np.zeros(512), b, t, 9, 0.01, 2, x, None), "at most 8"),
    ]
    for args, message in bad:
        with pytest.raises(ValueError, match=message):
            _rs.dense_forward(*args)
    with pytest.raises(TypeError):
        _rs.dense_forward(om, ph, de, v, b, t, n, 0.01, 2, np.zeros(b * d), None)  # type: ignore[arg-type]
    g_om, g_ph, g_de = np.zeros(b * t * n), np.zeros(b * t), np.zeros(b * t * n)
    bar = x.copy()
    _rs.dense_backward(om, ph, de, v, b, t, n, 0.01, 2, states, bar, g_om, g_ph, g_de)
    back: list[tuple[tuple[Any, ...], str]] = [
        ((om, ph, de, v, b, t, n, 0.01, 2, states[:-1], bar, g_om, g_ph, g_de), "states has 23"),
        ((om, ph, de, v, b, t, n, 0.01, 2, states, bar[:-1], g_om, g_ph, g_de), "bar has 7"),
        ((om, ph, de, v, b, t, n, 0.01, 2, states, bar, g_om[:-1], g_ph, g_de), "g_omega has"),
        ((om, ph, de, v, b, t, n, 0.01, 2, states, bar, g_om, g_ph[:-1], g_de), "g_phase has"),
        ((om, ph, de, v, b, t, n, 0.01, 2, states, bar, g_om, g_ph, g_de[:-1]), "g_detuning"),
        ((om, ph, de, v, b, t, n, 0.01, 0, states, bar, g_om, g_ph, g_de), "chunk must be"),
    ]
    for args, message in back:
        with pytest.raises(ValueError, match=message):
            _rs.dense_backward(*args)
    lam, rt = np.zeros(d), np.zeros(d * d)
    _rs.dense_eigh(np.eye(d).ravel(), 1, d, lam, rt)
    with pytest.raises(ValueError, match="d: 1 to 256"):
        _rs.dense_eigh(np.zeros(0), 1, 0, lam[:0], rt[:0])
    with pytest.raises(ValueError, match="a has 15 elements"):
        _rs.dense_eigh(np.eye(d).ravel()[:-1], 1, d, lam, rt)
    with pytest.raises(ValueError, match="q has"):
        _rs.dense_cell_eigh(om, ph, de, v, b, t, n, np.zeros(b * t * d), np.zeros(1, complex))
