"""`method="density_matrix"` on the `rust` engine (`_rust_density`, `rust/src/dm.rs`) against the
torch path (backend="torch-kron"), the reference: the forward rho(T) within 1e-12 absolute, and
the gradients (Ω, φ, Δ and ψ₀, through a loss that reads every entry of rho) within 1e-10
relative to the largest entry. These thresholds were set before the first run (rust step 1,
phase B brief). Covered: no channel, T1 alone, dephasing alone, both, losses; shared and per-row
positions; batch 2; N = 1 to 6, and 7 to 11 for the engine's tiled path (12 opted in); bitwise
equality at 1 and 4 threads; the portable kernels against the CPU's; the refusals at the
boundary. The dense Lindblad reference checks the same engine in `test_density.py` (backend
"auto" is rust)."""

import dataclasses
import math
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import _rs
from cosmiq.devices import get
from cosmiq.emulator import _density, _engine, _rust_density
from cosmiq.emulator._contracts import Channels, EngineOptions, Problem

F64, C128, I64 = torch.float64, torch.complex128, torch.int64
C6 = get("cosmiq-ref-1").species.c6
FORWARD = 1e-12
"""The most |rho_rust - rho_torch| may be, entry by entry."""
GRADIENT = 1e-10
"""The most max|g_rust - g_torch| / max|g_torch| may be, per input."""
KINDS = ("none", "t1", "dephasing", "both", "loss")


def problem(
    atoms: int,
    cells: int,
    kind: str,
    *,
    batch: int = 2,
    shared: bool = True,
    seed: int = 1,
    dt: float = 0.02,
) -> Problem:
    """Random drives on a zigzag chain, rates differing by atom, a random ψ₀ per row; `kind`
    picks the channels (`KINDS`; "loss": both rates, and losses in both rows, two at once in
    the second)."""
    g = torch.Generator().manual_seed(seed)
    relax = 0.7 * (1 + 0.1 * torch.arange(atoms, dtype=F64))
    dephase = torch.full((atoms,), 0.4, dtype=F64)
    zero = torch.zeros(atoms, dtype=F64)
    loss = None
    if kind == "loss":
        loss = torch.full((batch, atoms), -1, dtype=I64)
        loss[0, 0] = min(1, cells - 1)
        loss[-1, -1] = loss[-1, 0] = 0
    channels = {
        "none": None,
        "t1": Channels(relax, zero),
        "dephasing": Channels(zero, dephase),
        "both": Channels(relax, dephase),
        "loss": Channels(relax, dephase, loss),
    }[kind]
    where = torch.tensor([[(7.0 * i, 0.3 * (i % 2)) for i in range(atoms)]], dtype=F64)
    if not shared:
        where = where.repeat(batch, 1, 1)
        where[1:, :, 1] += 0.5 * torch.rand(batch - 1, atoms, generator=g, dtype=F64)
    psi = torch.randn(batch, 1 << atoms, generator=g, dtype=C128)
    return Problem(
        dt=dt,
        omega=2 * math.pi * torch.rand(batch, cells, atoms, generator=g, dtype=F64),
        phase=torch.rand(batch, cells, generator=g, dtype=F64),
        detuning=4 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 2,
        positions=where,
        c6=C6,
        initial=psi / psi.norm(dim=1, keepdim=True),
        channels=channels,
    )


def fixed(backend: str, n_sub: int = 2) -> EngineOptions:
    return EngineOptions(method="density_matrix", backend=backend, n_sub=n_sub, order=2)  # type: ignore[arg-type]


def forward(p: Problem, backend: str, n_sub: int = 2) -> torch.Tensor:
    evolution = _engine.evolve(p, fixed(backend, n_sub))
    assert evolution.info.backend == ("rust" if backend == "auto" else backend)
    return evolution.state


def gradients(
    p: Problem,
    backend: str,
    n_sub: int = 2,
    options: EngineOptions | None = None,
    runs: list[Any] | None = None,
) -> list[torch.Tensor]:
    """The cotangents of Ω, φ, Δ and ψ₀ of Re Σ W·rho(T), W random: every entry of rho counts.
    `options` in place of `fixed(backend, n_sub)`; `runs` gets the evolution."""
    assert p.initial is not None
    inputs = [t.detach().clone().requires_grad_(True) for t in (p.omega, p.phase, p.detuning)]
    inputs.append(p.initial.detach().clone().requires_grad_(True))
    q = dataclasses.replace(
        p, omega=inputs[0], phase=inputs[1], detuning=inputs[2], initial=inputs[3]
    )
    evolution = _engine.evolve(q, options or fixed(backend, n_sub))
    if runs is not None:
        runs.append(evolution)
    w = torch.randn(evolution.state.shape, generator=torch.Generator().manual_seed(9), dtype=C128)
    (evolution.state * w).real.sum().backward()  # type: ignore[no-untyped-call]
    expected = "adjoint" if backend == "auto" else "autograd"
    assert evolution.info.gradient_mode == expected
    out = []
    for t in inputs:
        assert t.grad is not None
        out.append(t.grad)
    return out


def relative(got: list[torch.Tensor], want: list[torch.Tensor]) -> float:
    return max(
        float((a - b).abs().max()) / float(b.abs().max()) for a, b in zip(got, want, strict=True)
    )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("atoms", [1, 2, 3, 4, 5, 6])
def test_forward_matches_torch(atoms: int, kind: str) -> None:
    """Each channel kind and losses, N = 1 to 6, batch 2, per-row positions at odd N."""
    p = problem(atoms, 3, kind, shared=atoms % 2 == 0, seed=atoms)
    error = float((forward(p, "auto") - forward(p, "torch-kron")).abs().max())
    assert error <= FORWARD, error


@pytest.mark.parametrize(("atoms", "kind"), [(7, "loss"), (8, "both"), (9, "loss"), (11, "t1")])
def test_forward_matches_torch_on_tiles(atoms: int, kind: str) -> None:
    """From N = 7 the engine's rows span tiles (2N > 12 bits); at N = 11, two tile groups."""
    p = problem(atoms, 2 if atoms < 11 else 1, kind, shared=atoms % 2 == 0, seed=atoms)
    n_sub = 2 if atoms < 11 else 1
    error = float((forward(p, "auto", n_sub) - forward(p, "torch-kron", n_sub)).abs().max())
    assert error <= FORWARD, error


@pytest.mark.skipif(
    os.environ.get("COSMIQ_EXIT_M") != "1",
    reason="density_matrix at N = 12 (rho is 256 MiB a row, torch-kron's path several times"
    " that): opt in with COSMIQ_EXIT_M=1, which the gate box sets",
)
def test_forward_matches_torch_at_twelve_atoms() -> None:
    """`MAX_ATOMS` (12): one row, one cell, n_sub 1, both channels: two tile groups of the
    24-bit state, against torch-kron within FORWARD."""
    p = problem(12, 1, "both", batch=1, seed=12)
    error = float((forward(p, "auto", 1) - forward(p, "torch-kron", 1)).abs().max())
    assert error <= FORWARD, error


def test_mixed_rates_match_torch() -> None:
    """Atoms with no channel, only relaxation, only dephasing and both, side by side."""
    p = problem(4, 3, "none", seed=12)
    relax = torch.tensor([0.0, 0.9, 0.0, 0.5], dtype=F64)
    dephase = torch.tensor([0.0, 0.0, 0.6, 0.3], dtype=F64)
    p = dataclasses.replace(p, channels=Channels(relax, dephase))
    error = float((forward(p, "auto") - forward(p, "torch-kron")).abs().max())
    assert error <= FORWARD, error
    worst = relative(gradients(p, "auto"), gradients(p, "torch-kron"))
    assert worst <= GRADIENT, worst


@pytest.mark.parametrize("relax", [33.0, 40.0])
def test_strong_channels_either_side_of_the_reversal_bound(relax: float) -> None:
    """The adjoint runs rho back over a cell while its inverse channels grow no entry by more
    than 16 (`GROWTH` in dm.rs), and recomputes the cell above that. N = 2, dt 0.02, n_sub 2,
    Γ₁ per atom 33 (a growth of e^{4·33·0.02} ≈ 14: run back) and 40 (≈ 25: recomputed): the
    gradient within GRADIENT of torch's either way."""
    p = problem(2, 3, "none", seed=13)
    assert not _rust_density.recomputes(p)
    rates = Channels(torch.full((2,), relax, dtype=F64), torch.zeros(2, dtype=F64))
    p = dataclasses.replace(p, channels=rates)
    assert _rust_density.recomputes(p) == (relax > 33.0)
    worst = relative(gradients(p, "auto"), gradients(p, "torch-kron"))
    assert worst <= GRADIENT, worst


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("atoms", [1, 2, 3, 4, 5, 6])
def test_gradient_matches_torch(atoms: int, kind: str) -> None:
    """The adjoint against autograd: each channel kind and losses, N = 1 to 6, batch 2,
    per-row positions at odd N, n_sub 2 (inner and end channels both)."""
    p = problem(atoms, 3, kind, shared=atoms % 2 == 0, seed=atoms)
    error = relative(gradients(p, "auto"), gradients(p, "torch-kron"))
    assert error <= GRADIENT, error


@pytest.mark.parametrize(("atoms", "kind", "n_sub"), [(7, "loss", 2), (8, "both", 1)])
def test_gradient_matches_torch_on_tiles(atoms: int, kind: str, n_sub: int) -> None:
    p = problem(atoms, 2, kind, shared=atoms % 2 == 0, seed=atoms)
    error = relative(gradients(p, "auto", n_sub), gradients(p, "torch-kron", n_sub))
    assert error <= GRADIENT, error


def test_one_substep_and_one_row() -> None:
    """n_sub 1 (only the ends' channel) and a batch of one row, which runs alone."""
    p = problem(3, 4, "loss", batch=1, seed=5)
    assert float((forward(p, "auto", 1) - forward(p, "torch-kron", 1)).abs().max()) <= FORWARD
    error = relative(gradients(p, "auto", 1), gradients(p, "torch-kron", 1))
    assert error <= GRADIENT, error


def test_only_omega_or_only_psi0() -> None:
    """A cotangent asked of u alone, or of rho₀ alone."""
    p = problem(3, 2, "both", seed=2)

    def one(backend: str, which: str) -> torch.Tensor:
        assert p.initial is not None
        omega = p.omega.detach().clone().requires_grad_(which == "omega")
        psi = p.initial.detach().clone().requires_grad_(which == "psi")
        q = dataclasses.replace(p, omega=omega, initial=psi)
        state = _engine.evolve(q, fixed(backend)).state
        (g,) = torch.autograd.grad(state.real.sum(), [omega if which == "omega" else psi])
        return g

    for which in ("omega", "psi"):
        assert relative([one("auto", which)], [one("torch-kron", which)]) <= GRADIENT


def test_second_order_takes_the_torch_path() -> None:
    """create_graph: the backward runs torch's path, so a second derivative (here in ψ₀)
    exists and is torch-kron's; the report says autograd."""
    p = problem(2, 2, "both", batch=1, seed=4)
    assert p.initial is not None

    def hessian_row(backend: str) -> tuple[torch.Tensor, str | None]:
        assert p.initial is not None
        psi = p.initial.detach().clone().requires_grad_(True)
        evolution = _engine.evolve(dataclasses.replace(p, initial=psi), fixed(backend))
        value = _density.populations(evolution.state)[0, -1]
        (g,) = torch.autograd.grad(value, [psi], create_graph=True)
        (h,) = torch.autograd.grad(g.real.sum(), [psi])
        return h, evolution.info.gradient_mode

    (got, mode), (want, _) = hessian_row("auto"), hessian_row("torch-kron")
    assert mode == "autograd"
    assert relative([got], [want]) <= GRADIENT


def _with_threads(k: int, f: Callable[[], Any]) -> Any:
    saved = torch.get_num_threads()
    torch.set_num_threads(k)
    try:
        return f()
    finally:
        torch.set_num_threads(saved)


@pytest.mark.parametrize(("atoms", "batch"), [(4, 3), (7, 1)])
def test_bitwise_at_one_and_four_threads(atoms: int, batch: int) -> None:
    """Rows on threads at once (N = 4), and one row's passes on threads (N = 7): rho(T) and
    every gradient bitwise the same at 1 and 4 threads."""
    p = problem(atoms, 2, "loss", batch=batch, shared=False, seed=7)

    def both() -> list[torch.Tensor]:
        return [forward(p, "auto"), *gradients(p, "auto")]

    one, four = _with_threads(1, both), _with_threads(4, both)
    for a, b in zip(one, four, strict=True):
        assert torch.equal(a, b)


def test_scalar_kernels_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """COSMIQ_RUST_SCALAR=1 (the portable kernels) against the CPU's own (AVX2 and FMA where it
    has them), at N = 7 (tiles) and N = 3, forward and gradient."""
    for atoms in (3, 7):
        p = problem(atoms, 2, "loss", seed=8)
        runs = []
        for scalar in ("1", "0"):
            monkeypatch.setenv("COSMIQ_RUST_SCALAR", scalar)
            runs.append((forward(p, "auto"), gradients(p, "auto")))
        (x1, g1), (x0, g0) = runs
        assert float((x1 - x0).abs().max()) <= FORWARD
        assert relative(g1, g0) <= GRADIENT


def test_gradient_run_reuses_its_last_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under error control, a gradient run's probes keep the adjoint's checkpoints, and when the
    chosen n_sub is the last probe's, that probe is the run (no forward of its own): rho(T) and
    every gradient bitwise those of a run with that n_sub given, which runs its own forward."""
    p = problem(3, 3, "loss", seed=6)
    calls: list[int] = []
    real = _rs.dm_forward

    def counted(*args: Any) -> None:
        calls.append(int(args[5]))  # n_sub
        real(*args)

    monkeypatch.setattr(_rs, "dm_forward", counted)
    auto = EngineOptions(method="density_matrix", backend="auto")
    runs: list[Any] = []
    controlled = gradients(p, "auto", options=auto, runs=runs)
    probes = [probe.n for probe in runs[0].info.probes]
    assert probes[-1] == runs[0].info.n_sub
    assert calls == probes
    calls.clear()
    given = gradients(p, "auto", probes[-1], runs=runs)
    assert calls == [probes[-1]]
    for a, b in zip([*controlled, runs[0].state], [*given, runs[1].state], strict=True):
        assert torch.equal(a, b)


def test_tracked_after_a_probe_at_another_n_sub() -> None:
    """A probe kept at another n_sub than the run's: the run makes its own forward (in the
    probe's buffer), the same bits as without the probe."""
    p = problem(2, 2, "both", seed=3)
    omega = p.omega.detach().clone().requires_grad_(True)
    q = dataclasses.replace(p, omega=omega)
    probed = _density.Density(q, "rust", grad=True)
    probed.run(3)
    assert probed.kept is not None
    assert probed.kept[0] == 3
    got = probed.tracked(2)
    assert probed.kept is None
    want = _density.Density(q, "rust").tracked(2)
    assert torch.equal(got, want)
    (g,) = torch.autograd.grad(got.real.sum(), [omega])
    (h,) = torch.autograd.grad(want.real.sum(), [omega])
    assert torch.equal(g, h)


def test_no_loss_rows_lose_nothing() -> None:
    """Losses of -1 everywhere are no losses (the Problem refuses other values outside the
    cells; the engine takes any value but a cell's index as none)."""
    p = problem(2, 2, "both", seed=3)
    assert p.channels is not None
    none = dataclasses.replace(
        p, channels=dataclasses.replace(p.channels, loss_cell=torch.full((2, 2), -1))
    )
    assert torch.equal(forward(none, "auto"), forward(p, "auto"))
    kept = np.full(4, 9, dtype=np.int64)
    rho = np.zeros(32, dtype=np.complex128)
    rho[0] = rho[16] = 1.0
    _call(rho=rho, loss=kept, keep=None)
    unlost = np.zeros(32, dtype=np.complex128)
    unlost[0] = unlost[16] = 1.0
    _call(rho=unlost, loss=None, keep=None)
    assert np.array_equal(rho, unlost)


def _call(**over: Any) -> None:
    """dm_forward on N = 2, two rows, two cells, with the arguments in `over` replaced."""
    n, rows, cells = 2, 2, 2
    d = 1 << (2 * n)
    u = np.zeros((rows, cells, 2 * n, 2, 2), dtype=np.complex128)
    u[..., 0, 0] = u[..., 1, 1] = 1.0
    args: dict[str, Any] = {
        "rho": np.zeros(rows * d, dtype=np.complex128),
        "rows": rows,
        "n": n,
        "u": u.reshape(-1),
        "cells": cells,
        "n_sub": 1,
        "tau": 0.01,
        "j": np.zeros(n * n),
        "j_rows": 1,
        "relax": np.full(n, 0.5),
        "dephase": np.zeros(n),
        "loss": np.full(rows * n, -1, dtype=np.int64),
        "keep": np.zeros((cells + 1) * rows * d, dtype=np.complex128),
    }
    args.update(over)
    _rs.dm_forward(**args)


def test_boundary_refuses_malformed_arrays() -> None:
    """Every array's length, dtype and layout, and every size and rate, checked before the
    engine runs (`arr.rs`)."""
    _call()
    bad: list[tuple[dict[str, Any], str]] = [
        ({"rho": np.zeros(31, dtype=np.complex128)}, "rho has 31 elements, expected 32"),
        ({"rho": np.zeros(64, dtype=np.complex128)[::2]}, "not C-contiguous"),
        ({"u": np.zeros(7, dtype=np.complex128)}, "u has"),
        ({"j": np.zeros(3)}, "j has"),
        ({"j": np.full(4, np.inf)}, "couplings must be finite"),
        ({"j_rows": 3, "j": np.zeros(12)}, "one row, or one per row"),
        ({"relax": np.zeros(3)}, "relax has"),
        ({"dephase": np.full(2, -1.0)}, "rates must be finite"),
        ({"relax": np.full(2, np.nan)}, "rates must be finite"),
        ({"loss": np.zeros(3, dtype=np.int64)}, "loss has"),
        ({"keep": np.zeros(5, dtype=np.complex128)}, "keep has"),
        ({"n": 13}, "n must be 1..=12"),
        ({"n": 0}, "n must be 1..=12"),
        ({"n_sub": 0}, "at least 1"),
        ({"tau": -1.0}, "tau must be positive"),
        ({"tau": math.inf}, "tau must be positive"),
    ]
    for over, match in bad:
        with pytest.raises(ValueError, match=match):
            _call(**over)
    with pytest.raises(TypeError):
        _call(rho=np.zeros(32))
    with pytest.raises(TypeError):
        _call(loss=np.zeros(4))


def test_backward_boundary() -> None:
    """dm_backward's own arrays: the cotangent, grad_u and the kept states."""
    n, rows, cells = 1, 1, 1
    u = np.zeros((rows, cells, 2 * n, 2, 2), dtype=np.complex128)
    u[..., 0, 0] = u[..., 1, 1] = 1.0
    rest = (rows, n, u.reshape(-1), cells, 1, 0.01, np.zeros(1), 1, np.zeros(1), np.zeros(1), None)
    lam = np.ones(4, dtype=np.complex128)
    keep = np.zeros(8, dtype=np.complex128)  # (cells + 1) rows of D²
    grad_u = np.zeros(8, dtype=np.complex128)
    _rs.dm_backward(lam, grad_u, *rest, keep)
    with pytest.raises(ValueError, match="lam has"):
        _rs.dm_backward(lam[:3], grad_u, *rest, keep)
    with pytest.raises(ValueError, match="grad_u has"):
        _rs.dm_backward(lam, grad_u[:7], *rest, keep)
    with pytest.raises(ValueError, match="keep has"):
        _rs.dm_backward(lam, grad_u, *rest, keep[:4])


def test_past_the_engines_size_runs_on_torch() -> None:
    """The engine takes up to `_rust_density.MAX_ATOMS` atoms, the strict limit; a run past it
    (only `unverified=` lets one through, DM_SIZE) takes torch-kron's path under "auto" and
    "rust", in the run and in its memory estimate, instead of the engine's ValueError. Exit M's
    N = 13 run (test_unverified_full.py) runs it end to end."""
    cpu = torch.device("cpu")
    assert _rust_density.MAX_ATOMS == _density.MAX_ATOMS
    for backend in ("auto", "rust"):
        assert _rust_density.chosen(_density.MAX_ATOMS, backend, cpu)
        assert not _rust_density.chosen(_density.MAX_ATOMS + 1, backend, cpu)
    assert not _rust_density.chosen(2, "torch-kron", cpu)
    with pytest.raises(ValueError, match=r"n must be 1\.\.=12"):
        _call(n=_rust_density.MAX_ATOMS + 1)
