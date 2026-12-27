"""The engine's instruction-set leaves (`rust/src/lib.rs`, `isa`): AVX-512, AVX2 and FMA, and
the portable path give the same bits on the split kernels (forward run, reverse sweep and its
cotangents, and noise="hardware"'s record pass, which runs them), on density_matrix's, on
dense's and on blockade's, and COSMIQ_RUST_ISA caps the leaf by name (COSMIQ_RUST_SCALAR=1 as
"scalar"). Every leaf the CPU has runs here."""

import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import _rs
from cosmiq.emulator import (
    _adjoint,
    _blockade,
    _hardware,
    _rust,
    _rust_blockade,
    _rust_dense,
    _split,
)
from cosmiq.emulator._hamiltonian import interaction_diagonal, occupation_diagonal
from emulator.test_rust_dense import bits as dense_bits
from emulator.test_rust_dense import chain as dense_chain
from emulator.test_rust_dense import plateaus, start, symmetric
from emulator.test_rust_density import forward as dm_forward
from emulator.test_rust_density import gradients as dm_gradients
from emulator.test_rust_density import problem as dm_problem
from emulator.test_rust_hardware import run as hardware_run

C128 = torch.complex128
CAPS = ("scalar", "avx2+fma", "")
"""COSMIQ_RUST_ISA for each leaf, from the portable path up ("": no cap, the CPU's best)."""


def _flags() -> set[str] | None:
    """The CPU's flags from /proc/cpuinfo (Linux), or None elsewhere."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return None


def _split_run(atoms: int, scheme: _split.Scheme, n_sub: int, batch: int, damped: bool) -> Any:
    """The native forward run and reverse sweep: (ψ(T), grad_u, the pair), on random uᵢ."""
    torch.manual_seed(atoms)
    w = len(scheme.rotation_weights)
    h = torch.randn(w, batch, 3, atoms, 2, 2, dtype=C128)
    u = torch.linalg.matrix_exp(-1j * (h + h.mH) / 2)
    v = interaction_diagonal(torch.rand(1, atoms, 2, dtype=torch.float64) * 4 * atoms, 5.4e6)
    damping = occupation_diagonal(torch.rand(atoms)) if damped else None
    psi0 = torch.randn(batch, 1 << atoms, dtype=C128)
    lam = torch.randn(batch, 1 << atoms, dtype=C128)
    phases = _split.Phases.build(v * 1e-2, 0.01, C128, scheme, damping)
    steps = _split.Steps(_rust.RustBackend(atoms), u, phases, n_sub, C128, scheme)
    x = steps.forward(psi0, 0, steps.count)
    grad_u, pair = _adjoint.adjoint_backward(steps, x.clone(), lam, True)
    return [x, grad_u, pair]


@pytest.mark.parametrize("atoms", [2, 3, 7, 13, 14, 17, 18])
@pytest.mark.parametrize(
    ("scheme", "n_sub", "batch", "damped"),
    [(_split.STRANG, 1, 1, False), (_split.FOURTH, 2, 2, True)],
)
def test_every_leaf_gives_the_same_split_bits(
    monkeypatch: pytest.MonkeyPatch,
    atoms: int,
    scheme: _split.Scheme,
    n_sub: int,
    batch: int,
    damped: bool,
) -> None:
    """Blocks alone (N <= 13), blocks and one tile group (14, 17, 18: three bits, three and
    one, three and two a sweep where a leaf fuses three), rows in parallel (batch 2): every
    leaf's ψ(T), grad_u and pair bitwise the portable path's."""
    out = []
    for cap in CAPS:
        monkeypatch.setenv("COSMIQ_RUST_ISA", cap)
        out.append(_split_run(atoms, scheme, n_sub, batch, damped))
    for other in out[1:]:
        for a, b in zip(out[0], other, strict=True):
            assert torch.equal(a, b)


def test_every_leaf_gives_the_same_hardware_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """noise="hardware"'s record pass (split's kernels, cell by cell): the same state, events
    and clocks on every leaf."""
    case: dict[str, Any] = {"rates": _hardware.Rates(2.0, 3.0), "lose": 0.4, "rows": 8}
    out = []
    for cap in CAPS:
        monkeypatch.setenv("COSMIQ_RUST_ISA", cap)
        out.append(hardware_run("auto", **case))
    for state, jumps, _ in out[1:]:
        assert torch.equal(state, out[0][0])
        assert jumps.record is not None
        assert out[0][1].record is not None
        assert jumps.record.events == out[0][1].record.events
        assert torch.equal(jumps.clock, out[0][1].clock)


@pytest.mark.parametrize(("atoms", "kind"), [(3, "loss"), (7, "both")])
def test_every_leaf_gives_the_same_density_matrix_bits(
    monkeypatch: pytest.MonkeyPatch, atoms: int, kind: str
) -> None:
    """density_matrix's forward run (AVX-512 where the CPU has it) and gradient run (the AVX2
    table there): rho(T) and every cotangent bitwise the portable path's, blocks alone (N = 3)
    and with tiles (N = 7)."""
    p = dm_problem(atoms, 2, kind, seed=atoms)
    out = []
    for cap in CAPS:
        monkeypatch.setenv("COSMIQ_RUST_ISA", cap)
        out.append([dm_forward(p, "auto"), *dm_gradients(p, "auto")])
    for other in out[1:]:
        for a, b in zip(out[0], other, strict=True):
            assert torch.equal(a, b)


def test_every_leaf_gives_the_same_dense_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    """dense's forward run, its gradients (runs of identical cells, rows of their own V) and
    the eigensolver alone: every leaf bitwise the portable path's."""
    p = plateaus(dense_chain(5, 6, 2, seed=13, per_row=True), 2)
    p = dataclasses.replace(p, initial=start(5, 2, seed=13))
    a = symmetric(4, 64, seed=13)
    out = []
    for cap in CAPS:
        monkeypatch.setenv("COSMIQ_RUST_ISA", cap)
        out.append([*dense_bits(p), *_rust_dense.eigh(a)])
    for other in out[1:]:
        for x, y in zip(out[0], other, strict=True):
            assert torch.equal(x, y)


def _blockade_run(sub: _blockade.Subspace, kept: bool) -> list[torch.Tensor]:
    """The native cells forward and back (every cell's input kept, or rebuilt by the reverse
    step), with a phase step: χ(T) and the cotangents of Ω and Δ_eff."""
    torch.manual_seed(sub.d1)
    om = (torch.rand(4, dtype=torch.float64) * 8).requires_grad_()
    de = (torch.randn(4, dtype=torch.float64) * 20).requires_grad_()
    g = torch.randn(sub.d1, dtype=C128)
    saved = _rust_blockade.STATES_BYTES
    try:
        _rust_blockade.STATES_BYTES = saved if kept else 0
        chi = _rust_blockade.evolve(sub, om, de, 0.02, kicks={1: 0.2})
        (chi * g.conj()).real.sum().backward()  # type: ignore[no-untyped-call]
    finally:
        _rust_blockade.STATES_BYTES = saved
    assert om.grad is not None
    assert de.grad is not None
    return [chi.detach(), om.grad, de.grad]


@pytest.mark.parametrize(("atoms", "weighted"), [(7, True), (18, False), (18, True)])
def test_every_leaf_gives_the_same_blockade_bits(
    monkeypatch: pytest.MonkeyPatch, atoms: int, weighted: bool
) -> None:
    """blockade's cells, forward and gradient, below and above blk.rs's parallel threshold
    (2^12 rows), with per-atom weights and local detunings or without: every leaf's χ(T)
    and cotangents bitwise the portable path's."""
    pos = np.array([(4.8 * i, 0.0) for i in range(atoms)], dtype=np.float64)
    rng = np.random.default_rng(atoms)
    weights = rng.uniform(0.5, 1.0, atoms) if weighted else None
    dloc = rng.uniform(-10.0, 0.0, atoms) if weighted else None
    geometry = _blockade.Geometry(pos, pos, 4.8, 4.8, 5420158.53, dloc=dloc, weights=weights)
    sub = _blockade.Subspace(geometry)
    assert (sub.d1 >= 1 << 12) == (atoms == 18)
    out = []
    for cap in CAPS:
        monkeypatch.setenv("COSMIQ_RUST_ISA", cap)
        out.append([*_blockade_run(sub, True), *_blockade_run(sub, False)])
    for other in out[1:]:
        for a, b in zip(out[0], other, strict=True):
            assert torch.equal(a, b)


def test_the_cap_names_the_leaf(monkeypatch: pytest.MonkeyPatch) -> None:
    """COSMIQ_RUST_ISA by `isa_name`'s names; COSMIQ_RUST_SCALAR=1 is "scalar"; another value
    caps nothing. On Linux the uncapped leaf is the best the CPU's flags allow."""
    monkeypatch.delenv("COSMIQ_RUST_SCALAR", raising=False)
    monkeypatch.setenv("COSMIQ_RUST_ISA", "scalar")
    assert _rs.isa_name() == "scalar"
    monkeypatch.setenv("COSMIQ_RUST_ISA", "avx2+fma")
    capped = _rs.isa_name()
    assert capped in ("avx2+fma", "scalar")
    monkeypatch.setenv("COSMIQ_RUST_ISA", "something else")
    other = _rs.isa_name()
    monkeypatch.delenv("COSMIQ_RUST_ISA")
    best = _rs.isa_name()
    assert other == best
    assert best in ("avx512", "avx2+fma", "scalar")
    monkeypatch.setenv("COSMIQ_RUST_SCALAR", "1")
    assert _rs.isa_name() == "scalar"
    flags = _flags()
    if flags is None or sys.platform != "linux":
        return
    x86 = {"avx2", "fma"} <= flags
    assert capped == ("avx2+fma" if x86 else "scalar")
    assert best == ("avx512" if x86 and "avx512f" in flags else capped)
