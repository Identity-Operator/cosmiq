"""`triton`: the gate (plan §4.5), the pass plan, the fused kernel against `torch-kron`, and the
backward's reductions (contracts §A3) against `torch-kron`'s.

The gates' logic and the runners run everywhere, with CUDA and Triton injected and a torch
stand-in for the kernel module. The kernel tests need Triton ≥ 3: without CUDA they run under
TRITON_INTERPRET=1 on the CPU (the CI job sets it); the `gpu` ones need CUDA (the lead runs them
on the GPU box).
"""

import importlib
import sys
import types
from typing import Any, Literal

import pytest
import torch

from cosmiq.emulator import _engine, _kron, _split, _triton
from cosmiq.emulator._adjoint import adjoint_backward
from cosmiq.emulator._contracts import EngineOptions, Problem
from cosmiq.emulator._dense import initial_state
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_u
from cosmiq.emulator._split import KronBackend, Phases, Scheme, Steps, integrate, ref_rotate
from cosmiq.emulator._triton import (
    TritonBackend,
    available,
    backward_self_test,
    batch_groups,
    gate,
    in_table,
    pass_plan,
    reduce_launch,
    reduction_gate,
    relative_error,
    self_test,
)

pytestmark = pytest.mark.filterwarnings("ignore:TRITON_DEFAULT_FP_FUSION is unset:UserWarning")
"""Triton 3.9 warns (UserWarning) at its first kernel compile when TRITON_DEFAULT_FP_FUSION is
unset. pytest's `filterwarnings = ["error"]` turns that warning into an exception inside
`_triton`'s self-test, whose `except Exception` then reads it as a failed self-test, so triton
falls back to torch-kron and the GPU tests that ask for triton fail (0.1.1 gate GPU box,
`bench/v0.1.1/gate/raw/gpu/logs/gpu-tests.log`: test_an_explicit_triton_run_matches_dense_on_the_gpu
and both rows of test_an_explicit_triton_gradient_has_triton_reductions_on_the_gpu, the same on
0.1.0). Outside pytest the warning is only printed and the self-test passes. Only that warning
is ignored, by its text; the self-test's numbers are checked as before. The self-test caches are
emptied for each test (`clean_state`), so any test of this file can be the one that compiles:
the filter is the module's."""
F64, C64, C128 = torch.float64, torch.complex64, torch.complex128
MEASURED = dict(_triton.THRESHOLDS)  # before the fixture empties them
MEASURED_REDUCTIONS = dict(_triton.REDUCTION_THRESHOLDS)
CUDA = torch.device("cuda")


@pytest.fixture(autouse=True)
def clean_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_triton, "_SELF_TESTS", {})
    monkeypatch.setattr(_triton, "_BACKWARD_SELF_TESTS", {})
    monkeypatch.setattr(_triton, "THRESHOLDS", {})
    monkeypatch.setattr(_triton, "REDUCTION_THRESHOLDS", {})


@pytest.mark.parametrize("atoms", [1, 5, 12, 13, 20, 24, 27])
def test_the_pass_plan_covers_every_bit_once(atoms: int) -> None:
    plan = pass_plan(atoms)
    bits = [b for s, k, _ in plan for b in range(s, s + k)]
    assert bits == list(range(atoms))
    assert plan[0] == (0, min(12, atoms), 0)
    assert all(k <= 8 and c == min(4, plan[0][1]) for _, k, c in plan[1:])
    assert len(plan) == (1 if atoms <= 12 else 1 + -(-(atoms - 12) // 8))


def test_batch_groups_reach_enough_programs() -> None:
    assert batch_groups(4, 1) == (1, 1)
    assert batch_groups(4, 300) == (150, 2)  # 256 groups asked; 2 rows each make 150
    assert batch_groups(2048, 64) == (1, 64)


def test_the_factors_go_in_bit_order() -> None:
    u = torch.randn(2, 3, 4, 2, 2, dtype=C128)
    ops = TritonBackend(4).ops(u, C64)
    assert len(ops) == 3
    for c, op in enumerate(ops):
        assert isinstance(op, torch.Tensor)
        assert op.is_contiguous()
        assert torch.equal(op, u[:, c].flip(1).to(C64))


def test_the_rtx_3090_thresholds_are_the_gpu_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_triton, "THRESHOLDS", MEASURED)
    name = "NVIDIA GeForce RTX 3090"
    assert in_table(name, 22, 1)
    assert in_table(name, 26, 1)
    assert not in_table(name, 21, 1)
    assert in_table(name, 20, 16)
    assert not in_table(name, 20, 15)
    assert not in_table(name, 19, 64)
    assert not in_table("NVIDIA A100-SXM4-80GB", 24, 1)  # not measured


def test_the_threshold_table_matches_by_gpu_class(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not in_table("NVIDIA GeForce RTX 3090", 24, 1)
    monkeypatch.setattr(_triton, "THRESHOLDS", {"RTX 3090": ((20, 26, 1),), "A100": ((22, 28, 8),)})
    assert in_table("NVIDIA GeForce RTX 3090", 24, 1)
    assert not in_table("NVIDIA GeForce RTX 3090", 18, 1)
    assert not in_table("NVIDIA A100-SXM4-80GB", 24, 4)
    assert not in_table("Tesla T4", 24, 64)


def fake_triton(monkeypatch: pytest.MonkeyPatch, version: str | None) -> None:
    real = importlib.import_module

    def import_module(name: str, package: str | None = None) -> types.ModuleType:
        if name == "triton":
            if version is None:
                raise ImportError(name)
            module = types.ModuleType("triton")
            module.__version__ = version  # type: ignore[attr-defined]
            return module
        return real(name, package)

    monkeypatch.setattr("cosmiq.emulator._triton.importlib.import_module", import_module)


def test_available_needs_triton_three(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_triton(monkeypatch, None)
    assert available() == "triton isn't installed"
    fake_triton(monkeypatch, "2.2.0")
    assert "older than 3.0" in str(available())
    fake_triton(monkeypatch, "3.1.0")
    assert available() is None


def ready(
    monkeypatch: pytest.MonkeyPatch, *, passed: bool = True, seconds: float = 2.0
) -> list[str]:
    """CUDA and Triton present, an RTX 3090 in the table, and a self-test that takes `seconds`."""
    fake_triton(monkeypatch, "3.1.0")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: "NVIDIA GeForce RTX 3090")
    monkeypatch.setattr(_triton, "THRESHOLDS", {"RTX 3090": ((20, 26, 1),)})
    runs: list[str] = []

    def error(device: torch.device, dtype: torch.dtype) -> float:
        runs.append(str(device))
        if not passed:
            raise RuntimeError("no compiler")
        return 0.0

    clock = iter([0.0, seconds] * 4)
    monkeypatch.setattr(_triton, "_self_test_error", error)
    monkeypatch.setattr(_triton, "time", types.SimpleNamespace(perf_counter=lambda: next(clock)))
    return runs


def test_the_gate_without_cuda_or_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    assert gate(torch.device("cpu"), C64, 24, 1, 10**6, explicit=True) == (
        False,
        "triton off: no CUDA",
    )
    fake_triton(monkeypatch, None)
    assert gate(CUDA, C64, 24, 1, 10**6, explicit=True) == (
        False,
        "triton off: triton isn't installed",
    )


def test_auto_needs_the_table_and_a_long_enough_run(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = ready(monkeypatch, seconds=300.0)  # a slow self-test changes nothing: see below
    use, why = gate(CUDA, C64, 18, 1, 10**9, explicit=False)
    assert (use, why) == (False, "triton off: outside the measured threshold table")
    # 24 atoms, c64, 3 passes: 1000 steps is ~1.6 s of stepping, under 10x the fixed 5 s.
    use, why = gate(CUDA, C64, 24, 1, 1000, explicit=False)
    assert not use
    assert why == (
        "triton off: the run's stepping (~1.6 s) is under 10x the compile and self-test time (5 s)"
    )
    assert runs == []
    use, why = gate(CUDA, C64, 24, 1, 10**5, explicit=False)  # ~160 s: run the self-test
    assert (use, why) == (True, "")
    assert runs == ["cuda"]
    # The same question, the same answer: the measured 300 s isn't weighed.
    assert gate(CUDA, C64, 24, 1, 10**5, explicit=False) == (True, "")
    assert runs == ["cuda"]  # once per device and dtype


def test_explicit_triton_still_needs_the_self_test(monkeypatch: pytest.MonkeyPatch) -> None:
    ready(monkeypatch, passed=False)
    use, why = gate(CUDA, C128, 10, 1, 1, explicit=True)
    assert not use
    assert why == "triton off: self-test failed (RuntimeError: no compiler)"
    assert self_test(CUDA, C128) == (False, 2.0, "self-test failed (RuntimeError: no compiler)")


def test_a_self_test_with_a_large_error_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_triton, "_self_test_error", lambda d, t: 1e-3)
    ok, _, why = self_test(CUDA, C64)
    assert not ok
    assert why == "self-test error 1.0e-03 above 1e-05"


def test_the_launches_cover_the_plan_with_the_phases_at_the_ends() -> None:
    plan = _triton.launches(17, 3, pre=True)
    assert [(p.s, p.k, p.c) for p in plan] == pass_plan(17)
    assert [(p.pre, p.post) for p in plan] == [(True, False), (False, True)]
    assert plan[0].grid == (1 << 5, 3)
    assert plan[1].grid == (1 << 8, 3)
    assert [p.warps for p in plan] == [8, 4]
    (single,) = _triton.launches(5, 1, pre=False)
    assert (single.pre, single.post, single.grid, single.per) == (False, True, (1, 1), 1)


def torch_fused(
    x: torch.Tensor,
    u_bits: torch.Tensor,
    pre: torch.Tensor | None,
    post: torch.Tensor,
    launches: list[_triton.Launch],
) -> None:
    """The kernel module's contract in plain torch: factors in bit order, in place."""
    assert launches == _triton.launches(u_bits.shape[1], x.shape[0], pre is not None)
    if pre is not None:
        x.mul_(pre)
    x.copy_(ref_rotate(x, u_bits.flip(1)) * post)


def test_the_runner_and_the_self_test_around_a_stand_in_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stand_in = types.ModuleType("stand_in_kernel")
    stand_in.fused_step = torch_fused  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stand_in_kernel", stand_in)
    monkeypatch.setattr(_triton, "KERNEL_MODULE", "stand_in_kernel")
    u, psi, phases, n_sub = random_run(6, 2, True, torch.device("cpu"))
    expected = integrate(KronBackend(6), u, psi, phases, n_sub)
    assert torch.allclose(integrate(TritonBackend(6), u, psi, phases, n_sub), expected, atol=1e-13)
    assert _triton._self_test_error(torch.device("cpu"), C128) < 1e-12
    assert _triton._self_test_error(torch.device("cpu"), C64) < 1e-5


# --- the backward's reductions (contracts §A3) ---------------------------------------------------


def test_the_reductions_are_off_by_default_until_a_gpu_session_measures_them() -> None:
    assert _triton.REDUCTION_THRESHOLDS == {}
    assert MEASURED_REDUCTIONS == {}


@pytest.mark.parametrize("wide", [False, True])
def test_a_reduction_launch_covers_its_rows_in_runs(wide: bool) -> None:
    for atoms in range(1, 31):
        for batch in (1, 3, 16, 64):
            for _, k in _kron.groups(atoms):
                width, rows = 1 << k, (1 << atoms) >> k
                launch = reduce_launch(batch, rows, width, wide)
                runs, run = launch.grid[0], launch.run
                assert launch.grid[1] == batch
                assert runs * run == rows
                assert run & (run - 1) == 0  # a power of two
                assert run >= min(rows, _triton.REDUCE_BLOCK)
                assert wide or run <= _kron.REDUCE_ROWS
                assert launch.padded == max(width, 8)
                assert launch.warps == (8 if width == 32 else 4)
                assert launch.block >= 16  # tl.dot's least
                assert 2 * launch.padded >= 16
                # Enough programs to fill a GPU, when there are enough rows for them.
                tiles = batch * max(1, rows // _triton.REDUCE_BLOCK)
                assert batch * runs >= min(_triton.REDUCE_PROGRAMS, tiles)


def test_the_partials_stay_within_the_memory_models_allowance() -> None:
    """The runs' partials (one buffer per group shape, none for a single run) are at most
    10 MiB past torch-kron's own float32 runs, which the memory model counts for complex64
    (`KronBackend.buffer_bytes`)."""
    for atoms in range(1, 31):
        for batch in (1, 16, 64, 1024):
            for dtype, item in ((C64, 8), (C128, 16)):
                shapes = set()
                for _, k in _kron.groups(atoms):
                    width, rows = 1 << k, (1 << atoms) >> k
                    launch = reduce_launch(batch, rows, width, dtype == C128)
                    if not launch.direct:
                        shapes.add((batch, launch.grid[0], width))
                partials = sum(b * runs * width * width * item for b, runs, width in shapes)
                kron = KronBackend(atoms)
                counted = kron.buffer_bytes(batch, dtype, 1, 1, backward=True)
                counted -= kron.buffer_bytes(batch, C128, 1, 1, backward=True)  # its runs only
                assert partials <= counted + 10 * 2**20, (atoms, batch, dtype)


def torch_reduction(
    psi_bar: torch.Tensor, lam: torch.Tensor, part: torch.Tensor, launch: _triton.ReduceLaunch
) -> None:
    """The kernel module's reduction contract in plain torch: run r's λᵀ·ψ̄ into part[:, r]."""
    batch, rows, width = psi_bar.shape
    assert launch == reduce_launch(batch, rows, width, psi_bar.dtype == C128)
    assert psi_bar.is_contiguous()
    assert lam.is_contiguous()
    runs = launch.grid[0]
    shaped = (batch, runs, launch.run, width)
    sums = torch.einsum("bryj,bryk->brjk", lam.reshape(shaped), psi_bar.reshape(shaped))
    if launch.direct:
        assert part.shape == (batch, width, width)
        assert part.dtype == C128
        part += sums[:, 0]
    else:
        assert part.shape == (batch, runs, width, width)
        part.copy_(sums)


def torch_traces(
    groups: list[torch.Tensor], plan: list[tuple[int, int]], out: torch.Tensor
) -> None:
    """The kernel module's traces contract in plain torch."""
    assert all(g.is_contiguous() and g.dtype == C128 for g in groups)
    out.copy_(_kron.atom_traces(groups, plan))


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """The kernel module, in plain torch."""
    module = types.ModuleType("stand_in_kernel")
    module.fused_step = torch_fused  # type: ignore[attr-defined]
    module.reduction = torch_reduction  # type: ignore[attr-defined]
    module.traces = torch_traces  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stand_in_kernel", module)
    monkeypatch.setattr(_triton, "KERNEL_MODULE", "stand_in_kernel")


def random_sweep(
    atoms: int, batch: int, scheme: Scheme, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, Phases, int, torch.Tensor, torch.Tensor]:
    """u [W, B, n_t, N, 2, 2], the phases, n_sub, ψ(T) and a cotangent λ for one sweep."""
    g = torch.Generator().manual_seed(100 + atoms)
    cells, n_sub, tau = 2, 2, 0.002
    omega = 12.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)
    phase = torch.rand(batch, cells, generator=g, dtype=F64)
    detuning = 20.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 10.0
    grid = torch.stack([6.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    u = _split.scheme_u(omega, phase, detuning, tau, scheme).to(device)
    phases = Phases.build(
        interaction_diagonal(grid[None].to(device), 5420158.53), tau, dtype, scheme
    )
    psi = torch.randn(batch, 1 << atoms, generator=g, dtype=C128)
    psi = (psi / psi.norm(dim=-1, keepdim=True)).to(device, dtype)
    state = integrate(KronBackend(atoms), u, psi, phases, n_sub, scheme)
    lam = torch.randn(batch, 1 << atoms, generator=g, dtype=C128).to(device, dtype)
    return u, phases, n_sub, state, lam


def sweep_error(
    backend: TritonBackend, atoms: int, batch: int, scheme: Scheme, dtype: torch.dtype
) -> float:
    """The relative error of a whole backward sweep's ∂u on `backend` against torch-kron's;
    the pairs it ends with must be equal (the GEMMs and phases are torch-kron's in both)."""
    device = torch.device("cpu")
    u, phases, n_sub, state, lam = random_sweep(atoms, batch, scheme, dtype, device)
    expected, want = adjoint_backward(
        Steps(KronBackend(atoms), u, phases, n_sub, dtype, scheme), state, lam, True
    )
    got, pair = adjoint_backward(Steps(backend, u, phases, n_sub, dtype, scheme), state, lam, True)
    assert expected is not None
    assert got is not None
    assert torch.equal(pair, want)
    return relative_error(got, expected)


@pytest.mark.parametrize("scheme", [_split.STRANG, _split.FOURTH], ids=["strang", "order4"])
@pytest.mark.parametrize("dtype", [C64, C128])
def test_the_sweep_with_triton_reductions_matches_kron_around_a_stand_in(
    stand_in: None, scheme: Scheme, dtype: torch.dtype
) -> None:
    for atoms, batch in ((3, 1), (7, 3), (11, 2)):  # one, two and three groups (both layouts)
        backend = TritonBackend(atoms, explicit=True)
        error = sweep_error(backend, atoms, batch, scheme, dtype)
        assert backend.reducing
        assert error <= (1e-5 if dtype == C64 else 1e-12), (atoms, batch, error)


def test_auto_keeps_kron_reductions_outside_the_table(stand_in: None) -> None:
    backend = TritonBackend(5)
    pair = torch.zeros(2, 1, 32, dtype=C128)
    runner = backend.back_runner(pair)
    assert not backend.reducing
    assert not isinstance(runner, _triton._TritonBackRunner)
    acc = backend.new_acc(1, 1, 5, pair.device)
    assert torch.equal(backend.traces(acc), KronBackend(5).traces(acc))
    assert sweep_error(backend, 5, 2, _split.STRANG, C128) == 0.0  # torch-kron's own


def test_the_backward_self_test_around_a_stand_in(stand_in: None) -> None:
    cpu = torch.device("cpu")
    assert _triton._backward_self_test_error(cpu, C128) < 1e-12
    assert _triton._backward_self_test_error(cpu, C64) < 1e-5
    ok, seconds, why = backward_self_test(cpu, C128)
    assert ok
    assert seconds >= 0.0
    assert why == ""


def test_the_reduction_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[str] = []
    passed = [True]

    def error(device: torch.device, dtype: torch.dtype) -> float:
        runs.append(str(dtype))
        if not passed[0]:
            raise RuntimeError("no dot")
        return 0.0

    monkeypatch.setattr(_triton, "_backward_self_test_error", error)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: "NVIDIA GeForce RTX 3090")
    off = (False, "triton's reductions off: outside their measured threshold table")
    assert reduction_gate(CUDA, C64, 24, 1, explicit=False) == off
    assert reduction_gate(torch.device("cpu"), C64, 24, 1, explicit=False) == off
    assert runs == []
    monkeypatch.setattr(_triton, "REDUCTION_THRESHOLDS", {"RTX 3090": ((22, 30, 1),)})
    assert reduction_gate(CUDA, C64, 21, 16, explicit=False) == off
    assert reduction_gate(CUDA, C64, 22, 1, explicit=False) == (True, "")
    assert reduction_gate(CUDA, C64, 26, 16, explicit=False) == (True, "")
    assert runs == ["torch.complex64"]  # once per device and dtype
    passed[0] = False
    assert reduction_gate(CUDA, C128, 12, 1, explicit=True) == (
        False,
        "triton's reductions off: backward self-test failed (RuntimeError: no dot)",
    )
    assert reduction_gate(CUDA, C64, 12, 1, explicit=True) == (True, "")  # cached
    monkeypatch.setattr(_triton, "_backward_self_test_error", lambda d, t: 2e-12)
    ok, _, why = backward_self_test(torch.device("cuda:1"), C128)
    assert not ok
    assert why == "backward self-test error 2.0e-12 above 1e-12"


def test_relative_error_is_absolute_against_zero() -> None:
    zero = torch.zeros(3, dtype=C128)
    assert relative_error(zero, zero) == 0.0
    assert relative_error(zero + 0.5, zero) == 0.5
    assert relative_error(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 4.0])) == 0.5


def test_the_engine_tells_the_backend_whether_triton_was_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_triton, "gate", lambda *args, explicit: (True, ""))
    grid = torch.stack([7.0 * torch.arange(3, dtype=F64), torch.zeros(3, dtype=F64)], 1)
    p = Problem(
        dt=0.004,
        omega=torch.full((1, 2, 3), 5.0, dtype=F64),
        phase=torch.zeros(1, 2, dtype=F64),
        detuning=torch.zeros(1, 2, 3, dtype=F64),
        positions=grid[None],
        c6=5420158.53,
    )
    for options, explicit in ((EngineOptions(backend="triton"), True), (EngineOptions(), False)):
        notes: list[str] = []
        backend = _engine._backend(options, p, C128, 4, KronBackend(3), notes)
        assert isinstance(backend, TritonBackend)
        assert backend.explicit is explicit
        assert notes == [f"backend {options.backend}: triton"]


# --- the kernel itself (Triton >= 3) ----------------------------------------------------------


@pytest.fixture
def kernel_device(monkeypatch: pytest.MonkeyPatch) -> torch.device:
    triton = pytest.importorskip("triton")
    if int(str(triton.__version__).split(".")[0]) < 3:
        pytest.skip("the kernel needs Triton >= 3")
    if torch.cuda.is_available():
        return CUDA
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    sys.modules.pop("cosmiq.emulator._triton_kernel", None)  # re-jit under the interpreter
    return torch.device("cpu")


def random_run(
    atoms: int, batch: int, per_row: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, Phases, int]:
    g = torch.Generator().manual_seed(atoms)
    cells, n_sub = 2, 2
    omega = 12.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)
    phase = torch.rand(batch, cells, generator=g, dtype=F64)
    detuning = 20.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 10.0
    grid = torch.stack([6.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    rows = batch if per_row else 1
    positions = grid.expand(rows, atoms, 2) + 0.1 * torch.randn(
        rows, atoms, 2, generator=g, dtype=F64
    )
    u = single_atom_u(omega, phase, detuning, 0.004 / n_sub).to(device)
    v = interaction_diagonal(positions.to(device), 5420158.53)
    psi = torch.randn(batch, 1 << atoms, generator=g, dtype=C128).to(device)
    return u, psi / psi.norm(dim=-1, keepdim=True), Phases.build(v, 0.004 / n_sub, C128), n_sub


@pytest.mark.parametrize("atoms", [3, 12, 14, 17])
@pytest.mark.parametrize("per_row", [False, True])
@pytest.mark.parametrize("dtype", [C64, C128])
def test_the_fused_step_matches_kron(
    kernel_device: torch.device, atoms: int, per_row: bool, dtype: torch.dtype
) -> None:
    u, psi, phases, n_sub = random_run(atoms, 3, per_row, kernel_device)
    phases = phases.to(dtype)
    expected = integrate(KronBackend(atoms), u, psi.to(dtype), phases, n_sub)
    got = integrate(TritonBackend(atoms), u, psi.to(dtype), phases, n_sub)
    tol = 1e-5 if dtype == C64 else 1e-12
    assert float((got - expected).abs().max()) <= tol


def test_the_self_test_passes(kernel_device: torch.device) -> None:
    for dtype in (C64, C128):
        ok, seconds, why = self_test(kernel_device, dtype)
        assert ok, why
        assert seconds > 0.0


# Every group width (K = 2 to 32) and count (1 to 3) at N <= 12.
REDUCTION_ATOMS = [1, 2, 3, 4, 6, 7, 9, 10, 11, 12]


def tolerance(dtype: torch.dtype) -> float:
    return 1e-5 if dtype == C64 else 1e-12


@pytest.mark.parametrize("atoms", REDUCTION_ATOMS)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("dtype", [C64, C128])
def test_the_reduction_kernel_matches_kron(
    kernel_device: torch.device, atoms: int, batch: int, dtype: torch.dtype
) -> None:
    g = torch.Generator().manual_seed(atoms)
    for _, k in _kron.groups(atoms):
        width = 1 << k
        pair = torch.randn(2, batch, (1 << atoms) >> k, width, generator=g, dtype=C128)
        pair = pair.to(kernel_device, dtype)
        got = torch.randn(batch, width, width, generator=g, dtype=C128).to(kernel_device)
        expected = got.clone()
        _triton._TritonReduction(pair[0], pair[1], {}).into(got)
        _kron._Reduction(pair[0], pair[1]).into(expected)
        assert relative_error(got, expected) <= tolerance(dtype)


@pytest.mark.parametrize("atoms", REDUCTION_ATOMS)
def test_the_trace_kernel_matches_kron(kernel_device: torch.device, atoms: int) -> None:
    g = torch.Generator().manual_seed(atoms)
    plan = _kron.groups(atoms)
    acc = [torch.randn(2, 3, 1 << k, 1 << k, generator=g, dtype=C128) for _, k in plan]
    acc = [a.to(kernel_device) for a in acc]
    got = _triton.group_traces(acc, plan)
    expected = KronBackend(atoms).traces(acc)
    assert got.shape == (2, 3, atoms, 2, 2)
    assert relative_error(got, expected) <= 1e-12


# 1, 2, 2 and 3 groups, K = 8 to 32, B = 1 and 3 (6a's interpreter check recorded the whole
# grid: N = 3-12, B = 1 and 3).
@pytest.mark.parametrize(("atoms", "batch"), [(3, 3), (7, 1), (10, 3), (12, 1)])
@pytest.mark.parametrize("scheme", [_split.STRANG, _split.FOURTH], ids=["strang", "order4"])
@pytest.mark.parametrize("dtype", [C64, C128])
def test_the_backward_sweep_matches_kron(
    kernel_device: torch.device, atoms: int, batch: int, scheme: Scheme, dtype: torch.dtype
) -> None:
    if kernel_device.type == "cuda":
        pytest.skip("sweep_error runs on the CPU; the GPU script covers CUDA")
    backend = TritonBackend(atoms, explicit=True)
    error = sweep_error(backend, atoms, batch, scheme, dtype)
    assert backend.reducing
    assert error <= tolerance(dtype)


def test_the_backward_self_test_passes(kernel_device: torch.device) -> None:
    for dtype in (C64, C128):
        ok, seconds, why = backward_self_test(kernel_device, dtype)
        assert ok, why
        assert seconds > 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_an_explicit_triton_run_matches_dense_on_the_gpu() -> None:
    from cosmiq.emulator._contracts import EngineOptions, Problem
    from cosmiq.emulator._engine import evolve

    g = torch.Generator().manual_seed(5)
    grid = torch.stack([7.0 * torch.arange(8, dtype=F64), torch.zeros(8, dtype=F64)], 1)
    p = Problem(
        dt=0.004,
        omega=(8.0 * torch.rand(4, 20, 8, generator=g, dtype=F64)).cuda(),
        phase=torch.rand(4, 20, generator=g, dtype=F64).cuda(),
        detuning=(10.0 * torch.rand(4, 20, 8, generator=g, dtype=F64) - 5.0).cuda(),
        positions=grid[None].cuda(),
        c6=5420158.53,
    )
    options = EngineOptions(method="split", backend="triton", precision="double", tol=1e-9)
    fused = evolve(p, options)
    assert fused.info.backend == "triton", fused.info.notes
    exact = evolve(p, EngineOptions(method="dense"))
    assert torch.allclose(fused.state, exact.state, atol=1e-8)
    assert initial_state(p, C128).device.type == "cuda"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [C64, C128])
def test_an_explicit_triton_gradient_has_triton_reductions_on_the_gpu(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """backend="triton" through the engine, with its reductions and with torch-kron's forced:
    the same fused forward, so the gradients differ only by the reductions."""
    from cosmiq.emulator._engine import evolve

    g = torch.Generator().manual_seed(6)
    grid = torch.stack([7.0 * torch.arange(14, dtype=F64), torch.zeros(14, dtype=F64)], 1)
    omega = (8.0 * torch.rand(2, 6, 14, generator=g, dtype=F64)).cuda()
    weights = torch.rand(2, 1 << 14, generator=g, dtype=F64).cuda()
    precision: Literal["single", "double"] = "single" if dtype == C64 else "double"
    options = EngineOptions(method="split", backend="triton", precision=precision, n_sub=3, order=2)
    real_gate = _triton.reduction_gate
    chosen: list[bool] = []
    grads = []
    for forced_off in (True, False):

        def gate(*args: Any, forced_off: bool = forced_off, **kwargs: Any) -> tuple[bool, str]:
            use, why = (False, "forced off") if forced_off else real_gate(*args, **kwargs)
            chosen.append(use)
            return use, why

        monkeypatch.setattr(_triton, "reduction_gate", gate)
        leaf = omega.clone().requires_grad_(True)
        p = Problem(
            dt=0.004,
            omega=leaf,
            phase=torch.zeros(2, 6, dtype=F64).cuda(),
            detuning=torch.zeros(2, 6, 14, dtype=F64).cuda(),
            positions=grid[None].cuda(),
            c6=5420158.53,
        )
        out = evolve(p, options)
        assert out.info.backend == "triton", out.info.notes
        (grad,) = torch.autograd.grad((out.state.abs().square() * weights).sum(), [leaf])
        grads.append(grad)
    assert chosen == [False, True]
    assert relative_error(grads[1], grads[0]) <= tolerance(dtype)
