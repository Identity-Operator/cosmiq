"""`triton`: the gate (plan §4.5), the pass plan, and the fused kernel against `torch-kron`.

The gate's logic runs everywhere, with CUDA and Triton injected. The kernel tests need
Triton ≥ 3: without CUDA they run under TRITON_INTERPRET=1 on the CPU (the CI job sets it);
the `gpu` ones need CUDA (the lead runs them on the GPU box).
"""

import importlib
import sys
import types

import pytest
import torch

from cosmiq.emulator import _triton
from cosmiq.emulator._dense import initial_state
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_u
from cosmiq.emulator._split import KronBackend, Phases, integrate, ref_rotate
from cosmiq.emulator._triton import (
    TritonBackend,
    available,
    batch_groups,
    gate,
    in_table,
    pass_plan,
    self_test,
)

F64, C64, C128 = torch.float64, torch.complex64, torch.complex128
MEASURED = dict(_triton.THRESHOLDS)  # before the fixture empties it
CUDA = torch.device("cuda")


@pytest.fixture(autouse=True)
def clean_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_triton, "_SELF_TESTS", {})
    monkeypatch.setattr(_triton, "THRESHOLDS", {})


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
