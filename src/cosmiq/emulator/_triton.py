"""`triton` (WP5, agent A; plan §4.5): the fused split step, from bench/linux/speed/sv_triton.py.

One step, pre·(⊗ᵢ uᵢ)·post, costs a pass per entry of the pass plan: each program loads one
tile of 2^(K+C) amplitudes, applies the K target bits' 2 x 2s in registers, and stores it back
in place. The first pass applies `pre`, the last `post`. Triton has no complex dtype, so the
state, the factors and the phases are passed as float views (float32 for complex64, float64
for complex128). The kernel numbers bits from the least significant one, so the factors go
in atom order reversed (bit q is atom N-1-q). The prototype's bug is fixed: the tile size T is
a constexpr argument, so `tl.arange(0, T)` compiles.

Only the forward step is fused. The backward sweep is `torch-kron`'s (`TritonBackend`
inherits it), so its reductions are the 32 x 32 GEMMs (plan §2: Triton reductions are Stage 6).

`gate` decides whether `split` may use it (plan §4.5): CUDA, Triton ≥ 3 importable, the run's
size inside `THRESHOLDS` (measured per GPU class), an estimated stepping time at least 10x a
fixed compile and self-test time, and the one-time self-test against `torch-kron` passed. The
choice depends on the problem, the options and the device only.

Everything that needs Triton is in `_triton_kernel.py`, imported lazily: the jitted pass and
the launches. This module plans them and runs without Triton.
"""

import importlib
import math
import time
from dataclasses import dataclass
from typing import Any, cast

import torch

from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_u
from cosmiq.emulator._split import KronBackend, Phases, Runner

THRESHOLDS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "RTX 3090": ((22, 30, 1), (20, 30, 16)),
}
"""GPU class (a substring of the CUDA device name) → (first N, last N, smallest B) ranges where
the GPU session measured Triton at least 1.3x faster than `torch-kron`. RTX 3090 (26 Oct
2026): 1.9-2.0x from N = 22 at B = 1, and from N = 20 at B = 16."""
ASSUMED_BANDWIDTH = 5e11
"""Bytes/s behind the stepping-time estimate (an RTX 3090 copies at 846e9)."""
COMPILE_SECONDS = 5.0
"""The compile and self-test time the time rule weighs. A constant, not the measured time,
so which backend runs (and so the result's rounding) doesn't depend on what ran before."""
K_LOW, K_HIGH, C_BITS = 12, 8, 4
KERNEL_MODULE = "cosmiq.emulator._triton_kernel"
"""Where the Triton-only code lives (tests point this at a stand-in)."""

_SELF_TESTS: dict[tuple[str, torch.dtype], tuple[bool, float, str]] = {}


def available() -> str | None:
    """None when Triton ≥ 3 imports, else why not."""
    try:
        triton = importlib.import_module("triton")
    except ImportError:
        return "triton isn't installed"
    major = int(str(triton.__version__).split(".")[0])
    if major < 3:
        return f"triton {triton.__version__} is older than 3.0 (tl.split and tl.join)"
    return None


def pass_plan(atoms: int) -> list[tuple[int, int, int]]:
    """(first bit S, target bits K, contiguous low bits C) per pass. Pass 0 takes the K_LOW
    lowest bits on contiguous tiles; the rest go in balanced passes of at most K_HIGH bits,
    with tiles of 2^C contiguous amplitudes."""
    k0 = min(K_LOW, atoms)
    plan = [(0, k0, 0)]
    rest = atoms - k0
    if rest > 0:
        count = math.ceil(rest / K_HIGH)
        base, extra = divmod(rest, count)
        start = k0
        for i in range(count):
            k = base + (1 if i < extra else 0)
            plan.append((start, k, min(C_BITS, k0)))
            start += k
    return plan


def batch_groups(tiles: int, batch: int, target: int = 1024) -> tuple[int, int]:
    """(groups, rows per group), so that tiles x groups ≥ target programs."""
    groups = max(1, min(batch, -(-target // tiles)))
    per = -(-batch // groups)
    return -(-batch // per), per


@dataclass(frozen=True)
class Launch:
    """One pass of the fused step: its grid, rows per program, bits and phase flags."""

    grid: tuple[int, int]
    per: int
    s: int
    k: int
    c: int
    pre: bool
    post: bool
    warps: int


def launches(atoms: int, rows: int, pre: bool) -> list[Launch]:
    """The passes of one fused step on [rows, 2^atoms]."""
    plan = pass_plan(atoms)
    out = []
    for i, (s, k, c) in enumerate(plan):
        tiles = 1 << (atoms - k - c)
        groups, per = batch_groups(tiles, rows)
        last = i == len(plan) - 1
        out.append(
            Launch((tiles, groups), per, s, k, c, i == 0 and pre, last, 8 if k + c >= 12 else 4)
        )
    return out


def kernels() -> Any:
    """The kernel module, imported on first use (TRITON_INTERPRET=1, when it's set by then,
    runs it on the CPU)."""
    return importlib.import_module(KERNEL_MODULE)


def fused_step(
    x: torch.Tensor,
    u_bits: torch.Tensor,
    pre: torch.Tensor | None,
    post: torch.Tensor,
) -> None:
    """x [B, D] ← post·(⊗ factors)·[pre·]x in place. u_bits is [B, N, 2, 2] in bit order;
    pre and post are [P, D]. Everything is contiguous and of one complex dtype."""
    plan = launches(int(u_bits.shape[1]), int(x.shape[0]), pre is not None)
    kernels().fused_step(x, u_bits, pre, post, plan)


class _TritonRunner(Runner):
    def __init__(self, state: torch.Tensor) -> None:
        self._state = state

    @property
    def state(self) -> torch.Tensor:
        return self._state

    def step(self, op: object, pre: torch.Tensor | None, post: torch.Tensor) -> None:
        fused_step(self._state, cast(torch.Tensor, op), pre, post)


class TritonBackend(KronBackend):
    """`triton`: the fused forward step; the backward sweep is `torch-kron`'s."""

    name = "triton"

    def ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        cells = u.flip(2).to(dtype).transpose(0, 1).contiguous()
        return list(cells.unbind(0))

    def runner(self, state: torch.Tensor) -> Runner:
        return _TritonRunner(state)


def self_test(device: torch.device, dtype: torch.dtype) -> tuple[bool, float, str]:
    """Once per device and dtype: one forward step against `torch-kron` on a small random
    problem, and its inverse back to the start. (passed, seconds, why not)."""
    key = (str(device), dtype)
    if key not in _SELF_TESTS:
        start = time.perf_counter()
        try:
            error = _self_test_error(device, dtype)
            tol = 1e-5 if dtype == torch.complex64 else 1e-12
            ok, why = error <= tol, f"self-test error {error:.1e} above {tol:.0e}"
        except Exception as exc:
            ok, why = False, f"self-test failed ({type(exc).__name__}: {exc})"
        _SELF_TESTS[key] = (ok, time.perf_counter() - start, "" if ok else why)
    return _SELF_TESTS[key]


def _self_test_error(device: torch.device, dtype: torch.dtype, atoms: int = 14) -> float:
    g = torch.Generator().manual_seed(1234)
    batch, f64 = 3, torch.float64
    omega = (12.0 * torch.rand(batch, 1, atoms, generator=g, dtype=f64)).to(device)
    phase = torch.rand(batch, 1, generator=g, dtype=f64).to(device)
    detuning = (20.0 * torch.rand(batch, 1, atoms, generator=g, dtype=f64) - 10.0).to(device)
    grid = torch.stack([6.0 * torch.arange(atoms, dtype=f64), torch.zeros(atoms, dtype=f64)], 1)
    v = interaction_diagonal(grid[None].to(device), 5420158.53)
    phases = Phases.build(v, 0.002, dtype)
    psi = torch.randn(batch, 1 << atoms, generator=g, dtype=torch.complex128).to(device, dtype)
    u = single_atom_u(omega, phase, detuning, 0.002)
    kron, fused = KronBackend(atoms), TritonBackend(atoms)
    reference = kron.runner(psi.clone())
    reference.step(kron.ops(u, dtype)[0], phases.half, phases.full)
    x = psi.clone()
    fused_step(x, _tensor(fused.ops(u, dtype)[0]), phases.half, phases.full)
    forward = float((x - reference.state).abs().max())
    conj = phases.conj()
    fused_step(x, _tensor(fused.ops(u.mH.resolve_conj(), dtype)[0]), conj.full, conj.half)
    return max(forward, float((x - psi).abs().max()))


def _tensor(op: object) -> torch.Tensor:
    return cast(torch.Tensor, op)


def gate(
    device: torch.device,
    dtype: torch.dtype,
    atoms: int,
    batch: int,
    n_steps: int,
    *,
    explicit: bool,
) -> tuple[bool, str]:
    """Whether `split` may use Triton, and why not (plan §4.5). An explicit request skips the
    threshold table and the time rule, but not the self-test."""
    if device.type != "cuda":
        return False, "triton off: no CUDA"
    missing = available()
    if missing is not None:
        return False, f"triton off: {missing}"
    if not explicit:
        if not in_table(torch.cuda.get_device_name(device), atoms, batch):
            return False, "triton off: outside the measured threshold table"
        item = torch.empty((), dtype=dtype).element_size()
        passes = len(pass_plan(atoms))
        stepping = n_steps * passes * 2 * batch * (1 << atoms) * item / ASSUMED_BANDWIDTH
        if stepping < 10 * COMPILE_SECONDS:
            return False, (
                f"triton off: the run's stepping (~{stepping:.2g} s) is under 10x the compile"
                f" and self-test time ({COMPILE_SECONDS:.2g} s)"
            )
    ok, _, why = self_test(device, dtype)
    if not ok:
        return False, f"triton off: {why}"
    return True, ""


def in_table(name: str, atoms: int, batch: int) -> bool:
    for gpu, ranges in THRESHOLDS.items():
        if gpu.lower() in name.lower():
            return any(lo <= atoms <= hi and batch >= rows for lo, hi, rows in ranges)
    return False
