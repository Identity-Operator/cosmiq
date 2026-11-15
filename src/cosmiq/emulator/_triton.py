"""`triton` (WP5, agent A; plan §4.5): the fused split step, from our speed prototype `sv_triton`.

One step, pre·(⊗ᵢ uᵢ)·post, costs a pass per entry of the pass plan: each program loads one
tile of 2^(K+C) amplitudes, applies the K target bits' 2 x 2s in registers, and stores it back
in place. The first pass applies `pre`, the last `post`. Triton has no complex dtype, so the
state, the factors and the phases are passed as float views (float32 for complex64, float64
for complex128). The kernel numbers bits from the least significant one, so the factors go
in atom order reversed (bit q is atom N-1-q). The prototype's bug is fixed: the tile size T is
a constexpr argument, so `tl.arange(0, T)` compiles.

The backward sweep keeps `torch-kron`'s cyclic layout, inverse GEMMs and phases. Its reductions
(Stage 6a, contracts §A3) can be Triton's: G_g += λᵀ·ψ̄ over each group's spectator bits, into
`torch-kron`'s own [W, B, K, K] complex128 accumulators, then each atom's partial trace, the same
[W, B, N, 2, 2]. A program sums one run of spectator rows; torch sums the runs' partials in
float64. complex128 is float64 throughout; complex64 multiplies and sums a run in float32 (at most
`_kron.REDUCE_ROWS` rows, as `torch-kron` does). `reduction_gate` picks them: `backend="triton"`
uses them, `"auto"` only inside `REDUCTION_THRESHOLDS` (empty until a GPU session measures them
faster than `torch-kron`'s), and either only after a backward self-test at N = 14. Otherwise the
sweep is `torch-kron`'s.

`gate` decides whether `split` may use it (plan §4.5): CUDA, Triton ≥ 3 importable, the run's
size inside `THRESHOLDS` (measured per GPU class), an estimated stepping time at least 10x a
fixed compile and self-test time, and the one-time self-test against `torch-kron` passed. The
choice depends on the problem, the options and the device only.

Everything that needs Triton is in `_triton_kernel.py`, imported lazily: the jitted kernels and
their launches. This module plans them and runs without Triton.
"""

import importlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import torch

from cosmiq.emulator import _kron
from cosmiq.emulator._hamiltonian import interaction_diagonal, single_atom_u
from cosmiq.emulator._split import BackRunner, KronBackend, Phases, Runner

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
REDUCTION_THRESHOLDS: dict[str, tuple[tuple[int, int, int], ...]] = {}
"""As `THRESHOLDS`, for the backward's reductions: the ranges where a GPU session measured
Triton's faster than `torch-kron`'s. `backend="auto"` uses them only there; `backend="triton"`
uses them anywhere. Empty: not measured on a GPU yet (contracts §A3: the RTX 3090 session sets
it if they're faster at N ≥ 22 for B = 1 and B = 16, else leaves it empty and records why)."""
REDUCE_PROGRAMS = 256
"""Programs (rows x runs) a reduction's launch aims at: enough to fill the GPU. A launch of more
than one run has at most 2·REDUCE_PROGRAMS of them (or `torch-kron`'s own count of float32 runs,
in complex64), so the runs' partials stay within 2·REDUCE_PROGRAMS·K²·16 bytes a group width
(10 MiB in all) beyond what the memory model counts for `torch-kron`."""
REDUCE_BLOCK = 32
"""Spectator rows a tile of complex64's reduction (tl.dot's inner dimension, at least 16), and the
fewest rows a run has; complex128's goes a row at a time."""

_SELF_TESTS: dict[tuple[str, torch.dtype], tuple[bool, float, str]] = {}
_BACKWARD_SELF_TESTS: dict[tuple[str, torch.dtype], tuple[bool, float, str]] = {}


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


@dataclass(frozen=True)
class ReduceLaunch:
    """One group's reduction: programs (runs, B), each summing `run` of the `rows` spectator
    rows of [B, rows, width] views, in tiles of `block` rows; `padded` is the width tl.dot sees
    (2·padded ≥ 16 floats). `direct`: a single run, added straight into the accumulator."""

    grid: tuple[int, int]
    rows: int
    run: int
    width: int
    padded: int
    block: int
    wide: bool
    warps: int

    @property
    def direct(self) -> bool:
        return self.grid[0] == 1


def reduce_launch(batch: int, rows: int, width: int, wide: bool) -> ReduceLaunch:
    """Runs of a power of two rows, as many as REDUCE_PROGRAMS asks for (at least a tile); in
    complex64 at most REDUCE_ROWS rows, so its float32 sums are no longer than `torch-kron`'s.
    Eight warps for 32-wide groups: with four, ptxas for sm_86 gives a thread 125-207 registers
    in complex64 and 96-128 in complex128 (Triton 3.9 and 3.4), against 63-80 with eight."""
    target = max(1, rows * batch // REDUCE_PROGRAMS)
    run = max(REDUCE_BLOCK, 1 << (target.bit_length() - 1))
    if not wide:
        run = min(run, _kron.REDUCE_ROWS)
    run = min(run, rows)
    warps = 8 if width >= 32 else 4
    return ReduceLaunch(
        (rows // run, batch), rows, run, width, max(width, 8), REDUCE_BLOCK, wide, warps
    )


class _TritonReduction:
    """G_g += λᵀ·ψ̄ for one group's [B, Y, K] views (`_kron.Reduction`), by the kernel: a
    single run straight into the accumulator; otherwise each run's partial into its own slot of
    `part` [B, runs, K, K], which every group of that shape shares (they run one after another),
    then torch's float64 sum of the runs."""

    def __init__(
        self,
        psi_bar: torch.Tensor,
        lam: torch.Tensor,
        buffers: dict[tuple[int, ...], torch.Tensor],
    ) -> None:
        batch, rows, width = psi_bar.shape
        self.psi_bar, self.lam = psi_bar, lam
        self.launch = reduce_launch(batch, rows, width, psi_bar.dtype == torch.complex128)
        shape = (batch, self.launch.grid[0], width, width)
        if not self.launch.direct and shape not in buffers:
            buffers[shape] = torch.empty(shape, dtype=psi_bar.dtype, device=psi_bar.device)
        self.part = buffers.get(shape)

    def into(self, acc: torch.Tensor) -> None:
        if self.part is None:
            kernels().reduction(self.psi_bar, self.lam, acc, self.launch)
        else:
            kernels().reduction(self.psi_bar, self.lam, self.part, self.launch)
            acc += self.part.sum(1, dtype=torch.complex128)


class _TritonBackRunner(BackRunner):
    """The backward pair on `torch-kron`'s cyclic layout and GEMMs, with Triton's reductions."""

    def __init__(self, pair: torch.Tensor, plan: list[tuple[int, int]]) -> None:
        buffers: dict[tuple[int, ...], torch.Tensor] = {}

        def reduction(psi_bar: torch.Tensor, lam: torch.Tensor) -> _TritonReduction:
            return _TritonReduction(psi_bar, lam, buffers)

        self.cyclic = _kron.Cyclic(pair, plan, reduction)

    @property
    def state(self) -> torch.Tensor:
        return self.cyclic.state

    def back(self, op: object, acc: object | None) -> None:
        self.cyclic.apply(_tensors(op), None if acc is None else _tensors(acc))


def group_traces(groups: list[torch.Tensor], plan: list[tuple[int, int]]) -> torch.Tensor:
    """Gᵢ [W, B, N, 2, 2] from every group's G_g [W, B, K, K] (complex128, contiguous), by the
    kernel: `_kron.atom_traces`, as `KronBackend.traces` shapes it."""
    weights, batch = groups[0].shape[:2]
    atoms = sum(k for _, k in plan)
    out = torch.empty(weights, batch, atoms, 2, 2, dtype=torch.complex128, device=groups[0].device)
    flat = [g.view(weights * batch, *g.shape[2:]) for g in groups]
    kernels().traces(flat, plan, out.view(weights * batch, atoms, 2, 2))
    return out


class TritonBackend(KronBackend):
    """`triton`: the fused forward step. The backward sweep is `torch-kron`'s, with Triton's
    reductions and traces where `reduction_gate` allows them. `explicit`: the run asked for
    `backend="triton"` (`_engine._backend`), not "auto"."""

    name = "triton"

    def __init__(self, atoms: int, *, explicit: bool = False) -> None:
        super().__init__(atoms)
        self.atoms, self.explicit = atoms, explicit
        self.reducing = False
        """Whether the last `back_runner`'s sweep has Triton's reductions; `traces` follows it
        (an engine run makes a backend of its own)."""

    def ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        cells = u.flip(2).to(dtype).transpose(0, 1).contiguous()
        return list(cells.unbind(0))

    def runner(self, state: torch.Tensor) -> Runner:
        return _TritonRunner(state)

    def back_runner(self, pair: torch.Tensor) -> BackRunner:
        self.reducing, _ = reduction_gate(
            pair.device, pair.dtype, self.atoms, int(pair.shape[1]), explicit=self.explicit
        )
        if self.reducing:
            return _TritonBackRunner(pair, self.plan)
        return super().back_runner(pair)

    def traces(self, acc: object) -> torch.Tensor:
        if self.reducing:
            return group_traces(_tensors(acc), self.plan)
        return super().traces(acc)


def _tensors(op: object) -> list[torch.Tensor]:
    return cast(list[torch.Tensor], op)


def _once(
    cache: dict[tuple[str, torch.dtype], tuple[bool, float, str]],
    device: torch.device,
    dtype: torch.dtype,
    error: Callable[[torch.device, torch.dtype], float],
    label: str,
) -> tuple[bool, float, str]:
    """A self-test, once per device and dtype: (passed, seconds, why not). 1e-5 in complex64,
    1e-12 in complex128."""
    key = (str(device), dtype)
    if key not in cache:
        start = time.perf_counter()
        try:
            value = error(device, dtype)
            tol = 1e-5 if dtype == torch.complex64 else 1e-12
            ok, why = value <= tol, f"{label} error {value:.1e} above {tol:.0e}"
        except Exception as exc:
            ok, why = False, f"{label} failed ({type(exc).__name__}: {exc})"
        cache[key] = (ok, time.perf_counter() - start, "" if ok else why)
    return cache[key]


def self_test(device: torch.device, dtype: torch.dtype) -> tuple[bool, float, str]:
    """Once per device and dtype: one forward step against `torch-kron` on a small random
    problem, and its inverse back to the start. (passed, seconds, why not)."""
    return _once(_SELF_TESTS, device, dtype, _self_test_error, "self-test")


def backward_self_test(device: torch.device, dtype: torch.dtype) -> tuple[bool, float, str]:
    """Once per device and dtype: the reductions and traces of two backward steps against
    `torch-kron`'s at N = 14, relative to their largest entry (contracts §A3)."""
    return _once(
        _BACKWARD_SELF_TESTS, device, dtype, _backward_self_test_error, "backward self-test"
    )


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


def _backward_self_test_error(device: torch.device, dtype: torch.dtype, atoms: int = 14) -> float:
    g = torch.Generator().manual_seed(4321)
    batch, f64 = 3, torch.float64
    omega = 12.0 * torch.rand(batch, 1, atoms, generator=g, dtype=f64)
    phase = torch.rand(batch, 1, generator=g, dtype=f64)
    detuning = 20.0 * torch.rand(batch, 1, atoms, generator=g, dtype=f64) - 10.0
    u = single_atom_u(omega, phase, detuning, 0.002).to(device)
    pair = torch.randn(2, batch, 1 << atoms, generator=g, dtype=torch.complex128).to(device, dtype)
    kron = KronBackend(atoms)
    op = kron.inverse_ops(u, dtype)[0]
    runners = (kron.back_runner(pair.clone()), _TritonBackRunner(pair.clone(), kron.plan))
    accs = [_tensors(kron.new_acc(1, batch, atoms, pair.device)) for _ in runners]
    for runner, acc in zip(runners, accs, strict=True):
        for _ in range(2):  # both cyclic layouts, when the plan has an odd number of groups
            runner.back(op, kron.weight_acc(acc, 0))
    errors = [relative_error(got, want) for got, want in zip(accs[1], accs[0], strict=True)]
    errors.append(relative_error(group_traces(accs[1], kron.plan), kron.traces(accs[0])))
    errors.append(relative_error(runners[1].state, runners[0].state))
    return max(errors)


def relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    """max |got - want| over max |want| (the reductions' tolerance is relative, contracts §A3)."""
    scale = float(want.abs().max())
    return float((got - want).abs().max()) / (scale if scale > 0 else 1.0)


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


def reduction_gate(
    device: torch.device,
    dtype: torch.dtype,
    atoms: int,
    batch: int,
    *,
    explicit: bool,
) -> tuple[bool, str]:
    """Whether a Triton backend's backward sweep has Triton's reductions, and why not
    (contracts §A3). The forward's `gate` has passed: the engine makes the backend only then.
    Then `backend="triton"`, or under "auto" a run inside `REDUCTION_THRESHOLDS`; then the
    backward self-test. Otherwise the sweep's reductions are `torch-kron`'s."""
    if not explicit:
        name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
        if not in_table(name, atoms, batch, REDUCTION_THRESHOLDS):
            return False, "triton's reductions off: outside their measured threshold table"
    ok, _, why = backward_self_test(device, dtype)
    if not ok:
        return False, f"triton's reductions off: {why}"
    return True, ""


def in_table(
    name: str,
    atoms: int,
    batch: int,
    table: dict[str, tuple[tuple[int, int, int], ...]] | None = None,
) -> bool:
    """Whether `THRESHOLDS` (or `table`) has the GPU's class and a range with N and B."""
    for gpu, ranges in (THRESHOLDS if table is None else table).items():
        if gpu.lower() in name.lower():
            return any(lo <= atoms <= hi and batch >= rows for lo, hi, rows in ranges)
    return False
