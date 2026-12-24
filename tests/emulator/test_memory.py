"""The memory model and the default budget, with the CUDA probe injected."""

import json
import os
import subprocess
import sys
from typing import Any

import pytest
import torch

from cosmiq.emulator import _dense, _engine, _memory, _precision, _split
from cosmiq.emulator._contracts import EngineOptions
from cosmiq.emulator._memory import checkpoint_states, default_max_memory, estimate

C64, C128 = torch.complex64, torch.complex128


def test_the_default_budget_is_half_the_ram_on_the_cpu() -> None:
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    assert default_max_memory(torch.device("cpu")) == ram // 2


def test_without_sysconf_there_is_no_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> int:
        raise ValueError(name)

    monkeypatch.setattr(os, "sysconf", broken)
    assert default_max_memory(torch.device("cpu")) == sys.maxsize


def test_on_cuda_the_budget_is_80_percent_of_the_free_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[torch.device] = []

    def mem_get_info(device: torch.device) -> tuple[int, int]:
        seen.append(device)
        return 10_000, 24_000

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    assert default_max_memory(torch.device("cuda", 1)) == 8_000
    assert seen == [torch.device("cuda", 1)]


def split(atoms: int, batch: int, **kw: object) -> int:
    base: dict[str, object] = {
        "shared_positions": True,
        "requires_grad": False,
        "method": "split",
        "backend": "torch-kron",
        "dtype": C128,
    }
    base.update(kw)
    return estimate(atoms, batch, **base)  # type: ignore[arg-type]


def test_split_counts_its_arrays() -> None:
    state, v = 16 << 20, (8 << 20) + (4 << 20)  # N = 20, B = 1, complex128: V and its pairs
    kron = _split.KronBackend(20)
    cells = _split.block_cells(kron, 1)
    readout, build = _memory.READOUT * state, 32 * _precision.CHUNK
    piece, grad_piece = (n * _split.U_PIECE for n in _memory.PIECE_BYTES)
    phases = 2 * state  # two phase arrays, each a state here
    blocks = kron.buffer_bytes(1, C128, 1, cells, backward=False)
    forward = v + 5 * state + phases + build + blocks + piece + readout
    assert split(20, 1) == _memory.OVERHEAD + forward
    # The backward holds the phases once: the sweep applies their conjugates in place.
    backward = 6 * state + phases + kron.buffer_bytes(1, C128, 1, cells, backward=True)
    backward += grad_piece + readout
    with_grad = max(forward - piece + grad_piece, backward)
    assert split(20, 1, requires_grad=True) == _memory.OVERHEAD + with_grad
    # At B = 4 the backward is the larger: each backend counts its own buffers there.
    ref, wide_cells = _split.RefBackend(20), _split.block_cells(kron, 4)
    assert split(20, 4, requires_grad=True, backend="torch-ref") - split(
        20, 4, requires_grad=True
    ) == ref.buffer_bytes(4, C128, 1, _split.BLOCK, backward=True) - kron.buffer_bytes(
        4, C128, 1, wide_cells, backward=True
    )
    assert split(20, 1, dtype=C64) < split(20, 1)
    assert split(20, 4, shared_positions=False) > 4 * split(20, 1) - 4 * _memory.OVERHEAD


@pytest.mark.parametrize(("grad", "weights"), [(False, 1), (True, 1), (False, 3), (True, 3)])
def test_the_per_cell_arrays_grow_with_n_t_and_nothing_else_does(grad: bool, weights: int) -> None:
    # Past 32 cells (a block) and 8192 / (W·B·N) cells (a piece of u), only they grow.
    def at(cells: int) -> int:
        return split(20, 2, requires_grad=grad, rotation_weights=weights, n_cells=cells)

    entry = weights * _memory.U_BYTES[grad] + _memory.INPUT_BYTES[grad]
    assert at(1000) - at(500) == 500 * 2 * 20 * entry
    assert at(10) < at(500)  # fewer cells than a block or a piece fill
    assert split(20, 2, requires_grad=grad, rotation_weights=weights) < at(500)


def test_complex64_counts_its_widened_chunks() -> None:
    state = 2 * (1 << 20) * 8  # N = 20, B = 2, complex64
    single = split(20, 2, dtype=C64, requires_grad=True)
    kron = _split.KronBackend(20)
    cells = _split.block_cells(kron, 2)
    wide, phases = 16 * _precision.CHUNK, 2 * (1 << 20) * 8
    backward = 6 * state + phases + wide
    backward += kron.buffer_bytes(2, C64, 1, cells, backward=True)
    backward += _memory.PIECE_BYTES[1] * _split.U_PIECE + _memory.READOUT * state
    forward = (8 << 20) + (4 << 20) + 5 * state + phases + 32 * _precision.CHUNK
    forward += kron.buffer_bytes(2, C64, 1, cells, backward=False)
    forward += _memory.PIECE_BYTES[1] * _split.U_PIECE + _memory.READOUT * state
    assert single == _memory.OVERHEAD + max(forward, backward)


def test_checkpointing_adds_its_buffers_and_marks() -> None:
    assert checkpoint_states(None) == checkpoint_states(1024) == 64
    assert checkpoint_states(15) == 15  # stored whole
    grad = split(16, 2, requires_grad=True)
    with_marks = split(16, 2, requires_grad=True, checkpoint=True, n_steps=100)
    kron = _split.KronBackend(16)
    forward_blocks = kron.buffer_bytes(2, C128, 1, _split.block_cells(kron, 2), backward=False)
    assert with_marks - grad == (2 + 20) * 2 * (1 << 16) * 16 + forward_blocks
    few = split(16, 2, requires_grad=True, checkpoint=True, n_steps=100, slots=8)
    assert few < with_marks


def test_dense_and_krylov() -> None:
    dense = estimate(
        8, 2, shared_positions=True, requires_grad=False, method="dense", backend="", dtype=C128
    )
    graph = estimate(
        8,
        2,
        shared_positions=True,
        requires_grad=True,
        method="dense",
        backend="",
        dtype=C128,
        n_cells=10,
    )
    matrix, state, v = 16 << 16, 2 * 256 * 16, 256 * 8 + 128 * 8  # N = 8, B = 2
    # Without grad or n_cells: a full chunk (64 MiB of exponentials: 32 cells of 2 rows) in
    # matrix_exp, and three states.
    full = _dense.chunk_cells(8, 2, False)
    assert full * 2 * matrix == _dense.DENSE_CHUNK_BYTES
    assert dense == _memory.OVERHEAD + v + _memory.DENSE_EXP * full * 2 * matrix + 3 * state
    # With grad, a chunk holds a quarter of the cells (8: all 10 don't fit), every cell keeps
    # its scaled H, its U and its state, and the backward exponentiates 4x blocks.
    chunk = _dense.chunk_cells(8, 2, True) * 2 * matrix
    assert chunk == _dense.DENSE_CHUNK_BYTES // 4
    saved = 10 * (2 * 2 * matrix + state)
    built = 10 * 2 * 8 * _memory.DENSE_H_BYTES[1] + 3 * state
    backward = (2 + _dense.GRAD_BLOCK * _memory.DENSE_EXP) * chunk + built
    inputs = 10 * 2 * 8 * _memory.INPUT_BYTES[1]
    assert graph == _memory.OVERHEAD + v + saved + backward + inputs
    krylov = estimate(
        20, 1, shared_positions=True, requires_grad=False, method="krylov", backend="", dtype=C128
    )
    assert krylov > (_memory.KRYLOV_M_MAX + 3) * (16 << 20)
    single = estimate(
        20, 1, shared_positions=True, requires_grad=False, method="krylov", backend="", dtype=C64
    )
    assert krylov - single > (_memory.KRYLOV_M_MAX + 3) * (8 << 20)


def test_the_capacity_is_the_device_total_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    class Properties:
        total_memory = 10_000

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: Properties())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1_000, 10_000))
    cuda = torch.device("cuda")
    assert _memory.capacity(cuda) == 8_000  # whatever is free
    assert default_max_memory(cuda) == 800
    assert _memory.capacity(torch.device("cpu")) == default_max_memory(torch.device("cpu"))


def test_each_phase_array_counts_once_with_a_gradient() -> None:
    plain = split(20, 1, requires_grad=True)
    five = split(20, 1, requires_grad=True, phase_arrays=5)
    assert five - plain == 3 * (16 << 20)  # three more arrays; their conjugates aren't stored


def test_the_checkpoint_plan_is_capped() -> None:
    assert _memory.checkpoint_plan(1) == (1, 2)
    assert _memory.checkpoint_plan(64) == (1, 64)
    assert _memory.checkpoint_plan(100) == (2, 10)
    assert _memory.checkpoint_plan(1500) == (3, 12)
    for n in (10, 1000, 10**5, 10**8):
        levels, fan = _memory.checkpoint_plan(n, 16)
        assert fan**levels >= n
        assert levels * fan <= 16 or fan == 2
    assert checkpoint_states(None) == _memory.CHECKPOINT_SLOTS


# The measured peak, in a fresh interpreter: the most tensor memory live at once over the run
# and its backward pass, from the profiler's allocation records (the CPU's max_memory_allocated,
# which is what CUDA reports). The OS's figures add the allocator's slack on top: macOS's RSS
# keeps freed pages until they're reclaimed, and its footprint keeps freed blocks under 1 MiB
# in libmalloc's regions, by amounts that vary from run to run.
PROBE = r"""
import gc, json, os, sys
import torch
from cosmiq.emulator import _engine, _memory, _split
from cosmiq.emulator._contracts import EngineOptions, Problem

cfg = json.loads(sys.argv[1])
torch.set_num_threads(1)
if cfg.get("orders"):
    _engine.ORDERS = tuple(cfg["orders"])
F64 = torch.float64


def problem(atoms, cells, grad):
    g = torch.Generator().manual_seed(0)
    batch, rows = cfg["batch"], 1 if cfg["shared"] else cfg["batch"]
    grid = torch.stack([7.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    omega = 10 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)
    return Problem(
        dt=0.01,
        omega=omega.requires_grad_(grad),
        phase=torch.zeros(batch, cells, dtype=F64),
        detuning=10 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 5,
        positions=grid[None] + 0.05 * torch.randn(rows, atoms, 2, generator=g, dtype=F64),
        c6=5420158.53,
    )


grad = cfg["gradient"] != "none"
options = EngineOptions(
    method="split",
    backend=cfg["backend"],
    precision=cfg["precision"],
    gradient=cfg["gradient"],
    tol=cfg["tol"],
)


def run(p):
    evolution = _engine.evolve(p, options)
    loss = (evolution.state.abs() ** 2 * torch.arange(evolution.state.shape[1])).sum()
    if grad:
        loss.backward()
    return evolution


def allocated(p):
    # The run's peak of live tensor bytes, from the profiler's allocation records: the CPU's
    # max_memory_allocated.
    import tempfile
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        evolution = run(p)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "trace.json")
        prof.export_chrome_trace(path)
        with open(path) as f:
            events = json.load(f)["traceEvents"]
    records = sorted((e for e in events if e.get("name") == "[memory]"), key=lambda e: e["ts"])
    live = top = 0
    for record in records:
        live += record["args"]["Bytes"]
        top = max(top, live)
    return evolution, top


run(problem(6, 2, grad))
gc.collect()
p = problem(cfg["atoms"], cfg["cells"], grad)
evolution, measured = allocated(p)
info = evolution.info
scheme = _split.FOURTH if any(n.startswith("order 4") for n in info.notes) else _split.STRANG
dtype = torch.complex64 if info.dtype == "complex64" else torch.complex128
sizes = dict(
    shared_positions=cfg["shared"],
    requires_grad=grad,
    method="split",
    backend=cfg["backend"],
    dtype=dtype,
    n_cells=cfg["cells"],
    phase_arrays=len(scheme.phase_weights),
    rotation_weights=len(scheme.rotation_weights),
)
if info.gradient_mode == "checkpoint":
    steps = cfg["cells"] * info.n_sub * scheme.stages
    engine = _memory.estimate(cfg["atoms"], cfg["batch"], n_steps=steps, checkpoint=True, **sizes)
else:
    engine = _memory.estimate(cfg["atoms"], cfg["batch"], **sizes)
front = _engine.memory_estimate(
    cfg["atoms"],
    cfg["batch"],
    shared_positions=cfg["shared"],
    requires_grad=grad,
    options=options,
    device=torch.device("cpu"),
    n_cells=cfg["cells"],
)
state = cfg["batch"] * (1 << cfg["atoms"]) * torch.empty((), dtype=dtype).element_size()
print(json.dumps({
    "measured": measured,
    "engine": engine - _memory.OVERHEAD,
    "estimate": front - _memory.OVERHEAD,
    "state": state,
    "mode": info.gradient_mode,
    "order": scheme.order,
}))
"""


PARALLEL = max(2, min(6, (os.cpu_count() or 2) // 2))


def peaks(configs: list[dict[str, object]]) -> list[dict[str, float]]:
    """Each config's measured peak and the model's figures (bytes beyond OVERHEAD), from
    fresh single-threaded interpreters, PARALLEL at a time."""
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    results: list[dict[str, float]] = []
    for first in range(0, len(configs), PARALLEL):
        procs = [
            subprocess.Popen(  # noqa: S603 (our own interpreter and code)
                [sys.executable, "-c", PROBE, json.dumps(cfg)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            for cfg in configs[first : first + PARALLEL]
        ]
        for proc in procs:
            out, err = proc.communicate(timeout=600)
            assert proc.returncode == 0, err
            results.append(json.loads(out.strip().splitlines()[-1]))
    return results


def config(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "atoms": 16,
        "batch": 2,
        "cells": 4,
        "shared": True,
        "backend": "torch-kron",
        "precision": "double",
        "gradient": "adjoint",
        "tol": 1e-4,
    }
    return {**base, **kw}


PEAKS = [
    config(backend=backend, precision=precision, gradient=gradient)
    for backend in ("torch-kron", "torch-ref")
    for precision in ("double", "single")
    for gradient in ("adjoint", "checkpoint")
] + [
    config(gradient="none"),
    config(shared=False, precision="single"),
    config(orders=[4], tol=1e-6),  # the fourth-order scheme's phases and weights
    config(atoms=10, batch=64, cells=2),  # the operands and accumulators outgrow the states
]


def test_the_estimates_bound_the_measured_peak() -> None:
    for cfg, result in zip(PEAKS, peaks(PEAKS), strict=True):
        assert result["mode"] == (None if cfg["gradient"] == "none" else cfg["gradient"])
        if cfg.get("orders"):
            assert result["order"] == cfg["orders"][0]  # type: ignore[index]
        assert result["measured"] <= result["engine"] <= result["estimate"], (cfg, result)


def test_the_peak_is_flat_in_n_t_apart_from_the_per_cell_arrays() -> None:
    runs = [
        config(atoms=14, batch=1, cells=cells, precision="single", gradient=gradient)
        for gradient in ("adjoint", "checkpoint")
        for cells in (10, 100)
    ]
    results = peaks(runs)
    for short, long in (results[:2], results[2:]):
        assert short["measured"] <= short["engine"]
        assert long["measured"] <= long["engine"]
        # Ten times the cells: the peak grows by no more than what the model adds for them
        # (the per-cell arrays, the bounded buffers filling up, and checkpointing's capped
        # marks), plus a state; a state-sized array per cell would be 90 states.
        growth = long["measured"] - short["measured"]
        assert growth <= long["engine"] - short["engine"] + long["state"], (short, long)


# --- 0.1.1: a whole run's readout (plan v0.1.1 §2) ------------------------------------------------

# A gradient run through the public API, density() and correlation() (and a diagonal where the
# readout map's own arrays count), its peak measured as PROBE measures the engine's, against the
# front end's whole estimate: the engine's, the observables' `extra` per trajectory and what the
# run holds (`kept`), as `Emulator._chunk` sums them.
RUN_PROBE = r"""
import json, os, sys, tempfile
import torch
from torch.profiler import ProfilerActivity, profile
import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator, NoiseModel, _api, _engine, _memory, correlation, density, diagonal,
)

cfg = json.loads(sys.argv[1])
torch.set_num_threads(1)
F64 = torch.float64
atoms = cfg["atoms"]
seen = {}
chunk = _api.Emulator._chunk


def counted(self, n_atoms, total, n_cells, shared, grad, device, extra, kept, options, gate,
            table=0):
    engine = _engine.memory_estimate(
        n_atoms, total, shared_positions=shared, requires_grad=grad, options=options,
        device=device, n_cells=n_cells, gate=gate,
    )
    seen.update(engine=engine, extra=extra, kept=kept, total=total)
    return chunk(self, n_atoms, total, n_cells, shared, grad, device, extra, kept, options, gate,
                 table)


_api.Emulator._chunk = counted
register = cq.Register.chain(atoms, 6.0)
omega = torch.tensor(7.0, dtype=F64, requires_grad=True)
drive = cq.GlobalDrive(cq.constant(0.2, omega), cq.constant(0.2, 2.0))
schedule = cq.Schedule.from_drive(register, cq.Drive(drive))
leaves = [omega]
rates = {}
if cfg["spam"] == "on":
    rates = {"spam.false_positive": 0.03, "spam.false_negative": 0.11}
elif cfg["spam"] == "grad":
    eps = torch.tensor(0.03, dtype=F64, requires_grad=True)
    eps2 = torch.tensor(0.11, dtype=F64, requires_grad=True)
    rates = {"spam.false_positive": eps, "spam.false_negative": eps2}
    leaves += [eps, eps2]
observables = [density(), correlation()]
if cfg["diagonal"]:
    observables.append(diagonal(torch.linspace(-1.0, 1.0, 2**atoms, dtype=F64)))
emulator = Emulator(precision="double")
g = torch.Generator().manual_seed(2)
weights = {
    "density": torch.randn(1, atoms, generator=g, dtype=F64),
    "correlation": torch.randn(1, atoms, atoms, generator=g, dtype=F64),
    "diagonal": torch.ones(1, dtype=F64),
}


def run():
    result = emulator.run(
        schedule, spec=get("cosmiq-ref-1"), dt=0.02, observables=observables,
        noise=NoiseModel(rates) if rates else None,
    )
    loss = sum((v * weights[k]).sum() for k, v in result.expectations.items())
    grads = torch.autograd.grad(loss, leaves)
    return result, grads


run()  # warm, at the same size (kernels, caches); the second run is measured
seen.clear()
with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
    result, grads = run()
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "trace.json")
    prof.export_chrome_trace(path)
    with open(path) as f:
        events = json.load(f)["traceEvents"]
records = sorted((e for e in events if e.get("name") == "[memory]"), key=lambda e: e["ts"])
live = top = 0
for record in records:
    live += record["args"]["Bytes"]
    top = max(top, live)
estimate = seen["engine"] + seen["total"] * seen["extra"] + seen["kept"]
print(json.dumps({
    "measured": top, "estimate": estimate - _memory.OVERHEAD, "engine": seen["engine"],
    "extra": seen["extra"], "kept": seen["kept"], "row": 8 << atoms,
    "finite": all(bool(torch.isfinite(g).all()) for g in grads),
    "torch": torch.__version__,
}))
"""


@pytest.mark.parametrize("atoms", [18, 20])
def test_a_runs_readout_is_inside_the_estimate(atoms: int) -> None:
    """Plan v0.1.1 §2's CPU memory rule: a gradient run with density() and correlation() at
    N = 18 and 20, the readout errors off, on, and requiring grad (with a diagonal, so the
    read distribution's per-site arrays are live too): the allocator's peak (OMP 1, the
    profiler's records) is at most the front end's estimate less OVERHEAD."""
    configs = [
        {"atoms": atoms, "spam": "off", "diagonal": False},
        {"atoms": atoms, "spam": "on", "diagonal": False},
        {"atoms": atoms, "spam": "grad", "diagonal": False},
        {"atoms": atoms, "spam": "grad", "diagonal": True},
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    procs = [
        subprocess.Popen(  # noqa: S603 (our own interpreter and code)
            [sys.executable, "-c", RUN_PROBE, json.dumps(cfg)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for cfg in configs
    ]
    results = []
    for proc in procs:
        out, err = proc.communicate(timeout=900)
        assert proc.returncode == 0, err
        results.append(json.loads(out.strip().splitlines()[-1]))
    path = os.environ.get("COSMIQ_READOUT_PEAKS_OUT")
    if path:  # the box run's evidence, unrounded (plan v0.1.1 §2)
        with open(path, "a", encoding="utf-8") as sink:
            for cfg, result in zip(configs, results, strict=True):
                sink.write(json.dumps({"probe": "readout", "cfg": cfg, **result}) + "\n")
    for cfg, result in zip(configs, results, strict=True):
        assert result["finite"], cfg
        assert result["measured"] <= result["estimate"], (cfg, result)
    # The readout map under ε's gradient keeps N more [D] arrays a trajectory, counted.
    plain, held = results[2]["extra"], results[3]["extra"]
    assert held - plain >= atoms * results[3]["row"]


# --- 0.2.0: cf4's sub-cells (contracts §2.8, H5) ----------------------------------------------


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("method", ["split", "dense", "krylov", "density_matrix"])
def test_sub_cells_count_every_engine_cell(method: str, grad: bool) -> None:
    """`sub_cells` engine cells a user cell: the per-cell terms count n_cells·sub_cells cells,
    in every method's branch; without n_cells there's nothing to count."""
    sizes: dict[str, object] = {
        "shared_positions": True,
        "requires_grad": grad,
        "method": method,
        "backend": "torch-kron",
        "dtype": C128,
    }

    def at(atoms: int, batch: int, **kw: object) -> int:
        return estimate(atoms, batch, **sizes, **kw)  # type: ignore[arg-type]

    for atoms, batch, cells in ((4, 2, 30), (6, 3, 7), (8, 1, 100)):
        assert at(atoms, batch, n_cells=cells, sub_cells=2) == at(atoms, batch, n_cells=2 * cells)
        assert at(atoms, batch, n_cells=cells, sub_cells=3) == at(atoms, batch, n_cells=3 * cells)
        assert at(atoms, batch, n_cells=cells, sub_cells=1) == at(atoms, batch, n_cells=cells)
        assert at(atoms, batch, n_cells=cells, sub_cells=2) > at(atoms, batch, n_cells=cells)
        assert at(atoms, batch, sub_cells=2) == at(atoms, batch)
    # Checkpointing's steps are given as they are: sub_cells doesn't scale n_steps.
    if method == "split" and grad:
        marks = {"checkpoint": True, "n_steps": 100}
        assert at(8, 1, n_cells=40, sub_cells=2, **marks) == at(8, 1, n_cells=80, **marks)


@pytest.mark.parametrize("method", ["auto", "split", "dense", "krylov"])
@pytest.mark.parametrize("grad", [False, True])
def test_the_engines_estimate_under_cf4_is_midpoints_at_twice_the_cells(
    method: str, grad: bool
) -> None:
    def at(cells: str, n_cells: int) -> int:
        return _engine.memory_estimate(
            5,
            2,
            shared_positions=False,
            requires_grad=grad,
            options=EngineOptions(method=method, cells=cells),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            n_cells=n_cells,
        )

    for n_t in (1, 33, 500):
        assert at("cf4", n_t) == at("midpoint", 2 * n_t)


# --- 0.2.0 B2: dense's measured peak (contracts §5: at N = 8, 10 and N_DENSE) -----------------

# As PROBE: a fresh single-threaded interpreter, the profiler's allocation records over the run
# and its backward, against the dense branch of the model.
DENSE_PROBE = r"""
import gc, json, os, sys, tempfile
import torch
from torch.profiler import ProfilerActivity, profile
from cosmiq import _rs
from cosmiq.emulator import _dense, _engine, _memory
from cosmiq.emulator._contracts import EngineOptions, Problem

cfg = json.loads(sys.argv[1])
torch.set_num_threads(1)
if cfg.get("chunk"):
    _dense.DENSE_CHUNK_BYTES = cfg["chunk"]
F64 = torch.float64
grad = cfg["grad"]


def problem(atoms, cells, batch, shared):
    g = torch.Generator().manual_seed(0)
    rows = 1 if shared else batch
    grid = torch.stack([7.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    return Problem(
        dt=cfg["dt"],
        omega=(10 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)).requires_grad_(grad),
        phase=torch.rand(batch, cells, generator=g, dtype=F64),
        detuning=10 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 5,
        positions=grid[None] + 0.05 * torch.randn(rows, atoms, 2, generator=g, dtype=F64),
        c6=5420158.53,
    )


options = EngineOptions(method=cfg["method"], threads="torch")


def run(p):
    evolution = _engine.evolve(p, options)
    loss = (evolution.state.abs() ** 2 * torch.arange(evolution.state.shape[1])).sum()
    if grad:
        loss.backward()
    return evolution


run(problem(2, 3, 1, True))
gc.collect()
p = problem(cfg["atoms"], cfg["cells"], cfg["batch"], cfg["shared"])
_rs.heap_reset()
heap0 = _rs.heap()[0]
with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
    evolution = run(p)
heap = _rs.heap()[1] - heap0
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "trace.json")
    prof.export_chrome_trace(path)
    with open(path) as f:
        events = json.load(f)["traceEvents"]
records = sorted((e for e in events if e.get("name") == "[memory]"), key=lambda e: e["ts"])
live = top = 0
for record in records:
    live += record["args"]["Bytes"]
    top = max(top, live)
backend = "rust" if evolution.info.backend == "rust" else ""
need = _engine._need(p, "dense", backend, torch.complex128, grad)
print(json.dumps({
    "tensors": top,
    "heap": heap,
    "measured": top + heap,
    "estimate": need - _memory.OVERHEAD,
    "method": evolution.info.method,
    "backend": evolution.info.backend,
    "chunk": _dense.chunk_cells(cfg["atoms"], cfg["batch"], grad),
    "torch": torch.__version__,
}))
"""


def dense_config(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "atoms": 4,
        "batch": 2,
        "cells": 300,
        "shared": True,
        "grad": False,
        "method": "dense",
        "dt": 0.004,
    }
    return {**base, **kw}


DENSE_PEAKS = [
    # N_DENSE, as method="auto" routes it: one chunk, then in chunks of 7 cells, per-row V.
    dense_config(method="auto"),
    dense_config(method="auto", grad=True),
    dense_config(method="auto", shared=False, chunk=7 * 2 * (16 << 8)),
    dense_config(method="auto", grad=True, shared=False, chunk=4 * 7 * 2 * (16 << 8)),
    # N = 8 with the default chunk: 64 cells a chunk (2 chunks), 16 with a gradient.
    dense_config(atoms=8, batch=1, cells=70),
    dense_config(atoms=8, batch=1, cells=10, grad=True),
    dense_config(atoms=8, batch=2, cells=12, grad=True, chunk=4 * 3 * 2 * (16 << 16)),
    # rust step 2: the engine's own count at N = 6 (its MAX_ATOMS), one chunk and several
    dense_config(atoms=6, batch=1, cells=40),
    dense_config(atoms=6, batch=2, cells=40, grad=True),
    dense_config(atoms=6, batch=4, cells=200, grad=True, shared=False),
    dense_config(atoms=5, batch=8, cells=300),
]
NATIVE_DENSE_MARGIN = 3.0
"""On rust at N = 5 and 6, dense's estimate is at most this many times the measured peak (set
before the first run, rust step 2): its chunk buffers count `_rust_dense.cell_bytes`, the QL
rotations' typical count."""
DENSE_PEAKS_N10 = [  # one cell is 16 MiB: four cells a chunk, one with a gradient
    dense_config(atoms=10, batch=1, cells=5, dt=0.001),
    dense_config(atoms=10, batch=1, cells=2, dt=0.001, grad=True),
]


def dense_peaks(configs: list[dict[str, object]]) -> None:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    results = []
    for first in range(0, len(configs), PARALLEL):
        procs = [
            subprocess.Popen(  # noqa: S603 (our own interpreter and code)
                [sys.executable, "-c", DENSE_PROBE, json.dumps(cfg)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            for cfg in configs[first : first + PARALLEL]
        ]
        for proc in procs:
            out, err = proc.communicate(timeout=1800)
            assert proc.returncode == 0, err
            results.append(json.loads(out.strip().splitlines()[-1]))
    path = os.environ.get("COSMIQ_DENSE_PEAKS_OUT")
    if path:  # the box run's evidence, unrounded
        with open(path, "a", encoding="utf-8") as sink:
            for cfg, result in zip(configs, results, strict=True):
                sink.write(json.dumps({"probe": "dense", "cfg": cfg, **result}) + "\n")
    for cfg, result in zip(configs, results, strict=True):
        assert result["method"] == "dense", (cfg, result)
        assert result["measured"] <= result["estimate"], (cfg, result)
        assert (result["backend"] == "rust") == (cfg["atoms"] <= 6), (cfg, result)  # type: ignore[operator]
        if cfg["atoms"] in (5, 6):
            assert result["estimate"] <= NATIVE_DENSE_MARGIN * result["measured"], (cfg, result)


def test_the_dense_estimate_bounds_the_measured_peak() -> None:
    dense_peaks(DENSE_PEAKS)


@pytest.mark.skipif(
    os.environ.get("COSMIQ_EXIT_M") != "1",
    reason="dense at N = 10 (contracts §5): about 2 GB and minutes at one thread; opt in with "
    "COSMIQ_EXIT_M=1, which the gate box sets",
)
def test_the_dense_estimate_bounds_the_measured_peak_at_ten_atoms() -> None:
    dense_peaks(DENSE_PEAKS_N10)


# --- rust step 2: density_matrix's measured peak on rust and on torch-kron ---------------------

# As PROBE, in a fresh interpreter: the profiler's tensor peak over the run and its backward,
# plus the engine's own heap at its peak (`_rs.heap`, the crate's counting allocator), against
# the run's own estimate (`_engine._need` at its n_sub). Their sum bounds the run's combined
# peak from above.
DM_PROBE = r"""
import gc, json, os, sys, tempfile
import torch
from torch.profiler import ProfilerActivity, profile
from cosmiq import _rs
from cosmiq.emulator import _engine, _memory
from cosmiq.emulator._contracts import Channels, EngineOptions, Problem

cfg = json.loads(sys.argv[1])
torch.set_num_threads(cfg["threads"])
F64 = torch.float64
grad = cfg["grad"]


def problem(atoms, cells, batch, shared, loss):
    g = torch.Generator().manual_seed(0)
    rows = 1 if shared else batch
    grid = torch.stack([7.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    lost = None
    if loss:
        lost = torch.full((batch, atoms), -1, dtype=torch.int64)
        lost[:, 0] = cells // 2
    rates = torch.full((atoms,), cfg["relax"], dtype=F64), torch.full((atoms,), 0.3, dtype=F64)
    return Problem(
        dt=0.01,
        omega=(10 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)).requires_grad_(grad),
        phase=torch.zeros(batch, cells, dtype=F64),
        detuning=10 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 5,
        positions=grid[None] + 0.05 * torch.randn(rows, atoms, 2, generator=g, dtype=F64),
        c6=5420158.53,
        channels=Channels(*rates, lost),
    )


options = EngineOptions(method="density_matrix", backend=cfg["backend"])


def run(p):
    evolution = _engine.evolve(p, options)
    loss = (evolution.state.abs() ** 2 * torch.arange(evolution.state.shape[1])).sum()
    if grad:
        loss.backward()
    return evolution


run(problem(2, 3, 1, True, False))
gc.collect()
p = problem(cfg["atoms"], cfg["cells"], cfg["batch"], cfg["shared"], cfg["loss"])
_rs.heap_reset()
heap0 = _rs.heap()[0]
with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
    evolution = run(p)
heap = _rs.heap()[1] - heap0
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "trace.json")
    prof.export_chrome_trace(path)
    with open(path) as f:
        events = json.load(f)["traceEvents"]
records = sorted((e for e in events if e.get("name") == "[memory]"), key=lambda e: e["ts"])
live = top = 0
for record in records:
    live += record["args"]["Bytes"]
    top = max(top, live)
info = evolution.info
need = _engine._need(p, "density_matrix", info.backend, torch.complex128, grad, n_sub=info.n_sub)
front = _engine.memory_estimate(
    cfg["atoms"],
    cfg["batch"],
    shared_positions=cfg["shared"],
    requires_grad=grad,
    options=options,
    device=torch.device("cpu"),
    n_cells=cfg["cells"],
)
print(json.dumps({
    "tensors": top,
    "heap": heap,
    "measured": top + heap,
    "estimate": need - _memory.OVERHEAD,
    "front": front - _memory.OVERHEAD,
    "backend": info.backend,
    "n_sub": info.n_sub,
    "torch": torch.__version__,
}))
"""

NATIVE_MARGIN = 2.0
"""On rust, from N = 8 (where rho's rows outweigh the fixed terms), the estimate is at most this
many times the measured peak: set before the first run (rust step 2), so that chunking gains
from it while it counts a recomputed cell's states for every row running, loss or not."""


def dm_config(**kw: object) -> dict[str, Any]:
    base: dict[str, Any] = {
        "atoms": 8,
        "batch": 2,
        "cells": 3,
        "shared": True,
        "grad": True,
        "loss": True,
        "backend": "auto",
        "threads": 1,
        "relax": 0.5,
    }
    return {**base, **kw}


DM_PEAKS = [
    dm_config(atoms=4, batch=1, cells=6, grad=False, loss=False),
    dm_config(atoms=4, batch=3, cells=6),
    dm_config(atoms=6, batch=2, cells=4, loss=False, shared=False),
    dm_config(),
    dm_config(batch=1, grad=False),
    dm_config(loss=False),
    dm_config(batch=3, threads=4),
    dm_config(atoms=9, batch=1, cells=2),  # rows one at a time (D² > 2^16), passes on threads
    dm_config(relax=40.0),  # channels too strong to run back: every cell recomputed
    dm_config(atoms=4, batch=3, cells=6, backend="torch-kron"),
    dm_config(atoms=6, batch=2, cells=4, backend="torch-kron", loss=False),
    dm_config(atoms=4, batch=1, cells=6, backend="torch-kron", grad=False),
]


def dm_peaks(configs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for first in range(0, len(configs), PARALLEL):
        procs = [
            subprocess.Popen(  # noqa: S603 (our own interpreter and code)
                [sys.executable, "-c", DM_PROBE, json.dumps(cfg)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, "OMP_NUM_THREADS": str(cfg["threads"])},
            )
            for cfg in configs[first : first + PARALLEL]
        ]
        for proc in procs:
            out, err = proc.communicate(timeout=1800)
            assert proc.returncode == 0, err
            results.append(json.loads(out.strip().splitlines()[-1]))
    path = os.environ.get("COSMIQ_DM_PEAKS_OUT")
    if path:  # the box run's evidence, unrounded
        with open(path, "a", encoding="utf-8") as sink:
            for cfg, result in zip(configs, results, strict=True):
                sink.write(json.dumps({"probe": "density_matrix", "cfg": cfg, **result}) + "\n")
    return results


def test_the_density_estimates_bound_the_measured_peak() -> None:
    """Each run's estimate bounds its measured peak (tensors and the engine's heap), on rust at
    N = 4 to 9, batch 1 to 3, with and without a gradient and losses, at 1 and 4 threads, with
    cells run back or recomputed, and on torch-kron; on rust from N = 8 within `NATIVE_MARGIN`
    of it."""
    for cfg, result in zip(DM_PEAKS, dm_peaks(DM_PEAKS), strict=True):
        assert result["backend"] == ("rust" if cfg["backend"] == "auto" else cfg["backend"])
        assert result["measured"] <= result["estimate"], (cfg, result)
        if result["backend"] == "rust" and cfg["atoms"] >= 8:
            assert result["estimate"] <= NATIVE_MARGIN * result["measured"], (cfg, result)


def test_the_engine_counts_its_heap() -> None:
    """`_rs.heap`: what the crate holds now and its peak since `heap_reset`, which an adjoint
    call's work state (one rho row, 16·D² bytes) raises."""
    import numpy as np

    from cosmiq import _rs

    _rs.heap_reset()
    now, peak = _rs.heap()
    assert peak == now
    n = 2
    d = 1 << (2 * n)
    u = np.zeros((1, 1, 2 * n, 2, 2), dtype=np.complex128)
    u[..., 0, 0] = u[..., 1, 1] = 1.0
    zeros = np.zeros(n)
    lam = np.ones(d, dtype=np.complex128)
    keep = np.zeros(2 * d, dtype=np.complex128)
    rest = (1, n, u.reshape(-1), 1, 1, 0.01, np.zeros(n * n), 1, zeros, zeros, None, keep)
    _rs.dm_backward(lam, None, *rest)
    assert _rs.heap()[1] - now >= 16 * d


@pytest.mark.parametrize("recompute", [False, True])
def test_the_native_density_terms(recompute: bool) -> None:
    """`_memory.native_density` with a gradient: the checkpoints and `NATIVE_ARRAYS` rows, the
    engine's tables, and per row running its work state (and a recomputed cell's n_sub - 1
    states) and one layer's sums; rows run two at once at N = 8 (B = 2, 4 threads), one at a
    time at N = 9 (D² > 2^16)."""
    m, table = 16 << 16, 16 << 10
    sums = 64 * 16 * ((1 << 8) + (1 << 4) + 1)
    per_cell = 10 * 2 * 16 * _memory.U_BYTES[1] + 10 * 2 * 8 * _memory.INPUT_BYTES[1]
    piece = _memory.PIECE_BYTES[1] * 2 * 8 * 10
    work = (3 if recompute else 1) * m
    heap = (5 * 2 + 4) * table + 2 * (work + sums)
    want = 11 * 2 * m + _memory.NATIVE_ARRAYS[1] * 2 * m + heap + per_cell + piece
    got = _memory.native_density(
        8, 2, requires_grad=True, n_cells=10, n_sub=3, threads=4, recompute=recompute
    )
    assert got == want
    nine = _memory.native_density(
        9, 2, requires_grad=True, n_cells=10, n_sub=3, threads=4, recompute=recompute
    )
    m9, sums9 = 16 << 18, 64 * 18 * ((1 << 10) + (1 << 6) + 1)
    heap9 = (5 + 4) * table + (3 if recompute else 1) * m9 + sums9
    per_cell9 = 10 * 2 * 18 * _memory.U_BYTES[1] + 10 * 2 * 9 * _memory.INPUT_BYTES[1]
    piece9 = _memory.PIECE_BYTES[1] * 2 * 9 * 10
    assert nine == 11 * 2 * m9 + _memory.NATIVE_ARRAYS[1] * 2 * m9 + heap9 + per_cell9 + piece9


@pytest.mark.parametrize("grad", [False, True])
def test_the_native_dense_terms(grad: bool) -> None:
    """`_memory.native_dense`: three states, with a gradient every cell's input and two more;
    a chunk's buffers; a row's work and a growing rotation vector per thread. At N = 6, B = 2,
    40 cells, 4 threads."""
    from cosmiq.emulator import _rust_dense

    size, state = 64, 2 * 64 * 16
    cells = min(40, _rust_dense.chunk_cells(6, 2))
    eig = 76 * size * size + 32 * size + _memory.DENSE_PIECE_BYTES
    back = eig + 16 * size * size + 96 * size + 16 * 13 * size if grad else eig
    work = 32 * size * size + 112 * size if grad else 16 * size
    kept = 42 * state if grad else 0
    want = 3 * state + kept + cells * 2 * back + 4 * (work + 32 * size * size)
    assert _memory.native_dense(6, 2, grad, 40, threads=4) == want
    assert _memory.native_dense(6, 2, grad, None, threads=4) >= _memory.native_dense(
        6, 2, grad, 1, threads=4
    )
