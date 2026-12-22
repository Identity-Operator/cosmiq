"""`evolve` and `memory_estimate`: option checks, the automatic choices and what they report.

Most problems here have 2-4 atoms, where `method="auto"` runs `dense` on the CPU since 0.2.0
(B2): these tests are about auto's split and krylov path, so they run with N_DENSE = 0 (no
routing). The routing has its own tests (test_dense.py)."""

import math
import warnings
from typing import Any

import pytest
import torch

from cosmiq._errors import Accepted, FormatError
from cosmiq.emulator import _adjoint, _engine, _memory, _precision, _rust, _split, _triton
from cosmiq.emulator._contracts import EngineOptions, Problem
from cosmiq.emulator._engine import evolve, memory_estimate

CPU_SPLIT = "rust" if _rust.available() else "torch-kron"
"""`split`'s backend on the CPU in complex128 under backend="auto": the native kernel when the
`cosmiq_rs` extension is installed."""

F64, C64, C128 = torch.float64, torch.complex64, torch.complex128
C6 = 5420158.53


@pytest.fixture(autouse=True)
def split_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    """auto's 0.1.0 path at every N: no routing to dense (`_engine._routed`)."""
    monkeypatch.setattr(_engine, "N_DENSE", 0)


def chain(
    atoms: int, cells: int = 4, batch: int = 2, *, grad: bool = False, seed: int = 0
) -> Problem:
    g = torch.Generator().manual_seed(seed)
    grid = torch.stack([7.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    return Problem(
        dt=0.004,
        omega=(4.0 + 8.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)).requires_grad_(
            grad
        ),
        phase=torch.rand(batch, cells, generator=g, dtype=F64),
        detuning=10.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 5.0,
        positions=grid[None],
        c6=C6,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("method", "rk4"), ("backend", "cuda"), ("precision", "half"), ("gradient", "fd")],
)
def test_unknown_options_are_refused(field: str, value: str) -> None:
    with pytest.raises(FormatError, match=field):
        evolve(chain(2), EngineOptions(**{field: value}))  # type: ignore[arg-type]


def test_contradictions_are_refused() -> None:
    with pytest.raises(FormatError, match="max_memory"):
        evolve(chain(2), EngineOptions(max_memory=0))
    with pytest.raises(FormatError, match="gradient='none'"):
        evolve(chain(2, grad=True), EngineOptions(gradient="none"))
    with pytest.raises(FormatError, match="above 12 atoms"):
        evolve(chain(13, cells=1, batch=1), EngineOptions(method="dense"))
    with pytest.raises(FormatError, match="tol must be at least"):
        evolve(chain(2), EngineOptions(precision="single", tol=1e-8))
    with pytest.raises(FormatError, match="tol must be at least"):
        evolve(chain(2), EngineOptions(tol=float("nan")))
    for options, match in (
        (EngineOptions(n_sub=3), "go together"),
        (EngineOptions(order=4), "go together"),
        (EngineOptions(n_sub=0, order=2), "positive int"),
        (EngineOptions(n_sub=2, order=3), "2 or 4"),  # type: ignore[arg-type]
        (EngineOptions(method="krylov", n_sub=2, order=2), "split's"),
    ):
        with pytest.raises(FormatError, match=match):
            evolve(chain(2), options)


def test_gradient_none_and_krylov_are_fine_without_autograd() -> None:
    p = chain(3, grad=True)
    with torch.no_grad():
        plain = evolve(p, EngineOptions(gradient="none", tol=1e-8))
        krylov = evolve(p, EngineOptions(method="krylov", tol=1e-8))
    assert not plain.state.requires_grad
    assert torch.allclose(plain.state, krylov.state, atol=1e-7)


def test_dense_reports_itself() -> None:
    options = EngineOptions(method="dense", precision="single", threads="torch")
    evolution = evolve(chain(3), options)
    info = evolution.info
    assert (info.method, info.backend, info.dtype, info.n_sub) == (
        "dense",
        None,
        "complex128",
        None,
    )
    assert info.notes == ("dense always runs in complex128",)
    assert info.peak_memory is None
    assert info.wall_seconds >= 0.0


def test_split_reports_its_choices_and_estimates_on_every_call() -> None:
    p = chain(3)
    first = evolve(p, EngineOptions(tol=1e-6)).info
    assert (first.method, first.backend, first.dtype) == ("split", CPU_SPLIT, "complex128")
    assert first.n_sub is not None
    assert first.error_estimate is not None
    assert first.error_estimate <= 1e-6
    assert first.re_estimated
    assert first.estimate_seconds > 0.0
    assert first.notes[0] == "precision auto: complex128 on cpu"
    assert first.notes[1].startswith("order ")
    assert first.notes[2] == f"backend auto: {CPU_SPLIT} (triton off: no CUDA)"
    assert first.notes[3].startswith("error control ran Strang n = ")
    assert first.notes[4].startswith(f"n_sub {first.n_sub}: of the probe pair at ")
    assert first.notes[5].startswith("method auto: split (")
    # Every probe run is recorded, the kept one too; the notes list them without their times.
    assert [q.n for q in first.probes][-1] == first.n_sub
    assert all(q.backend == CPU_SPLIT and q.dtype == "complex128" for q in first.probes)
    kept = first.probes[-1].seconds  # the forward's own time; the rest is the error control's
    assert first.estimate_seconds >= sum(q.seconds for q in first.probes) - kept
    again = evolve(p, EngineOptions(tol=1e-6)).info
    assert again.re_estimated
    assert (again.n_sub, again.error_estimate, again.notes) == (
        first.n_sub,
        first.error_estimate,
        first.notes,
    )


def test_checkpointed_chunks_recompute_bitwise() -> None:
    # The front end wraps each chunk's evolve and observables in torch.utils.checkpoint: the
    # backward pass runs the forward again and must get the very same state.
    p = chain(3, cells=6, grad=True)
    seen: list[torch.Tensor] = []

    def chunk(omega: torch.Tensor) -> torch.Tensor:
        q = Problem(p.dt, omega, p.phase, p.detuning, p.positions, p.c6)
        state = evolve(q, EngineOptions(method="split", tol=1e-8)).state
        seen.append(state.detach().clone())
        populations: torch.Tensor = (state.abs() ** 2)[:, 1:].sum()
        return populations

    checkpointed = torch.utils.checkpoint.checkpoint(chunk, p.omega, use_reentrant=False)
    evolve(chain(3, cells=6, seed=9), EngineOptions(method="split", tol=1e-8))  # in between
    (g,) = torch.autograd.grad(checkpointed, [p.omega])
    assert len(seen) == 2
    assert torch.equal(seen[0], seen[1])
    (expected,) = torch.autograd.grad(chunk(p.omega), [p.omega])
    assert torch.equal(g, expected)


def test_split_matches_dense_in_both_precisions() -> None:
    p = chain(4, cells=6)
    exact = evolve(p, EngineOptions(method="dense")).state
    double = evolve(p, EngineOptions(method="split", backend="torch-ref", tol=1e-9))
    assert double.info.backend == "torch-ref"
    assert torch.allclose(double.state, exact, atol=1e-8)
    single = evolve(p, EngineOptions(method="split", precision="single"))
    assert single.state.dtype == C64
    assert single.info.dtype == "complex64"
    assert torch.allclose(single.state.to(C128), exact, atol=2e-4)


def test_auto_goes_to_krylov_when_split_needs_too_many_substeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_engine, "N_SUB_MAX", {"cpu": 2})
    p = chain(3)
    evolution = evolve(p, EngineOptions(tol=1e-9))
    assert evolution.info.method == "krylov"
    assert evolution.info.error_estimate is not None
    assert any(n.startswith("method auto: krylov") for n in evolution.info.notes)
    exact = evolve(p, EngineOptions(method="dense")).state
    assert torch.allclose(evolution.state, exact, atol=1e-8)
    grad = evolve(chain(3, grad=True), EngineOptions(tol=1e-9))
    assert grad.info.method == "split"
    assert "method auto: split, since inputs require grad (n_sub uncapped)" in grad.info.notes


def test_auto_stays_split_when_krylov_cannot_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_engine, "N_SUB_MAX", {"cpu": 2})
    p = chain(12)
    need = _engine._need(p, "split", "torch-kron", C128, False, _split.FOURTH)
    assert need < _engine._need(p, "krylov", "", C128, False)  # its 30 vectors
    info = evolve(p, EngineOptions(tol=1e-9, max_memory=need + 1)).info
    assert info.method == "split"
    assert any("krylov's vectors don't fit max_memory" in n for n in info.notes)


def test_explicit_triton_without_cuda_falls_back() -> None:
    info = evolve(chain(2), EngineOptions(method="split", backend="triton")).info
    assert info.backend == "torch-kron"
    assert "backend triton: torch-kron (triton off: no CUDA)" in info.notes


class _Fused(_split.KronBackend):
    """Stands in for TritonBackend where there's no CUDA: same maths, its own name."""

    name = "triton"

    def __init__(self, atoms: int, *, explicit: bool = False) -> None:
        super().__init__(atoms)
        self.explicit = explicit


@pytest.mark.parametrize("grad", [False, True])
def test_a_gated_triton_backend_runs_the_main_pass(
    monkeypatch: pytest.MonkeyPatch, grad: bool
) -> None:
    monkeypatch.setattr(_triton, "gate", lambda *a, **k: (True, ""))
    monkeypatch.setattr(_triton, "TritonBackend", _Fused)
    p = chain(3, grad=grad)
    evolution = evolve(p, EngineOptions(method="split", tol=1e-8))
    assert evolution.info.backend == "triton"
    assert "backend auto: triton" in evolution.info.notes
    exact = evolve(p, EngineOptions(method="dense")).state
    assert torch.allclose(evolution.state, exact, atol=1e-7)
    if grad:
        (g,) = torch.autograd.grad(evolution.state.abs().pow(2)[:, 1].sum(), [p.omega])
        (e,) = torch.autograd.grad(exact.abs().pow(2)[:, 1].sum(), [p.omega])
        assert torch.allclose(g, e, atol=1e-6)


@pytest.mark.parametrize(
    ("backend", "runs", "order"),
    [
        ("torch-ref", "torch-ref", 2),
        ("torch-ref", "torch-ref", 4),
        ("torch-kron", "torch-kron", 2),
        ("torch-kron", "torch-kron", 4),
        ("auto", "triton", 2),
        ("auto", "triton", 4),
    ],
)
def test_the_error_control_takes_the_rounding_of_the_backend_that_runs(
    monkeypatch: pytest.MonkeyPatch, backend: str, runs: str, order: int
) -> None:
    monkeypatch.setattr(_engine, "ORDERS", (order,))
    if runs == "triton":
        monkeypatch.setattr(_triton, "gate", lambda *a, **k: (True, ""))
        monkeypatch.setattr(_triton, "TritonBackend", _Fused)
    rates: list[float] = []
    control = _split.control

    def spy(**kw: Any) -> _split.Choice:
        rates.append(kw["rounding"])
        return control(**kw)

    monkeypatch.setattr(_split, "control", spy)
    options = EngineOptions(method="split", backend=backend, precision="single")  # type: ignore[arg-type]
    info = evolve(chain(3, cells=20), options).info
    assert (info.backend, info.order) == (runs, order)
    per_atom = runs in ("torch-ref", "triton")  # each atom's complex64 factor in turn
    kappa = {2: 0.3, 4: 0.2} if per_atom else {2: 0.1, 4: 0.05}
    layers = 20 * (1 if order == 2 else 6)  # a substep of every cell
    eps = torch.finfo(torch.float32).eps
    assert rates == [pytest.approx(kappa[order] * math.sqrt(3) * eps * layers)]


def test_memory_errors_name_the_estimate() -> None:
    tiny = 1 << 20
    for options in (
        EngineOptions(method="dense", max_memory=tiny),
        EngineOptions(method="krylov", max_memory=tiny),
        EngineOptions(method="split", max_memory=tiny),
    ):
        with pytest.raises(MemoryError, match=r"needs about 0\.\d\d GiB for B=2, N=3"):
            evolve(chain(3), options)
    p = chain(3, grad=True)
    need = memory_estimate(
        3,
        2,
        shared_positions=True,
        requires_grad=True,
        options=EngineOptions(),
        device=torch.device("cpu"),
        n_cells=4,
    )
    assert need == _engine._need(p, "split", "torch-kron", C128, True, _split.FOURTH)
    order = evolve(p, EngineOptions(gradient="checkpoint")).info.order
    scheme = _split.FOURTH if order == 4 else _split.STRANG
    need = _engine._need(p, "split", "torch-kron", C128, True, scheme)
    with pytest.raises(MemoryError, match="split, checkpoint"):
        evolve(p, EngineOptions(gradient="checkpoint", max_memory=need + 1))


def test_memory_estimate_follows_the_options() -> None:
    cpu = torch.device("cpu")

    def bytes_for(options: EngineOptions, grad: bool = False, device: torch.device = cpu) -> int:
        return memory_estimate(
            16, 4, shared_positions=True, requires_grad=grad, options=options, device=device
        )

    split = bytes_for(EngineOptions())
    assert bytes_for(EngineOptions(method="split", backend="torch-ref"), grad=True) != bytes_for(
        EngineOptions(), grad=True
    )  # each backend counts its own buffers
    assert bytes_for(EngineOptions(), device=torch.device("cuda")) < split  # complex64
    assert bytes_for(EngineOptions(method="dense", precision="single")) > split
    assert bytes_for(EngineOptions(method="krylov")) > split
    assert bytes_for(EngineOptions(gradient="checkpoint"), grad=True) > bytes_for(
        EngineOptions(), grad=True
    )
    with pytest.raises(FormatError, match="mps"):
        bytes_for(EngineOptions(), device=torch.device("mps"))
    with pytest.raises(FormatError, match="method"):
        bytes_for(EngineOptions(method="exact"))  # type: ignore[arg-type]


def test_memory_estimate_counts_the_cells_and_the_checkpoint_cap() -> None:
    cpu = torch.device("cpu")

    def bytes_for(n_cells: int, gradient: str = "checkpoint") -> int:
        return memory_estimate(
            3,
            2,
            shared_positions=True,
            requires_grad=True,
            options=EngineOptions(gradient=gradient, tol=1e-6),  # type: ignore[arg-type]
            device=cpu,
            n_cells=n_cells,
        )

    # 500 cells: past a block (32) and a piece of u (8192 entries / (3 weights x 2 x 3)).
    per_cell = 3 * 2 * 3 * _memory.U_BYTES[1] + 2 * 3 * _memory.INPUT_BYTES[1]
    assert bytes_for(1000) - bytes_for(500) == 500 * per_cell
    assert bytes_for(1000, "adjoint") - bytes_for(500, "adjoint") == 500 * per_cell
    # n_sub isn't known here: checkpointing counts the cap on its stored states.
    state = 2 * 8 * 16
    marks = bytes_for(500) - bytes_for(500, "adjoint")
    forward_blocks = _split.KronBackend(3).buffer_bytes(2, C128, 3, 32, backward=False)
    assert marks == (2 + _memory.CHECKPOINT_SLOTS) * state + forward_blocks
    evolve(chain(3), EngineOptions(gradient="checkpoint", tol=1e-6))  # a run changes nothing
    assert bytes_for(500) - bytes_for(500, "adjoint") == marks
    exact = _memory.estimate(
        3,
        2,
        shared_positions=True,
        requires_grad=True,
        method="dense",
        backend="",
        dtype=C128,
        n_cells=4,
    )
    dense = EngineOptions(method="dense")
    assert (
        memory_estimate(
            3, 2, shared_positions=True, requires_grad=True, options=dense, device=cpu, n_cells=4
        )
        == exact
    )


def test_the_cuda_peak_memory_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d: calls.append("reset"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 1234)
    cuda = torch.device("cuda")
    _engine._reset_peak(cuda)
    assert _engine._peak(cuda) == 1234
    assert calls == ["reset"]
    _engine._reset_peak(torch.device("cpu"))
    assert _engine._peak(torch.device("cpu")) is None
    assert calls == ["reset"]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: calls.append("sync"))
    _engine._sync(cuda)  # a probe's time waits for its run
    _engine._sync(torch.device("cpu"))
    assert calls == ["reset", "sync"]


def long_run(atoms: int = 2, cells: int = 3000) -> Problem:
    """Thousands of 1 ns cells at small N: complex64's rounding outgrows its truncation."""
    g = torch.Generator().manual_seed(11)
    grid = torch.stack([5.5 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    return Problem(
        dt=0.001,
        omega=4 + 8 * torch.rand(1, cells, atoms, generator=g, dtype=F64),
        phase=torch.rand(1, cells, generator=g, dtype=F64),
        detuning=20 * torch.rand(1, cells, atoms, generator=g, dtype=F64) - 10,
        positions=grid[None],
        c6=C6,
    )


def cuda_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """precision="auto" picks complex64, as on CUDA."""
    real = _precision.storage_dtype
    monkeypatch.setattr(
        _engine,
        "storage_dtype",
        lambda precision, device: C64 if precision == "auto" else real(precision, device),
    )


# split: 3,000 cells; krylov (a Python loop per cell): 300 cells and a tighter tol.
RUNS = {"split": (3000, 1e-4), "krylov": (300, 2e-6)}


@pytest.mark.parametrize("method", ["split", "krylov"])
def test_a_long_single_run_reports_its_rounding(method: str) -> None:
    cells, tol = RUNS[method]
    p = long_run(cells=cells)
    exact = evolve(p, EngineOptions(method="dense")).state
    options = EngineOptions(method=method, precision="single", tol=tol)  # type: ignore[arg-type]
    with pytest.warns(UserWarning, match="is above tol") as caught:
        single = evolve(p, options)
    info = single.info
    assert info.dtype == "complex64"
    # The run goes on past tol and warns. Since 0.2.0 the front end refuses a tol below
    # complex64's floor (ENG_TOL_SINGLE); the engine's warning is a plain UserWarning, no
    # deprecation.
    [warning] = caught
    assert type(warning.message) is UserWarning
    assert warning.filename == __file__  # at the caller's frame
    unit = "steps" if method == "split" else "cells"
    plain = (
        f"the error estimate ({info.error_estimate:.2e}) is above tol ({tol:g}): complex64's"
        f" rounding over {_count(info, p):,} {unit}; the result isn't shown to meet tol; use"
        " precision='double' or a larger tol"
    )
    assert str(warning.message) == plain
    # A call that bypassed ENG_TOL_SINGLE (unverified=: the front end's gate holds the code)
    # says so, still as a UserWarning.
    bypassed = Accepted(frozenset({"ENG_TOL_SINGLE"}))
    with pytest.warns(UserWarning, match="is above tol") as caught:
        evolve(p, options, bypassed)
    [warning] = caught
    assert type(warning.message) is UserWarning
    assert warning.filename == __file__
    assert str(warning.message) == plain + (
        " (ENG_TOL_SINGLE, refused below complex64's floor, was bypassed with unverified=)"
    )
    assert info.error_estimate is not None
    actual = float((single.state.to(C128) - exact).norm())
    assert actual <= 1.1 * info.error_estimate
    assert info.error_estimate > tol  # explicit single: kept, and said so
    assert any(
        n.startswith("complex64's rounding over") and "using double" not in n for n in info.notes
    )


@pytest.mark.parametrize("method", ["split", "krylov"])
def test_auto_moves_to_double_when_single_cannot_meet_tol(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    cuda_policy(monkeypatch)
    cells, tol = RUNS[method]
    p = long_run(cells=cells)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        evolution = evolve(p, EngineOptions(method=method, tol=tol))  # type: ignore[arg-type]
    assert caught == []  # moved to double, which meets tol: no warning
    info = evolution.info
    assert info.dtype == "complex128"
    assert evolution.state.dtype == C128
    assert any(n.endswith("; using double") for n in info.notes)
    assert info.error_estimate is not None
    assert info.error_estimate <= tol
    exact = evolve(p, EngineOptions(method="dense")).state
    assert float((evolution.state - exact).norm()) <= tol


@pytest.mark.parametrize("method", ["split", "krylov"])
def test_auto_keeps_single_when_double_does_not_fit(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    cuda_policy(monkeypatch)
    cells, tol = RUNS[method]
    p = long_run(cells=cells)
    single = _engine._need(p, method, "torch-kron" if method == "split" else "", C64, False)
    options = EngineOptions(method=method, tol=tol, max_memory=single + 1)  # type: ignore[arg-type]
    with pytest.warns(UserWarning, match="is above tol") as caught:
        info = evolve(p, options).info
    assert info.dtype == "complex64"
    assert not any("using double" in n for n in info.notes)
    assert any(n.startswith("complex64's rounding over") for n in info.notes)
    # auto doesn't keep tol when complex128 doesn't fit (plan M11): it goes on, and warns.
    [warning] = caught
    assert type(warning.message) is UserWarning  # not a refusal to come: auto isn't refused
    assert warning.filename == __file__
    assert str(warning.message).startswith(
        f"the error estimate ({info.error_estimate:.2e}) is above tol ({tol:g}): complex64's"
    )
    assert str(warning.message).endswith(
        "; the result isn't shown to meet tol; complex128 doesn't fit max_memory; use a larger"
        " max_memory or a larger tol"
    )


@pytest.mark.parametrize("tol", [None, 1e-4])  # the default, and the same tol given
def test_a_short_single_run_meets_tol_without_notes(tol: float | None) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = evolve(chain(3, cells=20), EngineOptions(precision="single", tol=tol)).info
    assert caught == []  # tol met: no warning
    assert info.error_estimate is not None
    assert info.error_estimate <= 1e-4
    assert not any("rounding" in n for n in info.notes)


def _count(info: Any, p: Problem) -> int:
    """The steps (split) or cells (krylov) a run's rounding note and warning count."""
    if info.method == "krylov":
        return p.n_cells
    scheme = _split.FOURTH if info.order == 4 else _split.STRANG
    return int(info.n_sub) * scheme.stages * p.n_cells


def test_single_with_the_default_tol_warns_without_naming_a_refusal() -> None:
    # tol=None is complex64's default, 1e-4 (plan m8): past it, the run warns too. Only an
    # explicit tol is planned to be refused, so this one is a plain UserWarning.
    p = long_run(cells=RUNS["split"][0])
    with pytest.warns(UserWarning, match="is above tol") as caught:
        info = evolve(p, EngineOptions(method="split", precision="single")).info
    [warning] = caught
    assert type(warning.message) is UserWarning
    assert info.error_estimate is not None
    assert info.error_estimate > 1e-4
    assert str(warning.message) == (
        f"the error estimate ({info.error_estimate:.2e}) is above tol (0.0001): complex64's"
        f" rounding over {_count(info, p):,} steps; the result isn't shown to meet tol; use"
        " precision='double' or a larger tol"
    )
    assert any(n.startswith("complex64's rounding over") for n in info.notes)


@pytest.mark.parametrize("method", ["split", "density_matrix"])
def test_double_past_its_rounding_floor_warns(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    # complex128 can end above tol too (its rounding floor): a rounding rate no run can get
    # under stands in for it. Neither run moves anywhere: it warns, beside its note.
    monkeypatch.setattr(_split, "rounding_rate", lambda *args, **kwargs: 1.0)
    options = EngineOptions(method=method, precision="double", tol=1e-6)  # type: ignore[arg-type]
    with pytest.warns(UserWarning, match="is above tol") as caught:
        info = evolve(chain(2, cells=4, batch=1), options).info
    [warning] = caught
    assert type(warning.message) is UserWarning
    assert warning.filename == __file__
    assert info.dtype == "complex128"
    assert info.error_estimate is not None
    assert info.error_estimate > 1e-6
    message = str(warning.message)
    assert message.startswith(f"the error estimate ({info.error_estimate:.2e}) is above tol")
    assert message.endswith("; the result isn't shown to meet tol; use a larger tol")
    assert any(n.startswith("complex128's rounding over") for n in info.notes)


def corner(atoms: int, cells: int, dt: float, seed: int) -> Problem:
    """The κ check's corner (from our κ benchmark): Ω at the device's limit on a chain at 4 µm,
    sub-ns substeps and a random initial state, where complex64's rounding is most of the
    error and `torch-ref`'s ran furthest above `torch-kron`'s κ."""
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, cells, dtype=F64)
    detuning = (4 * math.pi * torch.cos(2 * math.pi * t))[None, :, None].expand(1, cells, atoms)
    start = torch.randn(1, 2**atoms, generator=g, dtype=C128)
    grid = torch.stack([4.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    return Problem(
        dt=dt,
        omega=torch.full((1, cells, atoms), 5 * math.pi, dtype=F64),
        phase=torch.zeros(1, cells, dtype=F64),
        detuning=detuning.contiguous(),
        positions=grid[None],
        c6=C6,
        initial=start / start.norm(),
    )


# (order, N, cells, dt, seed, tol), each tol out of complex64's reach. Under torch-kron's κ, the
# Strang cases' estimates were 1.21x and 1.19x under the actual error (n_sub 14 and 16); the
# fourth-order one was 1.56x under (n_sub 3), and claimed tol met with the actual error above it.
CORNERS = [
    (2, 4, 300, 5e-4, 8, 1.5e-6),
    (2, 6, 300, 4.896e-4, 4, 1.5e-6),
    (4, 8, 30, 1e-3, 1, 2e-5),
]


@pytest.mark.parametrize(("order", "atoms", "cells", "dt", "seed", "tol"), CORNERS)
def test_torch_ref_single_estimates_cover_its_rounding(
    monkeypatch: pytest.MonkeyPatch,
    order: int,
    atoms: int,
    cells: int,
    dt: float,
    seed: int,
    tol: float,
) -> None:
    # Where rounding is most of the error, the estimate is mostly the rounding term.
    monkeypatch.setattr(_engine, "ORDERS", (order,))
    p = corner(atoms, cells, dt, seed)
    options = EngineOptions(method="split", backend="torch-ref", precision="single", tol=tol)
    with pytest.warns(UserWarning, match="is above tol") as caught:
        single = evolve(p, options)
    assert [type(w.message) for w in caught] == [UserWarning]
    info = single.info
    assert (info.backend, info.dtype, info.order) == ("torch-ref", "complex64", order)
    assert info.error_estimate is not None
    exact = evolve(p, EngineOptions(method="dense")).state
    actual = float((single.state.to(C128) - exact).norm())
    assert actual <= info.error_estimate
    assert info.error_estimate > tol  # out of reach, and said so
    assert any(n.startswith("complex64's rounding over") for n in info.notes)


def test_the_order_follows_the_cost() -> None:
    loose = evolve(chain(3), EngineOptions(tol=1e-3)).info
    assert any(n.startswith("order 2 (Strang)") for n in loose.notes)
    tight = evolve(chain(3), EngineOptions(tol=1e-9)).info
    assert any(n.startswith("order 4 (Blanes-Moan S6)") for n in tight.notes)


@pytest.mark.parametrize("orders", [(2,), (4,)])
def test_the_orders_can_be_restricted(
    monkeypatch: pytest.MonkeyPatch, orders: tuple[int, ...]
) -> None:
    monkeypatch.setattr(_engine, "ORDERS", orders)
    p = chain(3, cells=10)
    evolution = evolve(p, EngineOptions(tol=1e-9))
    assert any(n.startswith(f"order {orders[0]} ") for n in evolution.info.notes)
    exact = evolve(p, EngineOptions(method="dense")).state
    assert torch.allclose(evolution.state, exact, atol=1e-8)


def test_an_untrusted_pair_doubles_until_it_is_trusted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_split, "ASYMPTOTIC", 1e-6)  # the first pairs count as untrusted
    p = chain(3, cells=20)
    evolution = evolve(p, EngineOptions(tol=1e-5))
    info = evolution.info
    ns = [q.n for q in info.probes]
    assert ns[2] == 2 * ns[1]  # doubled, reusing the fine run
    exact = evolve(p, EngineOptions(method="dense")).state
    assert info.error_estimate is not None
    worst_row = float((evolution.state - exact).norm(dim=-1).max())  # the estimate is per row
    assert worst_row <= info.error_estimate <= 1e-5


def test_auto_takes_krylov_in_single_for_many_atoms(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda_policy(monkeypatch)
    monkeypatch.setattr(_engine, "KRYLOV_SINGLE_FROM", 2)  # the GPU rule starts at N = 20
    p = long_run(cells=300)
    evolution = evolve(p, EngineOptions(tol=2e-5))  # split's rounding alone is 2.5e-5 a layer
    info = evolution.info
    assert (info.method, info.dtype) == ("krylov", "complex64")
    assert any(n.endswith("; using krylov in complex64") for n in info.notes)
    exact = evolve(p, EngineOptions(method="dense")).state
    assert info.error_estimate is not None
    assert float((evolution.state.to(C128) - exact).norm()) <= info.error_estimate
    # Krylov's vectors fit the capacity but not the free memory, which `_fits` would refuse
    # them against: split moves to double instead.
    real = _engine._need

    def need(problem: Problem, method: str, *args: object) -> int:
        return 1 << 41 if method == "krylov" else real(problem, method, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(_engine, "_need", need)
    monkeypatch.setattr(_memory, "capacity", lambda device: 1 << 42)
    monkeypatch.setattr(_memory, "default_max_memory", lambda device: 1 << 40)
    info = evolve(p, EngineOptions(tol=2e-5)).info
    assert (info.method, info.dtype) == ("split", "complex128")
    assert any(n.endswith("; using double") for n in info.notes)


def test_auto_on_cuda_takes_a_tol_only_double_can_reach(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda_policy(monkeypatch)
    p = chain(3, cells=10)
    evolution = evolve(p, EngineOptions(tol=1e-9))  # below complex64's floor, 1.2e-6
    info = evolution.info
    assert info.dtype == "complex128"
    assert any(n.endswith("; using double") for n in info.notes)
    assert info.error_estimate is not None
    assert info.error_estimate <= 1e-9
    exact = evolve(p, EngineOptions(method="dense")).state
    assert float((evolution.state - exact).norm(dim=-1).max()) <= 1e-9
    with pytest.raises(FormatError, match=r"at least 1\.2e-06 in complex64"):
        evolve(p, EngineOptions(precision="single", tol=1e-9))
    with pytest.raises(FormatError, match="in complex128"):
        evolve(p, EngineOptions(tol=1e-16))


def test_the_fallbacks_weigh_the_free_memory_that_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda_policy(monkeypatch)
    cells, tol = RUNS["split"]
    p = long_run(cells=cells)
    fourth = _split.FOURTH
    double = _engine._need(p, "split", "torch-kron", C128, False, fourth)
    monkeypatch.setattr(_memory, "capacity", lambda device: 1 << 40)
    seen = []
    for free in (double + 1, 1 << 40):
        monkeypatch.setattr(_memory, "default_max_memory", lambda device, free=free: free)
        evolution = evolve(p, EngineOptions(method="split", tol=tol))
        info = evolution.info
        seen.append((info.dtype, info.n_sub, info.notes, evolution.state))
    assert seen[0][0] == "complex128"  # complex64 can't meet tol over 3,000 cells
    assert seen[0][:3] == seen[1][:3]
    assert torch.equal(seen[0][3], seen[1][3])
    # Too little free memory for the double, even with Strang: complex64 is kept, and said so,
    # where the double would have been refused (`_fits` weighs the same budget).
    strang = _engine._need(p, "split", "torch-kron", C128, False)
    assert _engine._need(p, "split", "torch-kron", C64, False) < strang
    monkeypatch.setattr(_memory, "default_max_memory", lambda device: strang - 1)
    with pytest.warns(UserWarning, match="complex128 doesn't fit max_memory"):
        info = evolve(p, EngineOptions(method="split", tol=tol)).info
    assert info.dtype == "complex64"
    assert not any("using double" in n for n in info.notes)
    assert any(n.startswith("complex64's rounding over") for n in info.notes)


def test_the_budget_on_cuda_is_the_free_memory_and_the_capacity_the_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Properties:
        total_memory = 10_000

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: Properties())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1_000, 10_000))
    budget = _engine._Memory.of(EngineOptions(), torch.device("cuda"))
    assert (budget.limit, budget.capacity) == (800, 8_000)  # the first refuses and chooses


def test_the_checkpoint_slots_follow_the_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    p = chain(3, cells=30, grad=True)
    runs: list[_adjoint.Run] = []
    real = _adjoint.SplitFunction.apply

    def spy(u: torch.Tensor, initial: torch.Tensor | None, run: _adjoint.Run) -> torch.Tensor:
        runs.append(run)
        state: torch.Tensor = real(u, initial, run)  # type: ignore[no-untyped-call,unused-ignore]
        return state

    monkeypatch.setattr(_adjoint.SplitFunction, "apply", spy)
    order = evolve(p, EngineOptions(gradient="checkpoint")).info.order
    assert runs[-1].slots == _memory.CHECKPOINT_SLOTS
    scheme = _split.FOURTH if order == 4 else _split.STRANG
    adjoint = _memory.estimate(
        3,
        2,
        shared_positions=True,
        requires_grad=True,
        method="split",
        backend="torch-kron",
        dtype=C128,
        n_cells=30,
        phase_arrays=len(scheme.phase_weights),
        rotation_weights=len(scheme.rotation_weights),
    )
    state = 2 * 8 * 16
    monkeypatch.setattr(_memory, "capacity", lambda device: adjoint + 10 * state)
    monkeypatch.setattr(_memory, "default_max_memory", lambda device: adjoint)
    with pytest.raises(MemoryError):  # 10 slots fit the capacity, not the free memory
        evolve(p, EngineOptions(gradient="checkpoint"))
    monkeypatch.setattr(_memory, "default_max_memory", lambda device: 1 << 40)
    evolution = evolve(p, EngineOptions(gradient="checkpoint"))
    assert runs[-1].slots == 10
    torch.autograd.grad((evolution.state.abs() ** 2)[:, 1:].sum(), [p.omega])
    assert evolution.info.gradient_mode == "checkpoint"


def test_a_gradient_run_takes_the_smallest_n_sub(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    real = _split.control

    def spy(**kw: object) -> _split.Choice:
        seen.append(bool(kw["smallest"]))
        return real(**kw)  # type: ignore[arg-type]

    monkeypatch.setattr(_split, "control", spy)
    evolve(chain(3, grad=True), EngineOptions(tol=1e-7))
    assert seen == [True]  # its backward pays for every step
    evolve(chain(3), EngineOptions(tol=1e-7))
    assert seen == [True, False]  # a forward run keeps the more accurate run of the pair


def recorded_seconds(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    seconds: list[float] = []
    real = _split.control

    def spy(**kw: object) -> _split.Choice:
        choice = real(**kw)  # type: ignore[arg-type]
        seconds.append(choice.seconds)
        return choice

    monkeypatch.setattr(_split, "control", spy)
    return seconds


def test_the_estimate_seconds_include_the_complex64_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda_policy(monkeypatch)
    seconds = recorded_seconds(monkeypatch)
    cells, tol = RUNS["split"]
    info = evolve(long_run(cells=cells), EngineOptions(method="split", tol=tol)).info
    assert info.dtype == "complex128"
    assert len(seconds) == 2  # complex64's control, then complex128's
    assert {q.dtype for q in info.probes} == {"complex64", "complex128"}
    kept = info.probes[-1]  # the kept run is the forward, not the error control
    assert kept.n == info.n_sub
    assert info.estimate_seconds == pytest.approx(sum(seconds) - kept.seconds, rel=1e-12)
    seconds.clear()
    monkeypatch.setattr(_engine, "KRYLOV_SINGLE_FROM", 2)
    info = evolve(long_run(cells=300), EngineOptions(tol=2e-5)).info
    assert info.method == "krylov"
    assert seconds
    assert info.probes  # the split attempt's runs, none of them kept
    assert info.estimate_seconds == pytest.approx(sum(seconds), rel=1e-12)


def test_order_4_falls_back_to_strang_when_only_strang_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = chain(3, cells=10)
    assert evolve(p, EngineOptions(tol=1e-9)).info.order == 4  # order 4's ground
    exact = evolve(p, EngineOptions(method="dense")).state  # before the budget shrinks
    fourth = _engine._need(p, "split", "torch-kron", C128, False, _split.FOURTH)
    strang = _engine._need(p, "split", "torch-kron", C128, False)
    assert strang < fourth
    # The choice weighs the budget that refuses (here the free memory, not the capacity).
    monkeypatch.setattr(_memory, "capacity", lambda device: 1 << 40)
    monkeypatch.setattr(_memory, "default_max_memory", lambda device: fourth - 1)
    evolution = evolve(p, EngineOptions(tol=1e-9))
    info = evolution.info
    assert info.order == 2
    assert any(n.startswith("order 2 (Strang): order 4 would need about") for n in info.notes)
    assert info.error_estimate is not None
    assert float((evolution.state - exact).norm(dim=-1).max()) <= info.error_estimate <= 1e-9
    monkeypatch.setattr(_memory, "default_max_memory", lambda device: strang - 1)
    with pytest.raises(MemoryError, match="needs about"):
        evolve(p, EngineOptions(tol=1e-9))


@pytest.mark.parametrize("grad", [False, True])
def test_given_n_sub_and_order_take_the_same_steps_without_error_control(grad: bool) -> None:
    p = chain(3, cells=6, grad=grad)
    first = evolve(p, EngineOptions(tol=1e-8))
    options = _engine.repeat(EngineOptions(tol=1e-8), first.info)
    assert (options.method, options.backend, options.precision) == ("split", CPU_SPLIT, "double")
    assert (options.n_sub, options.order) == (first.info.n_sub, first.info.order)
    again = evolve(p, options)
    assert torch.equal(again.state, first.state)
    info = again.info
    assert (info.n_sub, info.order) == (first.info.n_sub, first.info.order)
    assert (info.error_estimate, info.re_estimated, info.probes) == (None, False, ())
    assert info.estimate_seconds == 0.0
    assert f"n_sub {info.n_sub} given: no error control" in info.notes[0]
    if grad:
        (g,) = torch.autograd.grad((first.state.abs() ** 2)[:, 1:].sum(), [p.omega])
        (h,) = torch.autograd.grad((again.state.abs() ** 2)[:, 1:].sum(), [p.omega])
        assert torch.equal(g, h)


def test_repeat_pins_only_a_split_run() -> None:
    options = EngineOptions(tol=1e-5)
    for method in ("dense", "krylov"):
        info = evolve(chain(2), EngineOptions(method=method)).info
        assert _engine.repeat(options, info) is options
    single = evolve(chain(2), EngineOptions(method="split", precision="single")).info
    assert _engine.repeat(options, single).precision == "single"


def test_auto_takes_krylov_once_the_probes_outgrow_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = chain(3)
    plain = evolve(p, EngineOptions(tol=1e-6)).info
    ns = [q.n for q in plain.probes]
    assert plain.order == 2
    assert len(ns) == 3  # the first pair misses tol, and the next one reuses its fine run
    monkeypatch.setattr(_engine, "N_SUB_MAX", {"cpu": ns[1]})  # room for the first pair only
    evolution = evolve(p, EngineOptions(tol=1e-6))
    info = evolution.info
    assert info.method == "krylov"
    assert [q.n for q in info.probes] == ns[:2]
    assert f"method auto: krylov, since split would need about {ns[2]} layers a cell" in " ".join(
        info.notes
    )
    exact = evolve(p, EngineOptions(method="dense")).state
    assert torch.allclose(evolution.state, exact, atol=1e-6)


def test_the_order_weighs_the_probes_and_a_gradient_runs_backward() -> None:
    # Forward: the first pair's layers, Strang's (6 + 11) against order 4's (1 + 2)·6. With a
    # gradient, the kept run's too, BACKWARD times: order 4 keeps its coarse run (1 substep,
    # 6 layers), where Strang keeps 11.
    forward = evolve(chain(2, cells=50), EngineOptions(tol=1e-6)).info
    assert forward.order == 2
    assert forward.notes[1] == (
        "order 2 (Strang): guessed 11 substeps a cell, 17 rotation layers with its probes,"
        " against order 4's 18"
    )
    evolution = evolve(chain(2, cells=50, grad=True), EngineOptions(tol=1e-6))
    info = evolution.info
    assert (info.order, info.n_sub) == (4, 1)
    assert info.notes[1] == (
        "order 4 (Blanes-Moan S6): guessed 1 substeps a cell, 36 rotation layers with its"
        " probes and backward, against order 2's 50"
    )
    exact = evolve(chain(2, cells=50), EngineOptions(method="dense")).state
    assert info.error_estimate is not None
    assert float((evolution.state.detach() - exact).norm(dim=-1).max()) <= info.error_estimate


def test_given_n_sub_takes_no_tol_and_says_when_it_is_below_the_angle_floor() -> None:
    p = chain(3, cells=6)
    with pytest.raises(FormatError, match="no error control meets a tol"):
        evolve(p, EngineOptions(n_sub=2, order=2, tol=1e-6))
    first = evolve(p, EngineOptions(tol=1e-8)).info
    assert _engine.repeat(EngineOptions(tol=1e-8), first).tol is None
    strong = evolve(hard_chain(), EngineOptions(n_sub=1, order=2)).info
    assert any(n.startswith("n_sub 1 is below the ") for n in strong.notes)
    assert not any(
        "is below the" in n for n in evolve(p, EngineOptions(n_sub=9, order=2)).info.notes
    )


def hard_chain() -> Problem:
    """Two atoms at 3 µm: the local field, 7.4e3 rad/µs, wants 30 substeps of 4 ns."""
    p = chain(2, cells=2, batch=1)
    positions = torch.tensor([[[0.0, 0.0], [3.0, 0.0]]], dtype=F64)
    return Problem(p.dt, p.omega, p.phase, p.detuning, positions, C6)
