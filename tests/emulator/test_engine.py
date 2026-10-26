"""`evolve` and `memory_estimate`: option checks, the automatic choices and what they report."""

import pytest
import torch

from cosmiq._errors import FormatError
from cosmiq.emulator import _engine, _memory, _precision, _split, _triton
from cosmiq.emulator._contracts import EngineOptions, Problem
from cosmiq.emulator._engine import evolve, memory_estimate

F64, C64, C128 = torch.float64, torch.complex64, torch.complex128
C6 = 5420158.53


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


def test_gradient_none_and_krylov_are_fine_without_autograd() -> None:
    p = chain(3, grad=True)
    with torch.no_grad():
        plain = evolve(p, EngineOptions(gradient="none", tol=1e-8))
        krylov = evolve(p, EngineOptions(method="krylov", tol=1e-8))
    assert not plain.state.requires_grad
    assert torch.allclose(plain.state, krylov.state, atol=1e-7)


def test_dense_reports_itself() -> None:
    evolution = evolve(chain(3), EngineOptions(method="dense", precision="single"))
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
    assert (first.method, first.backend, first.dtype) == ("split", "torch-kron", "complex128")
    assert first.n_sub is not None
    assert first.error_estimate is not None
    assert first.error_estimate <= 1e-6
    assert first.re_estimated
    assert first.estimate_seconds > 0.0
    assert first.notes[0] == "precision auto: complex128 on cpu"
    assert first.notes[1].startswith("order ")
    assert first.notes[2].startswith("n_sub estimated: probe pair at ")
    assert first.notes[3].startswith("method auto: split (")
    assert first.notes[4] == "backend auto: torch-kron (triton off: no CUDA)"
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
    p = chain(3)
    options = EngineOptions(tol=1e-9)
    need = memory_estimate(
        3, 2, shared_positions=True, requires_grad=False, options=options, device=p.omega.device
    )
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
    )
    with pytest.raises(MemoryError, match="split, checkpoint"):
        evolve(p, EngineOptions(gradient="checkpoint", max_memory=need + 1))


def test_memory_estimate_follows_the_options() -> None:
    cpu = torch.device("cpu")

    def bytes_for(options: EngineOptions, grad: bool = False, device: torch.device = cpu) -> int:
        return memory_estimate(
            10, 4, shared_positions=True, requires_grad=grad, options=options, device=device
        )

    split = bytes_for(EngineOptions())
    assert bytes_for(EngineOptions(method="split", backend="torch-ref")) > split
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


def test_memory_estimate_sizes_checkpoints_from_n_cells() -> None:
    cpu, options = torch.device("cpu"), EngineOptions(gradient="checkpoint", tol=1e-6)

    def bytes_for(n_cells: int | None, batch: int = 2) -> int:
        return memory_estimate(
            3,
            batch,
            shared_positions=True,
            requires_grad=True,
            options=options,
            device=cpu,
            n_cells=n_cells,
        )

    state = 2 * 8 * 16
    base = bytes_for(None) - _memory.checkpoint_states(None) * state
    assert bytes_for(4) == base + _memory.checkpoint_states(4 * _engine.ASSUMED_N_SUB) * state
    evolve(chain(3), options)  # nothing a run does changes the estimate
    assert bytes_for(4) == base + _memory.checkpoint_states(4 * _engine.ASSUMED_N_SUB) * state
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
    single = evolve(p, EngineOptions(method=method, precision="single", tol=tol))  # type: ignore[arg-type]
    info = single.info
    assert info.dtype == "complex64"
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
    evolution = evolve(p, EngineOptions(method=method, tol=tol))  # type: ignore[arg-type]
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
    info = evolve(p, EngineOptions(method=method, tol=tol, max_memory=single + 1)).info  # type: ignore[arg-type]
    assert info.dtype == "complex64"
    assert not any("using double" in n for n in info.notes)
    assert any(n.startswith("complex64's rounding over") for n in info.notes)


def test_a_short_single_run_meets_tol_without_notes() -> None:
    info = evolve(chain(3, cells=20), EngineOptions(precision="single")).info
    assert info.error_estimate is not None
    assert info.error_estimate <= 1e-4
    assert not any("rounding" in n for n in info.notes)


def strong_run(cells: int = 200) -> Problem:
    """A 4-atom chain at 5.5 µm on 5 ns cells: Strang's first probe pair isn't asymptotic."""
    g = torch.Generator().manual_seed(21)
    grid = torch.stack([5.5 * torch.arange(4, dtype=F64), torch.zeros(4, dtype=F64)], 1)
    return Problem(
        dt=0.005,
        omega=4 + 8 * torch.rand(1, cells, 4, generator=g, dtype=F64),
        phase=torch.zeros(1, cells, dtype=F64),
        detuning=40 * torch.rand(1, cells, 4, generator=g, dtype=F64) - 20,
        positions=grid[None],
        c6=C6,
    )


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


def test_a_strang_quick_look_is_settled_before_strang_can_win(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_split, "ASYMPTOTIC", 1e-3)  # Strang's first pair (4e-3) isn't settled
    p = strong_run()
    chosen = evolve(p, EngineOptions(tol=1e-6)).info
    assert any(n.startswith("order 4") for n in chosen.notes)
    monkeypatch.setattr(_engine, "_better", lambda *args: False)  # as if Strang were cheaper
    strang = evolve(p, EngineOptions(tol=1e-6))
    assert any(
        n.startswith("order 2 (Strang): n_sub") and "against order 4" in n
        for n in strang.info.notes
    )
    exact = evolve(p, EngineOptions(method="dense")).state
    assert float((strang.state - exact).norm()) <= 1e-6


def test_an_unsettled_cheap_strang_is_settled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_split, "ASYMPTOTIC", 0.0)  # every first pair counts as unsettled
    p = chain(3, cells=20)
    evolution = evolve(p, EngineOptions(tol=1e-5))
    info = evolution.info
    assert info.notes[1].startswith("order 2 (Strang)")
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


def test_better_meets_first_then_cost_then_error() -> None:
    def choice(n_sub: int, error: float, meets: bool) -> _split.Choice:
        return _split.Choice(n_sub, error, 0.0, None, 1, meets)

    strang, fourth = _split.STRANG, _split.FOURTH
    assert _engine._better(choice(9, 1e-3, True), fourth, choice(5, 1e-5, False), strang)
    assert not _engine._better(choice(2, 1e-7, True), fourth, choice(11, 1e-7, True), strang)
    assert _engine._better(choice(1, 1e-7, True), fourth, choice(7, 1e-7, True), strang)
    assert _engine._better(choice(1, 1e-3, False), fourth, choice(7, 2e-3, False), strang)
