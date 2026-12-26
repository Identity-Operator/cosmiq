"""`krylov` on the engine (`_rust_krylov`, rust/src/kry.rs) against the torch path, the same
algorithm: thresholds written before the first run (step 4 plan; brief "paths" §1).

- states within `STATE_REL` (relative 2-norm per row) of the torch path's;
- error estimates within `ESTIMATE_REL` (relative);
- the same pieces per cell;
- the same bits at 1 and 4 threads;
- the tridiagonal exponential within `tail_abs` of an exact (mpmath) reference.

**Revision after run 1** (2026-12-25, rust4-paths). Run 1 passed every rule but the estimates'
(9 of 9 cases failed it: |ΔE| from 7.1e-19 to 2.5e-14 on E from 1.6e-16 to 4.9e-10, relative
from 2.1e-4 to 2.3). The cause is the reference, not the engine: the torch path reads the
estimate's factor [e^{-i·h·T}·e₁]_m off torch's eigh, whose entries are accurate to about eps
in absolute terms (`tail_abs`, which both passed), while at a stop that entry is about 1e-12
or smaller, so the torch path's own estimate carries a relative rounding noise of 1e-4 and
more: no two evaluations of it can agree to 1e-9. The fix: the engine evaluates the entry to a
few eps relative to its size (kry.rs `tri_exp`, checked below at `TAIL_REL` against mpmath),
and the rule `ESTIMATE_REL` = 1e-9, unchanged, now holds the engine's estimate against the
torch path's own Lanczos with the exact entry (mpmath, `exact`): the same algorithm without
the eigh's rounding. States and pieces are still held against the plain torch path, as in run 1.

**Revision after run 2** (2026-12-25). Run 2 passed `ESTIMATE_REL` in every case whose rows
keep a residual β_m well above rounding, and failed it in the three whose estimate sits at the
residual's own rounding floor: two atoms (D = 4: the Krylov space is the whole space, β_m is
rounding), and rows that are eigenstates (no drive), where β_m ≈ eps·‖H‖ (E 1.6e-16 against
1.6e-16, 4.2e-15 against 2.3e-15; with no drive and φ ≠ 0, 8.4e-13 against the rounding term
alone, 1.2e-15). The cause is again the test: β_m = ‖w‖ after the orthogonalisation is accurate
to about eps·‖H‖·β₀ in absolute terms, so where it is that small the estimate is rounding in
both paths; the engine's phase frame (it holds e^{-iφ·|x|}·ψ) rounds a basis state's amplitude
by an ulp, where torch's path keeps it exact. The fix: those cases (`AT_FLOOR`) are held to
the floor, not to a relative rule: both estimates within `floor` of the rounding term, n_exp
exponentials times 8·eps·max(β₀·‖H‖) (‖H‖ by Gershgorin per cell). The other cases keep
`ESTIMATE_REL`, unchanged.
"""

from collections.abc import Callable, Iterator
from typing import Any

import mpmath  # type: ignore[import-untyped,unused-ignore]
import numpy as np
import numpy.typing as npt
import pytest
import torch

from cosmiq import _rs
from cosmiq.emulator import _krylov, _rust
from cosmiq.emulator._contracts import EngineOptions, Problem
from cosmiq.emulator._dense import evolve_dense, initial_state
from cosmiq.emulator._engine import evolve
from cosmiq.emulator._hamiltonian import bit_sum, interaction_diagonal
from cosmiq.emulator._krylov import evolve_krylov
from cosmiq.emulator._precision import KRYLOV_ROUNDING, rounding_error
from emulator.test_krylov import chain

F64, C64, C128 = torch.float64, torch.complex64, torch.complex128
STATE_REL = 1e-12
ESTIMATE_REL = 1e-9
TAIL_REL = 1e-11
"""The engine's e^{-i·h·T}·e₁, relative to each entry's own size, where the entries decay along
the band (|exact| <= 1e-3: the regime of a Lanczos stop), for h·‖T‖ <= 8 (its Taylor path)."""
EPS = float(np.finfo(np.float64).eps)


def tail_abs(m: int, ht: float) -> float:
    """The bound on |y - y_exact| per component of y = e^{-i·h·T}·e₁ (T m by m, ht = h·‖T‖):
    an eigensolver that is backward stable gives the exact decomposition of T + E with ‖E‖ of
    order m·eps·‖T‖, which moves f(T) = e^{-i·h·T} by at most h·‖E‖, and forming V·e^{-i·h·Λ}·V^T·e₁
    from orthonormal columns adds a few eps per component: 4·m·eps·(1 + h·‖T‖)."""
    return 4 * m * EPS * (1 + ht)


def run(
    p: Problem, native: bool, tol: float = 1e-10, dtype: torch.dtype = C128
) -> tuple[torch.Tensor, float, list[int]]:
    pieces: list[int] = []
    v = interaction_diagonal(p.positions, p.c6)
    state, error = evolve_krylov(p, v, dtype, tol, native=native, pieces=pieces)
    return state, error, pieces


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """The largest row's ‖a - b‖₂/‖b‖₂ (0 for two zero rows)."""
    diff = torch.linalg.vector_norm(a - b, dim=-1)
    norm = torch.linalg.vector_norm(b, dim=-1).clamp_min(1e-300)
    return float((diff / norm).max())


def exact_exp_tridiagonal(
    alphas: list[torch.Tensor], betas: list[torch.Tensor], h: float
) -> torch.Tensor:
    """`_krylov._exp_tridiagonal` exactly: every row's e^{-i·h·T}·e₁ at 60 digits (mpmath)."""
    rows = [
        exact_tail([float(a[b]) for a in alphas], [float(x[b]) for x in betas], h, digits=60)
        for b in range(alphas[0].shape[0])
    ]
    return torch.tensor(np.stack(rows), dtype=C128)


def exact(
    p: Problem, tol: float = 1e-10, *, monkeypatch: pytest.MonkeyPatch
) -> tuple[torch.Tensor, float, list[int]]:
    """The torch path on p with the exact tridiagonal exponential."""
    with monkeypatch.context() as m:
        m.setattr(_krylov, "_exp_tridiagonal", exact_exp_tridiagonal)
        return run(p, False, tol)


def floor(p: Problem, pieces: list[int]) -> float:
    """The estimates' rounding floor (revision after run 2): Σ over exponentials of
    8·eps·max over rows of β₀·‖H_k‖, ‖H_k‖ <= max_x |V(x) - Σᵢ Δᵢxᵢ| + Σᵢ |Ωᵢ|/2."""
    v = interaction_diagonal(p.positions, p.c6)
    beta0 = float(torch.linalg.vector_norm(initial_state(p, C128), dim=-1).max())
    total = 0.0
    for k, count in enumerate(pieces):
        diag = torch.empty(p.batch_size, 1 << p.n_atoms, dtype=F64)
        d = bit_sum(-p.detuning[:, k].detach(), diag).add(v).abs().amax(-1)
        h = float((d + p.omega[:, k].detach().abs().sum(-1) / 2).max())
        total += count * 8 * EPS * beta0 * h
    return total


def agree(
    p: Problem, monkeypatch: pytest.MonkeyPatch, tol: float = 1e-10, *, at_floor: bool = False
) -> tuple[torch.Tensor, list[int]]:
    """The engine on p against the torch path (states, pieces) and against the torch path with
    the exact tail (estimates, pieces), at the thresholds; the engine's state and pieces.
    `at_floor`: p's estimates sit at the residual's rounding floor (`AT_FLOOR`)."""
    ours, e_ours, n_ours = run(p, True, tol)
    theirs, _, n_theirs = run(p, False, tol)
    _, e_exact, n_exact = exact(p, tol, monkeypatch=monkeypatch)
    assert ours.dtype == C128
    assert rel(ours, theirs) <= STATE_REL
    assert n_ours == n_theirs == n_exact
    if at_floor:
        rounding = rounding_error(p.n_atoms, sum(n_ours), C128, KRYLOV_ROUNDING)
        bound = floor(p, n_ours)
        assert 0.0 <= e_ours - rounding <= bound
        assert 0.0 <= e_exact - rounding <= bound
    else:
        assert abs(e_ours - e_exact) <= ESTIMATE_REL * e_exact
    return ours, n_ours


def phases(p: Problem, constant: bool) -> Problem:
    """p with one laser phase for the whole run (constant) or 0 everywhere."""
    with torch.no_grad():
        if constant:
            p.phase.copy_(p.phase[:, :1].clone().expand_as(p.phase))
        else:
            p.phase.zero_()
    return p


CASES: dict[str, Callable[[], Problem]] = {
    "shared positions": lambda: chain(5, 12, 3, seed=1),
    "positions per row": lambda: chain(5, 12, 3, seed=1, per_row=True),
    "8 atoms": lambda: chain(8, 20, 2, seed=11),
    "phase 0": lambda: phases(chain(6, 10, 2, seed=12), constant=False),
    "one phase": lambda: phases(chain(6, 10, 2, seed=13), constant=True),
    "15 atoms (chunks in parallel)": lambda: chain(15, 3, 2, seed=14),
    "two atoms": lambda: chain(2, 8, 2, seed=15),
}
AT_FLOOR = {"two atoms"}
"""Cases whose estimates sit at the residual's rounding floor (D = 4: the Krylov space is the
whole space)."""


SMALL_TOLS = (1e-12, 1e-13)
"""Step 5 (brief tn §2): the torch path's tail is the engine's (`_krylov._exp_tridiagonal`), so
at small tolerances its estimates are held to the engine's at `ESTIMATE_REL` directly, its
states at `STATE_REL` and its pieces exactly; the cases at the residual's rounding floor
(`AT_FLOOR`) are left out, as in `agree`."""


@pytest.mark.parametrize("tol", SMALL_TOLS)
@pytest.mark.parametrize("name", [name for name in CASES if name not in AT_FLOOR])
def test_the_torch_path_estimates_as_the_engine_at_small_tol(name: str, tol: float) -> None:
    p = CASES[name]()
    ours, e_ours, n_ours = run(p, True, tol)
    theirs, e_theirs, n_theirs = run(p, False, tol)
    assert n_theirs == n_ours
    assert rel(theirs, ours) <= STATE_REL
    assert abs(e_theirs - e_ours) <= ESTIMATE_REL * e_ours, (e_theirs, e_ours)


@pytest.mark.parametrize("name", list(CASES))
def test_the_engine_agrees_with_the_torch_path(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    p = CASES[name]()
    state, _ = agree(p, monkeypatch, at_floor=name in AT_FLOOR)
    if p.n_atoms <= 8:
        assert torch.allclose(state, evolve_dense(p), atol=1e-9)


def test_a_hard_cell_is_split_alike(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_krylov, "M_MAX", 12)
    p = chain(4, 6, 2, seed=3, spacing=20.0)
    with torch.no_grad():
        p.omega[:, 0] *= 100.0  # about 8 rad in the first cell
        p.omega[:, 1:] = 0.0
        p.detuning[:, 1:] = 0.0
    state, pieces = agree(p, monkeypatch, tol=1e-9)
    assert pieces[0] > 1  # split
    assert pieces[-1] < pieces[0]  # then relaxed
    assert torch.allclose(state, evolve_dense(p), atol=1e-8)


def test_rows_stop_on_their_own_and_a_zero_row_stays_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial = torch.zeros(4, 8, dtype=C128)
    initial[0, 5] = 1.0
    initial[2] = torch.full((8,), 8**-0.5, dtype=C128)
    initial[3, 1] = 0.3  # with 0.4i below: a row of norm 0.5, β₀ in the estimate
    initial[3, 6] = torch.tensor(0.4j, dtype=C128)
    p = chain(3, 4, 4, seed=5, initial=initial)
    with torch.no_grad():
        p.omega[0] = 0.0
    state, _ = agree(p, monkeypatch, at_floor=True)  # row 0 is an eigenstate
    assert torch.equal(state[1], torch.zeros(8, dtype=C128))
    assert torch.allclose(state, evolve_dense(p), atol=1e-10)


def test_the_estimate_carries_the_rounding_over_every_exponential() -> None:
    # No drive and a basis state: every cell stops at once with no truncation, and the
    # residual is at its rounding floor (after the first cell the amplitude is a rounded unit
    # complex number, so |v₀|² = 1 only to an ulp, in either path: run 3 gave 5.9e-13 on the
    # engine and 7.8e-13 on torch's path at φ = 0): the estimate is the rounding term plus at
    # most the floor, at the run's φ and at φ = 0.
    initial = torch.zeros(1, 8, dtype=C128)
    initial[0, 3] = 1.0

    def still() -> Problem:
        p = chain(3, 50, 1, seed=7, initial=initial)
        with torch.no_grad():
            p.omega.zero_()
        return p

    rounding = rounding_error(3, 50, C128, KRYLOV_ROUNDING)
    for problem in (still(), phases(still(), constant=False)):
        for native in (True, False):
            _, error, pieces = run(problem, native, 1e-4)
            assert pieces == [1] * 50
            assert 0.0 <= error - rounding <= floor(problem, pieces)


@pytest.fixture
def threads() -> Iterator[None]:
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


@pytest.mark.usefixtures("threads")
@pytest.mark.parametrize(("atoms", "batch"), [(15, 2), (6, 5)])
def test_the_same_bits_at_1_and_4_threads(atoms: int, batch: int) -> None:
    p = chain(atoms, 4, batch, seed=20 + atoms, per_row=True)
    out = []
    for k in (1, 4):
        torch.set_num_threads(k)
        state, error, pieces = run(p, True)
        out.append((state, error, pieces))
    assert torch.equal(out[0][0], out[1][0])
    assert out[0][1:] == out[1][1:]


def test_the_scalar_and_avx2_leaves_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    # COSMIQ_RUST_SCALAR is read per call: the portable leaves against the machine's own.
    p = chain(13, 3, 2, seed=30)
    state, error, _ = run(p, True)
    monkeypatch.setenv("COSMIQ_RUST_SCALAR", "1")
    scalar, scalar_error, _ = run(p, True)
    assert torch.equal(state, scalar)
    assert error == scalar_error


def exact_tail(
    alpha: list[float], beta: list[float], h: float, digits: int = 120
) -> npt.NDArray[np.complex128]:
    """e^{-i·h·T}·e₁ at `digits` digits (mpmath's expm), complex128: entries down to about
    10^-(digits - 20) relative to 1 keep their own digits."""
    with mpmath.workdps(digits):
        m = len(alpha)
        t = mpmath.zeros(m, m)
        for i in range(m):
            t[i, i] = alpha[i]
            if i + 1 < m:
                t[i, i + 1] = t[i + 1, i] = beta[i]
        e = mpmath.expm(-1j * h * t)
        return np.array([complex(e[i, 0]) for i in range(m)])


def tridiagonals() -> Iterator[tuple[list[float], list[float], float, float]]:
    g = np.random.default_rng(7)
    for m in (1, 2, 5, 12, 30):
        alpha = g.normal(0.0, 50.0, m).tolist()
        beta = np.abs(g.normal(0.0, 30.0, m - 1)).tolist()
        t = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
        norm = float(np.abs(np.linalg.eigvalsh(t)).max())
        for scale in (0.1, 1.0, 8.0, 400.0):  # 400: past Q_MAX, the QL fallback
            yield alpha, beta, scale / norm, scale


def test_the_tridiagonal_exponential_against_an_exact_reference() -> None:
    for alpha, beta, h, ht in tridiagonals():
        bound = tail_abs(len(alpha), ht)
        reference = exact_tail(alpha, beta, h)
        re, im = _rs.kry_tri_exp(alpha, beta, h)
        ours = np.array(re) + 1j * np.array(im)
        torch_path = _krylov._exp_tridiagonal(
            [torch.tensor([a], dtype=F64) for a in alpha],
            [torch.tensor([b], dtype=F64) for b in beta],
            h,
        )[0].numpy()
        assert np.abs(ours - reference).max() <= bound
        assert np.abs(torch_path - reference).max() <= bound
        if ht <= 8.0:
            small = np.abs(reference) <= 1e-3
            error = np.abs(ours - reference)[small]
            assert (error <= TAIL_REL * np.abs(reference)[small]).all()


def test_the_engine_checks_its_arguments() -> None:
    with pytest.raises(ValueError, match="beta is one shorter"):
        _rs.kry_tri_exp([1.0, 2.0], [], 0.1)
    with pytest.raises(ValueError, match="1 to 64 values"):
        _rs.kry_tri_exp([], [], 0.1)
    with pytest.raises(RuntimeError, match="exponential failed"):
        _rs.kry_tri_exp([float("nan"), 0.0], [1.0], 0.1)
    p = chain(3, 2, 1, seed=8)
    x = torch.zeros(1, 8, dtype=C128)
    good: dict[str, Any] = {
        "omega": p.omega.detach().numpy(),
        "phase": p.phase.detach().numpy(),
        "detuning": p.detuning.detach().numpy(),
        "v": interaction_diagonal(p.positions, p.c6).numpy(),
        "b": 1,
        "t": 2,
        "n": 3,
        "dt": 0.004,
        "tol": 1e-10,
        "m_max": 30,
        "max_pieces": 4,
        "x": x.numpy(),
        "pieces": np.zeros(2, dtype=np.int64),
    }
    for change, match in (
        ({"n": 0}, "1 to 30 atoms"),
        ({"b": 0}, "at least one row"),
        ({"m_max": 65}, "m_max from 1 to 64"),
        ({"max_pieces": 0}, "max_pieces at least 1"),
        ({"dt": float("inf")}, "must be finite"),
        ({"v": np.zeros(3)}, "one row, or one per row"),
        ({"pieces": np.zeros(3, dtype=np.int64)}, "pieces has 3 elements"),
    ):
        with pytest.raises(ValueError, match=match):
            _rs.kry_forward(**(good | change))
    nan = good | {"omega": np.full_like(good["omega"], np.nan)}
    with pytest.raises(RuntimeError, match="exponential failed"):
        _rs.kry_forward(**nan)


def test_evolve_runs_krylov_on_the_engine_by_default() -> None:
    p = chain(5, 6, 2, seed=40)
    info = evolve(p, EngineOptions(method="krylov", tol=1e-8)).info
    assert (info.method, info.backend, info.dtype) == ("krylov", _rust.NAME, "complex128")
    for options in (
        EngineOptions(method="krylov", tol=1e-8, backend="torch-kron"),
        EngineOptions(method="krylov", tol=1e-4, precision="single"),
    ):
        info = evolve(p, options).info
        assert (info.method, info.backend) == ("krylov", None)


def test_the_engine_and_torch_states_agree_through_evolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = chain(6, 8, 2, seed=41)
    ours = evolve(p, EngineOptions(method="krylov", tol=1e-9))
    theirs = evolve(p, EngineOptions(method="krylov", tol=1e-9, backend="torch-kron"))
    assert rel(ours.state, theirs.state) <= STATE_REL
    monkeypatch.setattr(_krylov, "_exp_tridiagonal", exact_exp_tridiagonal)
    reference = evolve(p, EngineOptions(method="krylov", tol=1e-9, backend="torch-kron"))
    e_ours, e_exact = ours.info.error_estimate, reference.info.error_estimate
    assert e_ours is not None
    assert e_exact is not None
    assert abs(e_ours - e_exact) <= ESTIMATE_REL * e_exact
