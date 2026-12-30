"""cosmiq's compiled CPU engine (rust/). Internal: the emulator's `_rust*` modules call it.

Every array is a numpy view of a contiguous CPU tensor (`_rust.view`); the engine checks its
dtype, C-contiguity and length against the sizes passed and raises ValueError otherwise.
"""

import numpy as np
import numpy.typing as npt

_C = npt.NDArray[np.complex128]
_F = npt.NDArray[np.float64]
_I = npt.NDArray[np.int64]

def isa_name() -> str: ...
def set_threads(k: int) -> None: ...
def heap() -> tuple[int, int]: ...
def heap_reset() -> None: ...
def forward(
    x: _C,
    n: int,
    w: int,
    b: int,
    t: int,
    weight: list[int],
    post: list[int],
    start_phase: int,
    end_phase: int,
    n_sub: int,
    u: _C,
    thetas: list[float],
    j: _F,
    j_rows: int,
    gamma: _F | None,
    start: int,
    stop: int,
) -> None: ...
def backward(
    pair: _C,
    grad_u: _C | None,
    n: int,
    w: int,
    b: int,
    t: int,
    weight: list[int],
    post: list[int],
    start_phase: int,
    end_phase: int,
    n_sub: int,
    u: _C,
    thetas: list[float],
    j: _F,
    j_rows: int,
    gamma: _F | None,
) -> None: ...
def scheme_u(
    omega: _F, phase: _F, detuning: _F, b: int, t: int, n: int, taus: list[float], out: _C
) -> None: ...
def scheme_u_vjp(
    omega: _F,
    phase: _F,
    detuning: _F,
    b: int,
    t: int,
    n: int,
    taus: list[float],
    grad_u: _C,
    g_omega: _F | None,
    g_phase: _F | None,
    g_detuning: _F | None,
) -> None: ...
def dense_forward(
    omega: _F,
    phase: _F,
    detuning: _F,
    v: _F,
    b: int,
    t: int,
    n: int,
    dt: float,
    chunk: int,
    x: _C,
    states: _C | None,
) -> None: ...
def dense_backward(
    omega: _F,
    phase: _F,
    detuning: _F,
    v: _F,
    b: int,
    t: int,
    n: int,
    dt: float,
    chunk: int,
    states: _C,
    bar: _C,
    g_omega: _F,
    g_phase: _F,
    g_detuning: _F,
) -> None: ...
def dense_eigh(a: _F, m: int, d: int, lam: _F, rt: _F) -> None: ...
def dense_cell_eigh(
    omega: _F,
    phase: _F,
    detuning: _F,
    v: _F,
    b: int,
    t: int,
    n: int,
    lam: _F,
    q: _C,
) -> None: ...
def dm_forward(
    rho: _C,
    rows: int,
    n: int,
    u: _C,
    cells: int,
    n_sub: int,
    tau: float,
    j: _F,
    j_rows: int,
    relax: _F,
    dephase: _F,
    loss: _I | None,
    keep: _C | None,
) -> None: ...
def dm_backward(
    lam: _C,
    grad_u: _C | None,
    rows: int,
    n: int,
    u: _C,
    cells: int,
    n_sub: int,
    tau: float,
    j: _F,
    j_rows: int,
    relax: _F,
    dephase: _F,
    loss: _I | None,
    keep: _C,
) -> None: ...
def blk_forward(
    n: int,
    d1: int,
    nnz_m: int,
    ints: list[_I],
    floats: list[_F | None],
    omega: list[float],
    deff: list[float],
    kicks: list[float],
    dt: float,
    chi: _C,
    states: _C | None,
) -> None: ...
def blk_backward(
    n: int,
    d1: int,
    nnz_m: int,
    ints: list[_I],
    floats: list[_F | None],
    omega: list[float],
    deff: list[float],
    kicks: list[float],
    dt: float,
    chi: _C,
    bar: _C,
    states: _C | None,
    grad_omega: _F,
    grad_deff: _F,
) -> None: ...
def hw_forward(
    x: _C,
    n: int,
    w: int,
    b: int,
    t: int,
    weight: list[int],
    post: list[int],
    start_phase: int,
    end_phase: int,
    n_sub: int,
    u: _C,
    thetas: list[float],
    j: _F,
    j_rows: int,
    gamma: _F | None,
    norms: _F | None,
    clock: _F,
    threshold: _F,
    pairs: _F,
    kp: int,
    loss: _I,
    measure: _F,
    rates: tuple[float, float] | None,
    reach: float,
    used: _I,
    at: _I,
    begun: _I,
    events: _I,
    counts: _I,
    deferred: _I,
) -> None: ...
def obs_sums(p: _F, rows: int, len: int, n: int, pairs: bool, keys: _I | None, out: _F) -> None: ...
def obs_spread(
    g: _F, rows: int, len: int, n: int, pairs: bool, keys: _I | None, out: _F
) -> None: ...
def obs_dot(p: _F, rows: int, len: int, w: _F, out: _F) -> None: ...
def kry_forward(
    omega: _F,
    phase: _F,
    detuning: _F,
    v: _F,
    b: int,
    t: int,
    n: int,
    dt: float,
    tol: float,
    m_max: int,
    max_pieces: int,
    x: _C,
    pieces: _I,
) -> tuple[float, int, int]: ...
def kry_tri_exp(
    alpha: list[float], beta: list[float], h: float
) -> tuple[list[float], list[float]]: ...
