"""`space="tensor"`'s Hamiltonian as an MPO (Stage 8.2, contracts B1; Crosswhite & Bacon 2008):
an exact finite-state automaton for

    H = Σᵢ (Ω/2·σˣᵢ - Δ·nᵢ) + Σ_{i<j, j-i <= r_c} Vᵢⱼ·nᵢnⱼ,   Vᵢⱼ = C6/|rᵢ - rⱼ|⁶,

from the atoms' actual positions, with the pairs beyond r_c dropped and their sum reported.

The automaton has D_W = r_c + 2 states: S (nothing placed yet), C_k (an n placed k sites to the
left, k = 1 ... r_c) and F (done). At site j: S→S and F→F carry the identity, S→F the
single-atom term, S→C_1 places nᵢ, C_k→C_{k+1} carries it, and C_k→F closes it with
V_{j-k, j}·n_j. The first site keeps row S, the last column F. Site tensors are
W[w, v, s', s] (rows w, columns v, acting |s⟩ → |s'⟩), complex128; the basis is (g, r), as
`_hamiltonian.single_atom_h`'s: h = [[0, Ω/2], [Ω/2, -Δ]] at φ = 0.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

C128 = torch.complex128
Floats = npt.NDArray[np.float64]

_N = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=C128)
_X = torch.tensor([[0.0, 0.5], [0.5, 0.0]], dtype=C128)  # σˣ/2
_I = torch.eye(2, dtype=C128)


@dataclass(frozen=True, eq=False)
class Static:
    """A register's MPO without the drive: the site tensors and the unit drive tensors (Ω = 1,
    Δ = 1) to add per cell."""

    sites: tuple[torch.Tensor, ...]
    omega: tuple[torch.Tensor, ...]
    """σˣ/2 at (S, F), per site."""
    delta: tuple[torch.Tensor, ...]
    """-n at (S, F), per site."""
    tail: float
    """rad/µs: Σ Vᵢⱼ over the pairs beyond r_c (the dropped tail)."""
    reach: int
    """r_c."""


def couplings(positions: Floats, c6: float) -> Floats:
    """[N, N]: C6/|rᵢ - rⱼ|⁶ off the diagonal, 0 on it."""
    diff = positions[:, None, :] - positions[None, :, :]
    r2 = (diff**2).sum(-1)
    np.fill_diagonal(r2, 1.0)
    v: Floats = c6 / r2**3
    np.fill_diagonal(v, 0.0)
    return v


def dropped_tail(v: Floats, reach: int) -> float:
    """Σ_{i<j, j-i > reach} Vᵢⱼ."""
    n = v.shape[0]
    return float(sum(v[i, j] for i in range(n) for j in range(i + reach + 1, n)))


def static(positions: Floats, c6: float, reach: int) -> Static:
    """The register's MPO without the drive (the module docstring's automaton)."""
    n = positions.shape[0]
    v = couplings(positions, c6)
    width = reach + 2
    s_, f_ = 0, reach + 1
    sites, unit_omega, unit_delta = [], [], []
    for j in range(n):
        w = torch.zeros(width, width, 2, 2, dtype=C128)
        w[s_, s_] = _I
        w[f_, f_] = _I
        w[s_, 1] = _N
        for k in range(1, reach + 1):
            if k < reach:
                w[k, k + 1] = _I
            if j - k >= 0:
                w[k, f_] = float(v[j - k, j]) * _N
        om = torch.zeros_like(w)
        om[s_, f_] = _X
        de = torch.zeros_like(w)
        de[s_, f_] = -_N
        rows = slice(s_, s_ + 1) if j == 0 else slice(None)
        cols = slice(f_, f_ + 1) if j == n - 1 else slice(None)
        sites.append(w[rows, cols].contiguous())
        unit_omega.append(om[rows, cols].contiguous())
        unit_delta.append(de[rows, cols].contiguous())
    return Static(tuple(sites), tuple(unit_omega), tuple(unit_delta), dropped_tail(v, reach), reach)


def at(mpo: Static, omega: torch.Tensor, delta: torch.Tensor) -> list[torch.Tensor]:
    """The MPO of one cell, Ω and Δ (rad/µs, 0-d float64, differentiable) at its midpoint."""
    return [
        w + omega * om + delta * de
        for w, om, de in zip(mpo.sites, mpo.omega, mpo.delta, strict=True)
    ]
