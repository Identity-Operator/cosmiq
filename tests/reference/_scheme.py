"""The exact expectation of `noise="hardware"`'s jump scheme for one atom (Stage 5a, after the
physics audit's F1), with no sampling noise: what an infinite number of trajectories would give.

For one atom every jump leaves a known state (relaxation: g; dephasing: r), so the scheme is a
renewal process. From a reset to |s⟩ the no-jump evolution is ψ̃ₘ = Mᵐ|s⟩, M = exp(-i·H_eff·dt)
per cell, and the clock after m cells is
- `clock="norm"` (contracts §A9): Λₘ = -ln‖ψ̃ₘ‖², each cell's own norm decay;
- `clock="start"` (5a's first build): Λₘ = Σ_{j<m} (Γ₁ + 2Γ₂)·⟨n⟩ⱼ·dt, ⟨n⟩ⱼ of the normalised
  state at cell j's start.

With E ~ Exp(1), the next jump lands at the end of cell m with probability e^{-Λₘ₋₁} - e^{-Λₘ},
relaxation with probability Γ₁/(Γ₁ + 2Γ₂) (for one atom the channel weights' ⟨n⟩ cancels).
Summing over the last reset gives E[⟨n⟩(T)] exactly, in O(n_t²).
"""

import math
from typing import Literal

import numpy as np
import numpy.typing as npt

Clock = Literal["norm", "start"]


def _cell(omega: float, delta: float, total: float, dt: float) -> npt.NDArray[np.complex128]:
    """exp(-i·H_eff·dt) for H_eff = [[0, Ω/2], [Ω/2, -Δ - i·total/2]], by eigen-decomposition."""
    h = np.array([[0.0, omega / 2], [omega / 2, -delta - 0.5j * total]], dtype=np.complex128)
    values, vectors = np.linalg.eig(h)
    out: npt.NDArray[np.complex128] = (
        vectors @ np.diag(np.exp(-1j * values * dt)) @ np.linalg.inv(vectors)
    )
    return out


def expected_density(
    omega: float,
    delta: float,
    relaxation: float,
    dephasing: float,
    duration: float,
    dt: float,
    clock: Clock = "norm",
) -> float:
    """E[⟨n⟩(T)] of the scheme for one atom from g, under constant Ω and Δ (rad/µs), with
    relaxation Γ₁ = 1/T1 and the dephasing rate Γ₂ (L₂ = √(2Γ₂)·n), on cells of dt."""
    cells = round(duration / dt)
    total = relaxation + 2 * dephasing
    step = _cell(omega, delta, total, dt)
    starts = {"g": np.array([1.0, 0.0], dtype=np.complex128), "r": np.array([0.0, 1.0])}
    survive: dict[str, npt.NDArray[np.float64]] = {}
    rydberg: dict[str, npt.NDArray[np.float64]] = {}  # unnormalised ⟨n⟩ after m cells
    for name, psi in starts.items():
        norms, ns = np.empty(cells + 1), np.empty(cells + 1)
        clock_value, state = 0.0, psi.astype(np.complex128)
        for m in range(cells + 1):
            weight = float(np.vdot(state, state).real)
            n = float(abs(state[1]) ** 2)
            if clock == "norm":
                norms[m] = weight
            else:
                norms[m] = math.exp(-clock_value)
                clock_value += total * n / weight * dt
            ns[m] = norms[m] * n / weight
            state = step @ state
        survive[name], rydberg[name] = norms, ns
    hazard = {name: survive[name][:-1] - survive[name][1:] for name in starts}  # m = 1..n_t
    share = {"g": relaxation / total, "r": 2 * dephasing / total}
    resets = {name: np.zeros(cells + 1) for name in starts}
    resets["g"][0] = 1.0
    for c in range(1, cells + 1):
        arriving = sum(float(np.dot(resets[name][:c][::-1], hazard[name][:c])) for name in starts)
        for name in starts:
            resets[name][c] += share[name] * arriving
    return float(sum(np.dot(resets[name], rydberg[name][::-1]) for name in starts))
