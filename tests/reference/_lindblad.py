"""A dense two-level Lindblad reference for `noise="hardware"`'s T2 (Stage 5a exit 1), written
from the master equation alone, in double precision, independent of the engine:

    d(rho)/dt = -i[H, rho] + Σᵢ Γ₁·(σᵢ⁻ rho σᵢ⁺ - ½{nᵢ, rho}) + Σᵢ 2Γ₂·(nᵢ rho nᵢ - ½{nᵢ, rho}),

σᵢ⁻ = |g⟩⟨r|ᵢ and Γ₂ the dephasing rate (Pulser's L = √(2Γ₂)·n), on the emulator's cell
model: within cell k, H = Σᵢ hᵢ(k) + V, with
hᵢ = [[0, Ωᵢe^{-iφ}/2], [Ωᵢe^{iφ}/2, -Δᵢ]] in (g, r) and V = Σ_{i<j} C6/rᵢⱼ⁶·nᵢnⱼ, in
`CONVENTIONS.state_order` (atom 0 the most significant bit). Each cell is integrated by a Taylor
series of the Lindbladian to machine precision: substeps h with h·‖L‖ ≤ 0.1, 18 terms.
"""

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

Complex = npt.NDArray[np.complex128]


def _single(op: Complex, atom: int, atoms: int) -> Complex:
    """op on `atom` (2 x 2), identity elsewhere: [D, D]."""
    out: Complex = np.ones((1, 1), dtype=np.complex128)
    for i in range(atoms):
        factor = op if i == atom else np.eye(2, dtype=np.complex128)
        out = np.asarray(np.kron(out, factor), dtype=np.complex128)
    return out


def hamiltonian(
    omega: npt.ArrayLike,
    delta: npt.ArrayLike,
    phase: float,
    positions: npt.ArrayLike,
    c6: float,
) -> Complex:
    """H [D, D] for per-atom Ω and Δ (rad/µs), the phase φ and positions [N, 2] µm."""
    omega_i = np.asarray(omega, dtype=np.float64)
    delta_i = np.asarray(delta, dtype=np.float64)
    where = np.asarray(positions, dtype=np.float64)
    atoms = len(omega_i)
    size = 1 << atoms
    h = np.zeros((size, size), dtype=np.complex128)
    for i in range(atoms):
        x = omega_i[i] * np.exp(1j * phase) / 2
        single = np.array([[0, np.conj(x)], [x, -delta_i[i]]], dtype=np.complex128)
        h += _single(single, i, atoms)
    n = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    for i in range(atoms):
        for j in range(i + 1, atoms):
            r = float(np.hypot(*(where[i] - where[j])))
            h += c6 / r**6 * _single(n, i, atoms) @ _single(n, j, atoms)
    return h


class Lindblad:
    """rho ↦ L(rho) for one H, with relaxation Γ₁ and dephasing rate Γ₂ (L₂ = √(2Γ₂)·n) per
    atom."""

    def __init__(self, h: Complex, relaxation: float, dephasing: float) -> None:
        size = h.shape[0]
        atoms = size.bit_length() - 1
        self.h = h
        lower = np.array([[0, 1], [0, 0]], dtype=np.complex128)  # |g⟩⟨r|
        n = np.array([[0, 0], [0, 1]], dtype=np.complex128)
        self.jumps: list[Complex] = []
        for i in range(atoms):
            if relaxation > 0:
                self.jumps.append(math.sqrt(relaxation) * _single(lower, i, atoms))
            if dephasing > 0:
                self.jumps.append(math.sqrt(2 * dephasing) * _single(n, i, atoms))
        self.decay = sum(
            (op.conj().T @ op for op in self.jumps), np.zeros((size, size), dtype=np.complex128)
        )
        self.effective = h - 0.5j * self.decay
        rates = np.abs(np.linalg.eigvalsh(self.decay)).max() if self.jumps else 0.0
        self.scale = float(np.abs(np.linalg.eigvalsh(h)).max()) * 2 + float(rates) * 2 + 1e-9

    def __call__(self, rho: Complex) -> Complex:
        out: Complex = -1j * (self.effective @ rho - rho @ self.effective.conj().T)
        for op in self.jumps:
            out += op @ rho @ op.conj().T
        return out

    def step(self, rho: Complex, dt: float) -> Complex:
        """rho(t + dt), by Taylor series on substeps with h·‖L‖ <= 0.1."""
        substeps = max(1, math.ceil(dt * self.scale / 0.1))
        h = dt / substeps
        for _ in range(substeps):
            term, total = rho, rho.copy()
            for m in range(1, 19):
                term = self(term) * (h / m)
                total = total + term
            rho = total
        return rho


def evolve(
    cells: Sequence[tuple[npt.ArrayLike, npt.ArrayLike, float]],
    dt: float,
    positions: npt.ArrayLike,
    c6: float,
    relaxation: float,
    dephasing: float,
) -> Complex:
    """rho(T) from |g…g⟩ over `cells`, each (Ω per atom, Δ per atom, φ), of length dt."""
    atoms = len(np.asarray(cells[0][0]))
    size = 1 << atoms
    rho = np.zeros((size, size), dtype=np.complex128)
    rho[0, 0] = 1.0
    cache: dict[bytes, Lindblad] = {}
    for omega, delta, phase in cells:
        key = np.concatenate([np.ravel(omega), np.ravel(delta), [phase]]).astype(float).tobytes()
        if key not in cache:
            h = hamiltonian(omega, delta, phase, positions, c6)
            cache[key] = Lindblad(h, relaxation, dephasing)
        rho = cache[key].step(rho, dt)
    return rho


def densities(rho: Complex) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """(⟨nᵢ⟩ [N], ⟨nᵢnⱼ⟩ [N, N]) of rho."""
    p = np.real(np.diag(rho))
    atoms = len(p).bit_length() - 1
    index = np.arange(len(p))
    bits = (index[:, None] >> np.arange(atoms - 1, -1, -1)) & 1
    n = bits.T @ p
    pairs = (bits.T * p) @ bits
    return n, pairs


def ramp_filtered(
    omega: npt.ArrayLike, dt: float, corrections: dict[float, float], substeps: int = 200
) -> npt.NDArray[np.float64]:
    """The ramp filter of contracts §A3 (§A9) on per-cell amplitudes, by quadrature: τ from the
    corrections {t µs: c} (τₖ = -t/ln(1 - c), their mean, the shortfall fraction A = 1 when
    they agree within 2%), the low-pass y' = (Ω - y)/τ stepped exactly over `substeps` pieces
    of each cell, and each cell's value (1 - A)·Ω + A·(the trapezoid average of y over it)."""
    taus = [-t / math.log(1 - c) for t, c in corrections.items()]
    if max(taus) > 1.02 * min(taus):
        raise ValueError("these corrections need a shortfall fraction: not this reference's")
    tau = sum(taus) / len(taus)
    h = dt / substeps
    decay = math.exp(-h / tau)
    y, out = 0.0, []
    for level in np.asarray(omega, dtype=np.float64):
        points = [y]
        for _ in range(substeps):
            y = level + (y - level) * decay
            points.append(y)
        average = (sum(points) - (points[0] + points[-1]) / 2) / substeps
        out.append(average)
    return np.array(out)
