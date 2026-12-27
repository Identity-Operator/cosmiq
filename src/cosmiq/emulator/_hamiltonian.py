"""The cell model's pieces (WP1, agent A; plan §3): the interaction diagonal, the single-atom
terms and their exact 2 x 2 exponentials, and the interaction phases.

The basis is `CONVENTIONS.state_order`: index x = Σᵢ sᵢ·2^(N-1-i), so atom 0 is the most
significant bit. Every D-sized array is built by Kronecker-sum doubling, one atom at a time,
from the least significant atom up: adding atom i as the new top bit turns a table t of the
atoms below it into [t, t + wᵢ]. No index arrays, O(D) work, and only the output (plus half
of it as scratch) in memory.
"""

import math

import torch

from cosmiq._errors import FormatError
from cosmiq.emulator._precision import column_step

TWO_PI = 2.0 * math.pi
_SERIES_BELOW = 1e-2
"""Below this (w·τ)², cos and sin(x)/x come from their Taylor series, which autograd can
differentiate at 0 (the square root can't)."""


def couplings(positions: torch.Tensor, c6: float) -> torch.Tensor:
    """[P, N, N] float64: c6/|rᵢ - rⱼ|⁶ off the diagonal, 0 on it. FormatError when two atoms
    share a position."""
    atoms = positions.shape[1]
    diff = positions[:, :, None, :] - positions[:, None, :, :]
    r2 = (diff**2).sum(-1)
    eye = torch.eye(atoms, dtype=torch.bool, device=positions.device)
    if bool((r2.masked_fill(eye, 1.0) == 0).any()):
        raise FormatError("two atoms share a position, so their interaction is infinite")
    j: torch.Tensor = (c6 / r2.masked_fill(eye, 1.0) ** 3).masked_fill(eye, 0.0)
    return j


def bit_sum(weights: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """out[:, x] = Σ_t weights[:, t]·s_t(x) for x < 2^n, with weight 0 on the top bit.
    `weights` is [R, n]; `out` is [R, ≥ 2^n] and is written in place. Returns out[:, :2^n]."""
    out[:, :1] = 0.0
    size = 1
    for t in range(weights.shape[1] - 1, -1, -1):
        torch.add(out[:, :size], weights[:, t, None], out=out[:, size : 2 * size])
        size *= 2
    return out[:, :size]


def interaction_diagonal(positions: torch.Tensor, c6: float) -> torch.Tensor:
    """V = Σ_{i<j} c6/|rᵢ - rⱼ|⁶·sᵢsⱼ, [P, D] float64, by Kronecker-sum doubling."""
    j = couplings(positions, c6)
    rows, atoms = j.shape[0], j.shape[1]
    v = torch.zeros(rows, 1 << atoms, dtype=torch.float64, device=positions.device)
    field = torch.empty(rows, max(1, 1 << (atoms - 1)), dtype=torch.float64, device=v.device)
    size = 1
    for i in range(atoms - 1, -1, -1):
        # Atom i's field from the atoms below it, then the doubling [v, v + field].
        f = bit_sum(j[:, i, i + 1 :], field)
        torch.add(v[:, :size], f, out=v[:, size : 2 * size])
        size *= 2
    return v


def occupation_diagonal(weights: torch.Tensor) -> torch.Tensor:
    """d(x) = Σᵢ weights[i]·sᵢ(x), [D] float64 from [N]: a damping's diagonal
    (`Problem.damping`), by Kronecker-sum doubling."""
    out = torch.empty(1, 1 << weights.shape[0], dtype=torch.float64, device=weights.device)
    return bit_sum(weights.to(torch.float64)[None], out)[0]


def local_field(positions: torch.Tensor, c6: float) -> float:
    """max_i Σ_j c6/|rᵢ - rⱼ|⁶: the most V can change when one atom flips."""
    return float(couplings(positions, c6).sum(-1).max())


def single_atom_h(omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor) -> torch.Tensor:
    """hᵢ = [[0, Ωᵢe^{-iφ}/2], [Ωᵢe^{+iφ}/2, -Δᵢ]], [B, n_t, N, 2, 2] complex128."""
    phi = phase[..., None].expand_as(omega)
    # (Ω/2)·e^{iφ} by cos and sin, not torch.polar: polar's gradient in its modulus is 0 at
    # modulus 0, so a cell with Ω = 0 would get dL/dΩ = 0 instead of its value.
    half = omega / 2
    x = torch.complex(half * phi.cos(), half * phi.sin())
    zero = torch.zeros_like(x)
    minus_delta = torch.complex(-detuning, torch.zeros_like(detuning))
    return torch.stack([torch.stack([zero, x.conj()], -1), torch.stack([x, minus_delta], -1)], -2)


def _cos_sinc(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cos(√s) and sin(√s)/√s for s ≥ 0, smooth at s = 0."""
    small = s < _SERIES_BELOW
    root = torch.where(small, torch.ones_like(s), s).sqrt()
    series_cos = 1 - s / 2 * (1 - s / 12 * (1 - s / 30 * (1 - s / 56)))
    series_sinc = 1 - s / 6 * (1 - s / 20 * (1 - s / 42 * (1 - s / 72)))
    return (
        torch.where(small, series_cos, root.cos()),
        torch.where(small, series_sinc, root.sin() / root),
    )


def single_atom_u(
    omega: torch.Tensor,
    phase: torch.Tensor,
    detuning: torch.Tensor,
    tau: float | torch.Tensor,
) -> torch.Tensor:
    """uᵢ = exp(-i·hᵢ·τ) in closed form, [B, n_t, N, 2, 2] complex128, differentiable in all
    three inputs everywhere (including Ω = Δ = 0). A tensor τ, [W, 1, 1, 1], gives
    [W, B, n_t, N, 2, 2], one set per τ.

    hᵢ = -Δ/2·I + K with K = [[Δ/2, x̄], [x, -Δ/2]], x = Ωe^{iφ}/2 and K² = w²I,
    w² = (Ω² + Δ²)/4. So uᵢ = e^{iΔτ/2}·(cos(wτ)·I - i·sin(wτ)/w·K)."""
    phi = phase[..., None].expand_as(omega)
    cos, sinc = _cos_sinc((omega**2 + detuning**2) / 4 * tau**2)
    sigma = tau * sinc
    xr, xi = omega / 2 * phi.cos(), omega / 2 * phi.sin()
    half = detuning / 2
    g = torch.polar(torch.ones_like(half * tau), half * tau)
    gc, gs = g.real, g.imag

    def turned(re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
        # e^{iΔτ/2}·(re + i·im) in real arithmetic, as the engine's `cmul` takes it: torch's
        # complex multiply rounds as fused multiply-adds on arm64 (its products there differ
        # from re·c - im·s in the last bits), so on those CPUs u wasn't the engine's bit for bit.
        # On x86 its complex multiply gives these very bits, so nothing moves there.
        return torch.complex(re * gc - im * gs, re * gs + im * gc)

    u00 = turned(cos, -sigma * half)
    u11 = turned(cos, sigma * half)
    u01 = turned(-sigma * xi, -sigma * xr)
    u10 = turned(sigma * xi, -sigma * xr)
    return torch.stack([torch.stack([u00, u01], -1), torch.stack([u10, u11], -1)], -2)


def phase_factor(
    v: torch.Tensor, scale: float, dtype: torch.dtype, damping: torch.Tensor | None = None
) -> torch.Tensor:
    """e^{-i·scale·V}, [P, D] in `dtype`. The angle is taken in float64 and reduced mod 2π
    before the cast, a chunk of at most `_precision.CHUNK` amplitudes at a time, so no
    float64 D-array beyond V exists. With `damping` ([D] float64, d(x) = Σᵢ Γᵢ·sᵢ(x)), the
    factor of H_eff's anti-Hermitian part too: e^{-scale·(i·V + d/2)}, its magnitude
    e^{-scale·d/2} (`Problem.damping`)."""
    out = torch.empty(v.shape, dtype=dtype, device=v.device)
    step = column_step(v.shape[0])
    for start in range(0, v.shape[-1], step):
        theta = torch.remainder(v[:, start : start + step] * scale, TWO_PI)
        if damping is None:
            magnitude = torch.ones_like(theta)
        else:
            magnitude = torch.exp(damping[start : start + step] * (-0.5 * scale)).expand_as(theta)
        out[:, start : start + step] = torch.polar(magnitude, theta.neg_())
    return out
