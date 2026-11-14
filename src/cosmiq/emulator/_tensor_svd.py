"""The SVD of `space="tensor"` (Stage 8.2, contracts B1): a custom autograd function, and the
truncation rule.

**Forward:** the thin SVD A = U·diag(S)·Vh of an m-by-n complex matrix (r = min(m, n) values).
The caller keeps the first k triplets; slicing passes zeros back for the rest, so the backward
below is the exact derivative of the *truncated* forward (the top-k triplets as functions of A),
not of a full one.

**Backward** (the standard formula, written for complex A): with
M_U = U^H·gU, M_V = V^H·gV, skew(M) = M - M^H and F_ij = 1/(s_j² - s_i²) off the diagonal,

    gA = U·[(skew(M_U)∘F)·S + S·(skew(M_V)∘F) + diag(gS)]·Vh
         + (I - U·U^H)·gU·S⁻¹·Vh + U·S⁻¹·gVh·(I - V·V^H),

and, for complex A, the relative phase of u_i and v_i on the diagonal:
+ i·(Im(M_U)_ii - Im(M_V)_ii)/(2·s_i). F is Lorentzian-broadened,
F_ij = (s_j² - s_i²)/((s_j² - s_i²)² + 1e-24), so degenerate values give a finite (broadened)
answer instead of inf. The free gauge part, a common phase of u_i and v_i, is dropped
(F_ii = 0): a loss of the state (densities) doesn't depend on it, so nothing is lost. The
relative-phase term is kept, since it moves the state (A_k changes when A does by
i·ε·u_1·v_1^H): this is the exact derivative of the truncated forward, for complex A,
Lorentzian-broadened only at degenerate values (contracts B1 as corrected by the lead, 14 Nov:
Liao et al.'s real-SVD formula alone drops that term). S⁻¹ acts only on entries with a nonzero
cotangent, which are kept, so a zero singular value among the discarded never divides.
"""

from typing import Any

import torch

BROADENING = 1e-24
"""ε of the Lorentzian F_ij = Δ/(Δ² + ε), Δ = s_j² - s_i² (s ~ 1 for a normalised state)."""
CUTOFF = 1e-10
"""Kept: s_i/s_1 >= 1e-10 (contracts B1)."""


class _SVD(torch.autograd.Function):
    """A = U·diag(S)·Vh, thin, with the backward of the module docstring."""

    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any, a: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, s, vh = torch.linalg.svd(a, full_matrices=False)
        ctx.save_for_backward(u, s, vh)
        return u, s, vh

    @staticmethod
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, gu: torch.Tensor, gs: torch.Tensor, gvh: torch.Tensor
    ) -> torch.Tensor:
        u, s, vh = ctx.saved_tensors
        return svd_backward(u, s, vh, gu, gs, gvh)


def svd_backward(
    u: torch.Tensor,
    s: torch.Tensor,
    vh: torch.Tensor,
    gu: torch.Tensor,
    gs: torch.Tensor,
    gvh: torch.Tensor,
) -> torch.Tensor:
    """gA for A = U·diag(S)·Vh (the module docstring's formula)."""
    s2 = s * s
    delta = s2[None, :] - s2[:, None]  # Δ_ij = s_j² - s_i²
    f = delta / (delta * delta + BROADENING)  # 0 on the diagonal
    mu = u.mH @ gu
    mv = vh @ gvh.mH  # V^H·gV, with gV = gVh^H
    core = (mu - mu.mH) * f * s[None, :] + s[:, None] * ((mv - mv.mH) * f)
    inverse = torch.where(s > 0, 1.0 / torch.where(s > 0, s, 1.0), 0.0)
    phase = (torch.diagonal(mu).imag - torch.diagonal(mv).imag) * inverse / 2
    core = core + torch.diag(torch.complex(gs, phase))
    inverse = inverse.to(u.dtype)
    gu_s = gu * inverse[None, :]
    gvh_s = inverse[:, None] * gvh
    out = u @ core @ vh
    out = out + (gu_s - u @ (u.mH @ gu_s)) @ vh
    out = out + u @ (gvh_s - (gvh_s @ vh.mH) @ vh)
    return out


def svd(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The thin SVD of `a` [m, n], differentiable as the module docstring says."""
    u, s, vh = _SVD.apply(a)  # type: ignore[no-untyped-call,unused-ignore]
    return u, s, vh


def keep(s: torch.Tensor, chi: int) -> int:
    """How many values the rule keeps: s_i/s_1 >= `CUTOFF`, at most `chi`, at least 1."""
    values = s.detach()
    count = int((values >= CUTOFF * values[0]).sum())
    return max(1, min(chi, count))


def discarded(s: torch.Tensor, k: int) -> float:
    """The weight dropped by keeping k values: Σ_{i>k} s_i² / Σ s_i² (a diagnostic)."""
    values = s.detach()
    total = float((values * values).sum())
    return float((values[k:] * values[k:]).sum()) / total
