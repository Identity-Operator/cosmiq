"""`space="tensor"`'s state (Stage 8.2, contracts B1): an MPS with open boundaries, d = 2,
complex128 on the CPU, in mixed-canonical form, and what it measures.

A state is a list of site tensors A[a, s, b] (left bond, physical index in the basis (g, r),
right bond). Between steps it is right-canonical with its centre at site 0: every site j >= 1
satisfies Σ_s A^s·A^{s†} = I, so an expectation value needs only the left half of the network.
"""

import torch

C128 = torch.complex128


def product(n: int) -> list[torch.Tensor]:
    """|g…g⟩: n sites of bond dimension 1 (canonical in any form)."""
    site = torch.zeros(1, 2, 1, dtype=C128)
    site[0, 0, 0] = 1.0
    return [site.clone() for _ in range(n)]


def _transfer(rho: torch.Tensor, a: torch.Tensor, s: int | None = None) -> torch.Tensor:
    """rho'[b, b'] = Σ conj(A[a', s, b'])·rho[a, a']·A[a, s, b], over every s (None) or one."""
    if s is None:
        return torch.einsum("xy,xsb,ysc->bc", rho, a, a.conj())
    return a[:, s, :].mT @ rho @ a[:, s, :].conj()


def norm2(mps: list[torch.Tensor]) -> torch.Tensor:
    """⟨ψ|ψ⟩, real: the centre's squared norm."""
    centre = mps[0]
    return (centre.real**2 + centre.imag**2).sum()


def measure(mps: list[torch.Tensor], pairs: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(⟨nᵢ⟩ [N], ⟨nᵢnⱼ⟩ [N, N] with ⟨nᵢ⟩ on the diagonal, or None), float64, normalised by
    ⟨ψ|ψ⟩; differentiable. The state must be right-canonical from site 1 on."""
    n = len(mps)
    lefts = [torch.ones(1, 1, dtype=C128)]
    for j in range(n - 1):
        lefts.append(_transfer(lefts[j], mps[j]))
    total = norm2(mps)
    dens = torch.stack([_transfer(lefts[j], mps[j], 1).trace().real for j in range(n)]) / total
    if not pairs:
        return dens, None
    rows = []
    for i in range(n):
        row = [dens.new_zeros(()) for _ in range(i)] + [dens[i]]
        sigma = _transfer(lefts[i], mps[i], 1)
        for j in range(i + 1, n):
            row.append(_transfer(sigma, mps[j], 1).trace().real / total)
            sigma = _transfer(sigma, mps[j])
        rows.append(torch.stack(row))
    upper = torch.stack(rows)
    corr = upper + upper.mT - torch.diag(torch.diagonal(upper))
    return dens, corr


def bonds(mps: list[torch.Tensor]) -> int:
    """The largest bond dimension."""
    return max(site.shape[2] for site in mps)
