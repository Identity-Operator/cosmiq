"""`space="tensor"`'s TDVP pieces as rust-core 9c8e091 had them (before step 5's changes),
verbatim but for the module prefix: the reference "today's path" that the agreement tests
hold the changed path against (test_tensor_agreement.py). `patch` puts them into `_tensor_tdvp`,
so `evolve` runs today's local steps: the residual estimate from numpy's eigh, the small
exponential by torch's matrix_exp, H_eff through L·W and W·R, the environments by einsum."""

import numpy as np
import pytest
import torch

from cosmiq.emulator import _tensor_tdvp

NAMES = ("_tail", "expm", "grow_left", "grow_right", "two_site", "one_site", "_forward")


def patch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Today's pieces into `_tensor_tdvp` (undone with the monkeypatch)."""
    for name in NAMES:
        monkeypatch.setattr(_tensor_tdvp, name, globals()[name])


def _tail(alphas: list[float], betas: list[float], step: float) -> float:
    """|[e^{-i·step·T}]_{m,1}| of the Lanczos tridiagonal T (m by m), detached."""
    t = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
    values, vectors = np.linalg.eigh(t)
    c = vectors @ (np.exp(-1j * step * values) * vectors[0])
    return float(abs(c[-1]))


def expm(
    apply: _tensor_tdvp.Apply, v: torch.Tensor, step: float, cursor: _tensor_tdvp._Cursor
) -> torch.Tensor:
    """e^{-i·step·H}·v by Lanczos (the module docstring), differentiable; `apply` is H."""
    shape = v.shape
    beta0 = torch.linalg.vector_norm(v)
    basis = [(v / beta0).reshape(-1)]
    alphas: list[torch.Tensor] = []
    betas: list[torch.Tensor] = []
    a_float: list[float] = []
    b_float: list[float] = []
    fixed = cursor.fixed()
    residual, k = 0.0, 0
    while True:
        w = apply(basis[k].reshape(shape)).reshape(-1)
        alpha = torch.vdot(basis[k], w).real
        w = w - alpha * basis[k]
        if k:
            w = w - betas[k - 1] * basis[k - 1]
        beta = torch.linalg.vector_norm(w)
        alphas.append(alpha)
        a_float.append(float(alpha.detach()))
        m = k + 1
        if fixed is not None:
            if m == fixed:
                break
        else:
            residual = float(beta.detach()) * _tail(a_float, b_float, step)
            if residual <= _tensor_tdvp.LANCZOS_TOL or m == _tensor_tdvp.LANCZOS_MAX:
                break
        betas.append(beta)
        b_float.append(float(beta.detach()))
        basis.append(w / beta)
        k += 1
    cursor.stopped(m, residual)
    t = torch.diag(torch.stack(alphas))
    if m > 1:
        off = torch.stack(betas[: m - 1])
        t = t + torch.diag(off, 1) + torch.diag(off, -1)
    c = torch.linalg.matrix_exp(t.to(_tensor_tdvp.C128) * (-1j * step))[:, 0]
    out: torch.Tensor = beta0 * (torch.stack(basis[:m]).mT @ c)
    return out.reshape(shape)


def grow_left(left: torch.Tensor, a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """L'[c, v, b] = Σ conj(A[x, t, c])·L[x, w, y]·W[w, v, t, s]·A[y, s, b] (bra, MPO, ket)."""
    t = torch.einsum("xwa,asb->xwsb", left, a)
    t = torch.einsum("xwsb,wvts->xtvb", t, w)
    return torch.einsum("xtvb,xtc->cvb", t, a.conj())


def grow_right(right: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """R'[e, w, a] = Σ conj(B[e, t, y])·W[w, v, t, s]·B[a, s, c]·R[y, v, c] (bra, MPO, ket)."""
    t = torch.einsum("asc,yvc->asyv", b, right)
    t = torch.einsum("asyv,wvts->awty", t, w)
    return torch.einsum("awty,ety->ewa", t, b.conj())


def two_site(
    left: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, right: torch.Tensor
) -> _tensor_tdvp.Apply:
    """H_eff on a pair θ[a, s, q, b], as two matrix products."""
    x, mid, a = left.shape[0], w1.shape[1], left.shape[2]
    y, b = right.shape[0], right.shape[2]
    lw = torch.einsum("xwa,wuts->xtuas", left, w1).reshape(x * 2 * mid, a * 2)
    rw = torch.einsum("uvrq,yvb->uqbry", w2, right).reshape(mid * 2 * b, 2 * y)

    def apply(theta: torch.Tensor) -> torch.Tensor:
        t = (lw @ theta.reshape(a * 2, 2 * b)).reshape(x * 2, mid * 2 * b)
        return (t @ rw).reshape(x, 2, 2, y)

    return apply


def one_site(left: torch.Tensor, w: torch.Tensor, right: torch.Tensor) -> _tensor_tdvp.Apply:
    """H_eff on a site M[a, s, b], as two matrix products."""
    x, mid, a = left.shape[0], w.shape[1], left.shape[2]
    y, b = right.shape[0], right.shape[2]
    lw = torch.einsum("xwa,wuts->xtuas", left, w).reshape(x * 2 * mid, a * 2)
    rm = right.permute(1, 2, 0).reshape(mid * b, y)

    def apply(site: torch.Tensor) -> torch.Tensor:
        t = (lw @ site.reshape(a * 2, b)).reshape(x * 2, mid * b)
        return (t @ rm).reshape(x, 2, y)

    return apply


def _forward(
    mps: list[torch.Tensor],
    mpo: list[torch.Tensor],
    lefts: list[torch.Tensor],
    rights: list[torch.Tensor],
    j: int,
    half: float,
    cursor: _tensor_tdvp._Cursor,
) -> torch.Tensor:
    """The pair (j, j+1) evolved forward by `half`."""
    theta = torch.einsum("asb,bqc->asqc", mps[j], mps[j + 1])
    return expm(two_site(lefts[j], mpo[j], mpo[j + 1], rights[j + 2]), theta, half, cursor)
