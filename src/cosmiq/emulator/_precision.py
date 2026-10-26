"""The precision policy (WP4, agent A; plan §4.7).

The state is stored in complex128 or complex64. Everything that accumulates is float64 either
way: the interaction phases, norms, inner products, the adjoint's reductions and the Lanczos
matrices. "auto" is complex128 on the CPU and complex64 on CUDA. MPS has no complex128, so
it's refused.
"""

import math

import torch

from cosmiq._errors import FormatError

CHUNK = 1 << 18
"""Amplitudes per chunk, all rows together, when a complex64 array is widened to complex128
for a reduction: its scratch is 4 MiB, whatever B and N are (`column_step`)."""
ROUNDING = 0.1
"""κ in `split`'s rounding term κ·√N·eps·layers, for Strang. A state's rounding grows about
linearly with the rotation layers; with ψ(T) rescaled to ψ₀'s norm in complex64 (most of the
drift on smooth drives is the norm), complex64 against complex128 at equal n_sub gave
κ ≤ 0.042 per layer (N = 4-16, smooth and random drives, 300-3,000 cells): a 2.4x margin."""
ROUNDING_FOURTH = 0.05
"""The same for the fourth-order scheme, per layer: ≤ 0.021 measured, a 2.4x margin."""
KRYLOV_ROUNDING = 0.0625
"""The same for `krylov`, per exponential: ≤ 0.031·√N measured (N = 4, 6; 300-3,000 cells)."""


def storage_dtype(precision: str, device: torch.device) -> torch.dtype:
    """The complex dtype a state is stored in, for `precision` on `device`."""
    if device.type == "mps":
        raise FormatError(
            "the emulator doesn't run on 'mps': it has no complex128 (plan §4.7);"
            " use device 'cpu' or 'cuda'"
        )
    if precision == "double":
        return torch.complex128
    if precision == "single":
        return torch.complex64
    return torch.complex64 if device.type == "cuda" else torch.complex128


def dtype_name(dtype: torch.dtype) -> str:
    return "complex128" if dtype == torch.complex128 else "complex64"


def real_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.complex128 else torch.float32


def default_tol(dtype: torch.dtype) -> float:
    """The error target when `tol` is None: 1e-6 in complex128, 1e-4 in complex64."""
    return 1e-6 if dtype == torch.complex128 else 1e-4


def certificate_limit(dtype: torch.dtype) -> float:
    """Above this ‖ψ₀^rebuilt - ψ₀‖₂, the adjoint's gradient isn't trusted."""
    return 1e-8 if dtype == torch.complex128 else 1e-4


def finest_tol(dtype: torch.dtype) -> float:
    """The smallest `tol` the dtype can resolve: ten times its machine epsilon."""
    return 10.0 * torch.finfo(real_dtype(dtype)).eps


def rounding_error(atoms: int, steps: int, dtype: torch.dtype, kappa: float = ROUNDING) -> float:
    """The state's rounding after `steps` steps (or Krylov exponentials) in `dtype`."""
    return kappa * math.sqrt(atoms) * torch.finfo(real_dtype(dtype)).eps * steps


def column_step(rows: int) -> int:
    """Columns per chunk of a [rows, D] array, so that a chunk holds at most CHUNK
    amplitudes."""
    return max(1, CHUNK // max(1, rows))


def row_norms(x: torch.Tensor) -> torch.Tensor:
    """‖x_b‖₂ for every row of [R, D], in float64."""
    if x.dtype == torch.complex128:
        norms: torch.Tensor = torch.linalg.vector_norm(x, dim=-1)
        return norms
    total = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
    step = column_step(x.shape[0])
    for start in range(0, x.shape[-1], step):
        part = x[:, start : start + step].to(torch.complex128)
        total += torch.linalg.vector_norm(part, dim=-1) ** 2
    return total.sqrt()


def renormalize(x: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    """x [R, D] scaled in place, row by row, to the float64 norms it should have (rows of
    norm 0 are left alone). The evolution is unitary, so this is exact in exact arithmetic:
    in complex64 it removes the rounding's norm drift, which is most of it on smooth drives."""
    now = row_norms(x)
    scale = torch.where(now > 0, norms / torch.where(now > 0, now, 1.0), 1.0)
    return x.mul_(scale.to(x.dtype)[:, None])


def row_dots(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """⟨a_b, b_b⟩ = Σ conj(a)·b for every row of [R, D], in complex128."""
    if a.dtype == torch.complex128:
        dots: torch.Tensor = torch.linalg.vecdot(a, b, dim=-1)
        return dots
    total = torch.zeros(a.shape[0], dtype=torch.complex128, device=a.device)
    step = column_step(a.shape[0])
    for start in range(0, a.shape[-1], step):
        stop = start + step
        total += torch.linalg.vecdot(
            a[:, start:stop].to(torch.complex128), b[:, start:stop].to(torch.complex128), dim=-1
        )
    return total
