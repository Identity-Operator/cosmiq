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
"""Amplitudes per chunk when a complex64 array is widened to complex128 for a reduction."""
ROUNDING = 0.5
"""κ in `split`'s rounding term κ·√N·eps·steps. A state's rounding grows linearly with the
steps, since the cast operators' rounding is coherent from step to step: split in complex64
against complex128 at equal n_sub gave κ ≤ 0.21·√N (N = 2-12, smooth and random drives,
300-48,000 steps), so this is a 2x margin."""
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


def row_norms(x: torch.Tensor) -> torch.Tensor:
    """‖x_b‖₂ for every row of [R, D], in float64."""
    if x.dtype == torch.complex128:
        norms: torch.Tensor = torch.linalg.vector_norm(x, dim=-1)
        return norms
    total = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[-1], CHUNK):
        part = x[:, start : start + CHUNK].to(torch.complex128)
        total += torch.linalg.vector_norm(part, dim=-1) ** 2
    return total.sqrt()


def row_dots(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """⟨a_b, b_b⟩ = Σ conj(a)·b for every row of [R, D], in complex128."""
    if a.dtype == torch.complex128:
        dots: torch.Tensor = torch.linalg.vecdot(a, b, dim=-1)
        return dots
    total = torch.zeros(a.shape[0], dtype=torch.complex128, device=a.device)
    for start in range(0, a.shape[-1], CHUNK):
        stop = start + CHUNK
        total += torch.linalg.vecdot(
            a[:, start:stop].to(torch.complex128), b[:, start:stop].to(torch.complex128), dim=-1
        )
    return total
