"""The precision policy (WP4, agent A; plan §4.7).

The state is stored in complex128 or complex64. Everything that accumulates is float64 either
way: the interaction phases, norms, inner products, the adjoint's reductions and the Lanczos
matrices. "auto" is complex128 on the CPU and complex64 on CUDA. MPS has no complex128, so
it's refused.
"""

import math

import torch

from cosmiq._errors import refuse

CHUNK = 1 << 18
"""Amplitudes per chunk, all rows together, when a complex64 array is widened to complex128
for a reduction: its scratch is 4 MiB, whatever B and N are (`column_step`)."""
ROUNDING = 0.1
"""κ in `split`'s rounding term κ·√N·eps·layers, for Strang on `torch-kron`, whose rotation
layer rounds one Kronecker factor per group of at most five atoms to complex64 and applies it
as one GEMM. A state's rounding grows about linearly with the rotation layers; with ψ(T)
rescaled to ψ₀'s norm in complex64 (most of the drift on smooth drives is the norm), complex64
against complex128 at equal n_sub gave κ ≤ 0.042 per layer (N = 4-16, smooth and random
drives, 300-3,000 cells): a 2.4x margin. The κ check's Part A (244 `torch-kron` runs end to
end: N = 2-14, steps of 17 ps to 7 ns, random, product and ground initial states) measured up
to 1.39x this term (a random initial state, 50 ps steps); the Richardson part, whose probe gap
carries complex64's rounding too, still kept every estimate above the actual error (worst
0.83)."""
ROUNDING_FOURTH = 0.05
"""The same for the fourth-order scheme, per layer: ≤ 0.021 measured, a 2.4x margin. Part A
measured up to 1.48x this term on `torch-kron` (|g…g⟩, 0.3 ns steps; estimates worst 0.65)."""
PER_ATOM_ROUNDING = 0.3
"""κ for Strang where the rotation layer applies each atom's 2 x 2 factor, rounded to
complex64, atom by atom (`_split.PER_ATOM_BACKENDS`): N factor roundings a layer, repeated in
every substep of the cell, against `torch-kron`'s one per group of at most five atoms.
- `torch-ref`: Part A (172 runs, steps of 17 ps to 15 ns) measured up to 2.27x `ROUNDING`'s
  term (κ 0.227: a random initial state, 0.1 ns steps). With that κ, a random initial state
  under a tol complex64 can't reach gave estimates up to 1.19x under the actual error (N = 6,
  1,883 cells at 4 µm, n_sub 16; 8 of 8 seeds). 0.3 is a 1.3x margin over the largest.
- Triton: the same arithmetic in its forward pass (a CPU emulation of the kernel reproduced
  `torch-ref`'s rounding; with FMA 1.06-1.59x `torch-kron`'s term); not yet measured on a GPU
  in these corners."""
PER_ATOM_ROUNDING_FOURTH = 0.2
"""The same for the fourth-order scheme: on `torch-ref`, up to 3.0x `ROUNDING_FOURTH`'s term in
Part A (κ 0.150: N = 8, phase jumps, a product initial state, 0.6 ns steps), a 1.3x margin."""
KRYLOV_ROUNDING = 0.0625
"""The same for `krylov`, per exponential: ≤ 0.031·√N measured (N = 4, 6; 300-3,000 cells)."""


def storage_dtype(precision: str, device: torch.device) -> torch.dtype:
    """The complex dtype a state is stored in, for `precision` on `device`."""
    if device.type == "mps":
        refuse("API_MPS")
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


def single_floor(n_atoms: int, n_cells: int, *, krylov: bool, per_atom: bool) -> float:
    """The smallest error estimate a complex64 run of `n_cells` engine cells can report: its
    rounding term alone, at one substep (or one Krylov exponential) a cell, with the smallest κ
    of the paths left open: KRYLOV_ROUNDING when krylov may run, else PER_ATOM_ROUNDING (a
    per-atom backend, Strang) or ROUNDING (torch-kron, Strang)."""
    kappa = KRYLOV_ROUNDING if krylov else (PER_ATOM_ROUNDING if per_atom else ROUNDING)
    return rounding_error(n_atoms, n_cells, torch.complex64, kappa)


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
