"""Whether torch's float64 cos and sin (and torch.polar's) give the C library's bits, those of
`math.cos` and `math.sin`, which are what the compiled engine's `f64::cos` and `f64::sin` call.

Where they do, the torch path's uᵢ (`_hamiltonian.single_atom_u`: cos, sin, polar and IEEE
arithmetic, none of it fused) is the engine's bit for bit, and the tests hold the two bitwise
equal. Where they don't, torch's own vectorized kernels round some angles differently in the last
bit; the two then agree to rounding, and those tests hold them to it. On x86 and on Linux on
arm64 the two were bitwise equal in every run; on macOS on arm64 (GitHub's macos-latest runners)
they were not, the case this module tells apart."""

import math

import torch

F64 = torch.float64

SPREAD = torch.linspace(-64.0, 64.0, 8193, dtype=F64)
"""A spread of angles for a test whose own angles aren't at hand."""


def trig_is_libm(angles: torch.Tensor = SPREAD) -> bool:
    """Whether torch's cos, sin and polar give `math`'s bits at every one of `angles`."""
    flat = angles.detach().to(F64).reshape(-1).contiguous()
    values = flat.tolist()
    cos = torch.tensor([math.cos(x) for x in values], dtype=F64)
    sin = torch.tensor([math.sin(x) for x in values], dtype=F64)
    polar = torch.polar(torch.ones_like(flat), flat)
    pairs = ((flat.cos(), cos), (flat.sin(), sin), (polar.real, cos), (polar.imag, sin))
    return all(torch.equal(got, want) for got, want in pairs)
