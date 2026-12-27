"""Whether torch's float64 cos and sin (and torch.polar's) give the C library's bits, those of
`math.cos` and `math.sin`, which are what the compiled engine's `f64::cos` and `f64::sin` call,
at a given set of angles.

Where they do, the torch path's uᵢ (`_hamiltonian.single_atom_u`: cos, sin, polar and IEEE
arithmetic, none of it fused) is the engine's bit for bit at those angles, and a test holds the
two bitwise equal; where they don't, the two agree to rounding, and a test holds them to it.
torch's vectorized kernels round some angles apart from the C library's on x86 too (a spread of
8,193 angles in [-64, 64] is not bitwise), so the question is asked at a test's own angles. At the
closed-form test's angles (test_rust.py) uᵢ was the engine's bit for bit on x86 and on Linux on
arm64, and apart from it in the last bits on macOS on arm64 (GitHub's macos-latest runners)."""

import math

import torch

F64 = torch.float64


def trig_is_libm(angles: torch.Tensor) -> bool:
    """Whether torch's cos, sin and polar give `math`'s bits at every one of `angles`."""
    flat = angles.detach().to(F64).reshape(-1).contiguous()
    values = flat.tolist()
    cos = torch.tensor([math.cos(x) for x in values], dtype=F64)
    sin = torch.tensor([math.sin(x) for x in values], dtype=F64)
    polar = torch.polar(torch.ones_like(flat), flat)
    pairs = ((flat.cos(), cos), (flat.sin(), sin), (polar.real, cos), (polar.imag, sin))
    return all(torch.equal(got, want) for got, want in pairs)
