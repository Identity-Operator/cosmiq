"""The precision policy, and the float64 reductions behind complex64 storage."""

import pytest
import torch

from cosmiq._errors import FormatError
from cosmiq.emulator import _precision
from cosmiq.emulator._precision import (
    certificate_limit,
    default_tol,
    dtype_name,
    finest_tol,
    real_dtype,
    rounding_error,
    row_dots,
    row_norms,
    storage_dtype,
)
from cosmiq.emulator._split import finish

C64, C128 = torch.complex64, torch.complex128


def test_auto_is_double_on_the_cpu_and_single_on_cuda() -> None:
    assert storage_dtype("auto", torch.device("cpu")) == C128
    assert storage_dtype("auto", torch.device("cuda")) == C64
    for device in ("cpu", "cuda"):
        assert storage_dtype("double", torch.device(device)) == C128
        assert storage_dtype("single", torch.device(device)) == C64


def test_mps_is_refused() -> None:
    with pytest.raises(FormatError, match="mps"):
        storage_dtype("double", torch.device("mps"))


def test_the_dtype_tables() -> None:
    assert (dtype_name(C128), dtype_name(C64)) == ("complex128", "complex64")
    assert (real_dtype(C128), real_dtype(C64)) == (torch.float64, torch.float32)
    assert (default_tol(C128), default_tol(C64)) == (1e-6, 1e-4)
    assert (certificate_limit(C128), certificate_limit(C64)) == (1e-8, 1e-4)
    assert finest_tol(C128) == pytest.approx(2.2e-15, rel=0.01)
    assert finest_tol(C64) == pytest.approx(1.19e-6, rel=0.01)


def test_norms_and_dots_are_float64_in_both_dtypes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_precision, "CHUNK", 5)  # several chunks
    g = torch.Generator().manual_seed(1)
    a = torch.randn(3, 17, dtype=C128, generator=g)
    b = torch.randn(3, 17, dtype=C128, generator=g)
    norms, dots = row_norms(a), row_dots(a, b)
    assert norms.dtype == torch.float64
    assert torch.allclose(norms, (a.abs() ** 2).sum(-1).sqrt())
    assert torch.allclose(dots, (a.conj() * b).sum(-1))
    a64, b64 = a.to(C64), b.to(C64)
    assert row_norms(a64).dtype == torch.float64
    assert torch.allclose(row_norms(a64), row_norms(a64.to(C128)), rtol=1e-15)
    assert row_dots(a64, b64).dtype == C128
    assert torch.allclose(row_dots(a64, b64), row_dots(a64.to(C128), b64.to(C128)), rtol=1e-14)


def test_the_rounding_model_is_linear_in_the_steps() -> None:
    eps = torch.finfo(torch.float32).eps
    assert rounding_error(9, 1000, C64) == pytest.approx(_precision.ROUNDING * 3 * eps * 1000)
    assert rounding_error(9, 2000, C64) == pytest.approx(2 * rounding_error(9, 1000, C64))
    assert rounding_error(9, 1000, C64, kappa=0.0625) == pytest.approx(0.0625 * 3 * eps * 1000)
    assert rounding_error(9, 1000, C128) < 1e-12


def test_a_chunk_holds_at_most_chunk_amplitudes_over_all_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _precision.column_step(1) == _precision.CHUNK
    assert _precision.column_step(0) == _precision.CHUNK
    assert _precision.column_step(4) == _precision.CHUNK // 4
    assert _precision.column_step(2 * _precision.CHUNK) == 1  # one column of many rows
    monkeypatch.setattr(_precision, "CHUNK", 6)
    assert _precision.column_step(4) == 1


def test_renormalize_restores_each_rows_norm_and_leaves_zero_rows() -> None:
    g = torch.Generator().manual_seed(2)
    x = torch.randn(3, 16, dtype=C128, generator=g)
    x[1] = 0.0
    target = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)
    single = x.to(C64)
    out = _precision.renormalize(single, target)
    assert out is single  # in place
    assert torch.allclose(row_norms(out), torch.tensor([1.0, 0.0, 0.5], dtype=torch.float64))
    assert bool((out[1] == 0).all())
    direction = x[2] / x[2].norm()
    assert torch.allclose(out[2].to(C128) / 0.5, direction, atol=1e-6)


def test_a_complex64_run_ends_at_its_start_norm() -> None:
    g = torch.Generator().manual_seed(3)
    drifted = (1 + 1e-4) * torch.randn(2, 8, dtype=C64, generator=g)
    norms = torch.tensor([3.0, 4.0], dtype=torch.float64)
    assert torch.allclose(row_norms(finish(drifted, norms)), norms, rtol=1e-7)
    double = torch.randn(2, 8, dtype=C128, generator=g)
    kept = double.clone()
    assert torch.equal(finish(double, norms), kept)  # complex128 isn't rescaled
