import math
from typing import Any

import numpy as np
import pytest
import torch
from torch.autograd.gradcheck import gradcheck

import cosmiq as cq
from cosmiq import FormatError, Waveform

F64 = torch.float64


def test_pwl_stores_float_times_and_values() -> None:
    waveform = cq.pwl([0, 1, 2.5], [0, 3, 1.5])
    assert waveform.kind == "pwl"
    assert waveform.times == (0.0, 1.0, 2.5)
    assert waveform.values == (0.0, 3.0, 1.5)
    assert all(type(t) is float for t in waveform.times)
    assert all(type(v) is float for v in waveform.values)
    assert waveform.duration == 2.5
    assert waveform.free == (False, False, False)


def test_numpy_numbers_are_accepted() -> None:
    times: Any = np.array([0.0, 1.0])
    values: Any = [np.float32(1.0), np.int64(2)]
    waveform = cq.pwl(times, values)
    assert waveform.values == (1.0, 2.0)


def test_pwc_has_one_value_per_segment() -> None:
    waveform = cq.pwc([0.0, 1.0, 3.0], [0.5, -0.5])
    assert waveform.kind == "pwc"
    assert waveform.duration == 3.0
    assert waveform.free == (False, False)


def test_tensor_values_are_free_and_kept_as_is() -> None:
    p = torch.tensor(2.0, dtype=F64, requires_grad=True)
    waveform = cq.pwl([0.0, 1.0], [0.0, p])
    assert waveform.free == (False, True)
    assert waveform.values[1] is p


@pytest.mark.parametrize(
    ("times", "values", "message"),
    [
        ([0.0, 1.0], [1.0], "2 breakpoint times needs 2 values, got 1"),
        ([0.0], [1.0], r"\[RT\] a pwl waveform needs at least two breakpoint times"),
        ([0.1, 1.0], [1.0, 1.0], r"\[RT\] breakpoint times must start at 0, got 0.1"),
        ([0.0, 1.0, 1.0], [1.0, 1.0, 1.0], r"\[RT\].*increase strictly: t\[1\] = 1.0"),
        ([0.0, 2.0, 1.0], [1.0, 1.0, 1.0], r"\[RT\].*increase strictly"),
        ([0.0, math.nan], [1.0, 1.0], r"\[RF\] t\[1\] is nan"),
        ([0.0, math.inf], [1.0, 1.0], r"\[RF\] t\[1\] is inf"),
        ([0.0, True], [1.0, 1.0], r"\[RT\].*fixed numbers of µs, got bool at t\[1\]"),
        ([0.0, torch.tensor(1.0)], [1.0, 1.0], r"\[RT\].*got Tensor at t\[1\]"),
        ([0.0, 1.0], [1.0, math.nan], r"\[RF\] value 1 is nan"),
        ([0.0, 1.0], [1.0, "2"], "value 1 must be a number or a tensor, got str"),
        ([0.0, 1.0], [1.0, False], "value 1 must be a number or a tensor, got bool"),
    ],
)
def test_pwl_structural_checks(times: Any, values: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        cq.pwl(times, values)


def test_times_given_as_a_tensor_are_refused() -> None:
    with pytest.raises(FormatError, match=r"\[RT\] breakpoint times are fixed numbers"):
        cq.pwl(torch.tensor([0.0, 1.0]), [1.0, 1.0])  # type: ignore[arg-type]


def test_pwc_shape_and_time_checks() -> None:
    with pytest.raises(FormatError, match="2 segment edges needs 1 values, got 2"):
        cq.pwc([0.0, 1.0], [1.0, 2.0])
    with pytest.raises(FormatError, match=r"\[RT\] a pwc waveform needs at least two segment"):
        cq.pwc([0.0], [])


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (torch.tensor([1.0 + 1j]), "must be a real tensor"),
        (torch.tensor([True]), "must be a real tensor"),
        (torch.zeros(2, 2), r"0-d tensor or a \[B\] batch.*\(2, 2\)"),
        (torch.zeros(0), r"0-d tensor or a \[B\] batch.*\(0,\)"),
    ],
)
def test_tensor_values_must_be_real_scalars_or_batches(value: torch.Tensor, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        cq.pwl([0.0, 1.0], [0.0, value])


def test_a_waveform_kind_is_pwl_or_pwc() -> None:
    with pytest.raises(FormatError, match="'pwl' or 'pwc', not 'spline'"):
        Waveform("spline", (0.0, 1.0), (0.0, 1.0))  # type: ignore[arg-type]


def test_batched_values_must_agree_on_the_batch_size() -> None:
    with pytest.raises(FormatError, match=r"different batch sizes: \[2, 3\]"):
        cq.pwl([0.0, 1.0], [torch.zeros(2), torch.zeros(3)])


def test_tensor_of_floats_only() -> None:
    out = cq.pwl([0.0, 1.0], [1.0, 2.0]).tensor()
    assert out.dtype == F64
    assert out.shape == (1, 2)
    torch.testing.assert_close(out, torch.tensor([[1.0, 2.0]], dtype=F64))


def test_tensor_mixes_floats_and_parameters_and_keeps_the_graph() -> None:
    p = torch.nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
    out = cq.pwl([0.0, 1.0, 2.0], [0.0, p, 1.0]).tensor()
    assert out.dtype == F64
    assert out.shape == (1, 3)
    torch.autograd.backward(out.sum())
    assert p.grad is not None
    assert float(p.grad) == 1.0


def test_tensor_broadcasts_floats_and_scalars_to_the_batch() -> None:
    x = torch.tensor([1.0, 2.0, 3.0], dtype=F64)
    p = torch.tensor(5.0, dtype=F64)
    out = cq.pwl([0.0, 1.0, 2.0], [0.5, p, x]).tensor()
    torch.testing.assert_close(
        out, torch.tensor([[0.5, 5.0, 1.0], [0.5, 5.0, 2.0], [0.5, 5.0, 3.0]], dtype=F64)
    )


def test_tensor_takes_the_requested_dtype_and_device() -> None:
    p = torch.tensor(1.0, dtype=F64)
    assert cq.pwl([0.0, 1.0], [0.0, p]).tensor().device == p.device
    out = cq.pwl([0.0, 1.0], [0.0, p]).tensor(device=torch.device("cpu"), dtype=torch.float32)
    assert out.device.type == "cpu"
    assert out.dtype == torch.float32


def test_tensor_refuses_non_finite_tensor_values() -> None:
    x = torch.tensor([1.0, math.inf], dtype=F64)
    with pytest.raises(FormatError, match=r"\[RF\] value 1 \(batch row 1\) is inf"):
        cq.pwl([0.0, 1.0], [0.0, x]).tensor()


def test_gradcheck_through_batched_stacking() -> None:
    def values(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return cq.pwl([0.0, 1.0, 2.0, 3.0], [0.0, p * p, x * p, x.sin()]).tensor()

    x = torch.tensor([0.3, -1.2, 2.0], dtype=F64, requires_grad=True)
    p = torch.tensor(0.7, dtype=F64, requires_grad=True)
    assert gradcheck(values, (x, p))


def test_constant() -> None:
    p = torch.tensor(2.0, dtype=F64)
    waveform = cq.constant(1.5, p)
    assert waveform.kind == "pwl"
    assert waveform.times == (0.0, 1.5)
    assert waveform.values[0] is p
    assert waveform.values[1] is p


def test_sampled_from_a_list() -> None:
    waveform = cq.sampled(0.25, [0.0, 1.0, 2.0])
    assert waveform.kind == "pwl"
    assert waveform.times == (0.0, 0.25, 0.5)
    assert waveform.values == (0.0, 1.0, 2.0)


def test_sampled_from_tensors_keeps_gradients() -> None:
    samples = torch.tensor([0.0, 1.0, 4.0], dtype=F64, requires_grad=True)
    waveform = cq.sampled(0.004, samples)
    assert waveform.times == (0.0, 0.004, 0.008)
    assert waveform.free == (True, True, True)
    torch.autograd.backward(waveform.tensor().sum())
    assert samples.grad is not None
    torch.testing.assert_close(samples.grad, torch.ones(3, dtype=F64))
    batched = cq.sampled(1.0, torch.arange(6, dtype=F64).reshape(2, 3))
    torch.testing.assert_close(batched.tensor(), torch.arange(6, dtype=F64).reshape(2, 3))


@pytest.mark.parametrize(
    ("dt", "samples", "message"),
    [
        (0.0, [0.0, 1.0], "dt must be positive"),
        (-1.0, [0.0, 1.0], "dt must be positive"),
        (math.nan, [0.0, 1.0], r"\[RF\] dt is nan"),
        ("1", [0.0, 1.0], "dt must be a number"),
        (1.0, torch.zeros(1, 2, 3), r"\[K\] or \[B, K\], got shape \(1, 2, 3\)"),
        (1.0, [0.0], "at least two breakpoint times"),
    ],
)
def test_sampled_checks(dt: Any, samples: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        cq.sampled(dt, samples)


def test_pwl_also_takes_a_tensor_of_values() -> None:
    assert cq.pwl([0.0, 1.0], torch.tensor([1.0, 2.0])).free == (True, True)
    batched = cq.pwl([0.0, 1.0], torch.zeros(4, 2, dtype=F64))
    assert cq.pwc([0.0, 1.0, 2.0], torch.zeros(3, 2, dtype=F64)).tensor().shape == (3, 2)
    assert batched.tensor().shape == (4, 2)


def test_pad_to_extends_pwl_with_the_last_value() -> None:
    p = torch.tensor(1.0, dtype=F64)
    padded = cq.pad_to(cq.pwl([0.0, 1.0], [0.0, p]), 3.0)
    assert padded.times == (0.0, 1.0, 3.0)
    assert padded.values[2] is p


def test_pad_to_extends_pwl_with_a_given_value() -> None:
    padded = cq.pad_to(cq.pwl([0.0, 1.0], [0.0, 2.0]), 3.0, value=0.0)
    assert padded.values == (0.0, 2.0, 0.0)


def test_pad_to_extends_the_last_pwc_segment_or_adds_one() -> None:
    waveform = cq.pwc([0.0, 1.0], [0.5])
    assert cq.pad_to(waveform, 2.0) == cq.pwc([0.0, 2.0], [0.5])
    assert cq.pad_to(waveform, 2.0, value=1.5) == cq.pwc([0.0, 1.0, 2.0], [0.5, 1.5])


def test_pad_to_its_own_end_is_a_no_op() -> None:
    waveform = cq.pwl([0.0, 1.0], [0.0, 2.0])
    assert cq.pad_to(waveform, 1.0) is waveform


@pytest.mark.parametrize(("t", "value"), [(0.5, None), (1.0, 3.0), (0.5, 3.0)])
def test_pad_to_never_shortens(t: float, value: float | None) -> None:
    with pytest.raises(FormatError, match="can't shorten or re-end"):
        cq.pad_to(cq.pwl([0.0, 1.0], [0.0, 2.0]), t, value)


def test_pad_to_needs_a_waveform_and_a_finite_time() -> None:
    with pytest.raises(FormatError, match="pad_to needs a Waveform, got float"):
        cq.pad_to(1.0, 2.0)  # type: ignore[arg-type]
    with pytest.raises(FormatError, match=r"\[RF\] t is inf"):
        cq.pad_to(cq.pwl([0.0, 1.0], [0.0, 2.0]), math.inf)
