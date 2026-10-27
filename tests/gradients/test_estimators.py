"""SPSA and central finite differences (cosmiq.gradients; plan §3.3, M7), against the adjoint.

The emulated function is a two-atom pulse, run untargeted with `spec=` so that the device's
value grid doesn't round it: a smooth f, in double precision, with tol 1e-10. Its constants
were measured once (C below), and every test runs a fixed seed.
"""

import itertools
import math

import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.devices import get
from cosmiq.emulator import density
from cosmiq.gradients import Jacobian, finite_diff, spsa
from cosmiq.gradients._estimators import FD_STEP, SPSA_SAMPLES, SPSA_STEP

F64 = torch.float64
REF = get("cosmiq-ref-1")
REGISTER = cq.Register.chain(2, spacing=9.0)
T = [0.0, 0.04, 0.16, 0.2]
WEIGHTS = torch.tensor([1.0, -0.5], dtype=F64)
EMULATOR = cq.Emulator(precision="double", tol=1e-10, gradient="adjoint")
THETA = torch.tensor([12.0, 8.0, 20.0], dtype=F64)  # Ω up, Ω down (rad/µs), Δ (rad/µs)

FD_C = 2.591e-5
"""|FD - g|₂ / h² for this f, measured at h = 0.4 ... 0.025 (it held to 4 digits)."""
SPSA_C = 4.86e-5
"""|ĝ(c) - ĝ(0)| / c² for this f, its worst component, measured over 10 fixed directions."""


def emulated(theta: torch.Tensor) -> torch.Tensor:
    up, down, delta = theta[0], theta[1], theta[2]
    drive = cq.GlobalDrive(
        cq.pwl(T, [0.0, up, down, 0.0]), cq.pwl([0.0, 0.2], [delta, -0.5 * delta]), phase=0.0
    )
    result = EMULATOR.run(
        cq.Schedule.from_drive(REGISTER, drive), spec=REF, observables=[density()]
    )
    loss: torch.Tensor = (result.expectations["density"][0] * WEIGHTS).sum()
    return loss


@pytest.fixture(scope="module")
def adjoint() -> torch.Tensor:
    theta = THETA.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(emulated(theta), [theta])
    return grad


def test_finite_differences_have_an_h_squared_bias(adjoint: torch.Tensor) -> None:
    errors = []
    for h in (0.4, 0.2, 0.1, 0.05):
        jacobian = finite_diff(emulated, THETA, step=h)
        assert jacobian.value.dtype == F64
        assert jacobian.value.shape == (3,)
        assert jacobian.stderr is None
        assert jacobian.evaluations == 6
        error = float((jacobian.value - adjoint).norm())
        assert error <= 1.05 * FD_C * h**2
        errors.append(error)
    for wide, narrow in itertools.pairwise(errors):
        assert 3.9 < wide / narrow < 4.1  # halving h quarters the error


def test_spsa_is_within_its_standard_error_and_a_c_squared_bias(adjoint: torch.Tensor) -> None:
    c = 0.2
    jacobian = spsa(emulated, THETA, samples=50, step=c, seed=11)
    assert jacobian.evaluations == 100
    assert jacobian.stderr is not None
    assert bool((jacobian.stderr > 0).all())
    assert bool(((jacobian.value - adjoint).abs() <= 4 * jacobian.stderr + SPSA_C * c**2).all())


def test_spsa_bias_falls_as_c_squared() -> None:
    # The same seed, so the same directions: what changes with c is the bias alone.
    limit = spsa(emulated, THETA, samples=10, step=1e-3, seed=5).value
    gaps = []
    for c in (0.4, 0.2, 0.1):
        gap = (spsa(emulated, THETA, samples=10, step=c, seed=5).value - limit).abs()
        assert bool((gap <= 1.05 * SPSA_C * c**2).all())
        gaps.append(gap)
    for wide, narrow in itertools.pairwise(gaps):
        assert bool(((wide / narrow > 3.9) & (wide / narrow < 4.1)).all())


def test_spsa_is_unbiased_on_a_quadratic() -> None:
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(4, 4, generator=generator, dtype=F64)
    a = a + a.T
    b = torch.randn(4, generator=generator, dtype=F64)
    theta = torch.randn(4, generator=generator, dtype=F64)

    def quadratic(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x @ a @ x + b @ x

    exact = a @ theta + b
    small = spsa(quadratic, theta, samples=2000, step=0.01, seed=3)
    assert small.stderr is not None
    assert bool(((small.value - exact).abs() <= 4 * small.stderr).all())
    # No bias at any c: with the same directions, every c gives the same estimate.
    for c in (1.0, 10.0):
        torch.testing.assert_close(
            spsa(quadratic, theta, samples=2000, step=c, seed=3).value,
            small.value,
            rtol=1e-9,
            atol=1e-9,
        )


def test_spsa_at_large_c_shows_its_bias_and_at_small_c_hides_it() -> None:
    def curved(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x).sum() + x[0] * x[1] * x[2]

    theta = torch.tensor([0.3, -0.7, 1.1], dtype=F64)
    exact = torch.cos(theta) + torch.stack(
        [theta[1] * theta[2], theta[0] * theta[2], theta[0] * theta[1]]
    )
    wide = spsa(curved, theta, samples=4000, step=1.5, seed=2)
    narrow = spsa(curved, theta, samples=4000, step=0.05, seed=2)
    assert wide.stderr is not None
    assert narrow.stderr is not None
    assert bool(((wide.value - exact).abs() > 4 * wide.stderr).any())  # the c² bias shows
    assert bool(((narrow.value - exact).abs() <= 4 * narrow.stderr).all())


def test_one_parameter_spsa_is_a_central_difference() -> None:
    theta = torch.tensor([0.4], dtype=F64)
    jacobian = spsa(torch.exp, theta, samples=3, step=0.1, seed=0)
    torch.testing.assert_close(jacobian.value, finite_diff(torch.exp, theta, step=0.1).value)
    assert jacobian.stderr is not None
    torch.testing.assert_close(jacobian.stderr, torch.zeros(1, 1, dtype=F64))  # out [1], P = 1


def test_a_vector_function_gives_a_jacobian() -> None:
    matrix = torch.arange(12, dtype=F64).reshape(2, 2, 3)

    def linear(x: torch.Tensor) -> torch.Tensor:
        return matrix @ x

    theta = torch.tensor([1.0, -2.0, 0.5], dtype=F64)
    central = finite_diff(linear, theta)
    assert central.value.shape == (2, 2, 3)
    torch.testing.assert_close(central.value, matrix)
    sampled = spsa(linear, theta, samples=4, seed=1)
    assert sampled.value.shape == sampled.stderr.shape == (2, 2, 3)  # type: ignore[union-attr]


def test_one_direction_has_no_standard_error() -> None:
    jacobian = spsa(torch.sum, torch.zeros(2, dtype=F64), samples=1, seed=0)
    assert jacobian.evaluations == 2
    assert jacobian.stderr is not None
    assert bool(torch.isnan(jacobian.stderr).all())


def test_the_defaults() -> None:
    calls: list[torch.Tensor] = []

    def record(x: torch.Tensor) -> torch.Tensor:
        calls.append(x)
        return x.sum()

    theta = torch.zeros(2, dtype=torch.float32)
    assert spsa(record, theta, seed=0).evaluations == 2 * SPSA_SAMPLES
    assert {round(float(x.abs().max()), 12) for x in calls} == {SPSA_STEP}
    assert all(x.dtype == F64 and not x.requires_grad for x in calls)
    calls.clear()
    assert finite_diff(record, theta).evaluations == 4
    assert {round(float(x.abs().max()), 12) for x in calls} == {FD_STEP}


def test_seeds_choose_the_directions() -> None:
    def f(x: torch.Tensor) -> torch.Tensor:
        return x.pow(3).sum()

    theta = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=F64)
    first = spsa(f, theta, samples=3, seed=7).value
    torch.testing.assert_close(spsa(f, theta, samples=3, seed=7).value, first)
    assert not torch.equal(spsa(f, theta, samples=3, seed=8).value, first)
    torch.manual_seed(1)
    drawn = spsa(f, theta, samples=3).value  # seed=None: drawn from torch's generator
    torch.manual_seed(1)
    torch.testing.assert_close(spsa(f, theta, samples=3).value, drawn)


def test_fn_gets_a_copy_and_may_return_a_number() -> None:
    def careless(x: torch.Tensor) -> float:
        value = float(x.sum())
        x.zero_()
        return value

    theta = torch.tensor([1.0, 2.0], dtype=F64)
    jacobian = finite_diff(careless, theta, step=0.5)  # type: ignore[arg-type]
    torch.testing.assert_close(jacobian.value, torch.ones(2, dtype=F64))
    torch.testing.assert_close(theta, torch.tensor([1.0, 2.0], dtype=F64))


def test_the_value_is_float64_on_the_device_of_theta() -> None:
    jacobian = finite_diff(lambda x: x.to(torch.float32).sum(), torch.ones(2, dtype=F64))
    assert jacobian.value.dtype == F64
    assert jacobian.value.device == torch.device("cpu")
    assert isinstance(jacobian, Jacobian)


@pytest.mark.parametrize(
    ("theta", "message"),
    [
        ([1.0, 2.0], "theta must be a real floating-point torch tensor, not list"),
        (torch.ones(2, dtype=torch.int64), "not torch.int64"),
        (torch.ones(2, 2, dtype=F64), r"one axis of P >= 1 values, got shape \[2, 2\]"),
        (torch.ones(0, dtype=F64), r"got shape \[0\]"),
        (torch.tensor([1.0, math.inf], dtype=F64), "theta must be finite"),
    ],
)
def test_theta_is_checked(theta: object, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        finite_diff(torch.sum, theta)  # type: ignore[arg-type]
    with pytest.raises(FormatError, match=message):
        spsa(torch.sum, theta)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"samples": 0}, "samples must be a whole number >= 1, not 0"),
        ({"samples": True}, "not True"),
        ({"samples": 2.0}, "not 2.0"),
        ({"step": 0.0}, "step must be positive and finite, got 0.0"),
        ({"step": -1}, "got -1.0"),
        ({"step": math.inf}, "got inf"),
        ({"step": "big"}, "step must be a number, not str"),
        ({"step": True}, "not bool"),
        ({"seed": -1}, "seed must be a whole number >= 0, not -1"),
        ({"seed": True}, "not True"),
    ],
)
def test_settings_are_checked(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(FormatError, match=message):
        spsa(torch.sum, torch.ones(2, dtype=F64), **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (
            torch.ones(1, dtype=torch.complex128),
            "fn must return a real tensor, not torch.complex128",
        ),
        (torch.ones(1, dtype=torch.bool), "not torch.bool"),
        ("1.0", "not str"),
        (True, "not bool"),
    ],
)
def test_what_fn_returns_is_checked(value: object, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        finite_diff(lambda x: value, torch.ones(2, dtype=F64))  # type: ignore[arg-type,return-value]


def test_fn_must_keep_its_shape() -> None:
    def growing(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(int(x[0] > 1.0) + 1, dtype=F64)

    with pytest.raises(FormatError, match=r"fn returned shape \[2\], then \[1\]"):
        finite_diff(growing, torch.ones(1, dtype=F64), step=0.5)


# Limits: a one-sided difference anchored at theta (audit M2)


def curved(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(3 * x).sum() + x[0] * x[1]


def curved_gradient(x: torch.Tensor) -> torch.Tensor:
    return 3 * torch.cos(3 * x) + torch.stack([x[1], x[0], torch.zeros((), dtype=F64)])


def test_finite_differences_at_a_limit_are_one_sided_and_second_order() -> None:
    theta = torch.tensor([1.0, 0.2, -0.3], dtype=F64)  # on its upper limit, on its lower one
    low = torch.tensor([-math.inf, 0.2, -math.inf], dtype=F64)
    high = torch.tensor([1.0, math.inf, math.inf], dtype=F64)
    exact = curved_gradient(theta)
    seen: list[torch.Tensor] = []

    def recording(x: torch.Tensor) -> torch.Tensor:
        seen.append(x)
        return curved(x)

    errors = []
    for h in (0.04, 0.02, 0.01):
        seen.clear()
        jacobian = finite_diff(recording, theta, step=h, low=low, high=high)
        assert jacobian.evaluations == 1 + 2 + 2 + 2  # theta, then two points per value
        assert all(bool(((x >= low) & (x <= high)).all()) for x in seen)  # never outside
        assert sorted({round(float(x[0]), 12) for x in seen}) == pytest.approx(
            [1 - 2 * h, 1 - h, 1]
        )
        assert sorted({round(float(x[1]), 12) for x in seen}) == pytest.approx(
            [0.2, 0.2 + h, 0.2 + 2 * h]
        )
        error = (jacobian.value - exact).abs()
        errors.append(error[:2])
        assert bool((error[:2] <= 27 * h**2 / 3).all())  # |-h²/3·f'''|, |f'''| <= 27
    for wide, narrow in itertools.pairwise(errors):
        assert bool(((wide / narrow > 3.8) & (wide / narrow < 4.2)).all())  # second order


def test_a_one_sided_difference_is_exact_on_a_quadratic() -> None:
    generator = torch.Generator().manual_seed(2)
    a = torch.randn(4, 4, generator=generator, dtype=F64)
    a = a + a.T

    def quadratic(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x @ a @ x + x.sum()

    theta = torch.tensor([0.0, 1.0, 0.4, -0.2], dtype=F64)
    low = torch.tensor([0.0, -1.0, -1.0, -1.0], dtype=F64)  # theta[0] on its lower limit
    high = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=F64)  # theta[1] on its upper limit
    exact = a @ theta + 1
    torch.testing.assert_close(
        finite_diff(quadratic, theta, step=0.1, low=low, high=high).value, exact
    )
    # SPSA: the values at a limit are exact; the free one is unbiased, within its spread.
    sampled = spsa(quadratic, theta, samples=400, step=0.1, seed=4, low=low, high=high)
    assert sampled.evaluations == 400 * (2 + 1 + 4)
    torch.testing.assert_close(sampled.value[:2], exact[:2])
    assert sampled.stderr is not None
    torch.testing.assert_close(sampled.stderr[:2], torch.zeros(2, dtype=F64))
    assert bool(((sampled.value[2:] - exact[2:]).abs() <= 4 * sampled.stderr[2:]).all())
    assert bool((sampled.stderr[2:] > 0).all())  # the free ones' random directions


def test_at_a_limit_spsa_measures_the_noise_of_fn() -> None:
    noise = torch.Generator().manual_seed(5)

    def noisy(x: torch.Tensor) -> torch.Tensor:
        return x.pow(2).sum() + 0.01 * torch.randn((), generator=noise, dtype=F64)

    theta = torch.tensor([1.0], dtype=F64)
    sampled = spsa(noisy, theta, samples=200, step=0.2, seed=0, high=torch.ones(1, dtype=F64))
    assert sampled.stderr is not None
    assert float(sampled.stderr[0]) > 0  # the spread of fn's noise, not of directions
    assert abs(float(sampled.value[0]) - 2.0) <= 4 * float(sampled.stderr[0])


def test_only_one_side_may_be_given_and_a_vector_function_works() -> None:
    theta = torch.tensor([0.0, 0.5], dtype=F64)
    low = torch.zeros(2, dtype=torch.float32)
    jacobian = finite_diff(torch.exp, theta, step=0.01, low=low)
    assert jacobian.value.shape == (2, 2)
    torch.testing.assert_close(jacobian.value, torch.diag(torch.exp(theta)), rtol=1e-4, atol=0)
    sampled = spsa(torch.exp, theta, samples=3, step=0.01, seed=1, low=low)
    assert sampled.value.shape == (2, 2)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"low": [0.0, 0.0]}, "low must be a real floating-point torch tensor, not list"),
        ({"high": torch.ones(2, dtype=torch.int64)}, "high must be a .* not torch.int64"),
        ({"low": torch.zeros(3, dtype=F64)}, r"low must be \[2\], like theta, got \[3\]"),
        ({"high": torch.tensor([math.nan, 1.0], dtype=F64)}, "high holds a NaN; use ±inf"),
        ({"high": torch.tensor([0.1, 1.0], dtype=F64)}, r"theta\[0\] = 0.5 is outside"),
        (
            {
                "low": torch.tensor([0.45, 0.0], dtype=F64),
                "high": torch.tensor([0.6, 1.0], dtype=F64),
            },
            r"a step of 0.1 doesn't fit inside theta\[0\]'s limits \(0.45, 0.6\) at 0.5",
        ),
    ],
)
def test_limits_are_checked(kwargs: dict[str, object], message: str) -> None:
    theta = torch.tensor([0.5, 0.5], dtype=F64)
    with pytest.raises(FormatError, match=message):
        finite_diff(torch.sum, theta, step=0.1, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(FormatError, match=message):
        spsa(torch.sum, theta, step=0.1, **kwargs)  # type: ignore[arg-type]
