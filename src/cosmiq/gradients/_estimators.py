"""SPSA and finite differences (Stage 3 WP1, agent A; plan §3.3): the sampled gradient
estimators, for a function of a flat parameter vector whose value may be a shot-noise estimate.
Both are long published (D5), and neither is a shift rule.

- `finite_diff`: column p of the Jacobian is the central difference
  (f(θ + h·e_p) - f(θ - h·e_p)) / 2h, so 2 calls of `fn` per value. Its bias is h²/6·∂³f.
- `spsa` (Spall, 1992): K Rademacher directions Δ_k ∈ {±1}^P, each giving
  ĝ_k = (f(θ + cΔ_k) - f(θ - cΔ_k)) / 2c · Δ_k⁻¹, so 2 calls per direction whatever P is. The
  value is their mean: its bias is O(c²) (c²/6 times sums of third derivatives), and it is
  unbiased for a quadratic f.

**Limits** (`low`, `high`, [P], ±inf for none; a clamp-mode `bounded` value has them). A value
whose step of h each way would cross a limit gets the second-order one-sided difference,
anchored at θ and pointing inside: (3f(θ) - 4f(θ - h·e_p) + f(θ - 2h·e_p)) / 2h at an upper
limit, mirrored at a lower one. Its bias is -h²/3·∂³f, so the estimate stays O(h²) on the
limit itself, where clamp mode's optima sit; its noise is about 3.6x a central difference's
(the weights' norm). Two steps must fit on the inside. In SPSA such a value is held at θ while
the others take their random step (so it adds nothing to their estimates), and each direction
also takes its one-sided difference, with c as h: 1 + 2 calls per value at a limit, per
direction, on top of the 2.

**The standard error** is the spread of SPSA's K samples, std(ĝ_k)/√K: the random directions
plus any noise in fn, never the bias. It is 0 when nothing varies between samples (fn exact,
and P = 1 or every value at a limit): the estimate then has no spread, only its O(c²) bias. NaN
with one sample. `finite_diff` evaluates each point once, so it can't tell, and gives None.

Each difference uses the points' actual positions, so rounding θ ± h never biases it.
"""

import math
import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from cosmiq._errors import FormatError
from cosmiq.emulator._noise import child_seed

FD_STEP = 0.05
"""`finite_diff`'s default h: well above the device's value grid (cosmiq-ref-1 rounds Ω to
1e-3 rad/µs, so a step of h moves the played value by h ± 1e-3), and small enough that the
h²/6·∂³f bias stays far below the gradient for drives of a few µs. Raise it, to 0.1-0.2,
when f is a shot estimate: a difference of noisy values grows as noise/h."""
SPSA_STEP = 0.1
"""`spsa`'s default c: SPSA is for sampled values, whose noise a small c would amplify."""
SPSA_SAMPLES = 20
"""`spsa`'s default K: 40 calls of `fn` (more with values at a limit), and a standard error
from 20 samples."""

Function = Callable[[torch.Tensor], torch.Tensor]
_CENTRAL, _UP, _DOWN = 0, 1, -1  # a value's stencil: central, or one-sided toward + or -


@dataclass(frozen=True)
class Jacobian:
    """What `spsa` and `finite_diff` return."""

    value: torch.Tensor
    r"""[*out, P]: :math:`\partial\,\mathrm{fn}/\partial\,\mathrm{theta}`, float64."""
    stderr: torch.Tensor | None
    """Same shape: SPSA's standard error, the spread of its samples (0 when they can't vary,
    NaN with one sample; never the bias). None from `finite_diff`, whose single evaluation
    per point can't tell whether fn is noisy."""
    evaluations: int
    """Calls of fn."""


def spsa(
    fn: Function,
    theta: torch.Tensor,
    *,
    samples: int = SPSA_SAMPLES,
    step: float = SPSA_STEP,
    seed: int | None = None,
    low: torch.Tensor | None = None,
    high: torch.Tensor | None = None,
) -> Jacobian:
    r"""SPSA's estimate of :math:`\partial\,\mathrm{fn}/\partial\,\mathrm{theta}`, from
    `samples` random directions.

    `fn` takes a detached float64 [P] tensor and returns a float64 [*out] tensor, which may be a
    shot-noise estimate. `step` is c, the size of each step along every axis. `seed` draws the
    directions (None: from torch's generator); fn's own randomness is its business. `low` and `high`
    are [P] limits (:math:`\pm\infty` for none): a value whose step would cross one takes a
    one-sided difference anchored at theta instead (see the module docstring)."""
    point = _theta(theta)
    c = _step(step)
    lows, highs = _limits(low, high, point)
    value, stderr, calls = perturb(
        fn, point, samples=_count(samples, "samples"), step=c, seed=seed, low=lows, high=highs
    )
    return Jacobian(value, stderr, calls)


def finite_diff(
    fn: Function,
    theta: torch.Tensor,
    *,
    step: float = FD_STEP,
    low: torch.Tensor | None = None,
    high: torch.Tensor | None = None,
) -> Jacobian:
    r"""Finite differences of `fn` along every axis of `theta`, a step of `step`: central (2 calls a
    value), or, where a step would cross a limit in `low` or `high` ([P], :math:`\pm\infty` for
    none), second-order one-sided and anchored at theta (2 calls a value, plus one at theta). `fn`
    takes a detached float64 [P] tensor and returns a float64 [*out] one."""
    point = _theta(theta)
    h = _step(step)
    lows, highs = _limits(low, high, point)
    value, calls = central(fn, point, step=h, low=lows, high=highs)
    return Jacobian(value, None, calls)


def perturb(
    fn: Function,
    point: torch.Tensor,
    *,
    samples: int,
    step: float,
    seed: int | None,
    low: torch.Tensor | None = None,
    high: torch.Tensor | None = None,
    names: Sequence[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """`spsa` on a checked [P] float64 point, inside optional [P] limits: (value, stderr,
    calls of fn). `names` name the values in errors (default: theta[i])."""
    calls = _Calls(fn)
    sides = stencils(point, step, low, high, names)
    free = torch.tensor([side == _CENTRAL for side in sides], dtype=torch.bool)
    generator = torch.Generator().manual_seed(child_seed(_root(seed), "directions"))
    signs = torch.randint(0, 2, (samples, point.shape[0]), generator=generator).to(point)
    directions = (2 * signs - 1) * free.to(point)  # values at a limit stay at theta

    def sample(k: int) -> torch.Tensor:
        columns: list[torch.Tensor | None] = [None] * len(sides)
        if bool(free.any()):
            plus = point + step * directions[k]
            minus = point - step * directions[k]
            difference = calls(plus) - calls(minus)
            for p in free.nonzero().flatten().tolist():
                columns[p] = difference / (plus[p] - minus[p])
        _one_sided(calls, point, step, sides, columns)
        return torch.stack([c for c in columns if c is not None], -1)

    # Welford's running mean and sum of squared deviations: one [*out, P] array of each.
    mean = sample(0)
    spread = torch.zeros_like(mean)
    for k in range(1, samples):
        value = sample(k)
        delta = value - mean
        mean = mean + delta / (k + 1)
        spread = spread + delta * (value - mean)
    if samples > 1:
        stderr = torch.sqrt(spread / (samples - 1) / samples)
    else:
        stderr = torch.full_like(mean, math.nan)
    return mean, stderr, calls.count


def central(
    fn: Function,
    point: torch.Tensor,
    *,
    step: float,
    low: torch.Tensor | None = None,
    high: torch.Tensor | None = None,
    names: Sequence[str] | None = None,
) -> tuple[torch.Tensor, int]:
    """`finite_diff` on a checked [P] float64 point, inside optional [P] limits: (value,
    calls of fn)."""
    calls = _Calls(fn)
    sides = stencils(point, step, low, high, names)
    columns: list[torch.Tensor | None] = [None] * len(sides)
    for p, side in enumerate(sides):
        if side == _CENTRAL:
            plus, minus = _moved(point, p, step), _moved(point, p, -step)
            columns[p] = (calls(plus) - calls(minus)) / (plus[p] - minus[p])
    _one_sided(calls, point, step, sides, columns)
    return torch.stack([c for c in columns if c is not None], -1), calls.count


def stencils(
    point: torch.Tensor,
    step: float,
    low: torch.Tensor | None,
    high: torch.Tensor | None,
    names: Sequence[str] | None = None,
) -> list[int]:
    """Each value's stencil: central when a step each way stays inside its limits, else
    one-sided toward the inside, which needs two steps there. Raises FormatError for a value
    outside its limits, or one with no room for either."""
    count = point.shape[0]
    if low is None or high is None:
        return [_CENTRAL] * count
    sides = []
    for p in range(count):
        x, lo, hi = float(point[p]), float(low[p]), float(high[p])
        name = f"theta[{p}]" if names is None else names[p]
        if not lo <= x <= hi:
            raise FormatError(
                f"{name} = {x} is outside its limits ({lo}, {hi}); fix: put it back inside "
                "first (cq.project_ after each optimiser step)"
            )
        if lo <= x - step and x + step <= hi:
            sides.append(_CENTRAL)
        elif x + step > hi and lo <= x - 2 * step:
            sides.append(_DOWN)
        elif x - step < lo and x + 2 * step <= hi:
            sides.append(_UP)
        else:
            raise FormatError(
                f"a step of {step:g} doesn't fit inside {name}'s limits ({lo}, {hi}) at {x}: a "
                f"difference there needs two steps on one side; fix: a step= of at most "
                f"{(hi - lo) / 3:g}"
            )
    return sides


def _one_sided(
    calls: "_Calls",
    point: torch.Tensor,
    step: float,
    sides: list[int],
    columns: list[torch.Tensor | None],
) -> None:
    """Fill the columns of the values at a limit: the three-point one-sided derivative at
    theta, from f(θ), f(θ + s·h·e_p) and f(θ + 2s·h·e_p), s pointing inside. Its weights come
    from the points' actual positions (exact for a quadratic)."""
    edge = [p for p, side in enumerate(sides) if side != _CENTRAL]
    if not edge:
        return
    base = calls(point)
    for p in edge:
        near, far = _moved(point, p, sides[p] * step), _moved(point, p, 2 * sides[p] * step)
        x0, x1, x2 = point[p], near[p], far[p]
        w0 = (2 * x0 - x1 - x2) / ((x0 - x1) * (x0 - x2))
        w1 = (x0 - x2) / ((x1 - x0) * (x1 - x2))
        w2 = (x0 - x1) / ((x2 - x0) * (x2 - x1))
        columns[p] = w0 * base + w1 * calls(near) + w2 * calls(far)


def _moved(point: torch.Tensor, p: int, by: float) -> torch.Tensor:
    moved = point.clone()
    moved[p] = point[p] + by
    return moved


class _Calls:
    """`fn`, called on a copy of each point, its values checked: real, and one shape for
    every point. Counts the calls."""

    def __init__(self, fn: Function) -> None:
        self.fn = fn
        self.shape: torch.Size | None = None
        self.count = 0

    def __call__(self, point: torch.Tensor) -> torch.Tensor:
        value = self.fn(point.clone())
        self.count += 1
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            value = torch.tensor(float(value), dtype=torch.float64)
        if not isinstance(value, torch.Tensor) or value.is_complex() or value.dtype == torch.bool:
            kind = value.dtype if isinstance(value, torch.Tensor) else type(value).__name__
            raise FormatError(f"fn must return a real tensor, not {kind}")
        value = value.detach().to(device=point.device, dtype=torch.float64)
        if self.shape is not None and value.shape != self.shape:
            raise FormatError(
                f"fn returned shape {list(self.shape)}, then {list(value.shape)}; it must "
                "return one shape for every theta"
            )
        self.shape = value.shape
        return value


def _limits(
    low: object, high: object, point: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The [P] float64 limits, ±inf filling a missing side; (None, None) without any."""
    if low is None and high is None:
        return None, None
    count = point.shape[0]
    out = []
    for name, limit, fill in (("low", low, -math.inf), ("high", high, math.inf)):
        if limit is None:
            out.append(torch.full_like(point, fill))
            continue
        if not isinstance(limit, torch.Tensor) or not limit.is_floating_point():
            kind = limit.dtype if isinstance(limit, torch.Tensor) else type(limit).__name__
            raise FormatError(f"{name} must be a real floating-point torch tensor, not {kind}")
        if tuple(limit.shape) != (count,):
            raise FormatError(
                f"{name} must be [{count}], like theta, got {list(limit.shape)} (±inf: no limit)"
            )
        values = limit.detach().to(device=point.device, dtype=torch.float64)
        if bool(torch.isnan(values).any()):
            raise FormatError(f"{name} holds a NaN; use ±inf for no limit")
        out.append(values)
    return out[0], out[1]


def _theta(theta: object) -> torch.Tensor:
    if not isinstance(theta, torch.Tensor) or not theta.is_floating_point():
        kind = theta.dtype if isinstance(theta, torch.Tensor) else type(theta).__name__
        raise FormatError(f"theta must be a real floating-point torch tensor, not {kind}")
    if theta.dim() != 1 or theta.shape[0] < 1:
        raise FormatError(
            f"theta must be one axis of P >= 1 values, got shape {list(theta.shape)}; fix: "
            "flatten it (theta.reshape(-1))"
        )
    point = theta.detach().to(torch.float64).clone()
    if not bool(torch.isfinite(point).all()):
        raise FormatError("theta must be finite")
    return point


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise FormatError(f"{name} must be a whole number >= 1, not {value!r}")
    return int(value)


def _step(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise FormatError(f"step must be a number, not {type(value).__name__}")
    out = float(value)
    if not (math.isfinite(out) and out > 0):
        raise FormatError(f"step must be positive and finite, got {out}")
    return out


def _root(seed: object) -> int:
    """The root of every seed: `seed`, or a draw from torch's generator when it's None."""
    if seed is None:
        return int(torch.randint(0, 2**62, (1,)).item())
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise FormatError(f"seed must be a whole number >= 0, not {seed!r}")
    return int(seed)
