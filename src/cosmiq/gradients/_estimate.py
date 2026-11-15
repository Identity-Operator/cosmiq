"""The gradient selector (Stage 3 WP1, agent A; plan §2.1, m4): ∂loss/∂θ for a program's
parameters, exactly through the emulator's adjoint or checkpointing, or sampled by SPSA or
central finite differences, as the hardware would have to.

Every method runs `emulator.run(program(*inputs), ...)` and hands the result to `loss_fn`:

- with the emulator's `observable` (when it has one), so `result.expectations[name]` holds it;
- in shot mode when `shots=` is given (`result.shots`), and always in samples-only mode;
- keeping the state when the run is noiseless (`result.state`, `result.probabilities()`).

`emulator` may also be a `cq.remote` session (Stage 4): the runs go to its box, with its
`emulator`'s options, and keep no state. The exact methods take one job (the Jacobian of the
slots comes back with the values, and the chain rule to θ runs here). SPSA and finite
differences collect every evaluation point first (the points depend only on θ, the step and
the seed, never on a value), evaluate drive() here at each, and send them as one job, one row
group per point, seeded as the local estimator seeds each run: so the estimate equals the local
one bitwise, in the same image and precision (docs/remote.md).
"""

import copy
import dataclasses
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

from cosmiq._errors import FormatError, refuse
from cosmiq._program import AnalogProgram, Bounded
from cosmiq.emulator import EmulationResult, Emulator, NoiseModel
from cosmiq.emulator._api import Noise
from cosmiq.emulator._contracts import Gradient
from cosmiq.emulator._noise import child_seed
from cosmiq.gradients._estimators import (
    FD_STEP,
    SPSA_SAMPLES,
    SPSA_STEP,
    _count,
    _root,
    _step,
    central,
    perturb,
)

if TYPE_CHECKING:
    from cosmiq.remote import LocalSession, RemoteSession
    from cosmiq.remote._session import _Session

Method = Literal["auto", "adjoint", "checkpoint", "spsa", "finite-diff"]
_METHODS = ("auto", "adjoint", "checkpoint", "spsa", "finite-diff")
_EXACT = ("auto", "adjoint", "checkpoint")

Loss = Callable[[EmulationResult], torch.Tensor | float]
"""A scalar: a tensor (which the exact methods differentiate), or a number read from shots."""


@dataclass(frozen=True)
class GradientEstimate:
    """What `estimate` returns."""

    value: Mapping[str, torch.Tensor]
    r""":math:`\partial\,\mathrm{loss}/\partial\theta` by name (`named_parameters`, the ones that
    require grad), shaped like :math:`\theta`, float64."""
    stderr: Mapping[str, torch.Tensor] | None
    """The standard error of each value, same shapes; None for the exact methods. Zeros when
    finite differences ran on exact values; NaN when it can't be told (one SPSA direction, or
    finite differences of sampled values with samples=1)."""
    shots: int
    """Shots used in all, over every run and batch row; 0 when nothing was sampled."""
    evaluations: int
    """Emulator runs."""
    method: str
    """The method used, "auto" resolved: "spsa", or the mode the engine's gradient took,
    "adjoint" or "checkpoint" (both, joined by "+", when chunks of the batch differed), or
    "autograd" when the emulator ran `method="dense"`, which autograd differentiates
    directly."""


def estimate(
    program: AnalogProgram,
    loss_fn: Loss,
    *,
    inputs: Sequence[Any] = (),
    method: Method = "auto",
    emulator: "Emulator | RemoteSession | LocalSession | None" = None,
    shots: int | None = None,
    samples: int | None = None,
    step: float | None = None,
    noise: Noise = None,
    seed: int | None = None,
) -> GradientEstimate:
    r""":math:`\partial\,\mathrm{loss}/\partial\theta`, where loss =
    `loss_fn(emulator.run(program(*inputs), ...))` is a scalar and :math:`\theta` are the
    program's parameters that require grad.

    - `method`:
      - "adjoint" and "checkpoint": exact, from one run of a copy of `emulator` with that
        `gradient=` (the caller's emulator is never changed); `loss_fn` must keep its graph.
      - "spsa": `samples` random directions (default 20), steps of `step` (default 0.1), two runs
        each. "finite-diff": central differences along every value of :math:`\theta`, steps of
        `step` (default 0.05), two runs each, repeated `samples` times (default 1).
      - "auto": "spsa" when `emulator.samples_only`. Otherwise the emulator's own choice
        (`gradient="auto"`): the adjoint, falling back to checkpointing when its certificate
        fails; `method` in the result says which ran. "adjoint" and "checkpoint" are strict.
    - The sampled methods step the *raw* parameters, so a sigmoid-mode `bounded` value can't leave
      its limits. A clamp-mode value whose step would cross a limit takes a second-order one-sided
      difference anchored at its value, pointing inside (bias :math:`-h^2/3 \cdot \partial^3 f`; two
      steps must fit inside), and SPSA holds it still in its random steps (`spsa`, `finite_diff`).
    - `shots`: run in shot mode, for a `loss_fn` that reads `result.shots` (samples-only mode
      needs it). For the sampled methods only.
    - `noise`: as in `Emulator.run`. With noise, the run keeps no state, so `loss_fn` reads the
      emulator's observable or the shots.
    - `seed`: the root of every seed: the directions and each run's draws, which are all
      different, as the hardware's would be. None draws one from torch's generator.
    - `emulator` may be a `cq.remote` session: the runs go to its box with its `emulator`'s
      options (see the module docstring); `loss_fn` then reads the observable or the shots,
      since remote runs keep no state.
    """
    if not isinstance(program, AnalogProgram):
        raise TypeError(f"estimate needs an AnalogProgram, not {type(program).__name__}")
    if not callable(loss_fn):
        raise TypeError(f"loss_fn must be callable, not {type(loss_fn).__name__}")
    if method not in _METHODS:
        raise FormatError(f"method must be one of {', '.join(_METHODS)}; got {method!r}")
    session = _session(emulator)
    if session is not None:
        emulator = session.emulator
    elif emulator is None:
        emulator = Emulator()
    elif not isinstance(emulator, Emulator):
        raise TypeError(
            f"emulator must be a cq.Emulator or a cq.remote session, not {type(emulator).__name__}"
        )
    elif emulator.unverified is not None:  # a GradientEstimate carries no report (6c-1, M6)
        refuse("GE_UNVERIFIED")
    shots = None if shots is None else _count(shots, "shots")
    samples = None if samples is None else _count(samples, "samples")
    step = None if step is None else _step(step)
    seed = None if seed is None else _root(seed)
    inputs = tuple(inputs)
    named = [(name, p) for name, p in program.named_parameters() if p.requires_grad]
    if not named:
        raise FormatError(
            "the program has no parameters that require grad, so nothing to differentiate"
        )
    chosen = "spsa" if method == "auto" and emulator.samples_only else method
    if emulator.samples_only and shots is None:
        raise FormatError("samples-only mode returns shots only; fix: pass shots=")
    if session is not None and shots is None and emulator.observable is None:
        raise FormatError(
            "remote runs keep no state, so loss_fn would have nothing to read; fix: give the "
            "session's emulator an observable, session.emulator = cq.Emulator(observable="
            "density()), or pass shots="
        )
    if not _quiet(noise) and shots is None and emulator.observable is None:
        raise FormatError(
            "with noise=, the run keeps no state, so loss_fn would have nothing to read; fix: "
            "give the emulator an observable, cq.Emulator(observable=density()), or pass shots="
        )
    if chosen in _EXACT:
        return _exact(
            program,
            loss_fn,
            inputs,
            chosen,
            emulator,
            named,
            shots,
            samples,
            step,
            noise,
            seed,
            session,
        )
    return _sampled(
        program,
        loss_fn,
        inputs,
        chosen,
        emulator,
        named,
        shots,
        samples,
        step,
        noise,
        seed,
        session,
    )


def _session(emulator: object) -> "_Session | None":
    """The cq.remote session `emulator` is, or None."""
    if emulator is None or isinstance(emulator, Emulator):
        return None
    from cosmiq.remote._session import _Session  # cq.remote imports this module's package

    return emulator if isinstance(emulator, _Session) else None


def _exact(
    program: AnalogProgram,
    loss_fn: Loss,
    inputs: tuple[Any, ...],
    method: str,
    emulator: Emulator,
    named: list[tuple[str, torch.nn.Parameter]],
    shots: int | None,
    samples: int | None,
    step: float | None,
    noise: Noise,
    seed: int | None,
    session: "_Session | None",
) -> GradientEstimate:
    if emulator.samples_only:
        raise FormatError(
            f"samples-only mode exposes shots only, so no {method} gradient; fix: "
            "method='spsa' or 'finite-diff' (or 'auto')"
        )
    exact = "adjoint" if method == "auto" else method
    for name, value in (("shots", shots), ("samples", samples), ("step", step)):
        if value is not None:
            raise FormatError(
                f"{name}= is for the sampled methods, and the {exact} is exact; fix: drop "
                f"{name}=, or use method='spsa' or 'finite-diff'"
            )
    gradient = cast(Gradient, method)  # "auto": the adjoint, or its checkpoint fallback
    runner = copy.copy(emulator)  # the caller's emulator keeps its own options
    runner.options = dataclasses.replace(emulator.options, gradient=gradient)
    with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
        if session is None:
            result = _run(runner, program(*inputs), shots=None, noise=noise, seed=seed)
        else:  # the Jacobian of the slots comes back with the values
            observables = None if runner.observable is None else [runner.observable]
            result = session.run(
                program(*inputs), observables=observables, noise=noise, seed=seed, emulator=runner
            )
        loss = _scalar(loss_fn(result))
        if not loss.requires_grad:
            raise FormatError(
                "loss_fn's value carries no gradient (built from shots, or detached?); fix: "
                "build it from result.expectations or result.state, or use method='spsa'"
            )
        grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
    values = {
        name: (torch.zeros_like(p) if grad is None else grad).detach().to(torch.float64)
        for (name, p), grad in zip(named, grads, strict=True)
    }
    used = method
    if method == "auto":  # what the engine did: the adjoint, or its checkpoint fallback
        used = result.report.gradient_mode or "autograd"  # dense: plain autograd, no mode
    return GradientEstimate(MappingProxyType(values), None, 0, 1, used)


def _sampled(
    program: AnalogProgram,
    loss_fn: Loss,
    inputs: tuple[Any, ...],
    method: str,
    emulator: Emulator,
    named: list[tuple[str, torch.nn.Parameter]],
    shots: int | None,
    samples: int | None,
    step: float | None,
    noise: Noise,
    seed: int | None,
    session: "_Session | None",
) -> GradientEstimate:
    spsa = method == "spsa"
    size = step if step is not None else (SPSA_STEP if spsa else FD_STEP)
    theta = torch.cat([p.detach().reshape(-1).to(torch.float64) for _, p in named])
    low, high = _limits(program, named, theta)
    names = _value_names(named)
    root = _root(seed)
    tally = _Tally()

    def schedule_at(point: torch.Tensor) -> Any:
        tensors: dict[str, torch.Tensor] = {}
        start = 0
        for name, p in named:
            part = point[start : start + p.numel()]
            tensors[name] = part.reshape(p.shape).to(dtype=p.dtype, device=p.device)
            start += p.numel()
        with torch.no_grad():
            return torch.func.functional_call(program, tensors, inputs)  # type: ignore[attr-defined,unused-ignore]  # exported in torch >= 2.5 stubs

    def finish(result: EmulationResult) -> torch.Tensor:
        with torch.no_grad():
            loss = _scalar(loss_fn(result)).detach()
        tally.add(result)
        return loss.to(torch.float64)

    def fn(point: torch.Tensor) -> torch.Tensor:
        run_seed = child_seed(root, "run", tally.runs)
        with torch.no_grad():
            result = _run(emulator, schedule_at(point), shots=shots, noise=noise, seed=run_seed)
        return finish(result)

    def estimator(fn: Callable[[torch.Tensor], torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if spsa:
            count = SPSA_SAMPLES if samples is None else samples
            flat, error, _ = perturb(
                fn,
                theta,
                samples=count,
                step=size,
                seed=child_seed(root, "spsa"),
                low=low,
                high=high,
                names=names,
            )
            return flat, error
        repeats = 1 if samples is None else samples
        rows = torch.stack(
            [
                central(fn, theta, step=size, low=low, high=high, names=names)[0]
                for _ in range(repeats)
            ]
        )
        flat = rows.mean(0)
        if tally.exact:
            error = torch.zeros_like(flat)
        elif repeats > 1:
            error = rows.std(0) / math.sqrt(repeats)
        else:
            error = torch.full_like(flat, math.nan)
        return flat, error

    if session is None:
        flat, error = estimator(fn)
    else:
        # The points depend only on θ, the step and the seed, never on fn's values: a first
        # pass records them, the box evaluates them all in one job, and a second pass runs the
        # estimator again on those values, in the same order.
        points: list[torch.Tensor] = []

        def record(point: torch.Tensor) -> torch.Tensor:
            points.append(point)
            return torch.zeros((), dtype=torch.float64)

        estimator(record)
        from cosmiq.remote._estimate import evaluate

        results = iter(
            evaluate(
                session,
                [schedule_at(point).to_data() for point in points],
                [child_seed(root, "run", k) for k in range(len(points))],
                emulator=emulator,
                shots=shots,
                noise=noise,
            )
        )
        flat, error = estimator(lambda point: finish(next(results)))
    return GradientEstimate(
        MappingProxyType(_split(flat, named)),
        MappingProxyType(_split(error, named)),
        tally.shots,
        tally.runs,
        method,
    )


class _Tally:
    """The runs so far: how many, the shots they drew, and whether every one was exact (no
    shots, and no noise drawn per trajectory)."""

    def __init__(self) -> None:
        self.runs = 0
        self.shots = 0
        self.exact = True

    def add(self, result: EmulationResult) -> None:
        report = result.report
        self.runs += 1
        self.shots += (report.shots or 0) * report.batch_size
        self.exact = self.exact and report.shots is None and report.trajectories == 1


def _run(
    emulator: Emulator, schedule: Any, *, shots: int | None, noise: Noise, seed: int | None
) -> EmulationResult:
    if emulator.samples_only:
        return emulator.run(schedule, shots=shots, noise=noise, seed=seed)
    observables = [] if emulator.observable is None else [emulator.observable]
    return emulator.run(
        schedule,
        observables=observables,
        shots=shots,
        noise=noise,
        seed=seed,
        keep_state=_quiet(noise),
    )


def _quiet(noise: Noise) -> bool:
    """No noise at all, so the run may keep its state."""
    return noise is None or (isinstance(noise, NoiseModel) and noise.is_empty)


def _limits(
    program: AnalogProgram, named: list[tuple[str, torch.nn.Parameter]], theta: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """[P] lower and upper limits of θ (±inf where there are none), from the clamp-mode
    `bounded` values, or (None, None) when there are none. The estimators check θ against
    them, and choose each value's stencil."""
    clamped = {
        id(m.raw): (m.low, m.high)
        for m in program.modules()
        if isinstance(m, Bounded) and m.mode == "clamp"
    }
    if not any(id(p) in clamped for _, p in named):
        return None, None
    lows, highs = [], []
    for (_, p), value in zip(named, torch.split(theta, [p.numel() for _, p in named]), strict=True):
        low, high = clamped.get(id(p), (None, None))
        lows.append(torch.full_like(value, -math.inf if low is None else low))
        highs.append(torch.full_like(value, math.inf if high is None else high))
    return torch.cat(lows), torch.cat(highs)


def _value_names(named: list[tuple[str, torch.nn.Parameter]]) -> list[str]:
    """A name for every value of θ, for errors: "omega.raw", "delta[1]"."""
    return [
        name if p.numel() == 1 and p.dim() == 0 else f"{name}[{i}]"
        for name, p in named
        for i in range(p.numel())
    ]


def _split(
    flat: torch.Tensor, named: list[tuple[str, torch.nn.Parameter]]
) -> dict[str, torch.Tensor]:
    parts = torch.split(flat, [p.numel() for _, p in named])
    return {
        name: part.reshape(p.shape).to(device=p.device)
        for (name, p), part in zip(named, parts, strict=True)
    }


def _scalar(loss: object) -> torch.Tensor:
    if isinstance(loss, numbers.Real) and not isinstance(loss, bool):
        return torch.tensor(float(loss), dtype=torch.float64)
    if not isinstance(loss, torch.Tensor):
        raise TypeError(f"loss_fn must return a real scalar tensor, not {type(loss).__name__}")
    if loss.numel() != 1 or loss.is_complex():
        raise FormatError(
            f"loss_fn must return one real number, got a {loss.dtype} of shape {list(loss.shape)}"
        )
    return loss.reshape(())
