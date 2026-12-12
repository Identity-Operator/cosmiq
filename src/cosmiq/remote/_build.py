"""A run's arguments as a `cosmiq.job/1` (contracts §1): checked, with every choice the box
would otherwise make resolved here (the precision, the gradient path), and what the client
needs to read the result back.

What 4a doesn't carry is refused with NotImplementedError, naming the argument and the local
alternative: `initial`, `keep_state`, `NoiseModel` objects, `diagonal(fn)`.
"""

import math
import numbers
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import FormatError, refuse
from cosmiq._schedule import Schedule
from cosmiq._version import __version__
from cosmiq._wire import ScheduleData
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import Emulator, NoiseModel
from cosmiq.emulator._observables import (
    Observable,
    _Correlation,
    _Density,
    _Diagonal,
    _Probabilities,
    _Projector,
)
from cosmiq.formats import _canonical, _document, _jobs, _ndarray
from cosmiq.remote._errors import RemoteError

Target = Literal[
    "emu:cpu", "emu:gpu", "vqpu:cosmiq-ref-1", "vqpu:cosmiq-ref-1-ideal", "vqpu:cosmiq-ref-1-future"
]
Gradient = Literal["auto", "jacobian", "vjp", "none"]
_GRADIENTS = ("auto", "jacobian", "vjp", "none")

JACOBIAN_OUTPUTS = 64
"""`gradient="auto"` takes the Jacobian only up to this many scalar outputs (O)..."""
JACOBIAN_VALUES = 524_288
"""...and B·O·S values (4 MiB of float64, half the inline cap); else the vjp path."""


@dataclass(frozen=True)
class Request:
    """A checked run: the job to send, and what reading its result needs."""

    job: dict[str, Any]
    batch: int
    names: tuple[str, ...]
    shapes: Mapping[str, tuple[int, ...]]
    """Each observable's value shape for one row."""
    samples_only: bool
    slots: torch.Tensor | None = field(default=None, compare=False)
    """[B, S], the schedule's slots in wire order, carrying the caller's graph, when a
    gradient is taken."""
    gradient: Literal["jacobian", "vjp"] | None = None
    """How the gradient comes back: in the job (`jacobian`), or from a second job carrying the
    cotangents (`vjp`), or not at all. On the vjp path, this job asks for a vjp of zero
    cotangents, which the box answers without a reverse pass: so its forward is a gradient
    run, whose values are what local autograd would differentiate, bitwise."""

    def vjp_job(
        self, cotangents: Mapping[str, npt.ArrayLike], seeds: Sequence[str | None]
    ) -> dict[str, Any]:
        """The vjp job for the backward pass: this job, its groups seeded as the forward run
        drew (`seeds`, one per group, from the forward result's reports), with the cotangents
        as ndarray objects."""
        groups = [
            {**group, "seed": seed} for group, seed in zip(self.job["groups"], seeds, strict=True)
        ]
        encoded = {name: _ndarray.encode(values, "f8") for name, values in cotangents.items()}
        return {**self.job, "groups": groups, "gradient": {"kind": "vjp", "cotangents": encoded}}


def build(
    schedule: Schedule | ScheduleData,
    *,
    target: Target,
    session_id: str | None,
    max_seconds: int,
    emulator: Emulator,
    observables: Sequence[Observable] | Observable | None,
    shots: int | None,
    seed: int | None,
    noise: object,
    trajectories: int | None,
    dt: float | None,
    spec: DeviceSpec | None,
    gradient: str,
    initial: object,
    keep_state: object,
    detached: bool,
    warned: set[str],
    groups: Sequence[tuple[int, int, int | None]] | None = None,
) -> Request:
    """Check a run's arguments and write its job. `detached`: the result won't carry a graph
    (submit), so no gradient is asked for. `warned` holds the warnings already given (the
    vjp path's is given once per session). `groups`: (start, stop, seed) row groups, instead
    of one group over every row seeded with `seed` (remote `estimate`)."""
    if initial is not None:
        raise NotImplementedError(
            "initial= isn't carried by remote jobs yet; fix: run locally, "
            "cq.Emulator().run(schedule, initial=...)"
        )
    if keep_state is not False:
        raise NotImplementedError(
            "keep_state= isn't carried by remote jobs yet; fix: ask for "
            "observables=[cq.emulator.probabilities()], or run locally with "
            "cq.Emulator().run(schedule, keep_state=True)"
        )
    if not isinstance(emulator, Emulator):
        raise TypeError(f"emulator must be a cq.Emulator, not {type(emulator).__name__}")
    if gradient not in _GRADIENTS:
        raise FormatError(f"gradient must be one of {', '.join(_GRADIENTS)}; got {gradient!r}")
    if detached and gradient in ("jacobian", "vjp"):
        raise FormatError(
            f"submit's result is detached from the graph, so gradient={gradient!r} has nothing "
            "to attach to; fix: use run() for gradients"
        )
    chosen = _observables(observables)
    encoded = [_encode(o) for o in chosen]
    shots = _count(shots, "shots", _jobs.MAX_SHOTS)
    trajectories = _count(trajectories, "trajectories", _jobs.MAX_TRAJECTORIES)
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0
    ):
        raise FormatError(f"seed must be a whole number >= 0, not {seed!r}")
    if dt is not None:
        dt = _positive(dt, "dt")
    if spec is not None and not isinstance(spec, DeviceSpec):
        raise TypeError(f"spec must be a DeviceSpec, not {type(spec).__name__}")
    if isinstance(schedule, Schedule):
        data = schedule.to_data()
    elif isinstance(schedule, ScheduleData):
        data = schedule
    else:
        raise TypeError(
            f"run needs a Schedule (a program's output) or a ScheduleData, not "
            f"{type(schedule).__name__}"
        )
    batch = data.batch_size
    if shots is not None and shots * batch > _jobs.MAX_TOTAL_SHOTS:
        raise FormatError(
            f"{shots} shots on each of {batch} rows is above the {_jobs.MAX_TOTAL_SHOTS} shots "
            "a job may take; fix: fewer shots or rows per job"
        )
    count = len(data.labels)
    shapes = {o.name: tuple(o.shape(count)) for o in chosen}
    job: dict[str, Any] = {
        "format": _jobs.JOB_FORMAT,
        "client": {"cosmiq": __version__, "frontend": "cosmiq"},
        "target": target,
        "session_id": session_id,
        "payload": {"schedule": _document.document(data)},
        "spec": None if spec is None else spec.model_dump(mode="json"),
        "groups": [
            {
                "start": start,
                "stop": stop,
                "seed": None if chosen_seed is None else str(chosen_seed),
            }
            for start, stop, chosen_seed in (
                [(0, batch, None if seed is None else int(seed))] if groups is None else groups
            )
        ],
        "observables": encoded,
        "shots": shots,
        "emulator": emulator_options(emulator, target),
        "run": {"noise": _noise(noise), "trajectories": trajectories, "dt": dt},
        "gradient": None,
        "limits": {"max_seconds": max_seconds},
        "metadata": {},
    }
    slots = None if detached else _slots(schedule, data)
    kind = None
    if slots is not None and chosen and gradient != "none":
        blocked = _blocked(shots, emulator)
        if blocked is not None:
            if gradient != "auto":
                raise FormatError(f"gradient={gradient!r}: {blocked}")
        elif gradient == "auto":
            kind = _size_rule(shapes, batch, int(slots.shape[1]), warned)
        else:
            kind = "vjp" if gradient == "vjp" else "jacobian"
    if kind == "jacobian":
        job["gradient"] = {"kind": "jacobian"}
    elif kind == "vjp":  # zero cotangents: a gradient run's forward, with no reverse pass
        job["gradient"] = {
            "kind": "vjp",
            "cotangents": {
                name: _ndarray.encode(np.zeros((batch, *shape)), "f8")
                for name, shape in shapes.items()
            },
        }
        _backward_fits(job, shapes, batch)
    return Request(
        job,
        batch,
        tuple(shapes),
        shapes,
        emulator.samples_only,
        slots if kind is not None else None,
        kind,
    )


BLOCKADE_LOCAL_ONLY = "blockade_local_only"
"""RemoteError's code for an Emulator(space="blockade") given to a session."""


def refuse_blockade(emulator: Emulator) -> None:
    """A job carries no `space` or `blockade`, so a session (remote or `local()`) would run the
    full space without a word: `space="blockade"` is refused on every session path, and
    `space="tensor"` by its code, TN_PATH (Stage 8.2)."""
    if emulator.space == "tensor":
        refuse("TN_PATH", where="a session's job (remote, local() or the virtual QPU)")
    if emulator.space != "full" or emulator.blockade is not None:
        raise RemoteError(
            f"space={emulator.space!r} runs only in this process, through Emulator.run: a "
            "session's job (remote or local()) carries no space, so the box would run the full "
            "space instead; fix: run Emulator(space='blockade') here, or give the session an "
            "Emulator with space='full'",
            code=BLOCKADE_LOCAL_ONLY,
        )


UNVERIFIED_LOCAL_ONLY = "unverified_local_only"
"""RemoteError's code for an `Emulator(..., unverified=...)` given to a session."""


def refuse_unverified(emulator: Emulator) -> None:
    """A job carries no `unverified=`, and device-faithful paths never run past a refusal, so
    an unverified emulator is refused on every session path, by name, instead of being run
    strict without a word."""
    if emulator.unverified is not None:
        raise RemoteError(
            f"an Emulator with unverified={emulator.unverified!r} runs only in this process, "
            "through Emulator.run: a session's job (remote or local()) carries no unverified=, "
            "and its results carry no provenance; fix: run that Emulator here, or give the "
            "session an Emulator without unverified=",
            code=UNVERIFIED_LOCAL_ONLY,
        )


CELLS_LOCAL_ONLY = "cells_local_only"
"""RemoteError's code for an `Emulator(cells="cf4")` given to a session."""


def refuse_cells(emulator: Emulator) -> None:
    """A job carries no `cells`, so a session (remote or `local()`) would run midpoint cells
    without a word: any `cells` but "midpoint" is refused on every session path."""
    cells = emulator.options.cells
    if cells != "midpoint":
        raise RemoteError(
            f"cells={cells!r} runs only in this process, through Emulator.run: a session's job "
            "(remote or local()) carries no cells, so the box would run midpoint cells instead; "
            "fix: run that Emulator here, or give the session an Emulator with "
            "cells='midpoint'",
            code=CELLS_LOCAL_ONLY,
        )


def emulator_options(emulator: Emulator, target: Target) -> dict[str, Any]:
    """A job's `emulator` section: the options as the box will run them, `precision="auto"`
    resolved as the box would (double on the CPU, single on CUDA). `unverified=`,
    `space="blockade"` and `cells="cf4"` are refused, in that order (`refuse_unverified`
    first: `unverified=` opens the blockade space only, so an unverified emulator is nearly
    always a blockade one, and it is named for what it is): the section has no field for
    them."""
    refuse_unverified(emulator)
    refuse_blockade(emulator)
    refuse_cells(emulator)
    options = emulator.options
    precision = options.precision
    if precision == "auto":
        precision = "double" if target == "emu:cpu" else "single"
    return {
        "precision": precision,
        "method": options.method,
        "backend": options.backend,
        "gradient": options.gradient,
        "tol": options.tol,
        "n_sub": options.n_sub,
        "order": options.order,
        "samples_only": emulator.samples_only,
        "max_memory": options.max_memory,
    }


def circuits_job(
    circuits: Sequence[Mapping[str, Any]],
    *,
    target: Target,
    session_id: str | None,
    max_seconds: int,
    emulator: Emulator,
    spec: DeviceSpec | None,
    jacobian: bool,
    frontend: str,
) -> dict[str, Any]:
    """A `cosmiq.job/1` of circuits (contracts §10; `cosmiq.pennylane.RemoteDevice` writes
    them): analytic, noise-free, with a Jacobian when `jacobian`. `frontend` is the client's
    front end, "pennylane/<version>"."""
    return {
        "format": _jobs.JOB_FORMAT,
        "client": {"cosmiq": __version__, "frontend": frontend},
        "target": target,
        "session_id": session_id,
        "payload": {"circuits": [dict(c) for c in circuits]},
        "spec": None if spec is None else spec.model_dump(mode="json"),
        "groups": [],
        "observables": [],
        "shots": None,
        "emulator": emulator_options(emulator, target),
        "run": {"noise": None, "trajectories": None, "dt": None},
        "gradient": {"kind": "jacobian"} if jacobian else None,
        "limits": {"max_seconds": max_seconds},
        "metadata": {},
    }


SEED_BYTES = 42
"""The most a group's seed adds to the backward job: up to 39 digits and quotes, for null."""


def _backward_fits(job: dict[str, Any], shapes: Mapping[str, tuple[int, ...]], batch: int) -> None:
    """The vjp path's backward job is this job with real cotangents (ndarrays of the same
    shapes, so the same size) and drawn seeds: refuse now, before the forward runs and costs
    box minutes, when it can't fit the job cap (contracts §9)."""
    size = len(_canonical.encode(job).encode("utf-8")) + SEED_BYTES * len(job["groups"])
    if size <= _jobs.MAX_JOB_BYTES:
        return
    outputs = {name: math.prod(shape) for name, shape in shapes.items()}
    largest = max(outputs, key=lambda name: outputs[name])
    rows = max(0, batch * (_jobs.MAX_JOB_BYTES - 4096) // size)
    listed = ", ".join(f"{name} {count}" for name, count in outputs.items())
    raise FormatError(
        f"this run's gradient takes the vjp path, whose backward job would be about {size} "
        f"bytes, above the {_jobs.MAX_JOB_BYTES}-byte job cap: its cotangents are {batch} rows "
        f"x the outputs a row ({listed}); fix: run at most about {rows} rows at a time, or "
        f"drop or shrink the largest observable ({largest!r}); nothing was sent"
    )


def _size_rule(
    shapes: Mapping[str, tuple[int, ...]], batch: int, width: int, warned: set[str]
) -> Literal["jacobian", "vjp"]:
    """Contracts §2: the Jacobian while O <= 64 and B·O·S <= 524,288; else the vjp path,
    with a warning, once."""
    outputs = sum(math.prod(shape) for shape in shapes.values())
    if outputs <= JACOBIAN_OUTPUTS and batch * outputs * width <= JACOBIAN_VALUES:
        return "jacobian"
    if "vjp" not in warned:
        warned.add("vjp")
        warnings.warn(
            f"{outputs} scalar outputs a row over {batch} row(s) and {width} slots is too large "
            f"for the Jacobian (O <= {JACOBIAN_OUTPUTS} and B·O·S <= {JACOBIAN_VALUES}): "
            "gradients take the vjp path, a second job in each backward pass",
            UserWarning,
            stacklevel=4,
        )
    return "vjp"


def _blocked(shots: int | None, emulator: Emulator) -> str | None:
    """Why no gradient can come back, or None."""
    if shots is not None:
        return "a gradient is for expectation mode; fix: drop shots="
    if emulator.samples_only:
        return "samples-only mode exposes no gradient"
    if emulator.options.gradient == "none":
        return "the emulator has gradient='none'"
    return None


def _slots(schedule: object, data: ScheduleData) -> torch.Tensor | None:
    """[B, S]: the schedule's free values in wire order, as one tensor that keeps their graph,
    when any of them requires grad and gradients are on; else None."""
    if not isinstance(schedule, Schedule) or not torch.is_grad_enabled():
        return None
    index = _document.slot_index(data)
    columns = [schedule.channels[name].values[:, k] for name, k in index]
    if not columns or not any(c.requires_grad for c in columns):
        return None
    return torch.stack(columns, 1)


def _observables(observables: object) -> list[Observable]:
    if observables is None:
        return []
    if isinstance(observables, Observable):
        observables = [observables]
    if not isinstance(observables, Sequence) or isinstance(observables, str):
        raise TypeError(f"observables is a list of Observables, not {type(observables).__name__}")
    chosen = list(observables)
    names: set[str] = set()
    for item in chosen:
        if not isinstance(item, Observable):
            raise TypeError(
                f"observables holds Observables (density(), ...), not {type(item).__name__}"
            )
        if item.name in names:
            raise FormatError(f"two observables are named {item.name!r}; fix: give one a name=")
        names.add(item.name)
    return chosen


_KINDS: dict[type, str] = {
    _Density: "density",
    _Correlation: "correlation",
    _Probabilities: "probabilities",
}


def _encode(observable: Observable) -> dict[str, Any]:
    """The observable as a job carries it: declarative only."""
    kind = _KINDS.get(type(observable))
    if kind is not None:
        if observable.name != kind:
            raise FormatError(f"{kind}() is always named {kind!r} in a job")
        return {"kind": kind}
    if isinstance(observable, _Projector):
        bitstrings = ["".join(map(str, bits)) for bits in observable.bitstrings]
        return {"kind": "projector", "name": observable.name, "bitstrings": bitstrings}
    if isinstance(observable, _Diagonal):
        weights = observable.weights
        if callable(weights):
            raise NotImplementedError(
                f"diagonal(fn) ({observable.name!r}) isn't carried by remote jobs: a function is "
                "code, and a job is data; fix: pass its weights, diagonal(fn(bits)) with bits "
                "the [2^N, N] basis, or run locally"
            )
        if weights.requires_grad:
            raise NotImplementedError(
                f"diagonal weights that require grad ({observable.name!r}) aren't carried by "
                "remote jobs (no gradient comes back for them); fix: pass weights.detach(), or "
                "run locally"
            )
        return {
            "kind": "diagonal",
            "name": observable.name,
            "weights": [float(w) for w in weights.detach().cpu().tolist()],
        }
    raise NotImplementedError(
        f"{type(observable).__name__} isn't an observable remote jobs carry; they carry "
        "density(), correlation(), probabilities(), projector(...) and diagonal(weights)"
    )


def _noise(noise: object) -> str | None:
    if noise is None:
        return None
    if isinstance(noise, NoiseModel):
        if noise.is_empty:
            return None
        raise NotImplementedError(
            "NoiseModel objects aren't carried by remote jobs yet; fix: noise='device' (or "
            "'hardware') for the device's calibrated model, or run locally with "
            "cq.Emulator().run(..., noise=model)"
        )
    if isinstance(noise, str) and noise in ("device", "hardware"):
        return noise
    raise FormatError(f"noise is None, 'device', 'hardware' or a NoiseModel, not {noise!r}")


def _count(value: object, name: str, top: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise FormatError(f"{name} must be a whole number >= 1, not {value!r}")
    count = int(value)
    if count > top:
        raise FormatError(f"{name} is at most {top} in a remote job, not {count}")
    return count


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise FormatError(f"{name} must be a number, not {type(value).__name__}")
    out = float(value)
    if not (math.isfinite(out) and out > 0):
        raise FormatError(f"{name} must be positive and finite, got {out}")
    return out
