"""`execute(job)`: the pure function behind a box's answer (contracts §5), which `local()` calls
in-process too, so both answer alike.

It checks the job, loads its schedule, checks the schedule's device version and limits
without rounding anything again (D25), rebuilds the observables and runs **one
`Emulator.run` per row group**, with that group's seed, over that group's rows, indexed from 0.
With a gradient request it runs each group as a gradient run on the schedule's slots (leaf
tensors), and then:

- `jacobian`: one reverse pass per scalar output, its one-hot cotangent over all the group's
  rows at once (rows are independent, so O passes for O outputs, not B·O), through the one
  forward graph;
- `vjp`: one reverse pass with the given cotangents, as `Emulator.vjp`; none when they are
  all zero (the client's vjp path asks so for its forward: a gradient run's values, whose
  engine choices are those local autograd makes, without paying for a reverse pass).

A circuits job (contracts §10, the remote PennyLane device) goes to
`cosmiq.pennylane._circuits`, which needs PennyLane on the box: without it, the job is
refused with `unsupported_field`.

A vQPU job (a `vqpu:*` target, Stage 5 contracts §A5) runs only with the site's `lease` (its
seed and the emulated-atom cap): the schedule is rounded onto the device's grid and checked
(`discretize`: a refusal is `constraint`), then each row group runs with `noise="hardware"`,
samples-only, one trajectory per shot, seeded `child_seed(lease seed, "group", k)`. Its result
holds shots without seeds, the reports' whitelist (`REPORT_WHITELIST`) and a `vqpu` block.

A digital job (Stage 8.1b, `payload.digital`, a `vqpu:*` target) goes to `remote/_digital.py`:
the native circuit bound to its rows on the CPU, with the lease's seed (in `local()`, the
payload's), without Qiskit.

It never raises for a bad job: errors come back as `{"error": {"code", "message",
"details"}}` with the codes of contracts §4.4, the message a first line, without tracebacks or
file paths. Only a signal (KeyboardInterrupt) gets through, for the job process to handle.
"""

import dataclasses
import hashlib
import importlib
import math
import re
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import ConstraintError, CosmiqError, FormatError, Violation
from cosmiq._schedule import Schedule
from cosmiq._version import __version__
from cosmiq._wire import ScheduleData
from cosmiq.devices._check import check
from cosmiq.devices._discretize import discretize
from cosmiq.devices._registry import available, cached
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import Emulator, correlation, density, diagonal, probabilities, projector
from cosmiq.emulator._api import EmulationResult, _cotangent, _leaf_slots
from cosmiq.emulator._noise import child_seed
from cosmiq.emulator._observables import Observable
from cosmiq.emulator._report import EmulationReport
from cosmiq.formats import _canonical, _document, _jobs, _ndarray
from cosmiq.formats import _parse as parse_json
from cosmiq.formats._jobs import (
    CotangentArray,
    DiagonalModel,
    GroupModel,
    JacobianRequest,
    JobDocument,
    ProjectorModel,
    VjpRequest,
    finite_or_none,
)
from cosmiq.formats._models import ScheduleDocument
from cosmiq.remote import _digital

MAX_MESSAGE = 2000
"""Characters of an error message."""
MAX_CONSTRAINT_LINES = 40
"""Lines of a ConstraintError's text in a `constraint` message (every rule is in details)."""

_PATH = re.compile(r"(?<![\w.~-])(?:[A-Za-z]:\\|/)(?:[^\s/\\'\"]+[/\\])+[^\s'\"]*")
"""An absolute file path, to be left out of messages."""
CIRCUITS = "cosmiq.pennylane._circuits"
"""The module that runs a circuits job (it needs PennyLane)."""


class RefusedError(Exception):
    """A job this box won't run, with its contracts §4.4 code."""

    def __init__(self, code: str, message: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details or {})


def error(code: str, message: str, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The error object `execute` returns."""
    return {"error": {"code": code, "message": clean(message), "details": dict(details or {})}}


def clean(message: str) -> str:
    """No file paths, and not longer than MAX_MESSAGE."""
    text = _PATH.sub("<path>", message)
    return text if len(text) <= MAX_MESSAGE else text[: MAX_MESSAGE - 1] + "…"


def first_line(exception: BaseException) -> str:
    """An exception as one line: its message's first line (cosmiq's own errors), or its type
    and that line (anything else)."""
    lines = str(exception).strip().splitlines()
    line = lines[0].strip() if lines else ""
    if isinstance(exception, CosmiqError) and line:
        return line
    name = type(exception).__name__
    return f"{name}: {line}" if line else name


def execute(
    job: Mapping[str, Any] | str, *, lease: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Run one `cosmiq.job/1` (a dict, or its JSON text) and return its `cosmiq.result/1`, or
    the error object `{"error": {"code", "message", "details"}}`. Never raises for a bad job
    or a failed run (see the Remote jobs guide). `lease` is the site's `{"seed": "<decimal 63-bit>",
    "max_atoms": n}`, which a vQPU job needs (and any other job ignores)."""
    started = time.perf_counter()
    fix = (
        "fewer rows or outputs per job, or take the vjp path (gradient='vjp': cotangents in, "
        "[B, S] back) instead of the Jacobian"
    )
    vqpu = False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            doc, digest = _received(job)
            checked = validated(doc)
            schedule = checked.payload.schedule
            vqpu = checked.is_vqpu
            if checked.payload.digital is not None:  # Stage 8.1b: remote/_digital.py
                fix = "fewer rows or shots per job"
                result = _digital.run(checked, digest, lease)
            elif vqpu and schedule is not None:  # a vQPU job's payload is a schedule
                fix = "fewer rows or shots per job"
                result = _vqpu(checked, schedule, digest, lease)
            elif schedule is None:
                fix = (
                    "fewer circuits, measurements or trainable parameters per execution (the "
                    "Jacobian has a column per trainable gate angle and block slot)"
                )
                result = _circuits(checked, digest)
            else:
                result = _run(_prepare(checked, schedule), digest)
        # A vQPU result carries nothing of the box's internals, its warnings included.
        result["warnings"] = [] if vqpu else [clean(first_line_of(str(w.message))) for w in caught]
        result["run_seconds"] = time.perf_counter() - started
        if vqpu:
            result["vqpu"]["run_seconds"] = result["run_seconds"]
        size = len(_canonical.encode(result).encode("utf-8"))
    except RefusedError as refused:
        return error(refused.code, refused.message, refused.details)
    except Exception as failure:
        return error("run_error", first_line(failure))
    if size > _jobs.MAX_RESULT_BYTES:
        return error(
            "too_large",
            f"the result is {size / 2**20:.1f} MiB, above the {_jobs.MAX_RESULT_BYTES // 2**20} "
            f"MiB inline cap; fix: {fix}",
            {"bytes": size, "cap": _jobs.MAX_RESULT_BYTES},
        )
    return result


def first_line_of(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[0] if lines else ""


# --- checking the job -----------------------------------------------------------------------


def _received(job: object) -> tuple[dict[str, Any], str]:
    """The job as a dict, within its size cap, and its digest."""
    if isinstance(job, str):
        size = len(job.encode("utf-8"))
        if size > _jobs.MAX_JOB_BYTES:
            raise RefusedError("invalid_job", f"the job is {size} bytes, above the 1 MiB cap")
        try:
            doc = parse_json(job)
        except FormatError as failure:
            raise RefusedError("invalid_job", first_line(failure)) from None
    elif isinstance(job, Mapping):
        doc = dict(job)
    else:
        raise RefusedError("invalid_job", f"a job is a JSON object, not {type(job).__name__}")
    try:
        text = _canonical.encode(doc)
    except (TypeError, ValueError) as failure:
        raise RefusedError("invalid_job", f"the job isn't plain JSON: {failure}") from None
    except RecursionError:
        raise RefusedError("invalid_job", "the job is nested too deeply") from None
    data = text.encode("utf-8")
    if len(data) > _jobs.MAX_JOB_BYTES:
        raise RefusedError("invalid_job", f"the job is {len(data)} bytes, above the 1 MiB cap")
    return doc, "sha256:" + hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class _Prepared:
    job: JobDocument
    data: ScheduleData
    spec: DeviceSpec
    emulator: Emulator
    observables: list[Observable]
    groups: list[GroupModel]
    cotangents: dict[str, npt.NDArray[np.float64]]
    """A vjp job's, by observable name; empty otherwise."""


def _unsupported(field: str, message: str) -> RefusedError:
    return RefusedError("unsupported_field", message, {"field": field, "cosmiq": __version__})


def validated(doc: dict[str, Any]) -> JobDocument:
    """The job, checked against `cosmiq.job/1`: `unsupported_field` for a field, kind or
    version this cosmiq doesn't know, `invalid_job` for anything else wrong."""
    try:
        return _jobs.job(doc)
    except _jobs.UnsupportedFieldError as failure:
        raise _unsupported(failure.field, first_line(failure)) from None
    except FormatError as failure:
        raise RefusedError("invalid_job", first_line(failure)) from None


def _circuits(job: JobDocument, digest: str) -> dict[str, Any]:
    """A circuits job's result, from `cosmiq.pennylane._circuits` (imported only now: it needs
    PennyLane, which a box may not have)."""
    try:
        runner = importlib.import_module(CIRCUITS)
    except ImportError:
        raise _unsupported(
            "payload.circuits",
            f"payload.circuits needs PennyLane on the box, and this box's cosmiq ({__version__}) "
            "runs without it; fix: install cosmiq[pennylane] where the job runs",
        ) from None
    result: dict[str, Any] = runner.run(job, digest)
    return result


def schedule_data(document: ScheduleDocument) -> ScheduleData:
    """A schedule document's data (`invalid_job` when it doesn't load: a digest that doesn't
    match, a structural rule broken)."""
    try:
        return _document.from_document(document)
    except FormatError as failure:
        raise RefusedError("invalid_job", first_line(failure)) from None


def emulator_for(job: JobDocument) -> Emulator:
    """The emulator a job's options describe, on `cuda:0` for `emu:gpu` when CUDA is here."""
    options = job.emulator
    on_gpu = job.target == "emu:gpu" and torch.cuda.is_available()
    emulator = Emulator(  # every option was checked with the job
        device="cuda:0" if on_gpu else None,
        precision=options.precision,
        method=options.method,
        backend=options.backend,
        gradient=options.gradient,
        tol=options.tol,
        samples_only=options.samples_only,
        max_memory=options.max_memory,
    )
    if options.n_sub is not None or options.order is not None:
        emulator.options = dataclasses.replace(
            emulator.options, n_sub=options.n_sub, order=options.order
        )
    return emulator


def _prepare(job: JobDocument, schedule: ScheduleDocument) -> _Prepared:
    data = schedule_data(schedule)
    spec = device_for(job, data)
    if data.device is not None:
        check_limits(data, spec)
    count = len(data.labels)
    observables = [_observable(o, count) for o in job.observables]
    if job.emulator.samples_only and (job.shots is None or observables):
        raise RefusedError(
            "invalid_job",
            "samples-only mode returns shots only: it needs shots and takes no observables",
        )
    emulator = emulator_for(job)
    groups = list(job.groups) or [GroupModel(start=0, stop=data.batch_size, seed=None)]
    cotangents = {}
    if isinstance(job.gradient, VjpRequest):
        cotangents = _cotangents(job.gradient, observables, data.batch_size, count)
    return _Prepared(job, data, spec, emulator, observables, groups, cotangents)


def device_for(job: JobDocument, data: ScheduleData) -> DeviceSpec:
    """The spec the schedule runs on, refusing a capabilities version this box doesn't have."""
    device, version = data.device, data.capabilities_version
    if job.spec is not None:
        spec = job.spec
        if device is not None and device != spec.device.id:
            raise RefusedError(
                "invalid_job",
                f"the schedule targets {device!r}, but the job's spec is {spec.device.id!r}",
            )
    elif device is None:
        raise RefusedError(
            "invalid_job",
            "the schedule has no device, so no C6, clock or noise to run with; fix: target the "
            "program, or send the device's spec with the job (spec=)",
        )
    elif device not in available():
        raise RefusedError(
            "invalid_job",
            f"the schedule targets {device!r}, which isn't a bundled device of this box's "
            f"cosmiq ({__version__}); fix: send its spec with the job (spec=)",
        )
    else:
        spec = cached(device)
    have = spec.device.capabilities_version
    if device is not None and version is not None and version != have:
        raise RefusedError(
            "unsupported_capabilities",
            f"the schedule was written for {device}@{version}, but this box's cosmiq "
            f"({__version__}) has {device}@{have}; fix: run the job with a cosmiq that has "
            f"{device}@{version}, or rebuild the schedule with this one's devices",
            {"device": device, "schedule": version, "box": have, "cosmiq": __version__},
        )
    return spec


def check_limits(data: ScheduleData, spec: DeviceSpec) -> None:
    """The device check (D25), on the values as they came: nothing is rounded again."""
    try:
        violations = check(data, spec)
    except CosmiqError as failure:
        raise RefusedError("invalid_job", first_line(failure)) from None
    if violations:
        raise _constraint(violations)


def _constraint(violations: Sequence[Violation]) -> RefusedError:
    """A `constraint` refusal: ConstraintError's text (cut at MAX_CONSTRAINT_LINES lines),
    every rule and violation in its details."""
    lines = str(ConstraintError(list(violations))).splitlines()
    if len(lines) > MAX_CONSTRAINT_LINES:
        more = len(lines) - MAX_CONSTRAINT_LINES
        lines = [*lines[:MAX_CONSTRAINT_LINES], f"… and {more} more lines"]
    return RefusedError(
        "constraint",
        "\n".join(lines),
        {"rules": [v.rule for v in violations], "violations": _violations(violations)},
    )


def _violations(violations: Sequence[Violation]) -> list[dict[str, Any]]:
    """The violations as plain JSON (their fields), or [] when one holds a number JSON can't."""
    out = [dataclasses.asdict(v) for v in violations]
    for item in out:
        item["atoms"] = list(item["atoms"])
        item["parameters"] = list(item["parameters"])
    try:
        _canonical.encode(out)
    except ValueError:
        return []
    return out


def _observable(model: Any, count: int) -> Observable:
    """`cosmiq.emulator.<kind>(...)`, checked against a register of `count` atoms."""
    if isinstance(model, ProjectorModel):
        wrong = [b for b in model.bitstrings if len(b) != count]
        if wrong:
            raise RefusedError(
                "invalid_job",
                f"projector {model.name!r}: the bitstring {wrong[0]!r} has {len(wrong[0])} bits "
                f"for {count} atoms",
            )
        return projector(list(model.bitstrings), name=model.name)
    if isinstance(model, DiagonalModel):
        if len(model.weights) != 2**count:
            raise RefusedError(
                "invalid_job",
                f"diagonal {model.name!r} needs {2**count} weights (2^N), got {len(model.weights)}",
            )
        return diagonal(np.asarray(model.weights, dtype=np.float64), name=model.name)
    kinds = {"density": density, "correlation": correlation, "probabilities": probabilities}
    return kinds[model.kind]()


def _cotangents(
    request: VjpRequest, observables: list[Observable], batch: int, count: int
) -> dict[str, npt.NDArray[np.float64]]:
    out = {}
    for observable in observables:
        given = request.cotangents[observable.name]
        if isinstance(given, CotangentArray):
            values = _ndarray.decode(given.model_dump()).astype(np.float64)
        else:
            values = np.asarray(given, dtype=np.float64)
        shape = (batch, *observable.shape(count))
        if values.shape != shape:
            raise RefusedError(
                "invalid_job",
                f"the cotangent of {observable.name!r} has shape {list(values.shape)}, but its "
                f"value has {list(shape)}",
            )
        out[observable.name] = values
    return out


# --- running it -----------------------------------------------------------------------------


@dataclass
class _Group:
    """What one group's run gave."""

    result: EmulationResult
    seed: int | None
    jacobian: dict[str, torch.Tensor] | None = None
    vjp: torch.Tensor | None = None


def rows(data: ScheduleData, start: int, stop: int) -> ScheduleData:
    """Rows [start, stop) of `data`, as a schedule of their own."""
    if start == 0 and stop == data.batch_size:
        return data
    channels = {
        name: dataclasses.replace(c, values=np.ascontiguousarray(c.values[start:stop]))
        for name, c in data.channels.items()
    }
    return dataclasses.replace(data, channels=channels, batch_size=stop - start)


def _run(prepared: _Prepared, digest: str) -> dict[str, Any]:
    job = prepared.job
    done = [_group(prepared, group) for group in prepared.groups]
    names = [o.name for o in prepared.observables]
    first = done[0].result.report
    return {
        "format": _jobs.RESULT_FORMAT,
        "job_digest": digest,
        "box": {
            "cosmiq": __version__,
            "torch": str(torch.__version__),
            "torch_device": first.torch_device,
            "capabilities_version": prepared.spec.device.capabilities_version,
        },
        "outputs": _outputs(done, names, job.shots is not None),
        "derivatives": _derivatives(done, names, job),
        "reports": [report_of(group.result.report) for group in done],
    }


def _group(prepared: _Prepared, group: GroupModel) -> _Group:
    job, emulator = prepared.job, prepared.emulator
    part = rows(prepared.data, group.start, group.stop)
    seed = None if group.seed is None else int(group.seed)
    options: dict[str, Any] = {
        "observables": prepared.observables,
        "shots": job.shots,
        "noise": job.run.noise,
        "trajectories": job.run.trajectories,
        "seed": seed,
        "spec": job.spec,
        "dt": job.run.dt,
    }
    if job.gradient is None:
        with torch.no_grad():
            return _Group(emulator.run(part, **options), seed)
    # The slots are leaves, put into the schedule with grad on: a vjp job runs inside the
    # caller's backward pass in local(), where grad is off.
    with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
        schedule, slots = _leaf_slots(part)
        result = emulator.run(schedule, **options)
        if isinstance(job.gradient, JacobianRequest):
            jacobian = {
                name: _jacobian(value, slots) for name, value in result.expectations.items()
            }
            return _Group(result, seed, jacobian=jacobian)
        total = slots.new_zeros(())
        nonzero = False
        for name, value in result.expectations.items():
            raw = prepared.cotangents[name][group.start : group.stop]
            nonzero = nonzero or bool(np.any(raw))
            total = total + (_cotangent(raw, value, name) * value).sum()
        grad = None
        # Zero cotangents (the vjp path's forward job) need no reverse pass; nor does a total
        # no slot reaches.
        if nonzero and total.requires_grad:
            (grad,) = torch.autograd.grad(total, [slots], allow_unused=True)
        vjp = (torch.zeros_like(slots) if grad is None else grad).detach().cpu()
        return _Group(result, seed, vjp=vjp)


def _jacobian(value: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """∂value/∂slots, [B, *value_shape, S]: one reverse pass per scalar output, its one-hot
    cotangent over every row at once (rows are independent)."""
    batch = value.shape[0]
    flat = value.reshape(batch, -1)
    columns = []
    for o in range(flat.shape[1]):
        total = flat[:, o].sum()
        grad = None
        if total.requires_grad:
            (grad,) = torch.autograd.grad(total, [slots], retain_graph=True, allow_unused=True)
        columns.append((torch.zeros_like(slots) if grad is None else grad).detach().cpu())
    return torch.stack(columns, 1).reshape(*value.shape, slots.shape[1])


def _outputs(done: list[_Group], names: list[str], shot_mode: bool) -> dict[str, Any]:
    expectations = {}
    errors = {}
    for name in names:  # none in samples-only mode
        expectations[name] = f8(torch.cat([g.result.expectations[name].detach() for g in done]))
        spread = [g.result.report.standard_error.get(name) for g in done]
        if all(s is not None for s in spread):
            errors[name] = f8(torch.cat([s.detach().cpu() for s in spread if s is not None]))
    shots = None
    if shot_mode:
        shots = [_shots(s) for g in done for s in (g.result.shots or ())]
    return {"expectations": expectations, "standard_error": errors, "shots": shots}


def _shots(shots: Any) -> dict[str, Any]:
    return {
        "labels": _ndarray.encode(shots.labels, "u1"),
        "pre": None if shots.pre is None else _ndarray.encode(shots.pre, "u1"),
        "post": None if shots.post is None else _ndarray.encode(shots.post, "u1"),
        "seed": None if shots.seed is None else str(int(shots.seed)),
        "device": shots.device,
        "conventions_version": shots.conventions_version,
    }


# --- the virtual QPU ------------------------------------------------------------------------


MAX_SEED = 2**63
"""A lease's seed is a decimal below this (63 bits)."""


def _lease(lease: object) -> tuple[int, int]:
    """The lease's (seed, max_atoms); `invalid_job` without one or when it's malformed."""
    if lease is None:
        raise RefusedError("invalid_job", "a vqpu job runs only with the site's lease")
    if not isinstance(lease, Mapping):
        raise RefusedError("invalid_job", 'the lease is an object: {"seed", "max_atoms"}')
    seed, atoms = lease.get("seed"), lease.get("max_atoms")
    if (
        not (isinstance(seed, str) and re.fullmatch(r"0|[1-9][0-9]{0,18}", seed))
        or int(seed) >= MAX_SEED
    ):
        raise RefusedError("invalid_job", "lease.seed is a decimal string of a 63-bit seed")
    if isinstance(atoms, bool) or not isinstance(atoms, int) or atoms < 1:
        raise RefusedError("invalid_job", "lease.max_atoms is a whole number >= 1")
    return int(seed), atoms


def _vqpu(
    job: JobDocument, document: ScheduleDocument, digest: str, lease: object
) -> dict[str, Any]:
    """A vQPU job: the lease, the atom cap, `discretize`, then one hardware run per group."""
    seed, max_atoms = _lease(lease)
    data = schedule_data(document)
    spec = device_for(job, data)
    count = len(data.labels)
    if count > max_atoms:
        raise RefusedError(
            "invalid_job",
            f"the schedule has {count} atoms, above the virtual QPU's {max_atoms} (the "
            "emulated atoms the site allows); fix: fewer atoms",
            {"atoms": count, "max_atoms": max_atoms},
        )
    try:
        rounded, _ = discretize(Schedule.from_data(data), spec)
    except ConstraintError as failure:
        raise _constraint(failure.violations) from None
    except CosmiqError as failure:
        raise RefusedError("invalid_job", first_line(failure)) from None
    on_gpu = torch.cuda.is_available()
    emulator = Emulator(  # complex128 and torch-kron, the job's own (VQPU_EMULATOR)
        device="cuda:0" if on_gpu else None,
        precision="double",
        method="split",
        backend="torch-kron",
        gradient="none",
        samples_only=True,
    )
    whole = rounded.to_data()
    groups = list(job.groups) or [GroupModel(start=0, stop=data.batch_size, seed=None)]
    shots = int(job.shots or 1)  # 1..1000: the job's rules
    done = []
    for k, group in enumerate(groups):
        with torch.no_grad():
            done.append(
                emulator.run(
                    rows(whole, group.start, group.stop),
                    shots=shots,
                    noise="hardware",
                    trajectories=shots,
                    seed=child_seed(seed, "group", k),
                )
            )
    return {
        "format": _jobs.RESULT_FORMAT,
        "job_digest": digest,
        "box": {  # nothing of the pool box's own (contracts §A9)
            "cosmiq": __version__,
            "capabilities_version": spec.device.capabilities_version,
        },
        "outputs": {
            "expectations": {},
            "standard_error": {},
            "shots": [_unseeded(s) for result in done for s in (result.shots or ())],
        },
        "derivatives": None,
        "reports": [_whitelisted(result.report) for result in done],
        "vqpu": {
            "device_id": spec.device.id,
            "capabilities_version": spec.device.capabilities_version,
            "calibration_id": spec.calibration.id,
            "emulator": f"cosmiq {__version__}",
            "shots_total": shots * data.batch_size,
            "run_seconds": 0.0,
        },
    }


def _unseeded(shots: Any) -> dict[str, Any]:
    """A row's shots without their seed: the virtual QPU's seed stays on the box."""
    row = _shots(shots)
    del row["seed"]
    return row


def _whitelisted(report: EmulationReport) -> dict[str, Any]:
    """A report's `REPORT_WHITELIST` fields only: no notes, engines, backend or seed."""
    full = report_of(report)
    return {key: full[key] for key in _jobs.REPORT_WHITELIST}


def _derivatives(done: list[_Group], names: list[str], job: JobDocument) -> dict[str, Any] | None:
    if isinstance(job.gradient, JacobianRequest):
        values = {}
        for name in names:
            parts = [g.jacobian[name] for g in done if g.jacobian is not None]
            values[name] = f8(torch.cat(parts))
        return {"kind": "jacobian", "values": values}
    if isinstance(job.gradient, VjpRequest):
        return {"kind": "vjp", "values": f8(torch.cat([g.vjp for g in done if g.vjp is not None]))}
    return None


def f8(tensor: torch.Tensor) -> dict[str, Any]:
    return _ndarray.encode(tensor.detach().cpu().to(torch.float64).numpy(), "f8")


def report_of(report: EmulationReport) -> dict[str, Any]:
    """One group's EmulationReport as JSON (docs/remote.md lists the fields)."""
    return {
        "device": report.device,
        "torch_device": report.torch_device,
        "dt": float(report.dt),
        "n_cells": int(report.n_cells),
        "batch_size": int(report.batch_size),
        "trajectories": int(report.trajectories),
        "shots": report.shots,
        "shots_per_trajectory": report.shots_per_trajectory,
        "effective_sample_size": report.effective_sample_size,
        "noise_used": list(report.noise_used),
        "noise_unused": dict(report.noise_unused),
        "calibration_id": report.calibration_id,
        "seed": None if report.seed is None else str(int(report.seed)),
        "chunks": int(report.chunks),
        "checkpointed": bool(report.checkpointed),
        "wall_seconds": _seconds(report.wall_seconds),
        "notes": list(report.notes),
        "engines": [
            {
                "method": info.method,
                "backend": info.backend,
                "precision": info.dtype,
                "order": info.order,
                "n_sub": info.n_sub,
                "error_estimate": finite_or_none(info.error_estimate),
                "re_estimated": bool(info.re_estimated),
                "estimate_seconds": _seconds(info.estimate_seconds),
                "wall_seconds": _seconds(info.wall_seconds),
                "peak_memory": info.peak_memory,
                "certificate": finite_or_none(info.certificate),
                "gradient_mode": info.gradient_mode,
                "notes": list(info.notes),
            }
            for info in report.engines
        ],
    }


def _seconds(value: float) -> float:
    return float(value) if math.isfinite(value) else 0.0
