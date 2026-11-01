"""A `cosmiq.result/1` read back into what `Emulator.run` returns (contracts §2): float64
expectations and standard errors, one `Shots` per row, and an `EmulationReport` built from the
groups' reports by one rule (docs/remote.md):

- one group: its report;
- several: the first group's report, with `batch_size`, `chunks`, `wall_seconds` and
  `checkpointed` taken over every group (summed; any), every group's engines, the whole
  result's standard errors, and, after the first group's notes, one note per later group with
  its rows, seed, chunks and time, then its own notes that the first group didn't have.
"""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from cosmiq._errors import FormatError
from cosmiq.emulator._api import EmulationResult
from cosmiq.emulator._contracts import EngineInfo
from cosmiq.emulator._report import EmulationReport
from cosmiq.formats import _jobs, _ndarray
from cosmiq.formats._jobs import NDArray, ReportModel, ResultDocument, VjpValues
from cosmiq.remote._build import Request
from cosmiq.results import Shots


@dataclass(frozen=True)
class Decoded:
    """A result, read: the EmulationResult (detached), the derivatives when they came back,
    and each group's seed as the box drew it."""

    result: EmulationResult
    jacobian: Mapping[str, torch.Tensor] | None
    """∂y/∂slots per observable, [B, *value_shape, S]."""
    vjp: torch.Tensor | None
    """∂L/∂slots, [B, S]."""
    seeds: tuple[str | None, ...]


@dataclass(frozen=True)
class _Read:
    model: ResultDocument
    expectations: dict[str, torch.Tensor]
    errors: dict[str, torch.Tensor]
    shots: tuple[Shots, ...] | None


def _read(doc: Mapping[str, Any], request: Request) -> _Read:
    result = _jobs.result(doc)
    for text in result.warnings:
        warnings.warn(f"the box warned: {text}", UserWarning, stacklevel=5)
    batch = request.batch
    expectations: dict[str, torch.Tensor] = {}
    errors: dict[str, torch.Tensor] = {}
    if not request.samples_only:
        for name in request.names:
            shape = (batch, *request.shapes[name])
            expectations[name] = _tensor(result.outputs.expectations.get(name), shape, name)
            spread = result.outputs.standard_error.get(name)
            if spread is not None:
                errors[name] = _tensor(spread, shape, name)
    if len(result.reports) != len(request.job["groups"]):
        raise FormatError(
            f"the result has {len(result.reports)} reports for {len(request.job['groups'])} "
            "row groups"
        )
    return _Read(result, expectations, errors, _shots(result, request))


def decode(doc: Mapping[str, Any], request: Request) -> Decoded:
    """Read `doc` (a result) for `request`. Raises FormatError when it doesn't fit what was
    asked."""
    read = _read(doc, request)
    report = _report(read.model, request.job["groups"], read.errors)
    jacobian, vjp = _derivatives(read.model, request)
    emulation = EmulationResult(
        None,
        read.expectations,
        read.shots,
        report,
        probabilities=read.expectations.get("probabilities"),
        samples_only=request.samples_only,
    )
    seeds = tuple(r.seed for r in read.model.reports)
    return Decoded(emulation, jacobian, vjp, seeds)


def per_group(doc: Mapping[str, Any], request: Request) -> list[EmulationResult]:
    """One EmulationResult per row group, each as that group's own run would have returned
    it (remote `estimate` reads each evaluation point so)."""
    read = _read(doc, request)
    out = []
    for index, group in enumerate(request.job["groups"]):
        start, stop = group["start"], group["stop"]
        expectations = {name: value[start:stop] for name, value in read.expectations.items()}
        errors = {name: value[start:stop] for name, value in read.errors.items()}
        shots = None if read.shots is None else read.shots[start:stop]
        out.append(
            EmulationResult(
                None,
                expectations,
                shots,
                _single(read.model.reports[index], errors, group),
                probabilities=expectations.get("probabilities"),
                samples_only=request.samples_only,
            )
        )
    return out


def _tensor(array: NDArray | None, shape: tuple[int, ...], name: str) -> torch.Tensor:
    if array is None:
        raise FormatError(f"the result has no values for {name!r}")
    values = torch.from_numpy(_ndarray.decode(array.model_dump()))
    if tuple(values.shape) != shape or array.dtype != "f8":
        raise FormatError(
            f"the result's {name!r} is {array.dtype} {list(values.shape)}, not f8 {list(shape)}"
        )
    return values


def _shots(result: ResultDocument, request: Request) -> tuple[Shots, ...] | None:
    rows = result.outputs.shots
    if request.job["shots"] is None:
        return None
    if rows is None or len(rows) != request.batch:
        raise FormatError(f"the result should have {request.batch} rows of shots")
    out = []
    for row in rows:
        out.append(
            Shots(
                _ndarray.decode(row.labels.model_dump()),
                pre=None if row.pre is None else _ndarray.decode(row.pre.model_dump()),
                post=None if row.post is None else _ndarray.decode(row.post.model_dump()),
                seed=None if row.seed is None else int(row.seed),
                device=row.device,
                conventions_version=row.conventions_version,
            )
        )
    return tuple(out)


def _derivatives(
    result: ResultDocument, request: Request
) -> tuple[dict[str, torch.Tensor] | None, torch.Tensor | None]:
    found = result.derivatives
    if found is None:
        return None, None
    width = 0 if request.slots is None else int(request.slots.shape[1])
    if isinstance(found, VjpValues):
        return None, _tensor(found.values, (request.batch, width), "the vjp")
    values = {}
    for name in request.names:
        shape = (request.batch, *request.shapes[name], width)
        values[name] = _tensor(found.values.get(name), shape, f"∂{name}/∂slots")
    return values, None


def _report(
    result: ResultDocument, groups: list[dict[str, Any]], errors: Mapping[str, torch.Tensor]
) -> EmulationReport:
    reports = result.reports
    first = reports[0]
    if len(reports) == 1:
        return _single(first, errors, groups[0])
    notes = list(first.notes)
    for group, report in zip(groups[1:], reports[1:], strict=True):
        seed = "none" if report.seed is None else report.seed
        notes.append(
            f"rows {group['start']}-{group['stop'] - 1} ran as their own group: seed {seed}, "
            f"{report.chunks} chunk(s), {report.wall_seconds:.3f} s"
        )
        notes += [note for note in report.notes if note not in first.notes]
    return EmulationReport(
        device=first.device,
        torch_device=first.torch_device or "",
        dt=first.dt,
        n_cells=first.n_cells,
        batch_size=sum(_rows(r, g) for r, g in zip(reports, groups, strict=True)),
        trajectories=_trajectories(first),
        shots=first.shots,
        shots_per_trajectory=first.shots_per_trajectory,
        effective_sample_size=first.effective_sample_size,
        noise_used=tuple(first.noise_used),
        noise_unused=MappingProxyType(dict(first.noise_unused)),
        standard_error=MappingProxyType(dict(errors)),
        calibration_id=first.calibration_id,
        seed=None if first.seed is None else int(first.seed),
        chunks=sum(r.chunks for r in reports),
        checkpointed=any(r.checkpointed for r in reports),
        wall_seconds=sum(r.wall_seconds for r in reports),
        notes=tuple(notes),
        infos=[_engine(e) for r in reports for e in r.engines],
    )


def _rows(report: ReportModel, group: Mapping[str, Any]) -> int:
    """A group's rows: its report's batch size, or (a vQPU's whitelisted report) its span."""
    return report.batch_size if report.batch_size is not None else group["stop"] - group["start"]


def _trajectories(report: ReportModel) -> int:
    """A report's K, or (a vQPU's whitelisted report) one trajectory per shot."""
    return report.trajectories if report.trajectories is not None else report.shots or 1


def _single(
    report: ReportModel, errors: Mapping[str, torch.Tensor], group: Mapping[str, Any]
) -> EmulationReport:
    """One group's report, as its run's EmulationReport (a vQPU's whitelisted report filled
    in from the job: its rows, a trajectory per shot, no torch device)."""
    return EmulationReport(
        device=report.device,
        torch_device=report.torch_device or "",
        dt=report.dt,
        n_cells=report.n_cells,
        batch_size=_rows(report, group),
        trajectories=_trajectories(report),
        shots=report.shots,
        shots_per_trajectory=report.shots_per_trajectory,
        effective_sample_size=report.effective_sample_size,
        noise_used=tuple(report.noise_used),
        noise_unused=MappingProxyType(dict(report.noise_unused)),
        standard_error=MappingProxyType(dict(errors)),
        calibration_id=report.calibration_id,
        seed=None if report.seed is None else int(report.seed),
        chunks=report.chunks,
        checkpointed=report.checkpointed,
        wall_seconds=report.wall_seconds,
        notes=tuple(report.notes),
        infos=[_engine(e) for e in report.engines],
    )


def _engine(model: Any) -> EngineInfo:
    return EngineInfo(
        method=model.method,
        backend=model.backend,
        dtype=model.precision,
        n_sub=model.n_sub,
        error_estimate=model.error_estimate,
        re_estimated=model.re_estimated,
        estimate_seconds=model.estimate_seconds,
        wall_seconds=model.wall_seconds,
        peak_memory=model.peak_memory,
        notes=tuple(model.notes),
        certificate=model.certificate,
        gradient_mode=model.gradient_mode,
        order=model.order,
    )
