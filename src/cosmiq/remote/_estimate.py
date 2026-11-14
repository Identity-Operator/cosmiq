"""Remote SPSA and finite differences (`cq.gradients.estimate(..., emulator=session)`; Stage 4
plan §3): every evaluation point's schedule, evaluated on the laptop, goes to the box in one
job, one row group per point, seeded as the local estimator seeds that run.

Points whose schedules share one skeleton (the usual case: only slot values move) share a job.
Points with different skeletons (a drive whose times or fixed values depend on θ) go in one job
per skeleton, all sent before any is waited for. A job also holds at most 4,096 rows, and stays
inside the job's 1 MiB, so a very large evaluation takes several jobs, sent together too. On a
`vqpu:*` session, a job holds at most min(256, 100,000 // shots) rows, the site's request caps
(Stage 8.5); a point past them alone is refused before it's sent.
"""

import dataclasses
from collections.abc import Sequence

import numpy as np

from cosmiq._wire import ScheduleData
from cosmiq.emulator import EmulationResult, Emulator
from cosmiq.emulator._api import Noise
from cosmiq.formats import _digital, digest
from cosmiq.formats._models import MAX_ROWS
from cosmiq.remote._build import Request
from cosmiq.remote._session import _Session

ROW_BYTES = 24
"""JSON bytes a slot value takes at most, about (shortest round-trip digits and a comma)."""
JOB_ROW_BUDGET = 900_000
"""Bytes of rows a job holds, leaving room in its 1 MiB for the skeleton and the envelope."""


def evaluate(
    session: _Session,
    schedules: Sequence[ScheduleData],
    seeds: Sequence[int],
    *,
    emulator: Emulator,
    shots: int | None,
    noise: Noise,
) -> list[EmulationResult]:
    """One EmulationResult per schedule, as `emulator.run(schedule, seed=seed, ...)` with the
    emulator's observable (if any) would return it, without the state."""
    by_skeleton: dict[str, list[int]] = {}
    for k, data in enumerate(schedules):
        by_skeleton.setdefault(digest(data), []).append(k)
    observables = None if emulator.observable is None else [emulator.observable]
    batches: list[tuple[Request, list[int]]] = []
    most = MAX_ROWS
    if session._vqpu_target() is not None and isinstance(shots, int) and shots >= 1:
        most = _digital.chunk_rows(shots)  # the site's request caps on a vQPU job (8.5)
    for indices in by_skeleton.values():
        for chunk in _chunks([schedules[k] for k in indices], indices, most):
            parts = [schedules[k] for k in chunk]
            groups, start = [], 0
            for k, data in zip(chunk, parts, strict=True):
                groups.append((start, start + data.batch_size, seeds[k]))
                start += data.batch_size
            request = session._request(
                _concat(parts),
                {
                    "observables": observables,
                    "shots": shots,
                    "seed": None,
                    "emulator": emulator,
                    "noise": noise,
                    "trajectories": None,
                    "dt": None,
                    "spec": None,
                    "gradient": "none",
                    "initial": None,
                    "keep_state": False,
                    "groups": groups,
                },
                detached=True,
            )
            batches.append((request, chunk))
    answers = session._evaluate([(request, request.job) for request, _ in batches])
    results: list[EmulationResult | None] = [None] * len(schedules)
    for (_, chunk), per_point in zip(batches, answers, strict=True):
        for k, result in zip(chunk, per_point, strict=True):
            results[k] = result
    return [result for result in results if result is not None]


def _chunks(parts: list[ScheduleData], indices: list[int], most: int) -> list[list[int]]:
    """The points of one skeleton, in order, packed into jobs: at most `most` rows, and rows
    that fit JOB_ROW_BUDGET bytes. A point is never split."""
    width = max(1, sum(sum(c.free) for c in parts[0].channels.values()))
    limit = max(1, min(most, JOB_ROW_BUDGET // (ROW_BYTES * width)))
    out: list[list[int]] = [[]]
    rows = 0
    for k, data in zip(indices, parts, strict=True):
        if out[-1] and rows + data.batch_size > limit:
            out.append([])
            rows = 0
        out[-1].append(k)
        rows += data.batch_size
    return out


def _concat(parts: list[ScheduleData]) -> ScheduleData:
    """Schedules of one skeleton as one, their rows stacked in order."""
    first = parts[0]
    if len(parts) == 1:
        return first
    channels = {
        name: dataclasses.replace(
            channel, values=np.concatenate([p.channels[name].values for p in parts])
        )
        for name, channel in first.channels.items()
    }
    return dataclasses.replace(
        first, channels=channels, batch_size=sum(p.batch_size for p in parts)
    )
