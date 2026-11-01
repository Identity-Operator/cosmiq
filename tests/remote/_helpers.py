"""Jobs and results for the remote tests."""

import copy
from typing import Any

import torch

import cosmiq as cq
from cosmiq.emulator import Emulator, density
from cosmiq.remote import execute
from cosmiq.remote._build import Request, build

from ._problems import make


def request(
    schedule: cq.Schedule | cq.ScheduleData | None = None,
    *,
    target: Any = "emu:cpu",
    session_id: str | None = "6f1c0000-0000-4000-8000-000000000000",
    emulator: Emulator | None = None,
    detached: bool = True,
    **arguments: Any,
) -> Request:
    """A checked run's Request, through `build`, with the defaults of `Session.run`."""
    if schedule is None:
        with torch.no_grad():
            schedule = make(2)()
    options: dict[str, Any] = {
        "observables": [density()],
        "shots": None,
        "seed": None,
        "noise": None,
        "trajectories": None,
        "dt": None,
        "spec": None,
        "gradient": "auto",
        "initial": None,
        "keep_state": False,
        **arguments,
    }
    return build(
        schedule,
        target=target,
        session_id=session_id,
        max_seconds=600,
        emulator=Emulator(precision="double") if emulator is None else emulator,
        detached=detached,
        warned=set(),
        **options,
    )


def job(**arguments: Any) -> dict[str, Any]:
    """A valid cosmiq.job/1 (a deep copy each time)."""
    return copy.deepcopy(request(**arguments).job)


def result(**arguments: Any) -> dict[str, Any]:
    """A cosmiq.result/1, as execute answers `job(**arguments)`."""
    answer = execute(job(**arguments))
    assert "error" not in answer, answer
    return answer
