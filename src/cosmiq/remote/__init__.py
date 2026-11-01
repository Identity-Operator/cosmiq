"""Remote jobs on your own box (Stage 4; docs/remote.md).

    with cq.remote.session("emu:gpu", max_minutes=30) as box:
        result = box.run(program(), observables=[cq.emulator.density()])
        loss = -result.expectations["density"][0].mean()
        loss.backward()                     # exact: ∂y/∂slots from the box, θ → slots here

- `session(...)`: a session on your own box, through the site: a job is data (the schedule,
  observables, options), never code, and one warm training step is one request.
- `local()`: the same API in this process, through `execute`, for tests and offline work.
- `execute(job)`: the pure function a box answers a `cosmiq.job/1` with.
- `cq.gradients.estimate(..., emulator=box)`: SPSA and finite differences in one job.
"""

from cosmiq.remote._errors import RemoteError
from cosmiq.remote._execute import execute
from cosmiq.remote._session import (
    LocalSession,
    RemoteJob,
    RemoteSession,
    SessionStatus,
    local,
    session,
)

__all__ = [
    "LocalSession",
    "RemoteError",
    "RemoteJob",
    "RemoteSession",
    "SessionStatus",
    "execute",
    "local",
    "session",
]
