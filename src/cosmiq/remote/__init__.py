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
- `session("vqpu:cosmiq-ref-1")`: the virtual QPU (Stage 5): shots only, the device's full
  noise, the site's seed; `status()` is its `TargetStatus`, and `verify` checks a job's signed
  receipt (the `cosmiq[verify]` extra).
- `session("vqpu:...", max_vqpu_seconds=, max_shots=, max_jobs=)`: caps checked before each job
  is sent (Stage 8.5); `budget()` is its `Budget`.
"""

from cosmiq.remote._budget import Budget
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
from cosmiq.remote._vqpu import TargetStatus, verify

__all__ = [
    "Budget",
    "LocalSession",
    "RemoteError",
    "RemoteJob",
    "RemoteSession",
    "SessionStatus",
    "TargetStatus",
    "execute",
    "local",
    "session",
    "verify",
]
