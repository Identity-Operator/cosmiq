"""E4-L's loop (7a-2 contracts H7): a training loop on the virtual QPU, for rehearsals.

Six steps on a 3-atom chain at 6.1 µm (cosmiq-ref-1 unless `cfg["target"]` names a sibling),
two rows a job. Each step sends `session.run(shots=1 + (7 * step) % 50)`, one
`submit(...).result()` with the same shots, and one `cq.gradients.estimate(..., emulator=session,
shots=8)` (SPSA, one sample: one job of its two points' four rows). Its cfg:

- `branch`: one extra job when step 2's first shot label is 1 (a path-dependent loop);
- `bypass_at`: one emulator call past a refusal (`_hooks.bypass`'s blockade chain) at the start
  of that step, or "after" the loop;
- `catch`: a REHEARSAL_UNVERIFIED is caught, and the loop returns its count so far;
- `swallow`: a stop (`Stopped`) is caught, so the count is returned;
- `one_job`: one run only, of 3 shots (each target's cell);
- `clock`: the runs' clock; `marker_at`/`marker_when`, `audit`, `audit_net`: R6's hooks.

It returns its own count, kept apart from the session: the jobs it sent, the sum of shots * rows,
and the sha256 of every shot label it got back, in order."""

import hashlib
import random
from typing import Any

import numpy as np
import torch

import cosmiq as cq
from cosmiq.results import RYDBERG
from cosmiq.runtime import RefusedError, Stopped, runtime, steps

from . import _hooks

STEPS = 6
TARGET = "vqpu:cosmiq-ref-1"
ROWS = (1.0, 0.8)


def ramp(duration: float) -> list[float]:
    return [0.0, 0.052, duration - 0.052, duration]


def drive(params: Any, x: torch.Tensor) -> cq.GlobalDrive:
    omega = params["omega"] * x
    return cq.GlobalDrive(
        amplitude=cq.pwl(ramp(0.2), [0.0, omega, omega, 0.0]),
        detuning=cq.pwl([0.0, 0.2], [params["delta"], -params["delta"]]),
        phase=cq.pwc([0.0, 0.1, 0.2], [0.0, params["phi"]]),
    )


def program(target: str = TARGET, atoms: int = 3) -> cq.AnalogProgram:
    """A chain of `atoms` at 6.1 µm, targeted at the device of `target`."""
    params = {"omega": 9.0, "delta": 4.0, "phi": 0.7}
    device = target.removeprefix("vqpu:")
    return cq.program(cq.Register.chain(atoms, 6.1), drive, params).to_target(device)


def inputs() -> torch.Tensor:
    return torch.tensor(ROWS, dtype=torch.float64)


def schedule(target: str = TARGET, atoms: int = 3) -> cq.Schedule:
    """The loop's schedule: two rows."""
    with torch.no_grad():
        built: cq.Schedule = program(target, atoms)(inputs())
    return built


class Count:
    """What the loop sent and got back, by its own count."""

    def __init__(self) -> None:
        self.jobs = 0
        self.shots = 0
        self.labels = hashlib.sha256()

    def sent(self, shots: int, rows: int) -> None:
        self.jobs += 1
        self.shots += shots * rows

    def saw(self, result: Any) -> None:
        for row in result.shots or ():
            self.labels.update(np.ascontiguousarray(row.labels).tobytes())

    def doc(self) -> dict[str, Any]:
        return {"jobs": self.jobs, "shots": self.shots, "labels": self.labels.hexdigest()}


def step_jobs(cfg: dict[str, Any], session: Any, step: int, count: Count) -> None:
    """One step's jobs: a run, a submitted job, an estimate, and the branch's extra job."""
    model, x, plan = program(session.target), inputs(), schedule(session.target)
    clock = cfg.get("clock")
    shots = 1 + (7 * step) % 50
    result = session.run(plan, shots=shots, clock=clock)
    count.sent(shots, len(ROWS))
    count.saw(result)
    if cfg.get("branch") and step == 2 and int(result.shots[0].labels[0, 0]) == RYDBERG:
        count.saw(session.run(plan, shots=5, clock=clock))
        count.sent(5, len(ROWS))
    count.saw(session.submit(plan, shots=shots, clock=clock).result())
    count.sent(shots, len(ROWS))

    def loss(found: Any) -> float:
        count.saw(found)
        return float(np.mean([(row.labels == RYDBERG).mean() for row in found.shots]))

    cq.gradients.estimate(model, loss, inputs=(x,), emulator=session, shots=8, samples=1, seed=step)
    count.sent(8, 2 * len(ROWS))  # one job: SPSA's two points, two rows each


@runtime(target="emu:gpu", max_minutes=10, include=["runtime/fixtures"])
def train(cfg: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    count = Count()
    out: dict[str, Any] = {}
    state = {"t": torch.zeros(1)}
    target = cfg.get("target", TARGET)
    try:
        with (
            _hooks.audit(cfg),
            _hooks.audit_net(cfg, out),
            cq.remote.session(target) as session,
        ):
            if cfg.get("one_job"):
                count.saw(session.run(schedule(target), shots=3, clock=cfg.get("clock")))
                count.sent(3, len(ROWS))
            else:
                for step in steps(STEPS, state=state, save_every=100):
                    _hooks.body(cfg, step)
                    if cfg.get("bypass_at") == step:
                        _hooks.bypass({"bypass": True}, 0)
                    step_jobs(cfg, session, step, count)
                    state["t"].add_(1.0)
            if cfg.get("bypass_at") == "after":
                _hooks.bypass({"bypass": True}, 0)
    except RefusedError as error:
        if not (cfg.get("catch") and error.code == "REHEARSAL_UNVERIFIED"):
            raise
    except Stopped:
        if not cfg.get("swallow"):
            raise
    return {**count.doc(), **out}
