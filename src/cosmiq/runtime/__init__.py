"""The hybrid runtime (Stage 7; docs/runtime.md): a whole training function, shipped as source,
with checkpoints a stop, a crash or a lost process can resume from.

    @cq.runtime(target="emu:gpu", max_minutes=60, include=["mymodels"])
    def train(cfg):
        ...
        for step in cq.runtime.steps(cfg["steps"], state={"model": model, "opt": opt},
                                     save_every=100):
            ...
            cq.runtime.log(step=step, loss=loss.item())
        return {"loss": loss.item()}

    run = train.local({"steps": 20})        # the packed source, in a fresh local process
    run = train.local({"steps": 20}, resume_from=run.run_dir)
    run = train.local({"steps": 20}, rehearse="vqpu:cosmiq-ref-1")  # its vQPU jobs, here

- `runtime(...)` (also `cq.runtime(...)`): the decorator; `train(cfg)` stays the plain function.
- `steps(total, state=, save_every=)`: the loop's steps, saving `state` at boundaries.
- `log(**fields)`: JSON values for this step, as events.
- `Stopped`: what a stop raises at its boundary (a KeyboardInterrupt).
- `RefusedError`: every refusal, by code.
- `load_checkpoint(path | bytes)`: a `cosmiq.checkpoint/1` file, decoded on the CPU.
- `Runtime`, `LocalRun`, `Checkpoint`: what the decorator, `.local()` and `load_checkpoint` return;
- `Rehearsal`: a rehearsal's report (`LocalRun.rehearsal`): jobs, shots and projected seconds.

Remote runs, on your own GPU box (Stage 7b):

    run = train.submit({"steps": 2000})     # queued; it prints the run's id
    for event in run.events(): ...          # Ctrl+C detaches: the run goes on
    print(run.result())

- `RemoteRun`, `RemoteCheckpoint`: what `.submit()`, `attach` and `run.checkpoint()` return;
- `attach(run_id)`: a run, from any process; `list(active=True)`: your runs not yet ended."""

import sys
import types
from collections.abc import Callable, Sequence
from typing import Any

from cosmiq.runtime._checkpoint import Checkpoint, load_checkpoint
from cosmiq.runtime._errors import RefusedError
from cosmiq.runtime._local import LocalRun, Runtime, runtime
from cosmiq.runtime._rehearse import Rehearsal
from cosmiq.runtime._remote import RemoteCheckpoint, RemoteRun, attach
from cosmiq.runtime._remote import list_runs as list  # cq.runtime.list (P15)
from cosmiq.runtime._steps import Stopped, log, steps


class _Module(types.ModuleType):
    """`cosmiq.runtime` is also the decorator: `@cq.runtime(...)` is `runtime(...)`."""

    def __call__(
        self, target: str = "emu:gpu", *, max_minutes: int, include: Sequence[str] = (), **more: Any
    ) -> Callable[[Callable[..., Any]], Any]:
        return runtime(target, max_minutes=max_minutes, include=include, **more)


sys.modules[__name__].__class__ = _Module

__all__ = [
    "Checkpoint",
    "LocalRun",
    "RefusedError",
    "Rehearsal",
    "RemoteCheckpoint",
    "RemoteRun",
    "Runtime",
    "Stopped",
    "attach",
    "list",
    "load_checkpoint",
    "log",
    "runtime",
    "steps",
]
