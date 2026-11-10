"""`cq.runtime.steps()` and `cq.runtime.log()` (contracts R2.1, R2.2, R2.5, R2.6).

```python
for step in cq.runtime.steps(2000, state={"model": model, "opt": opt}, save_every=100):
    ...                                  # one training step
```

Outside a runtime, `steps()` checks its arguments and the state, then is `range(total)`.
Inside one (`train.local`), it first restores the checkpoint the run resumes from, if any; then,
at the boundary after step s (the next `next()`), it saves when (s + 1) % save_every == 0, at the
last step, or when a stop was asked for. The first SIGINT inside the window asks for that stop:
the boundary saves, waits up to 100 s for the commit and raises `Stopped`. A second SIGINT
raises KeyboardInterrupt at once. A step longer than 60 s gets one `slow_step` event.

On a box (a remote run, 7b R7 and R22), the commit wait is its end budget's (at most 75 s) and
no SIGINT raises: each only asks for the stop."""

import hashlib
import json
import logging
import signal
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cosmiq._errors import FormatError
from cosmiq.runtime import _checkpoint, _context, _env
from cosmiq.runtime._errors import RefusedError
from cosmiq.runtime._events import MAX_LINE, line

STOP_WAIT = 100.0
"""Seconds a stop waits for its checkpoint's commit."""
SLOW_STEP = 60.0
"""A step longer than this gets one `slow_step` event (A1.5): a deadline's stop, which waits
for the step in progress, may then reach the hard kill and fall back to the last periodic save."""

clock = time.monotonic
"""The clock that times steps (tests replace it)."""

log_ = logging.getLogger("cosmiq.runtime")


class Stopped(KeyboardInterrupt):
    """A runtime stopped at a boundary after a SIGINT: `step` is the last step done and saved,
    `committed` says whether its checkpoint was committed within 100 s, `sha256` is its
    checkpoint's. A KeyboardInterrupt, so code that doesn't catch it stops as on Ctrl+C."""

    def __init__(self, step: int, committed: bool, sha256: str) -> None:
        state = "committed" if committed else "saved, not committed"
        super().__init__(f"stopped after step {step}; its checkpoint is {state}")
        self.step = step
        self.committed = committed
        self.sha256 = sha256


def steps(total: int, *, state: Mapping[str, object], save_every: int) -> Iterator[int]:
    """The steps of a training loop, 0 to `total` - 1, with checkpoints inside a runtime.

    - `state`: what a checkpoint holds, by name: modules, optimizers and LR schedulers (their
      `state_dict()`), torch (CPU) and numpy generators, dicts, lists, tensors and numpy arrays
      (restored in place). Python's, NumPy's and torch's global generators are always saved.
    - `save_every`: save after every this many steps; also after the last, and at a stop.

    FormatError for a bad argument; CHECKPOINT_TYPE or CHECKPOINT_TOO_LARGE (checked now, by a
    trial encode; a state that grows, an optimizer's, can still pass 32 MiB at a later save) for
    a state a checkpoint can't hold; STEPS_ONCE for a second call in one run."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise FormatError(f"total is a whole number of steps >= 1, not {total!r}")
    if isinstance(save_every, bool) or not isinstance(save_every, int) or save_every < 1:
        raise FormatError(f"save_every is a whole number of steps >= 1, not {save_every!r}")
    if not isinstance(state, Mapping) or not all(isinstance(key, str) for key in state):
        raise FormatError("state is a mapping from names (str) to what a checkpoint holds")
    # The trial encode: the whole checkpoint, so its kinds, nesting and size are checked now.
    _checkpoint.encode(
        _checkpoint.trees(state), _checkpoint.capture_rng(), _checkpoint.header_fields(0, 0)
    )
    run_dir = _env.runtime_dir()
    if run_dir is None:
        return iter(range(total))
    process = _context.current()
    if process.steps_called:
        raise RefusedError(
            "STEPS_ONCE", "steps() runs once per run; one loop holds what a checkpoint saves"
        )
    process.steps_called = True
    start = 0
    resume = _env.resume_checkpoint()
    if resume is not None:
        start = restore(resume, run_dir, state) + 1
    return _window(process, state, start, total, save_every)


def restore(path: Path, run_dir: Path, state: Mapping[str, object]) -> int:
    """Restore `state` and the global generators from the checkpoint the parent picked (R2.6);
    the step it was saved at. Its sha256 is checked against `resume.json` first."""
    data = _checkpoint.read(path)
    try:
        want = json.loads((run_dir / "resume.json").read_text(encoding="utf-8"))["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        want = None
    if hashlib.sha256(data).hexdigest() != want:
        raise RefusedError(
            "CHECKPOINT_SHA256",
            f"{path.name}'s sha256 isn't the one {run_dir / 'resume.json'} records",
        )
    checkpoint = _checkpoint.decode(data)
    load(state, checkpoint)
    step: int = checkpoint.header["step"]
    return step


def load(state: Mapping[str, object], checkpoint: _checkpoint.Checkpoint) -> None:
    """Put a checkpoint's values back into `state` (`load_state_dict`, in place, or the
    generators' states) and set the global generators back. RESUME_MISMATCH when its keys or
    kinds differ from `state`'s."""
    saved = checkpoint.state
    if set(saved) != set(state):
        raise RefusedError(
            "RESUME_MISMATCH",
            f"the checkpoint holds {sorted(saved)}, and state= has {sorted(state)}",
        )
    for key, value in state.items():
        _load_value(key, value, saved[key])
    _checkpoint.restore_rng(checkpoint.rng)


def _mismatch(key: str, value: object, saved: object) -> RefusedError:
    return RefusedError(
        "RESUME_MISMATCH",
        f"state[{key!r}] is a {_checkpoint.typename(value)}, and the checkpoint holds a "
        f"{_checkpoint.typename(saved)} that doesn't fit it",
    )


def _load_value(key: str, value: Any, saved: Any) -> None:
    kind = _checkpoint.kind_of(value, f"state[{key!r}]")
    if kind in ("module", "optimizer", "scheduler"):
        if not isinstance(saved, dict):
            raise _mismatch(key, value, saved)
        try:
            value.load_state_dict(saved)
        except (RuntimeError, ValueError, KeyError, TypeError, IndexError) as error:
            raise RefusedError("RESUME_MISMATCH", f"state[{key!r}]: {error}") from error
    elif kind == "torch_generator":
        if not isinstance(saved, torch.Generator):
            raise _mismatch(key, value, saved)
        value.set_state(saved.get_state())
    elif kind == "np_generator":
        if not isinstance(saved, np.random.Generator) or type(saved.bit_generator) is not type(
            value.bit_generator
        ):
            raise _mismatch(key, value, saved)
        value.bit_generator.state = saved.bit_generator.state
    elif kind == "dict":
        if not isinstance(saved, dict):
            raise _mismatch(key, value, saved)
        value.clear()
        value.update(saved)
    elif kind == "list":
        if not isinstance(saved, list):
            raise _mismatch(key, value, saved)
        value[:] = saved
    elif kind == "tensor":
        if not isinstance(saved, torch.Tensor) or (saved.shape, saved.dtype) != (
            value.shape,
            value.dtype,
        ):
            raise _mismatch(key, value, saved)
        with torch.no_grad():
            value.copy_(saved)
    else:  # an ndarray
        if not isinstance(saved, np.ndarray) or (saved.shape, saved.dtype) != (
            value.shape,
            value.dtype,
        ):
            raise _mismatch(key, value, saved)
        value[...] = saved


def _window(
    process: _context.Process,
    state: Mapping[str, object],
    start: int,
    total: int,
    save_every: int,
) -> Iterator[int]:
    """The window (R2.2): from the first yield to the return of the last `next()`, with the
    SIGINT handler of R2.5 installed throughout (on the main thread)."""
    previous: Any = None
    installed = False
    try:
        for step in range(start, total):
            if not installed and threading.current_thread() is threading.main_thread():
                previous = signal.signal(signal.SIGINT, process.on_sigint)
                installed = True
            began = clock()
            yield step
            took = clock() - began
            if took > SLOW_STEP and not process.slow_reported:
                process.slow_reported = True
                fields = {"step": step, "seconds": round(took, 3), "limit": SLOW_STEP}
                process.events.emit("slow_step", fields)
            # The boundary after `step`. A stop asked for during its save stops here too.
            if process.stop_requested or (step + 1) % save_every == 0 or step == total - 1:
                sha256 = process.save(step, state)
                if process.stop_requested:
                    budget = process.budget  # a remote run's (7b R7), else 7a's 100 s
                    wait = STOP_WAIT if budget is None else budget.commit_wait()
                    committed = process.uploader.wait_committed(step, wait)
                    raise Stopped(step, committed, sha256)
    finally:
        if installed:
            signal.signal(signal.SIGINT, previous)


def stop_requested() -> bool:
    """True once a SIGINT asked this runtime to stop (for tests' fixtures)."""
    return _env.runtime_dir() is not None and _context.current().stop_requested


def log(**fields: object) -> None:
    """Log JSON values for this step: `cq.runtime.log(step=step, loss=loss.item())`. Inside a
    runtime they become a `log` event, flushed at most once a second; outside, a line on the
    "cosmiq.runtime" logger at INFO. NOT_JSON for a value JSON can't hold (a tensor, NaN);
    TOO_LARGE past 4 KiB an event."""
    try:
        text = json.dumps(fields, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise RefusedError("NOT_JSON", f"log({', '.join(fields)}): {error}") from None
    # The longest the event can be: the largest seq and time it can carry.
    probe = len(line({"seq": 10**15, "t": 1e12 + 0.123456, "type": "log", "fields": fields}))
    if probe > MAX_LINE:
        raise RefusedError(
            "TOO_LARGE", f"log({', '.join(fields)}) makes a {probe}-byte event; at most {MAX_LINE}"
        )
    if _env.runtime_dir() is None:
        log_.info("%s", text)
        return
    _context.current().events.log(json.loads(text))
