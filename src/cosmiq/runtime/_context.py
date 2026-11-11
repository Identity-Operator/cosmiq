"""A runtime process's state (contracts R2, R4.4, R4.5, R7): its events, its store and uploader,
whether a stop was requested, whether `steps()` ran, its last save, and the `unverified` label.

The entry (`_entry`) makes it and installs it before the user's function runs. Inside a runtime
without the entry (the environment set by hand), `current()` makes one on first use whose events
go nowhere.

A remote run's process on its box (7b) also has an end budget (`budget`): its stop waits for its
commit within it, and its SIGINTs only ask for the stop (7b R22), whoever asked first and however
many come; the worker's SIGKILL is the hard stop there."""

import hashlib
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from cosmiq.runtime import _checkpoint, _env, _store
from cosmiq.runtime._events import Events
from cosmiq.runtime._uploader import Uploader

CKPT_DIR = ".ckpt"


class Budget(Protocol):
    """A remote run's end budget (7b R7; `_box.EndBudget`)."""

    def note_stop(self, at: float, guard: bool = False) -> None:
        """A stop was asked for at `at` (`time.monotonic()`), by the deadline guard when `guard`:
        the budget counts from the first."""

    def commit_wait(self) -> float:
        """Seconds a stop's boundary may wait for its commit, from now."""


class Process:
    """One runtime process: what `steps()`, `log()` and the entry share."""

    def __init__(
        self, run_dir: Path, events: Events, uploader: Uploader, budget: Budget | None = None
    ) -> None:
        self.run_dir = run_dir
        self.events = events
        self.uploader = uploader
        self.budget = budget
        self.stop_requested = False
        self.steps_called = False
        self.last_save: int | None = None
        self.unverified_count = 0
        self.slow_reported = False

    @property
    def store(self) -> Path:
        return self.run_dir / CKPT_DIR

    def on_sigint(self, signum: int, frame: object) -> None:
        """R2.5: the first SIGINT asks for a stop at the next boundary; a second raises
        KeyboardInterrupt at once. On a box (a budget), every SIGINT only asks for the stop and
        none raises (7b R22), so the boundary's save always happens."""
        if self.budget is not None:
            self.request_stop()
            return
        if self.stop_requested:
            raise KeyboardInterrupt
        self.stop_requested = True

    def request_stop(self, at: float | None = None, *, guard: bool = False) -> None:
        """Ask for a stop at the next boundary, as a SIGINT does. On a box, the end budget counts
        from the first ask (`at`, `time.monotonic()`'s; default now); `guard`: the deadline
        guard's (7b L21)."""
        self.stop_requested = True
        if self.budget is not None:
            self.budget.note_stop(time.monotonic() if at is None else at, guard)

    def save(self, step: int, state: Mapping[str, object]) -> str:
        """Save the state after `step` (R2.3) and hand it to the uploader; its sha256."""
        values = _checkpoint.trees(state)
        rng = _checkpoint.capture_rng()
        count = _env.bypass_count()
        data = _checkpoint.encode(values, rng, _checkpoint.header_fields(step, count))
        path = _store.save(self.store, step, data)
        sha256 = hashlib.sha256(data).hexdigest()
        fields = {
            "step": step,
            "sha256": sha256,
            "bytes": len(data),
            "state_sha256": _checkpoint.digest(values),
            "rng_sha256": _checkpoint.digest(rng, "rng"),
        }

        def submit() -> None:
            self.uploader.submit(step, path, sha256, len(data))

        self.events.emit("checkpoint_saved", fields, before=submit)
        self.last_save = step
        self.note_unverified(count)
        return sha256

    def note_unverified(self, count: int) -> None:
        """R7: the first time the bypass count is > 0, the `unverified` event."""
        if count > 0 and self.unverified_count == 0:
            self.events.emit("unverified", {"unverified_bypass_count": count})
        self.unverified_count = max(self.unverified_count, count)

    def close(self, timeout: float) -> None:
        """Write the queued logs, then let the uploader finish (up to `timeout` seconds)."""
        self.events.stop_flusher()
        self.uploader.close(timeout)


_current: list[Process] = []
_lock = threading.Lock()


def install(process: Process) -> None:
    """Make `process` this process's runtime (the entry does it first)."""
    with _lock:
        _current[:] = [process]


def reset() -> None:
    """Forget the installed process (tests)."""
    with _lock:
        _current.clear()


def installed() -> Process | None:
    """The installed process, or None (it makes none)."""
    with _lock:
        return _current[0] if _current else None


def current() -> Process:
    """This process's runtime: the installed one, else one made now from `COSMIQ_RUNTIME_DIR`,
    with its events going nowhere."""
    with _lock:
        if not _current:
            run_dir = _env.runtime_dir()
            if run_dir is None:
                raise RuntimeError("internal: current() outside a runtime")
            events = Events(None)
            store = run_dir / CKPT_DIR
            store.mkdir(parents=True, exist_ok=True)
            _store.cleanup(store)
            _current.append(Process(run_dir, events, _store.LocalCommitter(store, events)))
        return _current[0]
