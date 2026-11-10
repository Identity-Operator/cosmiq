"""Helpers for the runtime's tests: an in-process runtime, runs in threads, markers, digests."""

import contextlib
import json
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from cosmiq.runtime import _checkpoint, _context, _env, _store
from cosmiq.runtime._events import Events
from cosmiq.runtime._local import LocalRun, Runtime

WAIT = 120.0


class Inside:
    """This process as a runtime's, its events in `events.out` (in-process tests)."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.fd = os.open(run_dir / "events.out", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        self.events = Events(self.fd)
        store = run_dir / ".ckpt"
        store.mkdir(exist_ok=True)
        self.committer = _store.LocalCommitter(store, self.events)
        self.process = _context.Process(run_dir, self.events, self.committer)

    def read(self) -> list[dict[str, Any]]:
        text = (self.run_dir / "events.out").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [event for event in self.read() if event["type"] == kind]


@contextlib.contextmanager
def inside(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch, *, bypasses: int = 0
) -> Iterator[Inside]:
    monkeypatch.setenv(_env.RUNTIME, "local")
    monkeypatch.setenv(_env.RUNTIME_DIR, str(run_dir))
    monkeypatch.delenv(_env.RESUME, raising=False)
    monkeypatch.setattr(_env, "bypass_count", lambda: bypasses)
    here = Inside(run_dir)
    _context.install(here.process)
    try:
        yield here
    finally:
        here.process.close(10.0)
        _context.reset()
        _store.fail_next_commits(0)
        os.close(here.fd)


def in_thread(runtime: Runtime[..., Any], cfg: dict[str, Any], **kwargs: Any) -> "Future[LocalRun]":
    """`runtime.local(cfg, **kwargs)` on a thread of its own (so the test can signal it)."""
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(runtime.local, cfg, **kwargs)
    pool.shutdown(wait=False)
    return future


def wait_for(path: Path, *, ended: Callable[[], bool] | None = None) -> None:
    """Wait for `path`: while `ended()` is False (the run still going), else for 120 s."""
    deadline = time.monotonic() + WAIT
    while not path.exists():
        if ended is not None and ended():
            raise RuntimeError(f"{path}: the run ended before it appeared")
        if ended is None and time.monotonic() > deadline:
            raise TimeoutError(f"{path} never appeared")
        time.sleep(0.005)


def marker_pid(run_dir: Path, k: int, *, ended: Callable[[], bool] | None = None) -> int:
    path = run_dir / f"marker-{k}"
    wait_for(path, ended=ended)
    pid: int = json.loads(path.read_text(encoding="utf-8"))["pid"]
    return pid


def committed(run_dir: Path) -> list[int]:
    return [record.step for record in _store.markers(run_dir / ".ckpt")]


def saved(run: LocalRun, step: int) -> dict[str, Any]:
    """The `checkpoint_saved` event of `step`."""
    found = [e for e in run.events if e["type"] == "checkpoint_saved" and e["step"] == step]
    assert len(found) == 1, (step, [e for e in run.events if e["type"] == "checkpoint_saved"])
    return found[0]


def decoded_digests(run_dir: Path, step: int) -> dict[str, str]:
    """The digests of the decoded checkpoint of `step` (committed or not)."""
    path = run_dir / ".ckpt" / _store.checkpoint_name(step)
    checkpoint = _checkpoint.load_checkpoint(path)
    return {
        "state_sha256": _checkpoint.digest(checkpoint.state),
        "rng_sha256": _checkpoint.digest(checkpoint.rng, "rng"),
    }


def restored(run_dir: Path) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((run_dir / "restored.json").read_text(encoding="utf-8"))
    return doc


def status_event(run: LocalRun) -> dict[str, Any]:
    statuses = [e for e in run.events if e["type"] == "status"]
    assert len(statuses) == 1
    return statuses[0]
