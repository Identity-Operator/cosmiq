"""The local store (contracts R2.3, R2.4): checkpoints on local disk, committed by markers.

- **A save** (training thread, no network): encode, write `<step:010d>.ckpt.tmp`, flush and
  fsync, rename it to `.ckpt`, fsync the directory, hand it to the uploader.
- **A commit** (`LocalCommitter`, its own thread): re-read the file, check its sha256, write the
  marker `<step:010d>.commit` = `{"step", "sha256", "bytes"}` the same way, keep the latest 3
  committed (file and marker), emit `checkpoint_committed`.
- **Only a checkpoint with a matching marker counts.** At the start of every run, `.tmp` files
  and `.ckpt` files with no marker are deleted (m7).

`fail_next_commits(n)` is a test hook: the committer skips the markers of the next n saves."""

import hashlib
import json
import queue
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

from cosmiq.runtime._checkpoint import write_bytes
from cosmiq.runtime._events import Events
from cosmiq.runtime._uploader import CommitRecord

KEEP = 3
"""Committed checkpoints kept per run directory."""

_failures = [0]
_failures_lock = threading.Lock()


def fail_next_commits(n: int) -> None:
    """Test hook (R2.4): the committer writes no marker for the next `n` saves submitted."""
    with _failures_lock:
        _failures[0] = n


def _take_failure() -> bool:
    with _failures_lock:
        if _failures[0] > 0:
            _failures[0] -= 1
            return True
        return False


def checkpoint_name(step: int) -> str:
    return f"{step:010d}.ckpt"


def marker_name(step: int) -> str:
    return f"{step:010d}.commit"


def cleanup(directory: Path) -> None:
    """Delete `.tmp` files and `.ckpt` files with no marker (at a run's start)."""
    for path in sorted(directory.iterdir()):
        orphan = path.suffix == ".ckpt" and not path.with_suffix(".commit").exists()
        if path.suffix == ".tmp" or orphan:
            path.unlink()


def save(directory: Path, step: int, data: bytes) -> Path:
    """Write a checkpoint's bytes as `<step:010d>.ckpt`, whole (write, fsync, rename)."""
    path = directory / checkpoint_name(step)
    write_bytes(path, data)
    return path


def markers(directory: Path) -> list[CommitRecord]:
    """The committed checkpoints in `directory`, by their markers, in ascending step order. A
    marker that can't be read, or whose name and step differ, doesn't count."""
    records: list[CommitRecord] = []
    if not directory.is_dir():
        return records
    for path in sorted(directory.glob("*.commit")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            record = CommitRecord(doc["step"], doc["sha256"], doc["bytes"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
        valid = (
            type(record.step) is int
            and path.name == marker_name(record.step)
            and type(record.sha256) is str
            and type(record.nbytes) is int
        )
        if valid:
            records.append(record)
    return sorted(records)


class LocalCommitter:
    """7a-1's uploader (R2.4): commits each saved checkpoint to local disk with a marker, on its
    own thread."""

    def __init__(self, directory: Path, events: Events) -> None:
        self._directory = directory
        self._events = events
        self._queue: queue.Queue[tuple[int, Path, str, int, bool] | None] = queue.Queue()
        self._done = markers(directory)
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="cosmiq-committer", daemon=True)
        self._thread.start()

    def submit(self, step: int, path: Path, sha256: str, nbytes: int) -> None:
        self._queue.put((step, path, sha256, nbytes, _take_failure()))

    def wait_committed(self, step: int, timeout: float) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: self._has(step), timeout)

    def committed(self) -> Sequence[CommitRecord]:
        with self._changed:
            return list(self._done)

    def close(self, timeout: float) -> None:
        self._queue.put(None)
        self._thread.join(timeout)

    def _has(self, step: int) -> bool:
        return any(record.step == step for record in self._done)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            self._commit(*item)

    def _commit(self, step: int, path: Path, sha256: str, nbytes: int, fail: bool) -> None:
        try:
            data = path.read_bytes()
        except OSError as error:
            print(f"cosmiq.runtime: step {step} not committed: {error}", file=sys.stderr)
            return
        if len(data) != nbytes or hashlib.sha256(data).hexdigest() != sha256:
            print(
                f"cosmiq.runtime: step {step} not committed: {path.name} isn't the bytes saved",
                file=sys.stderr,
            )
            return
        if fail:  # the test hook
            return
        marker = {"step": step, "sha256": sha256, "bytes": nbytes}
        try:
            write_bytes(self._directory / marker_name(step), json.dumps(marker).encode("ascii"))
        except OSError as error:
            print(f"cosmiq.runtime: step {step} not committed: {error}", file=sys.stderr)
            return
        record = CommitRecord(step, sha256, nbytes)
        with self._changed:
            done = sorted({*self._done, record})
            old, self._done = done[:-KEEP], done[-KEEP:]
        for gone in old:  # the marker first: a file without one is cleaned up at the next start
            (self._directory / marker_name(gone.step)).unlink(missing_ok=True)
            (self._directory / checkpoint_name(gone.step)).unlink(missing_ok=True)
        self._events.emit("checkpoint_committed", {"step": step, "sha256": sha256, "bytes": nbytes})
        with self._changed:
            self._changed.notify_all()
