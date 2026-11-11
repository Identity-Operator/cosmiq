"""A remote run on its box (Stage 7b): how its process starts, and what it does there that a local
run doesn't (7b contracts R1, R2, R4, R7, R21, R22, P10-P16 and L4-L12; Part A R3).

**The start (R1, R2, L7).** The box's executor writes the run's workdir (`COSMIQ_RUNTIME_DIR`):
the package under `code/` (with `code/.cosmiq/package.json`), `cfg.json` and the entry file at
its root. The entry file's text is fixed here (`ENTRY_FILE`, two lines); it runs with R2's
environment (`environment()`). Importing cosmiq holds an early SIGINT (`cosmiq._entry`, keyed on
`COSMIQ_RUNTIME_BOOT=1`), and `boot()` takes the script's directory off `sys.path` (7a's `-P`)
and runs 7a's entry, with cwd `code/`.

**The run (`run`).** Before the function is imported: the access file (RUNTIME_ACCESS), every
unpacked file against `package.json` (CODE_MISMATCH), and the checkpoint a resume starts from,
fetched and verified here (`prepare_resume`: CHECKPOINT_UNREACHABLE, CHECKPOINT_NONE). Then 7a's
run, with:
- its events also spooled to `<workdir>/events.jsonl` and sent by `EventPoster`, a thread of its
  own (`cosmiq-events`), batches at least 1 s apart;
- its checkpoints committed at the site by `RemoteUploader` (`cosmiq-uploader`): create, PUT,
  commit, at most 2 cycles each, every attempt in `<workdir>/uploads.jsonl` and `log.txt`. The
  training thread never makes a network call;
- its end budget (`EndBudget`, R7): out by the first stop + 105 s, or D - 15 s;
- the deadline guard (`DeadlineGuard`, R22): a stop at D - 120 s, and exit 124 at D - 5 s.

**The end (`_End.finish`, L2).** The uploader's last commits, the result (only when `completed`),
the `status` event and its drain, `log.txt` as a `log` object, each within its budget; then exit
with 7a's code."""

import contextlib
import hashlib
import json
import math
import os
import platform
import random
import stat
import struct
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from cosmiq import _entry as _early
from cosmiq._version import __version__
from cosmiq.remote import _http
from cosmiq.remote._errors import RemoteError
from cosmiq.runtime import _checkpoint, _context, _entry, _env, _store
from cosmiq.runtime._errors import RefusedError
from cosmiq.runtime._events import Events
from cosmiq.runtime._uploader import CommitRecord

# --- the interface with the box's executor (7b section 5: R1, R2, L7) ----------------------

ENTRY_FILE = "import cosmiq.runtime._box as _b\n_b.boot()\n"
"""The generated entry file's text, exactly (R1)."""
ENTRY = "COSMIQ_RUNTIME_ENTRY"
FIXED_ENV = {
    "COSMIQ_RUNTIME_BOOT": "1",
    "COSMIQ_RUNTIME": "box",
    "COSMIQ_ON_BOX": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}
"""R2's names with fixed values; `environment()` adds the run's three paths."""
TEST_ENV = {"COSMIQ_INSECURE_HTTP_FOR_TESTS": "1"}
"""Added on the local stack only (R2)."""
CODE = "code"
CFG = "cfg.json"
MANIFEST = ".cosmiq/package.json"
SPOOL = "events.jsonl"
UPLOADS = "uploads.jsonl"
DEADLINE_MARKER = ".deadline_exit"
"""Written at D - 5 s, just before exit 124 (R22): `{"final_commit": bool}`."""
DEADLINE_EXIT = 124


def environment(
    workdir: str, entry: str, access: str, *, local_stack: bool = False
) -> dict[str, str]:
    """R2's `extra` environment for a run's process: what the box's executor passes."""
    paths = {_env.RUNTIME_DIR: workdir, ENTRY: entry, _http.ACCESS: access}
    return {**FIXED_ENV, **paths, **(TEST_ENV if local_stack else {})}


# --- the budgets (R7, R22, R4, R3.4) ------------------------------------------------------

STOP_END = 105.0
"""A stopped run is out by its first stop + this (the worker's SIGKILL is at + 110 s)."""
DEADLINE_END = 15.0
"""Any run is out by D - this."""
COMMIT_WAIT = 75.0
"""A stop's boundary waits at most this for its commit."""
RESERVE = 30.0
"""The last seconds before the end: the result, the `status` event and `log.txt`."""
PHASE = 10.0
"""Each of those three takes at most this."""
GUARD_STOP = 120.0
"""The deadline guard asks for a stop at D - this, with no signal."""
GUARD_EXIT = 5.0
"""It writes `.deadline_exit` and exits 124 at D - this, if the process still lives."""
RESUME_BUDGET = 120.0
"""Seconds a resume's checkpoint fetch may take, transport retries included (R4)."""
SPACING = 1.0
"""Event batches start at least this many seconds apart."""
MAX_BATCH_EVENTS = 1000
MAX_BATCH_BYTES = 256 * 1024
MAX_CYCLES = 2
"""Create, PUT, commit cycles per object, at most (section 4, M7)."""
NOT_UPLOADED_TRIES = 4
"""Commits answered NOT_UPLOADED after a PUT that succeeded, before a new cycle (P13)."""
RETRY_AFTER_MAX = 60.0
RETRIED = frozenset({429, 500, 502, 503, 504})
LOG_MAX = 32 * 1024 * 1024
"""The largest log object; a longer `log.txt` sends its last part."""
MAX_PACKAGE_JSON = 16 * 1024 * 1024


def _backoff(attempt: int, rng: random.Random) -> float:
    """R3.4's jittered backoff: uniform(0.25, min(30, 0.5 x 2^(attempt - 1))) seconds."""
    return rng.uniform(0.25, min(30.0, 0.5 * 2 ** max(0, attempt - 1)))


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


class EndBudget:
    """When a run must be out (R7): D - 15 s, or its first stop + 105 s if that's earlier."""

    def __init__(self, deadline: float, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.deadline = deadline
        self.stop_at: float | None = None
        self.by_guard = False
        """Whether the first stop was the deadline guard's own (L21)."""
        self._clock = clock
        self._lock = threading.Lock()

    def note_stop(self, at: float, guard: bool = False) -> None:
        with self._lock:
            if self.stop_at is None or at < self.stop_at:
                self.stop_at, self.by_guard = at, guard

    def deadline_stop(self) -> bool:
        """L21: the run's first stop came from its deadline: the guard's own (at D - 120 s), or
        a SIGINT at or after D - 120 s (the worker's, for the deadline)."""
        stop = self.stop_at
        return stop is not None and (self.by_guard or stop >= self.deadline - GUARD_STOP)

    def end_by(self) -> float:
        end = self.deadline - DEADLINE_END
        stop = self.stop_at
        return end if stop is None else min(end, stop + STOP_END)

    def commit_wait(self) -> float:
        return min(COMMIT_WAIT, self.before_reserve())

    def before_reserve(self) -> float:
        """Seconds until the reserve begins: the commit wait and the uploader's close."""
        return max(0.0, self.end_by() - RESERVE - self._clock())

    def phase(self) -> float:
        """Seconds for one of the last three steps: at most 10, and never past the end."""
        return min(PHASE, max(0.0, self.end_by() - self._clock()))


_guards: list["DeadlineGuard"] = []


class DeadlineGuard:
    """R22: the run enforces its own deadline D, so it never outlives it, even with the worker
    and its watchdog gone. At D - 120 s it asks for a stop directly (no signal); at D - 5 s, if
    the process still lives, it writes `.deadline_exit` and exits 124."""

    def __init__(
        self,
        process: _context.Process,
        deadline: float,
        run_dir: Path,
        *,
        clock: Callable[[], float] = time.monotonic,
        leave: Callable[[int], object] = os._exit,
        stop_before: float = GUARD_STOP,
        exit_before: float = GUARD_EXIT,
    ) -> None:
        self._process = process
        self._deadline = deadline
        self._run_dir = run_dir
        self._clock = clock
        self._leave = leave
        self._stop_before = stop_before
        self._exit_before = exit_before
        self._cancelled = threading.Event()
        self.thread = threading.Thread(target=self._run, name="cosmiq-deadline", daemon=True)
        _guards.append(self)
        self.thread.start()

    def cancel(self) -> None:
        self._cancelled.set()

    def _until(self, before: float) -> bool:
        """Wait until D - `before`; False when cancelled first."""
        return not self._cancelled.wait(max(0.0, self._deadline - before - self._clock()))

    def _run(self) -> None:
        if not self._until(self._stop_before):
            return
        self._process.request_stop(guard=True)
        if not self._until(self._exit_before):
            return
        steps = {record.step for record in self._process.uploader.committed()}
        last = self._process.last_save
        marker = {"final_commit": last is not None and last in steps}
        with contextlib.suppress(OSError):
            _checkpoint.write_bytes(
                self._run_dir / DEADLINE_MARKER, json.dumps(marker).encode("ascii")
            )
        self._leave(DEADLINE_EXIT)


def cancel_guards() -> None:
    """Cancel every deadline guard of this process (tests: an in-process run ends, the test
    process goes on)."""
    for guard in _guards:
        guard.cancel()
    _guards.clear()


# --- the request log (E2 iv, L9) -------------------------------------------------------------


class RequestLog:
    """Every upload attempt, one JSON line each, in `uploads.jsonl` and, prefixed `cosmiq.uploads `,
    in `log.txt` (fd 2): the kind, step, request, method, object id, cycle, attempt, status or
    error, cause and times. Never a URL, a token or a header."""

    def __init__(self, path: Path, *, mirror: int | None = 2) -> None:
        self._fd: int | None = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        self._mirror = mirror
        self._lock = threading.Lock()

    def record(self, fields: dict[str, Any]) -> None:
        line = json.dumps({"t": round(time.time(), 6), **fields}, separators=(",", ":"))
        data = (line + "\n").encode("ascii")
        with self._lock:
            for fd, prefix in ((self._fd, b""), (self._mirror, b"cosmiq.uploads ")):
                if fd is not None:
                    with contextlib.suppress(OSError):
                        os.write(fd, prefix + data)

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None


# --- objects at the site: create, PUT, commit (R3.4, P12, P13, section 4's M7) -------------


@dataclass(frozen=True)
class Outcome:
    """How an object's upload ended: "committed", "stopped" (before its create succeeded, or
    abandoned), "gone" (410: the run is dead), "failed" (with `code`), or "again" (a cycle
    that must start over, with `code`)."""

    state: str
    code: str | None = None


def _why(answer: _http.Attempt) -> str:
    if answer.status == 0:
        return f"no answer ({answer.failure})"
    return f"HTTP {answer.status}" + (f" {answer.code}" if answer.code else "")


class _Sender:
    """One object's upload, as the site's protocol has it: create (retried until it succeeds,
    not counted as a cycle when it fails), PUT (once per cycle; a single-use URL is never
    reused), commit. An unknown PUT outcome commits first. At most `MAX_CYCLES` cycles."""

    def __init__(
        self,
        client: _http.Client,
        runtime_id: str,
        requests: RequestLog,
        rng: random.Random,
        *,
        stop: Callable[[], bool],
        pause: Callable[[float], bool],
        limit: Callable[[], float],
        hold: Callable[[int | None], None] = lambda step: None,
    ) -> None:
        self._client = client
        self._base = f"/v1/runtimes/{runtime_id}/objects"
        self._requests = requests
        self._random = rng
        self._stop = stop
        self._pause = pause
        self._limit = limit
        self._hold = hold

    def send(
        self,
        kind: str,
        step: int | None,
        source: Path | bytes,
        sha256: str,
        nbytes: int,
        count: int,
        created: Callable[[], bool] = lambda: True,
    ) -> Outcome:
        fields: dict[str, Any] = {"kind": kind}
        if step is not None:  # a log object has none (L5)
            fields["step"] = step
        fields.update({"sha256": sha256, "bytes": nbytes, "unverified_bypass_count": count})
        body = json.dumps(fields, separators=(",", ":"))
        cycle, cause = 0, "first"
        while True:
            answer = self._create(kind, step, body, cause, cycle + 1)
            if isinstance(answer, Outcome):
                return answer
            cycle += 1
            if not created():
                return Outcome("stopped")
            object_id = str(answer["object_id"])
            if answer.get("state") == "committed":
                return Outcome("committed")
            url = answer.get("url")
            stored = False
            if isinstance(url, str) and url:
                put = self._put(kind, step, object_id, cycle, url, source, sha256, nbytes)
                if put == "unsent":
                    return Outcome("failed", "CHECKPOINT_SHA256")
                if put == "refused":
                    if cycle >= MAX_CYCLES:
                        return Outcome("failed", "UPLOAD_REFUSED")
                    cause = "new cycle: storage refused the PUT"
                    continue
                stored = put == "stored"
            self._hold(step)
            done = self._commit(kind, step, object_id, cycle, stored)
            if done.state != "again":
                return done
            if cycle >= MAX_CYCLES:
                return Outcome("failed", done.code)
            cause = f"new cycle: {done.code}"

    def _log(self, kind: str, step: int | None, request: str, method: str, **more: Any) -> None:
        self._requests.record(
            {"kind": kind, "step": step, "request": request, "method": method, **more}
        )

    def _attempted(
        self,
        kind: str,
        step: int | None,
        request: str,
        object_id: str | None,
        cycle: int,
        attempt: int,
        cause: str,
        answer: _http.Attempt,
        began: float,
    ) -> None:
        self._log(
            kind,
            step,
            request,
            "POST",
            object_id=object_id,
            cycle=cycle,
            attempt=attempt,
            status=answer.status,
            error=answer.failure if answer.status == 0 else answer.code,
            cause=cause,
            seconds=round(time.monotonic() - began, 6),
        )

    def _delay(self, answer: _http.Attempt, attempt: int) -> float:
        if answer.status == 429:
            return min(answer.retry_after or SPACING, RETRY_AFTER_MAX)
        return _backoff(attempt, self._random)

    def _create(
        self, kind: str, step: int | None, body: str, cause: str, cycle: int
    ) -> dict[str, Any] | Outcome:
        key = _http.idempotency_key()  # one per cycle: a cycle's create gets a fresh URL
        attempt = 0
        while True:
            if self._stop():
                return Outcome("stopped")
            attempt += 1
            began = time.monotonic()
            answer = self._client.once(
                "POST", self._base, body=body, idempotency=key, timeout=self._timeout()
            )
            self._attempted(kind, step, "create", None, cycle, attempt, cause, answer, began)
            found = answer.data.get("object_id")
            if answer.ok and isinstance(found, str) and _http.UUID.fullmatch(found):
                return answer.data
            if answer.status == 410:
                return Outcome("gone")
            if answer.ok or answer.status == 0 or answer.status in RETRIED:
                why = "an answer without an object id" if answer.ok else _why(answer)
                cause = f"retry: {why}"
            else:
                return Outcome("failed", answer.code or f"HTTP_{answer.status}")
            if not self._pause(self._delay(answer, attempt)):
                return Outcome("stopped")

    def _timeout(self, cap: float = _http.TIMEOUT) -> float:
        return max(0.1, min(cap, self._limit()))

    def _put(
        self,
        kind: str,
        step: int | None,
        object_id: str,
        cycle: int,
        url: str,
        source: Path | bytes,
        sha256: str,
        nbytes: int,
    ) -> str:
        """One PUT: "stored", "unknown" (no answer, a 5xx, or the path exists: commit first),
        "refused" (a storage 4xx), or "unsent" (the bytes weren't the ones named)."""
        began = time.monotonic()
        try:
            limit = self._timeout(_http.SIGNED_TIMEOUT)  # in all, too: a budgeted call (nM1)
            done = _http.put_signed(url, source, sha256, nbytes, timeout=limit, total=limit)
        except RemoteError:
            done = _http.Transfer(400, b"", "bad_url")
        self._log(
            kind,
            step,
            "put",
            "PUT",
            object_id=object_id,
            cycle=cycle,
            attempt=1,
            status=done.status,
            error=done.failure,
            cause="first" if cycle == 1 else "new cycle",
            seconds=round(time.monotonic() - began, 6),
        )
        if not done.sent:
            return "unsent"
        if done.ok:
            return "stored"
        if done.status == 0 or done.status >= 500 or done.exists:
            return "unknown"
        return "refused"

    def _commit(
        self, kind: str, step: int | None, object_id: str, cycle: int, stored: bool
    ) -> Outcome:
        path = f"{self._base}/{object_id}/commit"
        cause = "after the PUT" if stored else "the PUT's outcome is unknown: commit first"
        attempt = not_uploaded = 0
        while True:
            if self._stop():
                return Outcome("stopped")
            attempt += 1
            began = time.monotonic()
            answer = self._client.once("POST", path, body="{}", timeout=self._timeout())
            self._attempted(kind, step, "commit", object_id, cycle, attempt, cause, answer, began)
            if answer.ok:
                return Outcome("committed")
            if answer.status == 410:
                return Outcome("gone")
            if answer.status == 409 and answer.code in ("NOT_UPLOADED", "SIZE_MISMATCH"):
                not_uploaded += 1
                again = answer.code == "SIZE_MISMATCH" or not stored
                if again or not_uploaded >= NOT_UPLOADED_TRIES:
                    return Outcome("again", answer.code)
            elif answer.status != 0 and answer.status not in RETRIED:
                return Outcome("failed", answer.code or f"HTTP_{answer.status}")
            cause = f"retry: {_why(answer)}"
            if not self._pause(self._delay(answer, attempt)):
                return Outcome("stopped")


# --- the uploader (7a R2.4, implemented for the site: Part A R3.4) --------------------------

_held_at: list[int | None] = [None]
_released = threading.Event()


def hold_commit_at(step: int | None) -> None:
    """Test hook (Part A R6, E1c (ii)): the uploader stops between step `step`'s PUT and its
    commit, until the process dies (or `release_hold()`, in tests). None: no hold."""
    _held_at[0] = step
    _released.clear()


def release_hold() -> None:
    _held_at[0] = None
    _released.set()


def _hold(step: int | None) -> None:
    if step is not None and _held_at[0] == step:
        _released.wait()


@dataclass
class _Item:
    step: int
    path: Path
    sha256: str
    nbytes: int
    newer: int | None = None
    """The step of the newer save that replaced it before its create succeeded."""


def _bypasses_of(data: bytes) -> int:
    """The bypass count a checkpoint's header records (the site labels it from this)."""
    (length,) = struct.unpack_from("<Q", data, 12)
    count: object = json.loads(data[20 : 20 + length])["unverified_bypass_count"]
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("not a count")
    return count


class RemoteUploader:
    """Commits each saved checkpoint at the site, on its own thread (`cosmiq-uploader`): exactly
    create, PUT and commit per checkpoint when all goes well (plus retries, each logged with its
    cause). A newer save replaces one still waiting for its create (`upload_skipped`), so an
    outage leaves at most two files waiting. After the site's commit it writes the local marker,
    keeps the latest 3, and emits `checkpoint_committed`; "committed" means committed at the
    site. A 410 stops it for good: the run is dead."""

    def __init__(
        self,
        client: _http.Client,
        runtime_id: str,
        directory: Path,
        events: Events,
        requests: RequestLog,
        *,
        rng: random.Random | None = None,
    ) -> None:
        self._directory = directory
        self._events = events
        self._cond = threading.Condition()
        self._done = _store.markers(directory)
        self._waiting: _Item | None = None
        self._current: _Item | None = None
        self._created = False
        self._skipped: list[_Item] = []
        self._closing = False
        self._abandoned = False
        self.gone = False
        self._sender = _Sender(
            client,
            runtime_id,
            requests,
            rng or random.Random(),  # noqa: S311 (backoff jitter, not a secret)
            stop=self._stopping,
            pause=self._pause,
            limit=lambda: math.inf,
            hold=_hold,
        )
        self._thread = threading.Thread(target=self._run, name="cosmiq-uploader", daemon=True)
        self._thread.start()

    def submit(self, step: int, path: Path, sha256: str, nbytes: int) -> None:
        """Enqueue only (the training thread, under the events' lock): it never emits."""
        with self._cond:
            if self._waiting is not None:
                self._waiting.newer = step
                self._skipped.append(self._waiting)
            current = self._current
            if current is not None and not self._created and current.newer is None:
                current.newer = step
            self._waiting = _Item(step, path, sha256, nbytes)
            self._cond.notify_all()

    def wait_committed(self, step: int, timeout: float) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self._has(step), timeout)

    def committed(self) -> list[CommitRecord]:
        with self._cond:
            return list(self._done)

    def close(self, timeout: float) -> None:
        """Commit what's waiting, for up to `timeout` seconds; then stop making requests."""
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        self._thread.join(timeout)
        with self._cond:
            self._abandoned = True
            self._cond.notify_all()

    def _has(self, step: int) -> bool:
        return any(record.step == step for record in self._done)

    def _stopping(self) -> bool:
        current = self._current
        replaced = current is not None and current.newer is not None and not self._created
        return self._abandoned or replaced

    def _pause(self, seconds: float) -> bool:
        with self._cond:
            return not self._cond.wait_for(self._stopping, seconds)

    def _mark_created(self) -> bool:
        with self._cond:
            current = self._current
            self._created = current is not None and current.newer is None
            return self._created

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(
                    lambda: (
                        self._waiting is not None
                        or bool(self._skipped)
                        or self._closing
                        or self._abandoned
                    )
                )
                skipped, self._skipped = self._skipped, []
                item, self._waiting = self._waiting, None
                if self._abandoned:
                    item = None
                self._current, self._created = item, False
            for old in skipped:
                self._skip(old)
            if item is None:
                if skipped:
                    continue
                return
            try:
                self._upload(item)
            except Exception as error:  # a last resort (cm1): the thread goes on with the next save
                _last_resort(f"the uploader, at step {item.step}", error)
                with contextlib.suppress(Exception):  # said as for any save not committed (nm1)
                    self._failed(item, "INTERNAL")
            with self._cond:
                self._current = None
                self._cond.notify_all()
            if self.gone:  # a 410: the run is dead, and nothing more is sent
                return

    def _skip(self, item: _Item) -> None:
        with contextlib.suppress(OSError):
            item.path.unlink()
        self._events.emit("upload_skipped", {"step": item.step, "newer": item.newer})

    def _failed(self, item: _Item, code: str | None) -> None:
        fields = {"kind": "checkpoint", "step": item.step, "code": code}
        self._events.emit("upload_failed", fields)

    def _upload(self, item: _Item) -> None:
        try:
            data = item.path.read_bytes()
            ok = len(data) == item.nbytes and hashlib.sha256(data).hexdigest() == item.sha256
            count = _bypasses_of(data) if ok else 0
        except (OSError, ValueError, KeyError, TypeError, struct.error):
            ok = False
        if not ok:  # never uploaded: not the bytes saved
            self._failed(item, "CHECKPOINT_SHA256")
            return
        outcome = self._sender.send(
            "checkpoint", item.step, data, item.sha256, item.nbytes, count, self._mark_created
        )
        if outcome.state == "committed":
            self._committed(item)
        elif outcome.state == "gone":
            self.gone = True
        elif outcome.state == "failed":
            self._failed(item, outcome.code)
        elif item.newer is not None:  # stopped: replaced by a newer save
            self._skip(item)

    def _committed(self, item: _Item) -> None:
        marker = {"step": item.step, "sha256": item.sha256, "bytes": item.nbytes}
        with contextlib.suppress(OSError):  # the site holds it: the marker is local bookkeeping
            _checkpoint.write_bytes(
                self._directory / _store.marker_name(item.step), json.dumps(marker).encode("ascii")
            )
        record = CommitRecord(item.step, item.sha256, item.nbytes)
        with self._cond:
            done = sorted({*self._done, record})
            old, self._done = done[: -_store.KEEP], done[-_store.KEEP :]
        for gone in old:  # the marker first: a file without one is cleaned up at the next start
            (self._directory / _store.marker_name(gone.step)).unlink(missing_ok=True)
            (self._directory / _store.checkpoint_name(gone.step)).unlink(missing_ok=True)
        fields = {"step": item.step, "sha256": item.sha256, "bytes": item.nbytes}
        self._events.emit("checkpoint_committed", fields)
        with self._cond:
            self._cond.notify_all()


# --- events: the spool and the poster (Part A R3.5, P10, P11, L4) ---------------------------


def _last_resort(where: str, error: Exception) -> None:
    """An error a box thread didn't expect: said in `log.txt` (fd 2), and the thread goes on."""
    note = f"cosmiq.runtime: {where} failed: {type(error).__name__}: {error}"[:2000]
    with contextlib.suppress(OSError):
        os.write(2, (note + "\n").encode("ascii", "replace"))


class Spool:
    """`events.jsonl`: each event line appended whole (one `os.write`, under the events' lock),
    and the poster told. It's the poster's buffer: an outage of any length loses nothing."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        self.size = 0
        """Bytes written: always at a line's end."""
        self.wake: Callable[[], None] = lambda: None

    def append(self, data: bytes) -> None:
        if self._fd is None:
            return
        try:
            written = os.write(self._fd, data)
            while written < len(data):
                written += os.write(self._fd, data[written:])
        except OSError:  # a full disk: the events still reach stdout, not the site
            os.close(self._fd)
            self._fd = None
            return
        self.size += len(data)
        self.wake()

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


def _wire(raw: bytes) -> tuple[int, str] | None:
    """A spool line as the site takes it (P10): `{seq, t, type, body}`, compact JSON."""
    try:
        event = json.loads(raw)
        seq, t, kind = event.pop("seq"), event.pop("t"), event.pop("type")
    except (ValueError, AttributeError, KeyError, TypeError):
        return None
    if type(seq) is not int:
        return None
    wire = {"seq": seq, "t": t, "type": kind, "body": event}
    return seq, json.dumps(wire, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


class EventPoster:
    """Sends the spool to `POST /v1/runtimes/{id}/events` on its own thread (`cosmiq-events`):
    batches of contiguous `seq`, at most 1,000 events and 256 KiB, starting at least 1 s apart.
    A 200 means the whole batch is stored (P11). Retries as the uploader's; a 410 stops it. A
    batch the site refuses otherwise (a 413, say) is dropped, not retried: its count and seq
    range go to `log.txt`, and `refused` counts them for the `status` event (L4)."""

    def __init__(
        self,
        client: _http.Client,
        runtime_id: str,
        spool: Spool,
        *,
        rng: random.Random | None = None,
        log_fd: int | None = 2,
    ) -> None:
        self._client = client
        self._route = f"/v1/runtimes/{runtime_id}/events"
        self._spool = spool
        self._reader = spool.path.open("rb")
        self._random = rng or random.Random()  # noqa: S311 (backoff jitter)
        self._log_fd = log_fd
        self._cond = threading.Condition()
        self._offset = 0
        self.through = 0
        """The last seq the site stored or refused."""
        self.refused = 0
        self.gone = False
        self._closed = False
        self._not_before = 0.0
        self._failures = 0
        self._drained = False
        spool.wake = self.kick
        self._thread = threading.Thread(target=self._run, name="cosmiq-events", daemon=True)
        self._thread.start()

    def kick(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def drain(self, seq: int, timeout: float) -> bool:
        """Send now (once, even inside the 1 s spacing), and wait up to `timeout` seconds until
        `seq` is stored; True when it is."""
        end = time.monotonic() + timeout
        with self._cond:
            if not self._drained:
                self._drained = True
                self._not_before = min(self._not_before, time.monotonic())
                self._cond.notify_all()
            while self.through < seq and not self.gone:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cond.wait(left)
            return self.through >= seq

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join(1.0)
        self._reader.close()

    def _ready(self) -> bool:
        return (
            self._closed
            or self.gone
            or (self._spool.size > self._offset and time.monotonic() >= self._not_before)
        )

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._ready():
                    unread = self._spool.size > self._offset
                    wait = self._not_before - time.monotonic() if unread else None
                    self._cond.wait(wait)
                if self._closed or self.gone:
                    return
            try:
                self._send()
            except Exception as error:  # a last resort (cm1): back off, then go on
                _last_resort("the event poster", error)
                with self._cond:
                    self._failures += 1
                    self._not_before = time.monotonic() + _backoff(self._failures, self._random)

    def _batch(self) -> tuple[list[str], int, int, int]:
        """The next batch from the spool: its events, its end offset, its first and last seq."""
        self._reader.seek(self._offset)
        chunk = self._reader.read(min(self._spool.size - self._offset, 2 * MAX_BATCH_BYTES))
        events: list[str] = []
        size, used, first, last = len('{"events":[]}'), 0, 0, 0
        for raw in chunk.splitlines(keepends=True):
            if not raw.endswith(b"\n"):
                break
            found = _wire(raw)
            if found is not None:
                more = len(found[1]) + (1 if events else 0)
                if events and (len(events) >= MAX_BATCH_EVENTS or size + more > MAX_BATCH_BYTES):
                    break
                events.append(found[1])
                size += more
                first, last = first or found[0], found[0]
            used += len(raw)
        return events, self._offset + used, first, last

    def _send(self) -> None:
        events, end, first, last = self._batch()
        began = time.monotonic()
        answer = None
        if events:
            body = '{"events":[' + ",".join(events) + "]}"
            answer = self._client.once("POST", self._route, body=body)
        with self._cond:
            if answer is None or answer.ok:
                self._offset, self.through, self._failures = end, max(self.through, last), 0
                self._not_before = began + SPACING
            elif answer.status == 410:
                self.gone = True
            elif answer.status == 429:
                self._not_before = time.monotonic() + min(
                    answer.retry_after or SPACING, RETRY_AFTER_MAX
                )
            elif answer.status == 0 or answer.status in RETRIED:
                self._failures += 1
                self._not_before = time.monotonic() + _backoff(self._failures, self._random)
            else:  # refused (L4): dropped, never looped on, never silently
                self._offset, self.through = end, max(self.through, last)
                self.refused += len(events)
                self._not_before = began + SPACING
                note = (
                    f"cosmiq.runtime: {len(events)} events not delivered (seq {first}-{last}): "
                    f"the site answered {_why(answer)}\n"
                )
                if self._log_fd is not None:
                    with contextlib.suppress(OSError):
                        os.write(self._log_fd, note.encode("ascii", "replace"))
            self._cond.notify_all()


# --- before the function: the package and the resume (R0, R4, L8) --------------------------


def _digest(path: Path) -> tuple[int, str]:
    found = hashlib.sha256()
    size = 0
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            found.update(block)
            size += len(block)
    return size, found.hexdigest()


def _raise(error: OSError) -> None:
    raise error


def check_package(code: Path, entry: str) -> None:
    """CODE_MISMATCH unless the unpacked files are exactly `code/.cosmiq/package.json`'s, byte for
    byte (its sha256 and size each), for `entry`: what the box's write did to the bytes shows
    here, before anything of the package is imported."""

    def mismatch(why: str) -> RefusedError:
        return RefusedError("CODE_MISMATCH", f"the unpacked package {why}")

    try:
        with (code / MANIFEST).open("rb") as file:
            doc = json.loads(file.read(MAX_PACKAGE_JSON + 1))
        listed = {f["path"]: (f["bytes"], f["sha256"]) for f in doc["files"]}
        named = doc["entry"]
    except (OSError, ValueError, KeyError, TypeError):
        raise mismatch(f"has no readable {MANIFEST}") from None
    if named != entry:
        raise mismatch(f"is for {named!r}, not {entry!r}")
    found: set[str] = set()
    try:
        for here, dirs, names in os.walk(code, followlinks=False, onerror=_raise):
            for name in [*dirs, *names]:
                path = Path(here) / name
                relative = path.relative_to(code).as_posix()
                mode = os.lstat(path).st_mode
                if stat.S_ISDIR(mode):
                    continue
                if not stat.S_ISREG(mode):
                    raise mismatch(f"holds {relative}, which isn't a regular file")
                if relative != MANIFEST:
                    found.add(relative)
        extra, missing = sorted(found - set(listed)), sorted(set(listed) - found)
        if extra:
            raise mismatch(f"holds {extra[0]}, which {MANIFEST} doesn't list")
        if missing:
            raise mismatch(f"lacks {missing[0]}, which {MANIFEST} lists")
        for relative in sorted(listed):
            if _digest(code / relative) != listed[relative]:
                raise mismatch(f"has a {relative} that isn't the file packed (size or sha256)")
    except OSError as error:
        raise mismatch(f"can't be read ({error.strerror})") from None


def _fetch(candidate: _http.Candidate, end: float, rng: random.Random) -> bytes | None:
    """A candidate's bytes, retrying transport failures (no answer, 429, 5xx) until `end`;
    None for a definitive refusal (a 4xx, a URL that isn't one). CHECKPOINT_UNREACHABLE when the
    budget runs out: never a silent fall back to an older checkpoint (m11)."""
    attempt = 0
    while True:
        left = end - time.monotonic()
        if left <= 0:
            raise RefusedError(
                "CHECKPOINT_UNREACHABLE",
                f"step {candidate.step}'s checkpoint couldn't be fetched within "
                f"{RESUME_BUDGET:.0f} s; resume again once the site's storage answers",
            )
        attempt += 1
        try:
            limit = min(_http.SIGNED_TIMEOUT, left)  # in all, too: the 120 s budget (nM1)
            done = _http.get_signed(candidate.url, _http.MAX_OBJECT, timeout=limit, total=limit)
        except RemoteError:
            return None
        if done.ok:
            return done.body
        if done.status != 0 and done.status not in RETRIED:
            return None
        _sleep(min(_backoff(attempt, rng), max(0.0, end - time.monotonic())))


def _problem(candidate: _http.Candidate, data: bytes) -> str | None:
    """Why fetched bytes aren't the candidate's checkpoint (a code), or None when they are."""
    if len(data) < candidate.nbytes:
        return "CHECKPOINT_TRUNCATED"
    if len(data) != candidate.nbytes or hashlib.sha256(data).hexdigest() != candidate.sha256:
        return "CHECKPOINT_SHA256"
    try:
        checkpoint = _checkpoint.decode(data)
    except RefusedError as error:
        return error.code
    except Exception:  # anything else a malformed file raises: not a checkpoint to resume from
        return "CHECKPOINT_HEADER"
    return None if checkpoint.header["step"] == candidate.step else "CHECKPOINT_HEADER"


def prepare_resume(
    access: _http.RuntimeAccess, run_dir: Path, *, rng: random.Random | None = None
) -> dict[str, Any]:
    """R4: the checkpoint this run resumes from, fetched and verified newest first, before the
    function's import (outside the steps window): written to `resume.ckpt`, recorded in
    `resume.json` (`from`, `object_id`, `step`, `sha256`, `fallbacks`), and handed to `steps()`
    by `COSMIQ_RESUME`. {} for a fresh run. An integrity failure falls back to the next
    candidate, with its code; CHECKPOINT_UNREACHABLE when none can be fetched (or the site
    listed none: L8), CHECKPOINT_NONE when none fetched verifies."""
    if access.resume_from is None:
        return {}
    if not access.resume:
        raise RefusedError(
            "CHECKPOINT_UNREACHABLE",
            f"this run resumes {access.resume_from}, but the site listed no committed checkpoint "
            "to start from",
        )
    end = time.monotonic() + RESUME_BUDGET
    jitter = rng or random.Random()  # noqa: S311 (backoff jitter)
    fallbacks: list[dict[str, Any]] = []
    fetched = False
    for candidate in access.resume:
        data = _fetch(candidate, end, jitter)
        code = "CHECKPOINT_UNREACHABLE" if data is None else _problem(candidate, data)
        fetched = fetched or data is not None
        if data is not None and code is None:
            _checkpoint.write_bytes(run_dir / "resume.ckpt", data)
            record = {
                "from": access.resume_from,
                "object_id": candidate.object_id,
                "step": candidate.step,
                "sha256": candidate.sha256,
                "fallbacks": fallbacks,
            }
            _checkpoint.write_bytes(run_dir / "resume.json", json.dumps(record).encode("utf-8"))
            os.environ[_env.RESUME] = str(run_dir / "resume.ckpt")
            return record
        fallbacks.append({"object_id": candidate.object_id, "step": candidate.step, "code": code})
    tried = "; ".join(f"step {f['step']}: {f['code']}" for f in fallbacks)
    raise RefusedError(
        "CHECKPOINT_NONE" if fetched else "CHECKPOINT_UNREACHABLE",
        f"no checkpoint the site listed for {access.resume_from} verifies ({tried})",
    )


# --- the run and its end (R7, L2, L4, L5) ---------------------------------------------------


def _status_fields(
    status: str, exit_code: int, code: str | None, message: str | None
) -> dict[str, Any]:
    """A `status` event's fields for a run that never started its function (7a's fields)."""
    count = _env.bypass_count()
    return {
        "status": status,
        "exit_code": exit_code,
        "code": code,
        "message": message,
        "last_save": None,
        "final_commit": False,
        "committed": [],
        "unverified": count > 0,
        "unverified_bypass_count": count,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "events_dropped": 0,
    }


def _refused_early(events_fd: int | None, error: RefusedError) -> int:
    """A refusal before the run could reach the site (RUNTIME_ACCESS): its `status` event on
    stdout only, which the worker reads; exit 2."""
    fields = _status_fields("failed", 2, error.code, _entry._short(str(error)))
    Events(events_fd).emit("status", fields)
    return 2


def post_result(
    client: _http.Client, runtime_id: str, run_dir: Path, seconds: float, rng: random.Random
) -> bool:
    """POST the result (L10: result.json's text as is, the returned value's compact JSON),
    retried within `seconds`; True once the site stored it (any 200, L11)."""
    try:
        text = (run_dir / "result.json").read_text(encoding="ascii")
    except OSError:
        return False
    end = time.monotonic() + seconds
    route = f"/v1/runtimes/{runtime_id}/result"
    attempt = 0
    while (left := end - time.monotonic()) > 0:
        attempt += 1
        answer = client.once("POST", route, body=text, timeout=max(0.1, min(_http.TIMEOUT, left)))
        if answer.ok:
            return True
        if answer.status != 0 and answer.status not in RETRIED:
            print(f"cosmiq.runtime: the result wasn't stored: {_why(answer)}", file=sys.stderr)
            return False
        wait = min(answer.retry_after or SPACING, RETRY_AFTER_MAX)
        wait = wait if answer.status == 429 else _backoff(attempt, rng)
        _sleep(min(wait, max(0.0, end - time.monotonic())))
    print("cosmiq.runtime: the result wasn't stored: no answer in time", file=sys.stderr)
    return False


def _log_bytes(path: Path) -> bytes:
    """`log.txt` as it is now; past 32 MiB, its last part after a line saying how much isn't."""
    with path.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        if size <= LOG_MAX:
            return file.read(LOG_MAX)
        keep = LOG_MAX - 256
        file.seek(size - keep)
        tail = file.read(keep)
    return f"[cosmiq: {size - len(tail)} earlier bytes not uploaded]\n".encode("ascii") + tail


def upload_log(
    client: _http.Client,
    runtime_id: str,
    run_dir: Path,
    count: int,
    seconds: float,
    requests: RequestLog,
    rng: random.Random,
) -> Outcome:
    """`log.txt` as a `log` object (no step, L5): fds 1 and 2 flushed first; create, PUT and
    commit within `seconds`."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    for fd in (1, 2):
        with contextlib.suppress(OSError):
            os.fsync(fd)
    try:
        data = _log_bytes(run_dir / "log.txt")
    except OSError:
        return Outcome("failed", "NO_LOG")
    if not data:
        return Outcome("failed", "EMPTY_LOG")
    end = time.monotonic() + seconds

    def pause(wait: float) -> bool:
        _sleep(min(wait, max(0.0, end - time.monotonic())))
        return time.monotonic() < end

    sender = _Sender(
        client,
        runtime_id,
        requests,
        rng,
        stop=lambda: time.monotonic() >= end,
        pause=pause,
        limit=lambda: end - time.monotonic(),
    )
    return sender.send("log", None, data, hashlib.sha256(data).hexdigest(), len(data), count)


class _End:
    """A remote run's end (Part A R3.6, R7): within the budget, the uploader's last commits, the
    result (only for `completed`, L2), the `status` event and its drain, then `log.txt`."""

    def __init__(
        self,
        client: _http.Client,
        access: _http.RuntimeAccess,
        run_dir: Path,
        process: _context.Process,
        uploader: RemoteUploader,
        poster: EventPoster,
        requests: RequestLog,
        budget: EndBudget,
    ) -> None:
        self.client = client
        self.access = access
        self.run_dir = run_dir
        self.process = process
        self.uploader = uploader
        self.poster = poster
        self.requests = requests
        self.budget = budget
        self.rng = random.Random()  # noqa: S311 (backoff jitter)

    def finish(self, status: str, exit_code: int, code: str | None, message: str | None) -> None:
        process, runtime_id = self.process, self.access.runtime_id
        process.events.stop_flusher()
        self.uploader.close(self.budget.before_reserve())
        if status == "completed":
            post_result(self.client, runtime_id, self.run_dir, self.budget.phase(), self.rng)
        count = _env.bypass_count()
        process.note_unverified(count)
        committed = [record.step for record in self.uploader.committed()]
        if status == "stopped" and code is None and self.budget.deadline_stop():
            code = "DEADLINE"  # L21: the site maps a stop for the deadline to stopped / DEADLINE
        fields = {
            "status": status,
            "exit_code": exit_code,
            "code": code,
            "message": message,
            "last_save": process.last_save,
            "final_commit": process.last_save is not None and process.last_save in committed,
            "committed": committed,
            "unverified": count > 0,
            "unverified_bypass_count": count,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "events_dropped": process.events.dropped,
            "image_id": self.access.image_id,
            "events_refused": self.poster.refused,
        }
        seq = process.events.emit("status", fields)
        self.poster.drain(seq or 0, self.budget.phase())
        seconds = self.budget.phase()
        upload_log(self.client, runtime_id, self.run_dir, count, seconds, self.requests, self.rng)
        self.poster.close()
        self.requests.close()


def run(entry: str, cfg: Path, run_dir: Path, events_fd: int | None) -> int:
    """7a's `_entry.run`, as a remote run on its box; the exit code."""
    try:
        access = _http.runtime_access()
        if access is None:
            why = "this process isn't a remote run's (COSMIQ_RUNTIME)"
            raise RefusedError("RUNTIME_ACCESS", why)
    except RefusedError as error:
        return _refused_early(events_fd, error)
    client = _http.Client(access.site_url, access.token)
    spool = Spool(run_dir / SPOOL)
    events = Events(events_fd, sink=spool.append)
    poster = EventPoster(client, access.runtime_id, spool)
    requests = RequestLog(run_dir / UPLOADS)
    store = run_dir / _context.CKPT_DIR
    store.mkdir(parents=True, exist_ok=True)
    _store.cleanup(store)
    uploader = RemoteUploader(client, access.runtime_id, store, events, requests)
    budget = EndBudget(access.deadline_monotonic)
    process = _context.Process(run_dir, events, uploader, budget)
    _context.install(process)
    if _early.held:  # a SIGINT before this entry took over: its budget counts from then
        process.request_stop(min(_early.held_at, default=None))
        _early.held.clear()
        _early.held_at.clear()
    DeadlineGuard(process, access.deadline_monotonic, run_dir)
    end = _End(client, access, run_dir, process, uploader, poster, requests, budget)
    code_dir = str(run_dir / CODE)
    sys.path.insert(0, code_dir)
    try:
        try:
            check_package(run_dir / CODE, entry)
            resume = prepare_resume(access, run_dir)
        except RefusedError as error:
            end.finish("failed", 2, error.code, _entry._short(str(error)))
            spool.close()
            return 2
        events.emit(
            "start",
            {
                "entry": entry,
                "pid": os.getpid(),
                "cosmiq": __version__,
                "torch": str(torch.__version__),
                "python": platform.python_version(),
                "threads": torch.get_num_threads(),
                "resume_step": resume.get("step"),
                "image_id": access.image_id,
                "device_count": torch.cuda.device_count(),
            },
        )
        for fallback in resume.get("fallbacks", []):
            fields = {key: fallback[key] for key in ("object_id", "step", "code")}
            events.emit("checkpoint_fallback", fields)
        events.start_flusher()
        status, exit_code, code, message = _entry._call(entry, cfg, run_dir, process)
        end.finish(status, exit_code, code, message)
        spool.close()
        return exit_code
    finally:
        with contextlib.suppress(ValueError):  # the function may have taken it off itself
            sys.path.remove(code_dir)
        _context.reset()


def boot(argv0: str | None = None) -> None:
    """The generated entry file's second line (R1): take the script's directory off `sys.path`
    (7a's `-P`), read R2's environment, and run 7a's entry with cwd `<workdir>/code`; it exits
    with the entry's code.

    Only the real main module's call boots. A child that multiprocessing's spawn or forkserver
    starts (`DataLoader(..., multiprocessing_context="spawn")`, `torch.multiprocessing.spawn`)
    runs the main script again as `__mp_main__`: there `boot()` does nothing, so the child never
    runs the run again (the code audit's M4)."""
    if sys._getframe(1).f_globals.get("__name__") != "__main__":
        return
    script = os.path.dirname(os.path.realpath(sys.argv[0] if argv0 is None else argv0))
    sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.curdir) != script]
    entry, workdir = os.environ.get(ENTRY, ""), os.environ.get(_env.RUNTIME_DIR, "")
    if not entry or not workdir or not _env.in_box():
        missing = f"{ENTRY}, {_env.RUNTIME_DIR} and {_env.RUNTIME}=box"
        error = RefusedError("RUNTIME_ACCESS", f"the box's environment lacks one of {missing}")
        sys.exit(_refused_early(1, error))
    try:
        os.chdir(Path(workdir) / CODE)
    except OSError as failure:
        why = RefusedError("CODE_MISMATCH", f"the package isn't unpacked ({failure.strerror})")
        sys.exit(_refused_early(1, why))
    sys.exit(_entry.main([entry, "--cfg", str(Path(workdir) / CFG), "--run-dir", workdir]))
