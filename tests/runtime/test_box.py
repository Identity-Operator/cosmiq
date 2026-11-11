"""A remote run's box side, in this process (7b contracts R1, R4, R7, R22, P10-P16, L2-L12; Part A
R3): the end budget and the deadline guard, the request log, the object protocol (create, PUT,
commit; commit first after an unknown PUT; at most 2 cycles), the uploader and its coalescing,
the spool and the poster, the package check, the resume fetch, the result and the log, and the
interface with the box's executor (the entry file's text, the environment)."""

import hashlib
import json
import os
import random
import signal
import struct
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch

import cosmiq._entry
from cosmiq.remote import RemoteError, _http
from cosmiq.runtime import (
    RefusedError,
    _box,
    _checkpoint,
    _context,
    _entry,
    _env,
    _pack,
    _remote,
    _steps,
    _store,
)
from cosmiq.runtime._events import MAX_EVENTS, Events
from cosmiq.runtime._uploader import CommitRecord

RID = str(uuid.UUID(int=11))


def jitter(seed: int | None = None) -> random.Random:
    """A backoff's jitter source (not a secret's)."""
    return random.Random(seed)  # noqa: S311


OID = str(uuid.UUID(int=12))
NONE = _http.Attempt(0, {}, None, None, "no answer")


def ok(**data: Any) -> _http.Attempt:
    return _http.Attempt(200, data, None, None, None)


def status(n: int, code: str | None = None, retry: float | None = None) -> _http.Attempt:
    return _http.Attempt(n, {}, code, retry, None)


CREATED = ok(object_id=OID, url="https://storage.example/put?token=grant")


class Script:
    """A `Client` stand-in: `once` answers from a list per route kind (the last repeats), or
    from a function of (kind, body)."""

    def __init__(
        self,
        answer: Callable[[str, str | None], _http.Attempt] | None = None,
        **answers: list[_http.Attempt],
    ) -> None:
        self.answer = answer
        self.answers = {kind: list(found) for kind, found in answers.items()}
        self.calls: list[tuple[str, str | None]] = []
        self.lock = threading.Lock()

    def once(
        self,
        method: str,
        path: str,
        *,
        body: str | None = None,
        idempotency: str | None = None,
        timeout: float = _http.TIMEOUT,
    ) -> _http.Attempt:
        last = path.rsplit("/", 1)[-1]
        kind = last if last in ("commit", "events", "result") else "create"
        with self.lock:
            self.calls.append((kind, body))
        if self.answer is not None:
            return self.answer(kind, body)
        found = self.answers[kind]
        return found.pop(0) if len(found) > 1 else found[0]

    def kinds(self) -> list[str]:
        with self.lock:
            return [kind for kind, _ in self.calls]

    @property
    def client(self) -> _http.Client:
        return cast(_http.Client, self)


class Puts:
    """`_http.put_signed`, scripted: each PUT's Transfer in turn (the last repeats)."""

    def __init__(self, *outcomes: _http.Transfer | Exception) -> None:
        self.outcomes = list(outcomes)
        self.sent: list[bytes] = []
        self.urls: list[str] = []
        self.gate: threading.Event | None = None

    def __call__(
        self,
        url: str,
        source: Path | bytes,
        sha256: str,
        nbytes: int,
        *,
        timeout: float = 0,
        total: float | None = None,
    ) -> _http.Transfer:
        if self.gate is not None:
            self.gate.wait()
        data = source.read_bytes() if isinstance(source, Path) else source
        self.sent.append(data)
        self.urls.append(url)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


STORED = _http.Transfer(200, b"{}")
UNKNOWN = _http.Transfer(0, b"", "no answer: timeout")


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Backoffs of 5 ms and recorded sleeps, so retries take no time."""
    slept: list[float] = []
    monkeypatch.setattr(_box, "_backoff", lambda attempt, rng: 0.005)
    monkeypatch.setattr(_box, "_sleep", slept.append)
    monkeypatch.setattr(_box, "SPACING", 0.02)
    return slept


@pytest.fixture
def puts(monkeypatch: pytest.MonkeyPatch) -> Iterator[Puts]:
    scripted = Puts(STORED)
    monkeypatch.setattr(_http, "put_signed", scripted)
    yield scripted
    if scripted.gate is not None:
        scripted.gate.set()


def requests_log(tmp_path: Path) -> _box.RequestLog:
    return _box.RequestLog(tmp_path / "uploads.jsonl", mirror=None)


def logged(tmp_path: Path) -> list[dict[str, Any]]:
    text = (tmp_path / "uploads.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def sender(
    tmp_path: Path,
    script: Script,
    *,
    stop: Callable[[], bool] = lambda: False,
    pause: Callable[[float], bool] = lambda seconds: True,
    hold: Callable[[int | None], None] = lambda step: None,
) -> _box._Sender:
    return _box._Sender(
        script.client,
        RID,
        requests_log(tmp_path),
        jitter(1),
        stop=stop,
        pause=pause,
        limit=lambda: 5.0,
        hold=hold,
    )


def send(tmp_path: Path, script: Script, **kwargs: Any) -> _box.Outcome:
    return sender(tmp_path, script, **kwargs).send("checkpoint", 3, b"abc", "ab" * 32, 3, 0)


# --- the interface with the box's executor (section 5) -----------------------------------------


def test_the_entry_files_text_and_the_environment_are_pinned() -> None:
    """R1 and R2, exactly: B's side pins the same text and names."""
    assert _box.ENTRY_FILE == "import cosmiq.runtime._box as _b\n_b.boot()\n"
    assert _box.environment("/w", "pkg.mod:train", "/run/cosmiq/r/runtime.json") == {
        "COSMIQ_RUNTIME_BOOT": "1",
        "COSMIQ_RUNTIME": "box",
        "COSMIQ_ON_BOX": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "COSMIQ_RUNTIME_DIR": "/w",
        "COSMIQ_RUNTIME_ENTRY": "pkg.mod:train",
        "COSMIQ_RUNTIME_ACCESS": "/run/cosmiq/r/runtime.json",
    }
    local = _box.environment("/w", "m:f", "/a", local_stack=True)
    assert local["COSMIQ_INSECURE_HTTP_FOR_TESTS"] == "1"
    assert len(local) == 8
    assert (_box.CODE, _box.CFG, _box.MANIFEST) == ("code", "cfg.json", ".cosmiq/package.json")
    assert (_box.DEADLINE_MARKER, _box.DEADLINE_EXIT) == (".deadline_exit", 124)
    assert _http.ACCESS_FORMAT == "cosmiq.runtime-access/1"
    assert _http.ACCESS_KEYS == (
        "format",
        "runtime_id",
        "site_url",
        "token",
        "image_id",
        "deadline_monotonic",
        "resume_from",
        "resume",
    )
    assert _http.CANDIDATE_KEYS == ("object_id", "step", "sha256", "bytes", "url")


def test_the_early_hold_keys_on_the_boot_name_and_deletes_it() -> None:
    before = signal.getsignal(signal.SIGINT)
    try:
        environ = {"COSMIQ_RUNTIME_BOOT": "1", "OTHER": "x"}
        assert cosmiq._entry.guard(["python", "-u", "__cosmiq_runtime__.py"], environ)
        assert environ == {"OTHER": "x"}  # the run's own children never hold
        assert signal.getsignal(signal.SIGINT) is cosmiq._entry._hold
        began = time.monotonic()
        cosmiq._entry._hold(signal.SIGINT, None)
        assert cosmiq._entry.held == [signal.SIGINT]
        assert cosmiq._entry.held_at[0] >= began
        signal.signal(signal.SIGINT, before)
        other = {"COSMIQ_RUNTIME_BOOT": "0"}
        assert not cosmiq._entry.guard(["python", "x.py"], other)
        assert other == {}
        assert signal.getsignal(signal.SIGINT) is before
    finally:
        signal.signal(signal.SIGINT, before)
        cosmiq._entry.held.clear()
        cosmiq._entry.held_at.clear()


def test_the_boot_hold_unblocks_sigint_only_once_it_is_in_place() -> None:
    """L23: the executor starts a remote run with SIGINT blocked, so a SIGINT sent while the
    interpreter starts stays pending. The guard installs the hold first and then unblocks it, so
    the pending SIGINT is held; in the other order it would meet CPython's own handler (as here)
    and raise KeyboardInterrupt. No other path touches the mask: 7a's local `-m` path, the job
    path and any other process keep SIGINT blocked."""
    before = signal.getsignal(signal.SIGINT)

    def blocked() -> bool:
        return signal.SIGINT in signal.pthread_sigmask(signal.SIG_BLOCK, set())

    others: list[tuple[list[str], dict[str, str]]] = [
        (["python", "-P", "-m", "cosmiq.runtime._entry", "m:f"], {}),
        (["python", "-m", "cosmiq.remote._worker"], {}),
        (["python", "x.py"], {"COSMIQ_RUNTIME_BOOT": "0"}),
    ]
    cosmiq._entry.held.clear()
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        for argv, environ in others:
            cosmiq._entry.guard(argv, environ)
            assert blocked(), argv
            signal.signal(signal.SIGINT, before)
        signal.signal(signal.SIGINT, signal.default_int_handler)  # as CPython starts a process
        signal.pthread_kill(threading.get_ident(), signal.SIGINT)
        assert signal.SIGINT in signal.sigpending()
        try:
            boot = {"COSMIQ_RUNTIME_BOOT": "1"}
            assert cosmiq._entry.guard(["python", "-u", "__cosmiq_runtime__.py"], boot)
        except KeyboardInterrupt:
            pytest.fail("the pending SIGINT arrived before the hold was in place")
        assert cosmiq._entry.held == [signal.SIGINT]  # delivered at the unblock, to the hold
        assert not blocked()
        assert signal.SIGINT not in signal.sigpending()
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # drops a SIGINT still pending, if any
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
        signal.signal(signal.SIGINT, before)
        cosmiq._entry.held.clear()
        cosmiq._entry.held_at.clear()


def test_where_a_process_stands(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (_env.RUNTIME, _env.ON_BOX):
        monkeypatch.delenv(name, raising=False)
    assert not _env.in_box()
    assert not _env.on_a_box()
    monkeypatch.setenv(_env.ON_BOX, "1")  # any run the box's executor started (L6)
    assert _env.on_a_box()
    assert not _env.in_box()
    monkeypatch.delenv(_env.ON_BOX)
    monkeypatch.setenv(_env.RUNTIME, "local")
    assert _env.on_a_box()
    assert not _env.in_box()
    monkeypatch.setenv(_env.RUNTIME, "box")
    assert _env.in_box()


# --- the budgets ---------------------------------------------------------------------------


def test_the_end_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    budget = _box.EndBudget(2000.0, clock=lambda: now[0])
    assert budget.end_by() == 1985.0  # D - 15 s
    assert budget.commit_wait() == 75.0
    assert budget.before_reserve() == 955.0
    assert budget.phase() == 10.0
    budget.note_stop(1500.0)
    budget.note_stop(1600.0)  # the first counts
    assert budget.stop_at == 1500.0
    assert budget.end_by() == 1605.0  # the first stop + 105 s
    now[0] = 1550.0
    assert budget.commit_wait() == 25.0  # until the 30 s reserve
    now[0] = 1600.0
    assert (budget.commit_wait(), budget.before_reserve(), budget.phase()) == (0.0, 0.0, 5.0)
    now[0] = 1700.0
    assert budget.phase() == 0.0
    budget.note_stop(1400.0)
    assert budget.stop_at == 1400.0


def test_a_stop_for_the_deadline_is_known_as_one() -> None:
    """L21: the first stop was the deadline guard's own, or a SIGINT at or after D - 120 s (the
    worker's for the deadline); any other first stop isn't."""
    early = _box.EndBudget(1000.0)
    assert not early.deadline_stop()  # no stop
    early.note_stop(500.0)  # a SIGINT long before D - 120 s: a stop, STOPPED
    early.note_stop(890.0, guard=True)  # the guard later: the first stop counts
    assert (early.stop_at, early.by_guard, early.deadline_stop()) == (500.0, False, False)
    guarded = _box.EndBudget(1000.0)
    guarded.note_stop(879.9, guard=True)  # the guard's own, even a hair early
    assert guarded.deadline_stop()
    late = _box.EndBudget(1000.0)
    late.note_stop(880.0)  # a SIGINT at D - 120 s
    assert late.deadline_stop()
    late.note_stop(700.0)  # an earlier one, noted late (a held SIGINT): no longer the deadline's
    assert not late.deadline_stop()


def test_the_deadline_guard_stops_then_exits(tmp_path: Path) -> None:
    left: list[int] = []
    gone = threading.Event()
    process = _context.Process(tmp_path, Events(None), _NoUpload([3]))
    process.last_save = 3

    def leave(code: int) -> None:
        left.append(code)
        gone.set()

    now = time.monotonic()
    guard = _box.DeadlineGuard(
        process, now + 0.4, tmp_path, leave=leave, stop_before=0.3, exit_before=0.1
    )
    assert gone.wait(5.0)
    assert process.stop_requested
    assert left == [124]
    marker = json.loads((tmp_path / ".deadline_exit").read_text(encoding="ascii"))
    assert marker == {"final_commit": True}
    guard.thread.join(5.0)
    process.last_save = 4  # not committed
    missing = tmp_path / "gone"
    again = _box.DeadlineGuard(
        process, time.monotonic(), missing, leave=leave, stop_before=0, exit_before=0
    )
    again.thread.join(5.0)
    assert left == [124, 124]  # the marker's write failed (no directory): it exits anyway
    early = _box.DeadlineGuard(
        process, time.monotonic() + 60, tmp_path, leave=leave, stop_before=0, exit_before=0
    )
    later = _box.DeadlineGuard(
        process, time.monotonic() + 60, tmp_path, leave=leave, stop_before=60, exit_before=0
    )
    time.sleep(0.05)
    _box.cancel_guards()
    early.thread.join(5.0)
    later.thread.join(5.0)
    assert not early.thread.is_alive()
    assert not later.thread.is_alive()
    assert left == [124, 124]
    assert _box._guards == []


class _NoUpload:
    def __init__(self, steps: list[int] | None = None) -> None:
        self.steps = steps or []

    def submit(self, step: int, path: Path, sha256: str, nbytes: int) -> None:
        pass

    def wait_committed(self, step: int, timeout: float) -> bool:
        return step in self.steps

    def committed(self) -> list[Any]:
        return [CommitRecord(s, "x", 1) for s in self.steps]

    def close(self, timeout: float) -> None:
        pass


def test_on_a_box_no_sigint_raises_and_a_stop_waits_within_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R22: whoever asked first (here a SIGINT, then the guard, then more SIGINTs), the
    boundary's save happens, and its commit wait is the budget's (R7)."""
    monkeypatch.setenv(_env.RUNTIME, "local")
    monkeypatch.setenv(_env.RUNTIME_DIR, str(tmp_path))
    monkeypatch.delenv(_env.RESUME, raising=False)
    monkeypatch.setattr(_env, "bypass_count", lambda: 0)
    (tmp_path / ".ckpt").mkdir()
    events = Events(None)
    committer = _store.LocalCommitter(tmp_path / ".ckpt", events)
    budget = _box.EndBudget(time.monotonic() + 1000)
    waits: list[float] = []
    real = committer.wait_committed

    def wait_committed(step: int, timeout: float) -> bool:
        waits.append(timeout)
        return real(step, timeout)

    monkeypatch.setattr(committer, "wait_committed", wait_committed)
    process = _context.Process(tmp_path, events, committer, budget)
    _context.install(process)
    state = {"t": torch.zeros(1)}

    def train() -> None:
        for step in _steps.steps(5, state=state, save_every=10):
            state["t"].add_(1)
            if step == 1:
                process.on_sigint(signal.SIGINT, None)
                process.request_stop(time.monotonic() + 5)
                process.on_sigint(signal.SIGINT, None)  # never raises on a box

    try:
        with pytest.raises(_steps.Stopped) as stopped:
            train()
    finally:
        process.close(10.0)
        _context.reset()
    assert (stopped.value.step, stopped.value.committed) == (1, True)
    assert budget.stop_at is not None
    assert len(waits) == 1
    assert 74.0 < waits[0] <= 75.0


def test_a_local_process_still_raises_on_a_second_sigint(tmp_path: Path) -> None:
    process = _context.Process(tmp_path, Events(None), _NoUpload())
    process.on_sigint(signal.SIGINT, None)
    with pytest.raises(KeyboardInterrupt):
        process.on_sigint(signal.SIGINT, None)
    process.request_stop(5.0)  # no budget: only the flag
    assert process.stop_requested


def test_the_events_sink_gets_every_line_and_emit_gives_the_seq() -> None:
    lines: list[bytes] = []
    events = Events(None, sink=lines.append)
    assert events.emit("start", {"a": 1}) == 1
    events.log({"x": 1})  # no fd: logs aren't queued
    events.flush_logs()
    assert len(lines) == 1
    assert json.loads(lines[0])["type"] == "start"
    events._seq = MAX_EVENTS
    assert events.emit("log", {}) is None  # dropped past the cap
    assert events.emit("status", {}) == MAX_EVENTS + 2


def test_the_backoff_and_the_sleep() -> None:
    rng = jitter(3)
    first = [_box._backoff(1, rng) for _ in range(50)]
    assert all(0.25 <= d <= 0.5 for d in first)
    assert all(0.25 <= _box._backoff(20, rng) <= 30.0 for _ in range(50))
    began = time.monotonic()
    _box._sleep(0.01)
    assert time.monotonic() - began >= 0.009


# --- the request log ---------------------------------------------------------------------------


def test_the_request_log_holds_no_url_token_or_header(tmp_path: Path) -> None:
    read, write = os.pipe()
    log = _box.RequestLog(tmp_path / "uploads.jsonl", mirror=write)
    log.record({"kind": "checkpoint", "step": 1, "request": "create", "status": 201})
    os.close(write)
    log.record({"kind": "log", "step": None, "request": "put", "status": 0})  # mirror gone
    log.close()
    log.close()
    log.record({"after": "close"})
    lines = logged(tmp_path)
    assert [line["request"] for line in lines] == ["create", "put"]
    assert all(isinstance(line["t"], float) for line in lines)
    mirrored = os.read(read, 4096)
    os.close(read)
    assert mirrored.startswith(b"cosmiq.uploads {")
    assert mirrored.count(b"\n") == 1


# --- the object protocol ---------------------------------------------------------------------


def test_one_object_takes_exactly_create_put_commit(tmp_path: Path, puts: Puts) -> None:
    script = Script(create=[CREATED], commit=[ok(state="committed")])
    assert send(tmp_path, script) == _box.Outcome("committed")
    assert script.kinds() == ["create", "commit"]
    assert puts.sent == [b"abc"]
    body = json.loads(str(script.calls[0][1]))
    assert body == {
        "kind": "checkpoint",
        "step": 3,
        "sha256": "ab" * 32,
        "bytes": 3,
        "unverified_bypass_count": 0,
    }
    lines = logged(tmp_path)
    assert [(line["request"], line["status"]) for line in lines] == [
        ("create", 200),
        ("put", 200),
        ("commit", 200),
    ]
    text = (tmp_path / "uploads.jsonl").read_text(encoding="utf-8")
    assert "grant" not in text
    assert "token" not in text
    assert "storage.example" not in text


def test_a_log_object_has_no_step(tmp_path: Path, puts: Puts) -> None:
    """L5."""
    script = Script(create=[CREATED], commit=[ok()])
    outcome = sender(tmp_path, script).send("log", None, b"log", "cd" * 32, 3, 2)
    assert outcome.state == "committed"
    body = json.loads(str(script.calls[0][1]))
    assert body == {"kind": "log", "sha256": "cd" * 32, "bytes": 3, "unverified_bypass_count": 2}


def test_a_create_is_retried_until_it_succeeds_and_isnt_a_cycle(tmp_path: Path, puts: Puts) -> None:
    pauses: list[float] = []

    def pause(seconds: float) -> bool:
        pauses.append(seconds)
        return True

    answers = [ok(), NONE, status(503), status(429, retry=2.0), status(429), CREATED]
    script = Script(create=answers, commit=[ok()])
    assert send(tmp_path, script, pause=pause).state == "committed"
    assert script.kinds() == ["create"] * 6 + ["commit"]
    assert pauses[3:] == [2.0, 1.0]  # Retry-After, else 1 s
    causes = [line["cause"] for line in logged(tmp_path) if line["request"] == "create"]
    assert causes[0] == "first"
    assert causes[1] == "retry: an answer without an object id"
    assert causes[2] == "retry: no answer (no answer)"
    assert {line["cycle"] for line in logged(tmp_path)} == {1}


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (status(410), _box.Outcome("gone")),
        (status(403, "QUOTA"), _box.Outcome("failed", "QUOTA")),
        (status(400), _box.Outcome("failed", "HTTP_400")),
    ],
)
def test_a_create_that_wont_succeed(
    tmp_path: Path, puts: Puts, answer: _http.Attempt, outcome: _box.Outcome
) -> None:
    assert send(tmp_path, Script(create=[answer])) == outcome
    assert puts.sent == []


def test_a_stop_ends_an_upload_before_its_create_succeeds(tmp_path: Path, puts: Puts) -> None:
    assert send(tmp_path, Script(create=[CREATED]), stop=lambda: True).state == "stopped"
    paused = send(tmp_path, Script(create=[NONE]), pause=lambda seconds: False)
    assert paused.state == "stopped"
    replaced = sender(tmp_path, Script(create=[CREATED]))
    outcome = replaced.send("checkpoint", 3, b"abc", "ab" * 32, 3, 0, lambda: False)
    assert outcome.state == "stopped"
    assert puts.sent == []


def test_an_object_already_committed_or_uploaded(tmp_path: Path, puts: Puts) -> None:
    script = Script(create=[ok(object_id=OID, state="committed")])
    assert send(tmp_path, script).state == "committed"
    assert puts.sent == []
    uploaded = Script(create=[ok(object_id=OID, state="uploaded")], commit=[ok()])
    assert send(tmp_path, uploaded).state == "committed"  # no URL: it commits first
    assert uploaded.kinds() == ["create", "commit"]
    assert puts.sent == []


def test_an_unknown_put_commits_first_then_cycles_once(tmp_path: Path, puts: Puts) -> None:
    """Section 4's M7: the PUT's answer was lost; the commit says NOT_UPLOADED, so a second
    cycle (the same object, a fresh URL) PUTs again. A single-use URL is never reused: each
    PUT goes to the URL of the create just before it (cm3)."""
    puts.outcomes = [UNKNOWN, STORED]
    issued: list[str] = []
    commits = [status(409, "NOT_UPLOADED"), ok()]

    def answer(kind: str, body: str | None) -> _http.Attempt:
        if kind == "create":
            issued.append(f"https://storage.example/put?token=grant-{len(issued)}")
            return ok(object_id=OID, url=issued[-1])
        return commits.pop(0)

    script = Script(answer)
    assert send(tmp_path, script).state == "committed"
    assert script.kinds() == ["create", "commit", "create", "commit"]
    assert len(puts.sent) == 2
    assert puts.urls == issued  # the first cycle's URL, then the second's: never one twice
    assert len(set(puts.urls)) == 2
    cycles = [(line["request"], line["cycle"]) for line in logged(tmp_path)]
    assert cycles == [
        ("create", 1),
        ("put", 1),
        ("commit", 1),
        ("create", 2),
        ("put", 2),
        ("commit", 2),
    ]
    first_commit = next(line for line in logged(tmp_path) if line["request"] == "commit")
    assert first_commit["cause"] == "the PUT's outcome is unknown: commit first"


@pytest.mark.parametrize(
    "put",
    [UNKNOWN, _http.Transfer(503, b""), _http.Transfer(400, b'{"statusCode": "409"}')],
    ids=["no answer", "a 5xx", "the path exists"],
)
def test_a_put_whose_bytes_may_be_stored_commits_first(
    tmp_path: Path, puts: Puts, put: _http.Transfer
) -> None:
    puts.outcomes = [put]
    script = Script(create=[CREATED], commit=[ok()])
    assert send(tmp_path, script).state == "committed"
    assert script.kinds() == ["create", "commit"]


def test_a_put_storage_refuses_starts_a_cycle_at_most_twice(tmp_path: Path, puts: Puts) -> None:
    puts.outcomes = [_http.Transfer(403, b"expired"), RemoteError("x", code="bad_url")]
    script = Script(create=[CREATED], commit=[ok()])
    assert send(tmp_path, script) == _box.Outcome("failed", "UPLOAD_REFUSED")
    assert script.kinds() == ["create", "create"]
    puts.outcomes = [_http.Transfer(0, b"", "changed", sent=False)]
    assert send(tmp_path, Script(create=[CREATED])) == _box.Outcome("failed", "CHECKPOINT_SHA256")


def test_a_commit_after_a_put_that_worked(tmp_path: Path, puts: Puts) -> None:
    """P13: NOT_UPLOADED is retried a few times with backoff; past that, a new cycle; then it
    gives up. SIZE_MISMATCH repeats the cycle once."""
    retried = Script(create=[CREATED], commit=[status(409, "NOT_UPLOADED")] * 3 + [ok()])
    assert send(tmp_path, retried).state == "committed"
    assert retried.kinds() == ["create"] + ["commit"] * 4
    never = Script(create=[CREATED], commit=[status(409, "NOT_UPLOADED")])
    assert send(tmp_path, never) == _box.Outcome("failed", "NOT_UPLOADED")
    assert never.kinds() == (["create"] + ["commit"] * 4) * 2
    size = Script(create=[CREATED], commit=[status(409, "SIZE_MISMATCH")])
    assert send(tmp_path, size) == _box.Outcome("failed", "SIZE_MISMATCH")
    assert size.kinds() == ["create", "commit", "create", "commit"]
    flaky = Script(create=[CREATED], commit=[NONE, status(502), ok()])
    assert send(tmp_path, flaky).state == "committed"


@pytest.mark.parametrize(
    ("answers", "outcome"),
    [
        ([status(410)], _box.Outcome("gone")),
        ([status(400, "BAD_REQUEST")], _box.Outcome("failed", "BAD_REQUEST")),
        ([status(409)], _box.Outcome("failed", "HTTP_409")),
    ],
)
def test_a_commit_that_wont_succeed(
    tmp_path: Path, puts: Puts, answers: list[_http.Attempt], outcome: _box.Outcome
) -> None:
    assert send(tmp_path, Script(create=[CREATED], commit=answers)) == outcome


def test_a_commit_is_abandoned_on_a_stop(tmp_path: Path, puts: Puts) -> None:
    created = [False]

    def stop() -> bool:
        return created[0]

    def mark() -> bool:
        created[0] = True
        return True

    stopping = sender(tmp_path, Script(create=[CREATED], commit=[ok()]), stop=stop)
    assert stopping.send("checkpoint", 1, b"abc", "ab" * 32, 3, 0, mark).state == "stopped"
    paused = Script(create=[CREATED], commit=[NONE])
    assert send(tmp_path, paused, pause=lambda seconds: False).state == "stopped"


def test_the_hold_comes_between_the_put_and_the_commit(tmp_path: Path, puts: Puts) -> None:
    seen: list[tuple[int | None, list[str]]] = []
    script = Script(create=[CREATED], commit=[ok()])
    hooked = sender(tmp_path, script, hold=lambda step: seen.append((step, script.kinds())))
    assert hooked.send("checkpoint", 5, b"abc", "ab" * 32, 3, 0).state == "committed"
    assert seen == [(5, ["create"])]
    assert len(puts.sent) == 1


# --- which transfers carry a total limit (nM1) ------------------------------------------------


def test_only_the_boxs_budgeted_transfers_have_a_total_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """nM1: the laptop's package PUT and its downloads (a checkpoint's load, the log) carry only
    the per-read timeout; the box's uploader PUT, resume GET and end-of-run log PUT carry a total
    too, within their budgets."""
    seen: list[tuple[str, float | None]] = []

    def put(
        url: str, source: Path | bytes, sha256: str, nbytes: int, **limits: float | None
    ) -> _http.Transfer:
        seen.append(("put", limits.get("total")))
        return STORED

    def get(url: str, max_bytes: int, **limits: float | None) -> _http.Transfer:
        seen.append(("get", limits.get("total")))
        return _http.Transfer(200, b"x")

    monkeypatch.setattr(_http, "put_signed", put)
    monkeypatch.setattr(_http, "get_signed", get)
    package = _pack.Package("m:f", tmp_path, b"pkg", hashlib.sha256(b"pkg").hexdigest(), {})
    assert _remote._put("https://s/p?token=g", package)
    assert _remote._fetch("https://s/g?token=g", 10) == b"x"
    assert seen == [("put", None), ("get", None)]  # the laptop's
    seen.clear()
    assert send(tmp_path, Script(create=[CREATED], commit=[ok()])).state == "committed"
    assert _box._fetch(candidate(1, b"x"), time.monotonic() + 120, jitter(1)) == b"x"
    (tmp_path / "log.txt").write_bytes(b"log\n")
    requests = requests_log(tmp_path)
    logged_run = Script(create=[CREATED], commit=[ok()]).client
    outcome = _box.upload_log(logged_run, RID, tmp_path, 0, 5.0, requests, jitter(1))
    assert outcome.state == "committed"
    assert [kind for kind, _ in seen] == ["put", "get", "put"]  # the box's three
    for _, total in seen:
        assert total is not None
        assert 0 < total <= _http.SIGNED_TIMEOUT


# --- the uploader ----------------------------------------------------------------------------


class Store:
    """A run's `.ckpt/` and its events, for the uploader."""

    def __init__(self, tmp_path: Path) -> None:
        self.dir = tmp_path / ".ckpt"
        self.dir.mkdir()
        self.out = tmp_path / "events.out"
        self.fd = os.open(self.out, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        self.events = Events(self.fd)
        self.requests = requests_log(tmp_path)

    def save(self, step: int, count: int = 0) -> tuple[int, Path, str, int]:
        state = _checkpoint.trees({"t": torch.full((2,), float(step))})
        data = _checkpoint.encode(
            state, _checkpoint.capture_rng(), _checkpoint.header_fields(step, count)
        )
        path = _store.save(self.dir, step, data)
        return step, path, hashlib.sha256(data).hexdigest(), len(data)

    def uploader(self, script: Script) -> _box.RemoteUploader:
        return _box.RemoteUploader(
            script.client, RID, self.dir, self.events, self.requests, rng=jitter(2)
        )

    def of(self, kind: str) -> list[dict[str, Any]]:
        lines = self.out.read_text(encoding="utf-8").splitlines()
        return [e for e in (json.loads(line) for line in lines) if e["type"] == kind]

    def close(self) -> None:
        os.close(self.fd)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    made = Store(tmp_path)
    yield made
    _box.release_hold()
    made.close()


def test_the_uploader_commits_at_the_site_and_keeps_three(
    store: Store, puts: Puts, quick: list[float]
) -> None:
    counts: list[int] = []

    def answer(kind: str, body: str | None) -> _http.Attempt:
        if kind == "create":
            counts.append(json.loads(str(body))["unverified_bypass_count"])
            return ok(object_id=str(uuid.uuid4()), url="https://s/p?token=g")
        return ok(state="committed")

    uploader = store.uploader(Script(answer))
    for step in range(5):
        uploader.submit(*store.save(step, count=step % 2))
        assert uploader.wait_committed(step, 10.0)
    uploader.close(10.0)
    assert [r.step for r in uploader.committed()] == [2, 3, 4]
    assert counts == [0, 1, 0, 1, 0]  # each checkpoint's own count, from its header
    assert sorted(p.name for p in store.dir.iterdir()) == [
        f"{s:010d}.{kind}" for s in (2, 3, 4) for kind in ("ckpt", "commit")
    ]
    assert [e["step"] for e in store.of("checkpoint_committed")] == [0, 1, 2, 3, 4]
    assert not uploader.wait_committed(9, 0.01)


def wait_events(store: Store, kind: str, count: int) -> list[dict[str, Any]]:
    deadline = time.monotonic() + 10.0
    while len(found := store.of(kind)) < count:
        assert time.monotonic() < deadline, (kind, found)
        time.sleep(0.005)
    return found


def test_bytes_that_arent_the_ones_saved_are_never_uploaded(
    store: Store, puts: Puts, tmp_path: Path
) -> None:
    script = Script(create=[CREATED], commit=[ok()])
    uploader = store.uploader(script)
    step, path, sha, nbytes = store.save(1)
    header = b'{"unverified_bypass_count": -1}'
    crafted = b"COSMIQCK" + bytes([1, 0, 0, 0]) + struct.pack("<Q", len(header)) + header
    odd = store.dir / "0000000004.ckpt"
    odd.write_bytes(crafted)  # its own sha256, and a header, but no count in it
    junk = store.dir / "0000000003.ckpt"
    junk.write_bytes(b"x" * 40)  # its own sha256, but no header
    cases = [
        (step, path, "00" * 32, nbytes),
        (2, tmp_path / "missing.ckpt", sha, nbytes),
        (3, junk, hashlib.sha256(b"x" * 40).hexdigest(), 40),
        (4, odd, hashlib.sha256(crafted).hexdigest(), len(crafted)),
    ]
    for n, case in enumerate(cases, start=1):  # one at a time: none replaces another
        uploader.submit(*case)
        wait_events(store, "upload_failed", n)
    uploader.close(10.0)
    failed = store.of("upload_failed")
    assert [(e["kind"], e["step"], e["code"]) for e in failed] == [
        ("checkpoint", s, "CHECKPOINT_SHA256") for s in (1, 2, 3, 4)
    ]
    assert script.kinds() == []


def test_a_newer_save_replaces_one_waiting_for_its_create(
    store: Store, puts: Puts, quick: list[float]
) -> None:
    """An outage leaves at most two files waiting: one in flight, one newest."""
    site_up = threading.Event()

    def answer(kind: str, body: str | None) -> _http.Attempt:
        if not site_up.is_set():
            return NONE
        return (
            ok(object_id=str(uuid.uuid4()), url="https://s/p?token=g") if kind == "create" else ok()
        )

    script = Script(answer)
    uploader = store.uploader(script)
    saves = [store.save(step) for step in range(3)]
    uploader.submit(*saves[0])
    while "create" not in script.kinds():
        time.sleep(0.005)
    uploader.submit(*saves[1])  # replaces 0, still waiting for its create
    uploader.submit(*saves[2])  # replaces 1, waiting
    site_up.set()
    assert uploader.wait_committed(2, 10.0)
    uploader.close(10.0)
    skipped = sorted((e["step"], e["newer"]) for e in store.of("upload_skipped"))
    assert skipped == [(0, 1), (1, 2)]
    assert [r.step for r in uploader.committed()] == [2]
    assert not saves[0][1].exists()
    assert not saves[1][1].exists()


def test_a_save_whose_put_began_finishes_first(store: Store, puts: Puts) -> None:
    puts.gate = threading.Event()
    script = Script(lambda kind, body: ok(object_id=str(uuid.uuid4()), url="https://s/p?token=g"))
    uploader = store.uploader(script)
    uploader.submit(*store.save(1))
    while "create" not in script.kinds():
        time.sleep(0.005)
    time.sleep(0.05)  # now in its PUT
    uploader.submit(*store.save(2))
    puts.gate.set()
    assert uploader.wait_committed(2, 10.0)
    uploader.close(10.0)
    assert [r.step for r in uploader.committed()] == [1, 2]
    assert store.of("upload_skipped") == []


def test_a_save_waiting_behind_a_put_is_replaced_and_a_close_mid_put(
    store: Store, puts: Puts
) -> None:
    """While step 0's PUT runs, 1 waits and 2 replaces it; a close then times out in the PUT,
    and the uploader stops before the commit, dropping what's left."""
    puts.gate = threading.Event()
    script = Script(lambda kind, body: ok(object_id=str(uuid.uuid4()), url="https://s/p?token=g"))
    uploader = store.uploader(script)
    uploader.submit(*store.save(0))
    while not script.kinds():
        time.sleep(0.005)
    time.sleep(0.05)  # in its PUT
    uploader.submit(*store.save(1))
    uploader.submit(*store.save(2))  # 1 was waiting: replaced
    uploader.close(0.01)  # times out inside the PUT
    puts.gate.set()
    uploader._thread.join(10.0)
    assert not uploader._thread.is_alive()
    assert script.kinds() == ["create"]  # the commit never went out
    assert [(e["step"], e["newer"]) for e in store.of("upload_skipped")] == [(1, 2)]
    assert uploader.committed() == []


def test_a_410_stops_the_uploader_for_good(store: Store, puts: Puts) -> None:
    script = Script(create=[status(410)])
    uploader = store.uploader(script)
    uploader.submit(*store.save(1))
    uploader._thread.join(10.0)
    assert uploader.gone
    uploader.submit(*store.save(2))
    assert not uploader.wait_committed(2, 0.05)
    assert script.kinds() == ["create"]
    uploader.close(1.0)


def test_a_refused_create_is_an_upload_failed_event(store: Store, puts: Puts) -> None:
    uploader = store.uploader(Script(create=[status(403, "QUOTA")]))
    uploader.submit(*store.save(1))
    uploader.close(10.0)
    assert [(e["step"], e["code"]) for e in store.of("upload_failed")] == [(1, "QUOTA")]


def test_closing_stops_the_requests_at_its_timeout(
    store: Store, puts: Puts, quick: list[float]
) -> None:
    script = Script(create=[NONE])
    uploader = store.uploader(script)
    saves = [store.save(step) for step in range(3)]
    uploader.submit(*saves[0])
    while "create" not in script.kinds():
        time.sleep(0.005)
    uploader.submit(*saves[1])
    uploader.submit(*saves[2])
    began = time.monotonic()
    uploader.close(0.05)
    assert time.monotonic() - began < 5.0
    uploader._thread.join(5.0)
    assert not uploader._thread.is_alive()
    count = len(script.kinds())
    time.sleep(0.05)
    assert len(script.kinds()) == count
    assert uploader.committed() == []
    skipped = sorted(e["step"] for e in store.of("upload_skipped"))
    assert skipped == [0, 1]  # replaced; the newest, abandoned, isn't "skipped"


def test_the_commit_hold_hook(store: Store, puts: Puts) -> None:
    script = Script(create=[CREATED], commit=[ok()])
    _box.hold_commit_at(1)
    uploader = store.uploader(script)
    uploader.submit(*store.save(1))
    while len(puts.sent) < 1:
        time.sleep(0.005)
    assert not uploader.wait_committed(1, 0.1)
    assert script.kinds() == ["create"]
    _box.release_hold()
    assert uploader.wait_committed(1, 10.0)
    _box._hold(None)
    _box._hold(2)
    uploader.close(10.0)


def test_an_error_the_uploader_didnt_expect_is_said_and_it_goes_on(
    store: Store, puts: Puts, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """cm1: a last resort, so one bad answer can't end the thread and every later commit."""
    uploader = store.uploader(Script(create=[CREATED], commit=[ok()]))
    real = uploader._sender.send
    calls: list[int] = []

    def once_broken(*args: Any, **kwargs: Any) -> _box.Outcome:
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("internal: a 9000-byte upload_failed event")
        return real(*args, **kwargs)

    monkeypatch.setattr(uploader._sender, "send", once_broken)
    uploader.submit(*store.save(1))
    while not calls:
        time.sleep(0.005)
    uploader.submit(*store.save(2))
    assert uploader.wait_committed(2, 10.0)
    uploader.close(10.0)
    err = capfd.readouterr().err
    assert "cosmiq.runtime: the uploader, at step 1 failed: ValueError: internal:" in err
    failed = [(e["step"], e["code"]) for e in store.of("upload_failed")]
    assert failed == [(1, "INTERNAL")]  # said as any save not committed is (nm1)


def test_a_local_marker_that_cant_be_written_doesnt_undo_the_sites_commit(
    store: Store, puts: Puts, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(path: Path, data: bytes) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(_checkpoint, "write_bytes", broken)
    uploader = store.uploader(Script(create=[CREATED], commit=[ok()]))
    uploader.submit(*store.save(1))
    assert uploader.wait_committed(1, 10.0)
    uploader.close(10.0)
    assert not (store.dir / "0000000001.commit").exists()


# --- the spool and the poster ------------------------------------------------------------------


def test_the_spool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spool = _box.Spool(tmp_path / "events.jsonl")
    woken: list[int] = []
    spool.wake = lambda: woken.append(spool.size)
    spool.append(b"one\n")
    real = os.write
    parts: list[int] = []

    def partial(fd: int, data: bytes) -> int:
        parts.append(len(data))
        return real(fd, data[:2])

    monkeypatch.setattr(os, "write", partial)
    spool.append(b"three\n")
    monkeypatch.setattr(os, "write", real)
    assert (tmp_path / "events.jsonl").read_bytes() == b"one\nthree\n"
    assert parts == [6, 4, 2]
    assert woken == [4, 10]

    def full(fd: int, data: bytes) -> int:
        raise OSError("no space left")

    monkeypatch.setattr(os, "write", full)
    spool.append(b"lost\n")
    monkeypatch.setattr(os, "write", real)
    spool.append(b"after\n")  # closed: nothing more
    assert spool.size == 10
    spool.close()
    other = _box.Spool(tmp_path / "other.jsonl")
    other.close()
    other.close()


def test_a_spool_line_on_the_wire() -> None:
    line = b'{"seq":3,"t":1.5,"type":"log","fields":{"loss":0.25}}\n'
    assert _box._wire(line) == (
        3,
        '{"seq":3,"t":1.5,"type":"log","body":{"fields":{"loss":0.25}}}',
    )
    for bad in (b"junk\n", b"[1]\n", b'{"seq":1}\n', b'{"seq":"1","t":1,"type":"x"}\n'):
        assert _box._wire(bad) is None


class Poster:
    """A spool, events writing to it, and its poster against a script."""

    def __init__(self, tmp_path: Path, script: Script, *, log_fd: int | None = None) -> None:
        self.script = script
        self.spool = _box.Spool(tmp_path / "events.jsonl")
        self.events = Events(None, sink=self.spool.append)
        self.poster = _box.EventPoster(script.client, RID, self.spool, rng=jitter(4), log_fd=log_fd)

    def batches(self) -> list[list[dict[str, Any]]]:
        return [json.loads(str(body))["events"] for kind, body in self.script.calls]

    def close(self) -> None:
        self.poster.close()
        self.spool.close()


def test_the_poster_sends_the_spool_in_batches_on_the_wire(
    tmp_path: Path, quick: list[float]
) -> None:
    made = Poster(tmp_path, Script(events=[ok(accepted=1)]))
    for i in range(5):
        made.events.emit("log", {"fields": {"i": i}})
    seq = made.events.emit("status", {"status": "completed"})
    assert seq is not None
    assert made.poster.drain(seq, 10.0)
    made.close()
    sent = [event for batch in made.batches() for event in batch]
    assert [e["seq"] for e in sent] == [1, 2, 3, 4, 5, 6]
    assert sent[0]["type"] == "log"
    assert sent[0]["body"] == {"fields": {"i": 0}}
    assert set(sent[0]) == {"seq", "t", "type", "body"}
    assert made.poster.through == 6


def test_a_batch_holds_at_most_1000_events_and_256_kib(tmp_path: Path, quick: list[float]) -> None:
    made = Poster(tmp_path, Script(events=[ok()]))
    made.poster._not_before = time.monotonic() + 60  # hold it until all are spooled
    for i in range(1001):
        made.events.emit("log", {"fields": {"i": i}})
    for _ in range(100):
        made.events.emit("log", {"fields": {"pad": "x" * 3000}})
    assert made.poster.drain(1101, 20.0)
    made.close()
    sizes = [len(batch) for batch in made.batches()]
    assert sizes[0] == 1000
    assert sum(sizes) == 1101
    for _, body in made.script.calls:
        assert len(str(body).encode("utf-8")) <= 256 * 1024


def test_the_poster_retries_waits_and_stops_on_410(tmp_path: Path, quick: list[float]) -> None:
    script = Script(events=[NONE, status(503), status(429, retry=0.01), status(429), ok()])
    made = Poster(tmp_path, script)
    seq = made.events.emit("start", {})
    assert seq is not None
    assert made.poster.drain(seq, 20.0)
    assert len(script.calls) == 5
    made.close()
    (tmp_path / "gone").mkdir()
    gone = Poster(tmp_path / "gone", Script(events=[status(410)]))
    gone_seq = gone.events.emit("start", {})
    assert gone_seq is not None
    assert not gone.poster.drain(gone_seq, 10.0)
    assert gone.poster.gone
    gone.close()


@pytest.fixture
def subdir(tmp_path: Path) -> Path:
    (tmp_path / "gone").mkdir()
    return tmp_path


def test_a_refused_batch_is_dropped_and_said_so(subdir: Path, quick: list[float]) -> None:
    """L4: never looped on, never silent: log.txt gets the count and the seq range."""
    read, write = os.pipe()
    made = Poster(subdir, Script(events=[status(413, "TOO_LARGE"), ok()]), log_fd=write)
    made.poster._not_before = time.monotonic() + 60
    for i in range(3):
        made.events.emit("log", {"fields": {"i": i}})
    made.poster._not_before = 0.0
    made.poster.kick()
    while made.poster.through < 3:
        time.sleep(0.005)
    seq = made.events.emit("status", {})
    assert seq is not None
    assert made.poster.drain(seq, 10.0)
    made.close()
    os.close(write)
    note = os.read(read, 4096).decode("ascii")
    os.close(read)
    assert note == (
        "cosmiq.runtime: 3 events not delivered (seq 1-3): the site answered HTTP 413 TOO_LARGE\n"
    )
    assert made.poster.refused == 3
    quiet = Poster(subdir / "gone", Script(events=[status(400)]))
    quiet_seq = quiet.events.emit("x", {})
    assert quiet_seq is not None
    assert quiet.poster.drain(quiet_seq, 10.0)
    assert quiet.poster.refused == 1
    quiet.close()


def test_an_error_the_poster_didnt_expect_is_said_and_it_goes_on(
    tmp_path: Path, quick: list[float], capfd: pytest.CaptureFixture[str]
) -> None:
    """cm1: the poster backs off and goes on after an error it didn't expect."""
    made = Poster(tmp_path, Script(events=[ok()]))
    real = made.poster._batch
    calls: list[int] = []

    def once_broken() -> tuple[list[str], int, int, int]:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("the spool went away")
        return real()

    made.poster._batch = once_broken  # type: ignore[method-assign]
    seq = made.events.emit("start", {})
    assert seq is not None
    assert made.poster.drain(seq, 10.0)
    made.close()
    assert len(calls) >= 2
    err = capfd.readouterr().err
    assert "cosmiq.runtime: the event poster failed: OSError: the spool went away" in err


def test_a_drain_that_doesnt_get_through(tmp_path: Path, quick: list[float]) -> None:
    made = Poster(tmp_path, Script(events=[NONE]))
    seq = made.events.emit("status", {})
    began = time.monotonic()
    assert seq is not None
    assert not made.poster.drain(seq, 0.2)
    assert made.poster.drain(seq, 0.0) is False
    assert time.monotonic() - began < 5.0
    made.close()


def test_lines_that_arent_events_are_skipped(
    tmp_path: Path, quick: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_box, "MAX_BATCH_BYTES", 1000)
    made = Poster(tmp_path, Script(events=[ok()]))
    made.poster._not_before = time.monotonic() + 60
    for _ in range(25):  # 3,750 bytes of junk: a read of 2,000 ends inside a line
        made.spool.append(b"x" * 149 + b"\n")
    seq = made.events.emit("start", {})
    made.poster._not_before = 0.0
    made.poster.kick()
    assert seq is not None
    assert made.poster.drain(seq, 10.0)
    made.close()
    assert [[e["seq"] for e in batch] for batch in made.batches()] == [[1]]


# --- the package check -------------------------------------------------------------------------


def write_package(code: Path, files: dict[str, bytes], entry: str = "m:f") -> None:
    for relative, data in files.items():
        (code / relative).parent.mkdir(parents=True, exist_ok=True)
        (code / relative).write_bytes(data)
    listed = [
        {"path": p, "bytes": len(d), "sha256": hashlib.sha256(d).hexdigest()}
        for p, d in files.items()
    ]
    manifest = {"format": "cosmiq.package/1", "entry": entry, "files": listed}
    (code / ".cosmiq").mkdir(parents=True, exist_ok=True)
    (code / ".cosmiq" / "package.json").write_text(json.dumps(manifest), encoding="utf-8")


def mismatch(code: Path, entry: str = "m:f") -> str:
    with pytest.raises(RefusedError) as caught:
        _box.check_package(code, entry)
    assert caught.value.code == "CODE_MISMATCH"
    return caught.value.detail


def test_the_unpacked_package_is_checked_byte_for_byte(tmp_path: Path) -> None:
    code = tmp_path / "code"
    code.mkdir()
    assert "no readable .cosmiq/package.json" in mismatch(code)
    write_package(code, {"m.py": b"def f(cfg): ...\n", "pkg/data.bin": bytes(range(256))})
    (code / "pkg" / "empty").mkdir()
    _box.check_package(code, "m:f")
    assert "is for 'm:f', not 'm:g'" in mismatch(code, "m:g")
    (code / "m.py").write_bytes(b"def f(cfg): ... \n")
    assert "has a m.py that isn't the file packed" in mismatch(code)
    (code / "m.py").write_bytes(b"def f(cfg): ...\n")
    (code / "extra.py").write_bytes(b"")
    assert "holds extra.py, which .cosmiq/package.json doesn't list" in mismatch(code)
    (code / "extra.py").unlink()
    (code / "pkg" / "data.bin").unlink()
    assert "lacks pkg/data.bin" in mismatch(code)
    (code / "pkg" / "data.bin").symlink_to(code / "m.py")
    assert "holds pkg/data.bin, which isn't a regular file" in mismatch(code)
    (code / "pkg" / "data.bin").unlink()
    (code / ".cosmiq" / "package.json").write_text('{"files": 5}', encoding="utf-8")
    assert "no readable" in mismatch(code)


def test_an_unreadable_package_is_a_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = tmp_path / "code"
    write_package(code, {"m.py": b"x"})

    def broken(*args: Any, **kwargs: Any) -> Iterator[Any]:
        onerror = kwargs["onerror"]
        onerror(PermissionError(13, "Permission denied"))
        yield from ()

    monkeypatch.setattr(os, "walk", broken)
    assert "can't be read (Permission denied)" in mismatch(code)


# --- the resume (R4, L8) ---------------------------------------------------------------------


def checkpoint_bytes(step: int) -> bytes:
    state = _checkpoint.trees({"t": torch.full((2,), float(step))})
    return _checkpoint.encode(state, _checkpoint.capture_rng(), _checkpoint.header_fields(step, 0))


def access(*candidates: _http.Candidate, source: str | None = RID) -> _http.RuntimeAccess:
    return _http.RuntimeAccess(
        runtime_id=str(uuid.UUID(int=20)),
        site_url="https://identityoperator.com",
        token=_http.RuntimeToken("t" * 43, "test"),
        image_id=None,
        deadline_monotonic=time.monotonic() + 3600,
        resume_from=source,
        resume=candidates,
    )


def candidate(step: int, data: bytes, **more: Any) -> _http.Candidate:
    fields: dict[str, Any] = {
        "object_id": str(uuid.UUID(int=100 + step)),
        "step": step,
        "sha256": hashlib.sha256(data).hexdigest(),
        "nbytes": len(data),
        "url": f"https://s/{step}?token=g",
    }
    fields.update(more)
    return _http.Candidate(**fields)


class Gets:
    """`_http.get_signed`, scripted per URL: Transfers in turn (the last repeats)."""

    def __init__(self, **by_step: list[_http.Transfer | Exception]) -> None:
        self.by_step = {int(k.removeprefix("s")): list(v) for k, v in by_step.items()}
        self.calls: list[int] = []

    def __call__(
        self, url: str, max_bytes: int, *, timeout: float = 0, total: float | None = None
    ) -> _http.Transfer:
        step = int(url.split("/")[-1].split("?")[0])
        self.calls.append(step)
        found = self.by_step[step]
        outcome = found.pop(0) if len(found) > 1 else found[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def resume_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(_env.RESUME, raising=False)
    yield
    os.environ.pop(_env.RESUME, None)


def test_a_fresh_run_has_nothing_to_resume(tmp_path: Path) -> None:
    assert _box.prepare_resume(access(source=None), tmp_path) == {}


def test_a_resume_the_site_listed_nothing_for_fails_unreachable(tmp_path: Path) -> None:
    """L8 (b): checkpoints went between the create and the lease; never a silent fresh start."""
    with pytest.raises(RefusedError, match="CHECKPOINT_UNREACHABLE"):
        _box.prepare_resume(access(), tmp_path)


def test_the_newest_candidate_that_verifies_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quick: list[float], resume_env: None
) -> None:
    newest, older, oldest = checkpoint_bytes(300), checkpoint_bytes(200), checkpoint_bytes(100)
    flipped = bytearray(newest)
    flipped[-40] ^= 1
    gets = Gets(
        s300=[_http.Transfer(200, bytes(flipped))],
        s200=[
            _http.Transfer(0, b"", "no answer"),
            _http.Transfer(503, b""),
            _http.Transfer(200, older),
        ],
        s100=[_http.Transfer(200, oldest)],
    )
    monkeypatch.setattr(_http, "get_signed", gets)
    found = _box.prepare_resume(
        access(candidate(300, newest), candidate(200, older), candidate(100, oldest)),
        tmp_path,
        rng=jitter(1),
    )
    assert found["step"] == 200
    assert found["from"] == RID
    assert found["fallbacks"] == [
        {"object_id": str(uuid.UUID(int=400)), "step": 300, "code": "CHECKPOINT_SHA256"}
    ]
    assert gets.calls == [300, 200, 200, 200]  # transport errors retried, never fallen past
    assert (tmp_path / "resume.ckpt").read_bytes() == older
    assert json.loads((tmp_path / "resume.json").read_text())["sha256"] == found["sha256"]
    assert os.environ[_env.RESUME] == str(tmp_path / "resume.ckpt")
    assert len(quick) == 2


def test_every_way_a_candidate_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume_env: None
) -> None:
    good = checkpoint_bytes(7)
    other = checkpoint_bytes(8)
    junk = b"COSMIQCK" + bytes(60)
    cases = [
        (candidate(7, good, nbytes=len(good) + 1), "CHECKPOINT_TRUNCATED"),
        (candidate(7, good, nbytes=len(good) - 1), "CHECKPOINT_SHA256"),
        (candidate(7, junk), "CHECKPOINT_VERSION"),
        (candidate(7, other), "CHECKPOINT_HEADER"),  # its header's step isn't the record's
    ]
    for case, code in cases:
        data = other if code == "CHECKPOINT_HEADER" else (junk if "VERSION" in code else good)
        monkeypatch.setattr(_http, "get_signed", Gets(s7=[_http.Transfer(200, data)]))
        with pytest.raises(RefusedError, match="CHECKPOINT_NONE") as caught:
            _box.prepare_resume(access(case), tmp_path)
        assert code in caught.value.detail
    monkeypatch.setattr(_http, "get_signed", Gets(s7=[_http.Transfer(200, good)]))

    def broken(data: bytes) -> Any:
        raise ValueError("a shape NumPy refuses")

    monkeypatch.setattr(_checkpoint, "decode", broken)
    with pytest.raises(RefusedError, match="CHECKPOINT_HEADER"):
        _box.prepare_resume(access(candidate(7, good)), tmp_path)


def test_a_resume_that_cant_fetch_any_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quick: list[float]
) -> None:
    one, two = checkpoint_bytes(1), checkpoint_bytes(2)
    refused = Gets(s2=[_http.Transfer(404, b"")], s1=[RemoteError("x", code="bad_url")])
    monkeypatch.setattr(_http, "get_signed", refused)
    with pytest.raises(RefusedError, match="CHECKPOINT_UNREACHABLE") as caught:
        _box.prepare_resume(access(candidate(2, two), candidate(1, one)), tmp_path)
    assert "step 2: CHECKPOINT_UNREACHABLE; step 1: CHECKPOINT_UNREACHABLE" in caught.value.detail
    monkeypatch.setattr(_box, "RESUME_BUDGET", 0.05)
    monkeypatch.setattr(_http, "get_signed", Gets(s2=[_http.Transfer(0, b"", "timeout")]))
    with pytest.raises(RefusedError, match="CHECKPOINT_UNREACHABLE") as budget:
        _box.prepare_resume(access(candidate(2, two), candidate(1, one)), tmp_path)
    assert "couldn't be fetched within 0 s" in budget.value.detail  # no fall back past it (m11)


# --- the result and the log ------------------------------------------------------------------


def test_the_result_is_posted_as_its_own_json(tmp_path: Path, quick: list[float]) -> None:
    """L10, L11: result.json's text as is; any 200 is stored."""
    assert not _box.post_result(Script(result=[ok()]).client, RID, tmp_path, 10.0, jitter())
    (tmp_path / "result.json").write_text("null", encoding="ascii")
    script = Script(result=[NONE, status(429, retry=0.5), status(502), ok(stored=True)])
    assert _box.post_result(script.client, RID, tmp_path, 10.0, jitter())
    assert [body for _, body in script.calls] == ["null"] * 4
    assert quick == [0.005, 0.5, 0.005]
    refused = Script(result=[status(409, "RESULT_CONFLICT")])
    assert not _box.post_result(refused.client, RID, tmp_path, 10.0, jitter())
    down = Script(result=[NONE])
    assert not _box.post_result(down.client, RID, tmp_path, 0.01, jitter())
    assert not _box.post_result(down.client, RID, tmp_path, 0.0, jitter())


def test_the_log_is_uploaded_as_a_log_object(
    tmp_path: Path, puts: Puts, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = requests_log(tmp_path)
    rng = jitter()
    script = Script(create=[NONE, CREATED], commit=[ok()])
    missing = _box.upload_log(script.client, RID, tmp_path, 0, 5.0, requests, rng)
    assert missing == _box.Outcome("failed", "NO_LOG")
    (tmp_path / "log.txt").write_bytes(b"")
    empty = _box.upload_log(script.client, RID, tmp_path, 0, 5.0, requests, rng)
    assert empty == _box.Outcome("failed", "EMPTY_LOG")
    (tmp_path / "log.txt").write_bytes(b"printed\n")
    monkeypatch.setattr(_box, "_backoff", lambda attempt, rng: 0.01)
    outcome = _box.upload_log(script.client, RID, tmp_path, 1, 5.0, requests, rng)
    assert outcome.state == "committed"
    assert puts.sent == [b"printed\n"]
    body = json.loads(str(script.calls[0][1]))
    assert (body["kind"], "step" in body, body["unverified_bypass_count"]) == ("log", False, 1)
    late = _box.upload_log(Script(create=[NONE]).client, RID, tmp_path, 0, 0.05, requests, rng)
    assert late.state == "stopped"


def test_a_long_log_sends_its_last_32_mib(tmp_path: Path) -> None:
    path = tmp_path / "log.txt"
    with path.open("wb") as file:
        file.write(b"first\n")
        file.seek(_box.LOG_MAX + 100)
        file.write(b"last line\n")
    data = _box._log_bytes(path)
    size = _box.LOG_MAX + 110
    assert len(data) <= _box.LOG_MAX
    head = f"[cosmiq: {size - (_box.LOG_MAX - 256)} earlier bytes not uploaded]\n".encode()
    assert data.startswith(head)
    assert data.endswith(b"last line\n")
    path.write_bytes(b"short\n")
    assert _box._log_bytes(path) == b"short\n"


# --- the run, in this process ----------------------------------------------------------------

FUNCTIONS = """
import torch
from cosmiq.runtime import steps

def ok(cfg):
    state = {"t": torch.zeros(1)}
    for step in steps(cfg["steps"], state=state, save_every=1):
        state["t"].add_(1)
        print("printed", step)
    return {"done": cfg["steps"]}

def nothing(cfg):
    return None

def boom(cfg):
    raise ValueError("boom")
"""


def test_a_status_for_a_run_that_never_started(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_env, "bypass_count", lambda: 2)
    fields = _box._status_fields("failed", 2, "RUNTIME_ACCESS", "why")
    assert (fields["status"], fields["code"], fields["unverified"], fields["committed"]) == (
        "failed",
        "RUNTIME_ACCESS",
        True,
        [],
    )


def as_main(code: str, script: str) -> None:
    """Run `code` as the entry file's main module would: its globals' `__name__` is
    "__main__"."""
    exec(code, {"__name__": "__main__", "_b": _box, "script": script})  # noqa: S102


def test_boot_runs_the_entry_in_code_with_the_script_dir_off_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    workdir = tmp_path / "work"
    (workdir / "code").mkdir(parents=True)
    script = str(workdir / "__cosmiq_runtime__.py")
    monkeypatch.setattr(sys, "path", [str(workdir), "", "/elsewhere", str(workdir) + "/"])
    calls: list[list[str]] = []

    def main(argv: list[str]) -> int:
        calls.append(argv)
        return 130

    monkeypatch.setattr(_entry, "main", main)
    moved: list[str] = []
    monkeypatch.setattr(os, "chdir", lambda path: moved.append(str(path)))
    monkeypatch.setattr(os, "getcwd", lambda: str(tmp_path))
    for name, value in _box.environment(str(workdir), "pkg.m:train", "/a").items():
        monkeypatch.setenv(name, value)
    paths = list(sys.path)
    _box.boot(script)  # not called by a main module: it does nothing (cM4)
    assert (sys.path, calls, moved) == (paths, [], [])
    with pytest.raises(SystemExit) as exited:
        as_main("_b.boot(script)", script)
    assert exited.value.code == 130
    assert sys.path == ["", "/elsewhere"]
    assert moved == [str(workdir / "code")]
    assert calls == [["pkg.m:train", "--cfg", str(workdir / "cfg.json"), "--run-dir", str(workdir)]]
    monkeypatch.undo()
    monkeypatch.delenv(_box.ENTRY, raising=False)
    with pytest.raises(SystemExit) as refused:
        as_main("_b.boot(script)", script)
    assert refused.value.code == 2
    status_line = json.loads(capfd.readouterr().out.splitlines()[-1])
    assert (status_line["type"], status_line["code"]) == ("status", "RUNTIME_ACCESS")
    for name, value in _box.environment(str(tmp_path / "nowhere"), "m:f", "/a").items():
        monkeypatch.setenv(name, value)
    saved = list(sys.path)
    try:
        with pytest.raises(SystemExit) as unpacked:
            as_main("_b.boot(script)", script)
    finally:
        sys.path[:] = saved
    assert unpacked.value.code == 2
    assert json.loads(capfd.readouterr().out.splitlines()[-1])["code"] == "CODE_MISMATCH"


def test_run_refuses_a_process_that_isnt_a_remote_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(_env.RUNTIME, raising=False)
    monkeypatch.setattr(_env, "bypass_count", lambda: 0)
    _http.forget_access()
    out = tmp_path / "events.out"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        assert _box.run("m:f", tmp_path / "cfg.json", tmp_path, fd) == 2
    finally:
        os.close(fd)
    event = json.loads(out.read_text().splitlines()[0])
    assert (event["type"], event["code"]) == ("status", "RUNTIME_ACCESS")
