"""The child's entry in this process (contracts R4.2-R4.5): events, statuses and exit codes for
every way a function can end, the result's checks, resume records and the fd plumbing."""

import json
import os
import signal
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import cosmiq._entry
from cosmiq.runtime import _context, _entry, _env
from cosmiq.runtime._events import Events

FUNCTIONS = """
import torch
from cosmiq.runtime import RefusedError, runtime, steps
from cosmiq.runtime import _context

def ok(cfg):
    state = {"t": torch.zeros(1)}
    for step in steps(cfg["steps"], state=state, save_every=1):
        state["t"].add_(1)
        print("printed", step)
    return {"done": cfg["steps"]}

wrapped = runtime(max_minutes=1)(ok)

def refuse(cfg):
    raise RefusedError("STEPS_ONCE", "a refusal from the function")

def boom(cfg):
    raise ValueError("boom " + "x" * 500)

def leave(cfg):
    raise SystemExit(3)

def interrupt(cfg):
    raise KeyboardInterrupt

def swallow(cfg):
    _context.current().stop_requested = True
    return {"swallowed": True}

def nan(cfg):
    return {"x": float("nan")}

def huge(cfg):
    return "x" * (1024 * 1024 + 1)

NOT_CALLABLE = 5
"""


class Run:
    def __init__(self, base: Path, monkeypatch: pytest.MonkeyPatch, bypasses: int) -> None:
        self.dir = base / "run"
        (self.dir / "code").mkdir(parents=True)
        self.module = f"entry_{uuid.uuid4().hex[:10]}"
        (self.dir / "code" / f"{self.module}.py").write_text(FUNCTIONS)
        (self.dir / "cfg.json").write_text(json.dumps({"steps": 3}))
        monkeypatch.setenv(_env.RUNTIME, "local")
        monkeypatch.setenv(_env.RUNTIME_DIR, str(self.dir))
        monkeypatch.delenv(_env.RESUME, raising=False)
        monkeypatch.setattr(_env, "bypass_count", lambda: bypasses)

    def __call__(self, function: str) -> tuple[int, list[dict[str, Any]]]:
        out = self.dir / f"events-{function}.out"
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            code = _entry.run(f"{self.module}:{function}", self.dir / "cfg.json", self.dir, fd)
        finally:
            os.close(fd)
        lines = out.read_text(encoding="utf-8").splitlines()
        return code, [json.loads(line) for line in lines]

    def clean(self) -> None:
        sys.modules.pop(self.module, None)


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Run]:
    made = Run(tmp_path, monkeypatch, 0)
    yield made
    made.clean()


def status(events: list[dict[str, Any]]) -> dict[str, Any]:
    assert events[-1]["type"] == "status"
    return events[-1]


def test_a_function_that_returns_completes(run: Run) -> None:
    code, events = run("ok")
    assert code == 0
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    start = events[0]
    assert start["type"] == "start"
    assert start["entry"] == f"{run.module}:ok"
    assert start["pid"] == os.getpid()
    assert start["resume_step"] is None
    end = status(events)
    assert (end["status"], end["exit_code"], end["code"]) == ("completed", 0, None)
    assert end["final_commit"] is True
    assert end["last_save"] == 2
    assert end["committed"] == [0, 1, 2]
    assert end["unverified"] is False
    assert end["unverified_bypass_count"] == 0
    assert json.loads((run.dir / "result.json").read_text()) == {"done": 3}
    assert str(run.dir / "code") not in sys.path
    assert not _context._current  # the entry's process is gone with it
    code, events = run("wrapped")
    assert code == 0
    assert status(events)["status"] == "completed"


@pytest.mark.parametrize(
    ("function", "exit_code", "state", "refusal"),
    [
        ("refuse", 2, "failed", "STEPS_ONCE"),
        ("nan", 2, "failed", "NOT_JSON"),
        ("huge", 2, "failed", "TOO_LARGE"),
        ("NOT_CALLABLE", 2, "failed", "NOT_A_MODULE"),
        ("missing", 2, "failed", "NOT_A_MODULE"),
        ("boom", 1, "failed", None),
        ("leave", 1, "failed", None),
        ("interrupt", 130, "stopped", None),
        ("swallow", 130, "stopped", None),
    ],
)
def test_every_ending_has_its_exit_code_and_status(
    run: Run, function: str, exit_code: int, state: str, refusal: str | None
) -> None:
    code, events = run(function)
    end = status(events)
    assert (code, end["exit_code"], end["status"], end["code"]) == (
        exit_code,
        exit_code,
        state,
        refusal,
    )
    assert end["final_commit"] is False
    assert end["last_save"] is None
    if state == "failed":
        assert len(end["message"]) <= _entry.MAX_MESSAGE
    else:
        assert end["message"] is None
    assert not (run.dir / "result.json").exists() or function == "swallow"


def test_a_bypass_labels_the_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = Run(tmp_path, monkeypatch, 3)
    try:
        code, events = made("ok")
    finally:
        made.clean()
    assert code == 0
    assert [e["unverified_bypass_count"] for e in events if e["type"] == "unverified"] == [3]
    assert status(events)["unverified"] is True


def test_a_resumed_run_reports_its_fallbacks(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_env.RESUME, str(run.dir / "resume.ckpt"))
    code, events = run("refuse")  # no resume.json: nothing to report
    assert events[0]["resume_step"] is None
    assert code == 2
    (run.dir / "resume.json").write_text("[]")
    _, events = run("refuse")
    assert events[0]["resume_step"] is None
    fallbacks = [{"run_dir": "/r", "step": 9, "code": "CHECKPOINT_SHA256"}]
    record = {"from": "/r", "step": 4, "sha256": "0" * 64, "fallbacks": fallbacks}
    (run.dir / "resume.json").write_text(json.dumps(record))
    _, events = run("refuse")
    assert events[0]["resume_step"] == 4
    found = [e for e in events if e["type"] == "checkpoint_fallback"]
    assert [(e["run_dir"], e["step"], e["code"]) for e in found] == [("/r", 9, "CHECKPOINT_SHA256")]
    assert events[1]["type"] == "checkpoint_fallback"


def test_an_early_sigint_asks_the_run_to_stop(run: Run) -> None:
    cosmiq._entry.held.append(signal.SIGINT)  # as during the imports
    try:
        code, events = run("ok")
    finally:
        cosmiq._entry.held.clear()
        cosmiq._entry.held_at.clear()
    assert (code, status(events)["status"]) == (130, "stopped")
    assert not cosmiq._entry.held


def test_the_early_hold_is_the_runtime_childs_only() -> None:
    before = signal.getsignal(signal.SIGINT)
    try:
        assert cosmiq._entry.guard(["python", "-P", "-m", "cosmiq.runtime._entry", "m:f"])
        assert signal.getsignal(signal.SIGINT) is cosmiq._entry._hold
        cosmiq._entry._hold(signal.SIGINT, None)
        assert cosmiq._entry.held == [signal.SIGINT]
    finally:
        signal.signal(signal.SIGINT, before)
        cosmiq._entry.held.clear()
        cosmiq._entry.held_at.clear()


def test_outside_the_function_a_sigint_only_asks_for_a_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _context.reset()
    try:
        _entry._on_sigint(signal.SIGINT, None)  # no runtime process yet: held (m19)
        assert cosmiq._entry.held == [signal.SIGINT]
    finally:
        cosmiq._entry.held.clear()
        cosmiq._entry.held_at.clear()
    made = Run(tmp_path, monkeypatch, 0)
    process = _context.Process(made.dir, Events(None), _NoUpload())
    _context.install(process)
    try:
        _entry._on_sigint(signal.SIGINT, None)
        assert process.stop_requested
        _entry._calling[0] = True
        with pytest.raises(KeyboardInterrupt):
            _entry._on_sigint(signal.SIGINT, None)
    finally:
        _entry._calling[0] = False
        _context.reset()
        made.clean()


class _NoUpload:
    def submit(self, step: int, path: Path, sha256: str, nbytes: int) -> None:
        pass

    def wait_committed(self, step: int, timeout: float) -> bool:
        return False

    def committed(self) -> list[Any]:
        return []

    def close(self, timeout: float) -> None:
        pass


def test_main_keeps_stdout_for_events_and_logs_the_rest(
    run: Run, capfd: pytest.CaptureFixture[str]
) -> None:
    saved = os.dup(1), os.dup(2)
    before = signal.getsignal(signal.SIGINT)
    argv = [f"{run.module}:boom", "--cfg", str(run.dir / "cfg.json"), "--run-dir", str(run.dir)]
    try:
        with open(2, "w", buffering=1, closefd=False) as stderr:  # fd 2, as in the child
            old, sys.stderr = sys.stderr, stderr
            try:
                code = _entry.main(argv)
            finally:
                sys.stderr = old
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])
    assert code == 1
    assert signal.getsignal(signal.SIGINT) is before
    out = capfd.readouterr().out
    assert [json.loads(line)["type"] for line in out.splitlines()] == ["start", "status"]
    log = (run.dir / "log.txt").read_text()
    assert "ValueError: boom" in log
    assert "Traceback" in log
