"""The job process, `python -m cosmiq.remote._worker` (contracts §5): newline JSON on stdin
and stdout, the ready line first, one answer per job, logs on stderr, and SIGINT ending the
job in hand as `interrupted`."""

import io
import json
import os
import signal
import subprocess
import sys
from typing import Any

import pytest

import cosmiq as cq
from cosmiq.remote import _execute, _worker

from ._helpers import job


def serve(lines: list[bytes], *argv: str) -> tuple[int, list[dict[str, Any]]]:
    out = io.StringIO()
    code = _worker.main(list(argv), io.BytesIO(b"".join(lines)), out)
    return code, [json.loads(line) for line in out.getvalue().splitlines()]


def line(message: Any) -> bytes:
    return (json.dumps(message) + "\n").encode()


def test_ready_first_then_one_answer_per_job() -> None:
    bad = job()
    bad["extra"] = 1
    code, answers = serve(
        [
            line({"type": "job", "job_id": "j1", "job": job(shots=3, seed=1)}),
            line({"type": "job", "job_id": "j2", "job": bad}),
            b"not json\n",
            line([1, 2]),
            line({"type": "ping", "job_id": "j3"}),
            b"\xff\n",
        ],
        "--target",
        "emu:cpu",
    )
    assert code == 0
    ready, first, second, *rest = answers
    assert ready == {
        "type": "ready",
        "cosmiq": cq.__version__,
        "torch": ready["torch"],
        "device": "cpu",
    }
    assert first["type"] == "result"
    assert first["job_id"] == "j1"
    assert first["result"]["format"] == "cosmiq.result/1"
    assert second == {
        "type": "error",
        "job_id": "j2",
        "code": "unsupported_field",
        "message": second["message"],
        "details": {"field": "extra", "cosmiq": cq.__version__},
    }
    assert [a["job_id"] for a in rest] == [None, None, "j3", None]
    assert all(a["code"] == "invalid_job" for a in rest)


def test_a_line_longer_than_a_job_is_refused_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_worker, "MAX_LINE", 100)
    long_line = b'{"type": "job", "pad": "' + b"x" * 300 + b'"}\n'
    code, answers = serve([long_line, line({"type": "job", "job_id": "j"})])
    assert [a["type"] for a in answers] == ["ready", "error", "error"]
    assert "longer than 100 bytes" in answers[1]["message"]
    assert answers[2]["job_id"] == "j"  # the next line reads on its own
    code, answers = serve([b"y" * 250])  # the stream ends inside the long line
    assert code == 0
    assert answers[1]["code"] == "invalid_job"


def test_a_signal_ends_the_job_as_interrupted(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(job: Any, *, lease: Any = None) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(_execute, "execute", interrupted)
    code, answers = serve([line({"type": "job", "job_id": "j", "job": job()}), line({})])
    assert code == 130
    assert answers[-1] == {
        "type": "error",
        "job_id": "j",
        "code": "interrupted",
        "message": "the job was interrupted",
        "details": {},
    }


def test_as_a_process_the_protocol_keeps_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    saved = os.dup(1)
    read, write = os.pipe()
    os.dup2(write, 1)
    os.close(write)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    try:
        assert _worker.main([], io.BytesIO(b"")) == 0
        print("stray")  # now on stderr
    finally:
        os.dup2(saved, 1)
        os.close(saved)
    with os.fdopen(read, encoding="utf-8") as pipe:
        written = pipe.read()
    assert json.loads(written)["type"] == "ready"
    assert "stray" not in written


def test_a_deeply_nested_line_is_answered_not_fatal() -> None:
    deep = b'{"type": "job", "job_id": "j", "job": {"metadata": ' + b"[" * 200_000 + b"]" * 200_000
    code, answers = serve([deep + b"}}\n", line({"type": "job", "job_id": "k", "job": job()})])
    assert code == 0
    assert [a["type"] for a in answers] == ["ready", "error", "result"]
    assert answers[1]["code"] == "invalid_job"


class _Idle(io.BytesIO):
    """stdin whose next read is interrupted: SIGINT while the worker waits for a job."""

    def readline(self, size: int | None = -1) -> bytes:
        raise KeyboardInterrupt


def test_a_signal_between_jobs_ends_quietly_with_130() -> None:
    out = io.StringIO()
    assert _worker.main([], _Idle(), out) == 130
    assert [json.loads(x)["type"] for x in out.getvalue().splitlines()] == ["ready"]


class _Interrupted(io.StringIO):
    """stdout that receives SIGINT while a line is being written."""

    def write(self, text: str) -> int:
        if text.startswith('{"type":"result"'):
            os.kill(os.getpid(), signal.SIGINT)
        return super().write(text)


def _interrupt_then(record: Any) -> None:
    os.kill(os.getpid(), signal.SIGINT)
    record("after the signal")


def test_a_line_is_written_whole_and_the_signal_lands_after() -> None:
    before = signal.getsignal(signal.SIGINT)
    with _worker._whole():  # nothing arrives: nothing raised
        assert signal.getsignal(signal.SIGINT) is not before
    assert signal.getsignal(signal.SIGINT) is before
    reached: list[str] = []
    with pytest.raises(KeyboardInterrupt), _worker._whole():
        _interrupt_then(reached.append)  # held: the block runs to its end
    assert reached == ["after the signal"]
    assert signal.getsignal(signal.SIGINT) is before
    out = _Interrupted()
    stdin = io.BytesIO(line({"type": "job", "job_id": "j", "job": job()}) + line({}))
    assert _worker.main([], stdin, out) == 130
    lines = out.getvalue().splitlines()
    assert [json.loads(x)["type"] for x in lines] == ["ready", "result"]  # whole, then stopped


def test_cuda_memory_goes_back_between_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    freed: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(1))
    _, answers = serve([line({"type": "job", "job_id": "j", "job": job()})])  # emu:cpu
    assert answers[0]["device"] == "cuda:0"
    assert answers[1]["type"] == "result"
    assert freed == [1]


def _stderr_until(process: subprocess.Popen[str], text: str) -> str:
    """stderr's lines up to and including the first that holds `text`."""
    assert process.stderr is not None
    seen = ""
    while text not in seen:
        got = process.stderr.readline()
        assert got, f"the worker ended before logging {text!r}: {seen}"
        seen += got
    return seen


def test_the_process_end_to_end() -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "cosmiq.remote._worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    try:
        ready = json.loads(process.stdout.readline())
        assert ready["type"] == "ready"
        process.stdin.write(
            json.dumps({"type": "job", "job_id": "a", "job": job(shots=2, seed=4)}) + "\n"
        )
        process.stdin.flush()
        answer = json.loads(process.stdout.readline())
        assert (answer["type"], answer["job_id"]) == ("result", "a")
        slow = job(noise="device", trajectories=200_000)  # seconds of work
        process.stdin.write(json.dumps({"type": "job", "job_id": "b", "job": slow}) + "\n")
        process.stdin.flush()
        _stderr_until(process, "job b: running")  # it's in execute now: no timing guess
        process.send_signal(signal.SIGINT)
        answer = json.loads(process.stdout.readline())
        rest = ""
        try:
            code: int | None = process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            code = None
        else:
            rest = process.stderr.read() if process.stderr is not None else ""
        found = (answer["type"], answer["job_id"], answer.get("code"), code)
        shown = {k: v for k, v in answer.items() if k != "result"}
        assert found == ("error", "b", "interrupted", 130), (shown, rest)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()


def test_the_idle_process_ends_with_130_on_sigint() -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "cosmiq.remote._worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    try:
        assert json.loads(process.stdout.readline())["type"] == "ready"
        _stderr_until(process, "ready: cosmiq")
        process.send_signal(signal.SIGINT)  # it's waiting on stdin
        assert process.wait(timeout=60) == 130
        rest = process.stderr.read() if process.stderr is not None else ""
        assert "Traceback" not in rest
        assert "interrupted" in rest
        assert process.stdout.read() == ""
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
