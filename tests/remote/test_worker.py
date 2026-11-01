"""The job process, `python -m cosmiq.remote._worker` (contracts §5): newline JSON on stdin
and stdout, the ready line first, one answer per job, logs on stderr, and SIGINT ending the
job in hand as `interrupted`."""

import io
import json
import os
import signal
import subprocess
import sys
import time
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
    def interrupted(job: Any) -> Any:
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
        slow = job(noise="device", trajectories=50_000)  # long enough to be interrupted
        process.stdin.write(json.dumps({"type": "job", "job_id": "b", "job": slow}) + "\n")
        process.stdin.flush()
        time.sleep(1.5)
        process.send_signal(signal.SIGINT)
        answer = json.loads(process.stdout.readline())
        assert (answer["type"], answer["job_id"], answer["code"]) == ("error", "b", "interrupted")
        assert process.wait(timeout=30) == 130
        logs = process.stderr.read() if process.stderr is not None else ""
        assert "job a: running" in logs
        assert "job b: interrupted" in logs
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
