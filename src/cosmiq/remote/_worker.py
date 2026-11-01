"""The box's job process (contracts §5): `python -m cosmiq.remote._worker [--target emu:gpu]`.

One long-lived child per box, with torch and cosmiq imported once. It speaks newline-delimited
JSON: stdin carries the parent's jobs, stdout the protocol only (anything else that writes to
stdout, C code included, lands on stderr), and logs go to stderr.

- At start: `{"type": "ready", "cosmiq", "torch", "device"}`. `device` is "cuda:0" when CUDA is
  available and the box's target is `emu:gpu` (`--target`; without it, whenever CUDA is
  available), else "cpu". Each job then runs on "cuda:0" when CUDA is available and its own
  target is `emu:gpu`, else on the CPU.
- For each `{"type": "job", "job_id", "job"}`: one answer, `{"type": "result", "job_id",
  "result"}` or `{"type": "error", "job_id", "code", "message", "details"}`, from `execute`.
  One job at a time: the parent writes the next only after the answer.
- SIGINT (the parent's cancel, timeout or wind-down) answers `interrupted` for the job in hand
  and ends the process; the parent starts a new one.
"""

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from typing import IO, Any

MAX_LINE = 2**20 + 2**16
"""Bytes of one line from the parent: a job (1 MiB) and its envelope."""

log = logging.getLogger("cosmiq.remote.worker")


def main(
    argv: Sequence[str] | None = None,
    stdin: IO[bytes] | None = None,
    stdout: IO[str] | None = None,
) -> int:
    """Serve jobs until stdin closes (0) or a signal stops the job in hand (130). Without
    `stdout`, as a process: the protocol takes the real stdout, and logs go to stderr."""
    parser = argparse.ArgumentParser(prog="python -m cosmiq.remote._worker")
    parser.add_argument("--target", choices=["emu:cpu", "emu:gpu"], default=None)
    args = parser.parse_args(argv)
    own = stdout is None
    protocol = _protocol() if stdout is None else stdout
    try:
        return _serve(args.target, sys.stdin.buffer if stdin is None else stdin, protocol)
    finally:
        if own:
            protocol.close()


def _protocol() -> IO[str]:
    """The real stdout, for the protocol alone: fd 1 then points at stderr, so whatever else
    writes to stdout (print, C code) lands there, and logging goes to stderr."""
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s: %(message)s"
    )
    return protocol


def _serve(target: str | None, source: IO[bytes], stdout: IO[str]) -> int:
    import torch

    import cosmiq
    from cosmiq.remote._execute import execute

    cuda = torch.cuda.is_available()
    device = "cuda:0" if cuda and target in ("emu:gpu", None) else "cpu"
    _write(
        stdout,
        {
            "type": "ready",
            "cosmiq": cosmiq.__version__,
            "torch": str(torch.__version__),
            "device": device,
        },
    )
    log.info("ready: cosmiq %s, torch %s, %s", cosmiq.__version__, torch.__version__, device)
    while True:
        line = source.readline(MAX_LINE + 1)
        if not line:
            return 0
        if len(line) > MAX_LINE and not line.endswith(b"\n"):
            while line and not line.endswith(b"\n"):  # the rest of the long line
                line = source.readline(MAX_LINE + 1)
            _write(stdout, _error(None, "invalid_job", f"a line is longer than {MAX_LINE} bytes"))
            continue
        job_id, job = _message(line)
        if job is None:
            _write(
                stdout, _error(job_id, "invalid_job", 'expected {"type": "job", "job_id", "job"}')
            )
            continue
        log.info("job %s: running", job_id)
        try:
            answer = execute(job)
        except KeyboardInterrupt:
            log.info("job %s: interrupted", job_id)
            _write(stdout, _error(job_id, "interrupted", "the job was interrupted"))
            return 130
        if "error" in answer:
            error = answer["error"]
            log.info("job %s: %s", job_id, error["code"])
            _write(
                stdout,
                {
                    "type": "error",
                    "job_id": job_id,
                    "code": error["code"],
                    "message": error["message"],
                    "details": error["details"],
                },
            )
        else:
            log.info("job %s: done in %.3f s", job_id, answer["run_seconds"])
            _write(stdout, {"type": "result", "job_id": job_id, "result": answer})


def _message(line: bytes) -> tuple[str | None, Any]:
    """(job_id, job) of a job line; job is None when the line isn't one."""
    try:
        message = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, None
    if not isinstance(message, dict):
        return None, None
    job_id = message.get("job_id")
    job_id = job_id if isinstance(job_id, str) else None
    if message.get("type") != "job" or job_id is None or not isinstance(message.get("job"), dict):
        return job_id, None
    return job_id, message["job"]


def _error(job_id: str | None, code: str, message: str) -> dict[str, Any]:
    return {"type": "error", "job_id": job_id, "code": code, "message": message, "details": {}}


def _write(stdout: IO[str], message: dict[str, Any]) -> None:
    stdout.write(
        json.dumps(message, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    stdout.flush()


if __name__ == "__main__":  # pragma: no cover (run as a process: tests/remote/test_worker.py)
    sys.exit(main())
