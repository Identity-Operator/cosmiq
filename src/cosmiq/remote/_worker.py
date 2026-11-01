"""The box's job process (contracts §5; Stage 5 §A6): `python -m cosmiq.remote._worker
[--target emu:gpu] [--once | --prespawn]`.

One long-lived child per box, with torch and cosmiq imported once. It speaks newline-delimited
JSON: stdin carries the parent's jobs, stdout the protocol only (anything else that writes to
stdout, C code included, lands on stderr), and logs go to stderr.

- `--once`: after the ready line it reads one line, answers it, and exits with 0 (EOF before a
  job: 0 too). A fresh process per job, as the virtual QPU's pool runs them (D14).
- `--prespawn`: `--once`, with a tiny warm-up run (the emulator's first-call imports and
  set-up) before the ready line, so a parent can start it while it waits for a lease.

- At start: `{"type": "ready", "cosmiq", "torch", "device"}`. `device` is "cuda:0" when CUDA is
  available and the box's target is `emu:gpu` (`--target`; without it, whenever CUDA is
  available), else "cpu". Each job then runs on "cuda:0" when CUDA is available and its own
  target is `emu:gpu`, else on the CPU.
- For each `{"type": "job", "job_id", "job"}` (and, for a vQPU job, the site's `"lease": {"seed",
  "max_atoms"}`): one answer, `{"type": "result", "job_id", "result"}` or `{"type": "error",
  "job_id", "code", "message", "details"}`, from `execute(job, lease=lease)`.
  One job at a time: the parent writes the next only after the answer.
- SIGINT (the parent's cancel, timeout or wind-down) answers `interrupted` for the job in hand
  and ends the process with 130; between jobs it just ends it with 130. A line is written
  whole: SIGINT waits until it's out.
- A line that isn't a job (not JSON, nested too deeply, too long) is answered `invalid_job`.
- Between jobs, CUDA's cached memory goes back to the box (the user's other runs share it).
"""

import argparse
import contextlib
import json
import logging
import os
import signal
import sys
from collections.abc import Iterator, Sequence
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
    once = parser.add_mutually_exclusive_group()
    once.add_argument("--once", action="store_true", help="answer one job, then exit")
    once.add_argument(
        "--prespawn", action="store_true", help="--once, warmed up before the ready line"
    )
    args = parser.parse_args(argv)
    own = stdout is None
    protocol = _protocol() if stdout is None else stdout
    source = sys.stdin.buffer if stdin is None else stdin
    try:
        # SIGINT is Python's KeyboardInterrupt again from here (`cosmiq._entry` exited 130
        # before), so every path below answers it with 130.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        return _serve(
            args.target, source, protocol, once=args.once or args.prespawn, warm=args.prespawn
        )
    except KeyboardInterrupt:  # between jobs, or as a line went out: nothing to answer
        log.info("interrupted")
        return 130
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


def _serve(
    target: str | None,
    source: IO[bytes],
    stdout: IO[str],
    *,
    once: bool = False,
    warm: bool = False,
) -> int:
    import torch

    import cosmiq
    from cosmiq.remote._execute import execute

    if warm:
        _warm()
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
            if once:
                return 0
            continue
        job_id, job, lease = _message(line)
        if job is None:
            _write(
                stdout, _error(job_id, "invalid_job", 'expected {"type": "job", "job_id", "job"}')
            )
            if once:
                return 0
            continue
        try:
            log.info("job %s: running", job_id)
            answer = execute(job, lease=lease)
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
        if once:
            return 0
        if cuda:
            torch.cuda.empty_cache()


def _warm() -> None:
    """A tiny run, so the job's own run finds the emulator's imports and set-up done: one atom
    on cosmiq-ref-1 under `noise="hardware"`, samples-only, a fixed seed (nothing global moves)."""
    import torch

    import cosmiq as cq

    drive = cq.GlobalDrive(cq.constant(0.052, 1.0), cq.constant(0.052, 0.0))
    schedule = cq.Schedule.from_drive(cq.Register([(0.0, 0.0)]), cq.Drive(drive, None))
    with torch.no_grad():
        cq.Emulator(samples_only=True, precision="double", backend="torch-kron").run(
            schedule, shots=2, noise="hardware", seed=0, spec=cq.devices.get("cosmiq-ref-1")
        )
    log.info("warmed up")


def _message(line: bytes) -> tuple[str | None, Any, Any]:
    """(job_id, job, lease) of a job line; job is None when the line isn't one. The lease is
    passed to `execute` as it came (it checks it)."""
    try:
        message = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, None, None
    if not isinstance(message, dict):
        return None, None, None
    job_id = message.get("job_id")
    job_id = job_id if isinstance(job_id, str) else None
    if message.get("type") != "job" or job_id is None or not isinstance(message.get("job"), dict):
        return job_id, None, None
    return job_id, message["job"], message.get("lease")


def _error(job_id: str | None, code: str, message: str) -> dict[str, Any]:
    return {"type": "error", "job_id": job_id, "code": code, "message": message, "details": {}}


def _write(stdout: IO[str], message: dict[str, Any]) -> None:
    """One protocol line, in one write, flushed, with SIGINT held off until it's out."""
    line = json.dumps(message, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _whole():
        stdout.write(line)
        stdout.flush()


@contextlib.contextmanager
def _whole() -> Iterator[None]:
    """SIGINT held while a line goes out, then raised: a handler that only records it stands
    in meanwhile (a write it interrupts resumes, PEP 475), so neither the line nor the
    restoring of the handler can be cut short."""
    held: list[int] = []

    def hold(signum: int, frame: object) -> None:
        held.append(signum)

    previous = signal.signal(signal.SIGINT, hold)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if held:
        raise KeyboardInterrupt


if __name__ == "__main__":  # pragma: no cover (run as a process: tests/remote/test_worker.py)
    sys.exit(main())
