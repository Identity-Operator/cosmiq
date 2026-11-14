"""A runtime's child process (contracts R4.2-R4.5):

    python -m cosmiq.runtime._entry <module>:<qualname> --cfg <run_dir>/cfg.json --run-dir <run_dir>

It keeps the original stdout for events and sends fds 1 and 2 (prints, warnings, tracebacks) to
`<run_dir>/log.txt`, puts `<run_dir>/code` first on `sys.path`, imports the function and calls it
with the cfg. Its exit code and `status` event:

| The function | Exit | Status |
| --- | --- | --- |
| returned, no stop asked for | 0 | completed |
| returned after a stop was asked for (it caught `Stopped`) | 130 | stopped |
| raised a `RefusedError` (its code in the event) | 2 | failed |
| raised anything else | 1 | failed |
| raised `Stopped` or KeyboardInterrupt | 130 | stopped |

In a rehearsal (7a-2), a `rehearsal` event follows `start`, and an emulator call that bypassed
a refusal anywhere in the run ends it `failed`, exit 2, with REHEARSAL_UNVERIFIED (H5), whatever
the function did.

Before the `status` event it lets the uploader finish (10 s at most). A process killed, or one
that ends with no `status` event, is `lost` to the parent. On a box (a remote run, 7b), `run`
hands over to `_box.run`: the same function, statuses and exit codes, with the site's uploader,
events and end budget.

**SIGINT, outside `steps()`'s window:** from the interpreter's start (`cosmiq._entry.guard`
holds it until `main()` runs) to the end, a SIGINT asks the run to stop. While the function (and
its module's import) runs, it's also a KeyboardInterrupt, as Python's own; before and after, the
process goes on to report `stopped`. Inside the window, `steps()`'s own handler stands in."""

import argparse
import contextlib
import importlib
import json
import os
import platform
import signal
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from cosmiq import _entry as _early
from cosmiq._version import __version__
from cosmiq.runtime import _context, _env, _rehearse, _store
from cosmiq.runtime._checkpoint import write_bytes
from cosmiq.runtime._errors import RefusedError
from cosmiq.runtime._events import Events
from cosmiq.runtime._local import Runtime

MAX_RESULT = 1024 * 1024
CLOSE_TIMEOUT = 10.0
MAX_MESSAGE = 200
"""Characters of an error's message kept in the `status` event (the log has it whole)."""

_calling = [False]
"""True while the user's module is imported and its function runs."""


def _on_sigint(signum: int, frame: object) -> None:
    """A SIGINT outside `steps()`'s window: the run is asked to stop, and, while the user's code
    runs, interrupted (Python's KeyboardInterrupt). Elsewhere it's otherwise ignored, so the
    process still reports its status."""
    process = _context.installed()
    if process is not None:
        process.request_stop()
    else:  # before run() installs it: held, as during the imports, and turned into a stop (m19)
        _early.held.append(signum)
        _early.held_at.append(time.monotonic())
    if _calling[0]:
        raise KeyboardInterrupt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cosmiq.runtime._entry")
    parser.add_argument("entry")
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    # Installed even when this process started with SIGINT ignored (a background job's).
    previous = signal.signal(signal.SIGINT, _on_sigint)
    events_fd = os.dup(1)
    log_fd = os.open(run_dir / "log.txt", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    os.close(log_fd)
    try:
        return run(args.entry, Path(args.cfg), run_dir, events_fd)
    finally:
        os.close(events_fd)
        signal.signal(signal.SIGINT, previous)


def run(entry: str, cfg: Path, run_dir: Path, events_fd: int | None) -> int:
    """Run the function as a runtime, its events to `events_fd`; the exit code. A remote run on
    its box (`COSMIQ_RUNTIME=box`) runs as `_box.run` has it (7b)."""
    if _env.in_box():
        from cosmiq.runtime import _box  # lazily: it imports this module

        return _box.run(entry, cfg, run_dir, events_fd)
    events = Events(events_fd)
    store = run_dir / _context.CKPT_DIR
    store.mkdir(parents=True, exist_ok=True)
    _store.cleanup(store)
    committer = _store.LocalCommitter(store, events)
    process = _context.Process(run_dir, events, committer)
    _context.install(process)
    if _early.held:  # a SIGINT before this entry took over (during the imports)
        process.stop_requested = True
        _early.held.clear()
        _early.held_at.clear()
    code_dir = str(run_dir / "code")
    sys.path.insert(0, code_dir)
    _rehearse.reset()
    try:
        resume = _resume_record(run_dir)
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
            },
        )
        for fallback in resume.get("fallbacks", []):
            fields = {key: fallback.get(key) for key in ("run_dir", "step", "code")}
            events.emit("checkpoint_fallback", fields)
        events.start_flusher()
        status, exit_code, code, message = _call(entry, cfg, run_dir, process)
        return _finish(process, committer, status, exit_code, code, message)
    finally:
        with contextlib.suppress(ValueError):  # the function may have taken it off itself
            sys.path.remove(code_dir)
        _context.reset()
        _rehearse.reset()


def _resume_record(run_dir: Path) -> dict[str, Any]:
    """The parent's resume.json (R2.6) when this run resumes, else {}."""
    if _env.resume_checkpoint() is None:
        return {}
    try:
        record = json.loads((run_dir / "resume.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _call(
    entry: str, cfg: Path, run_dir: Path, process: _context.Process
) -> tuple[str, int, str | None, str | None]:
    """Call the function: (status, exit code, refusal code, message)."""
    try:
        value = json.loads(cfg.read_text(encoding="utf-8"))
        _rehearse.announce(process.events)
        _calling[0] = True
        try:
            function = _resolve(entry)
            result = function(value)
        finally:
            _calling[0] = False
        _write_result(run_dir, result)
    except KeyboardInterrupt:  # Stopped too
        return "stopped", 130, None, None
    except RefusedError as error:
        traceback.print_exc()
        return "failed", 2, error.code, _short(str(error))
    except BaseException as error:  # SystemExit too: the function didn't return
        traceback.print_exc()
        return "failed", 1, None, _short(f"{type(error).__name__}: {error}")
    if process.stop_requested:
        return "stopped", 130, None, None
    return "completed", 0, None, None


def _short(message: str) -> str:
    return message if len(message) <= MAX_MESSAGE else message[: MAX_MESSAGE - 3] + "..."


def _resolve(entry: str) -> Callable[[Any], Any]:
    module, _, qualname = entry.partition(":")
    found: object = importlib.import_module(module)
    for part in qualname.split("."):
        found = getattr(found, part, None)
    if isinstance(found, Runtime):
        function: Callable[[Any], Any] = found.function
        return function
    if callable(found):
        return found
    raise RefusedError("NOT_A_MODULE", f"{entry} isn't a function of the package")


def _write_result(run_dir: Path, result: object) -> None:
    try:
        text = json.dumps(result, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise RefusedError("NOT_JSON", f"the result isn't JSON: {error}") from None
    if len(text) > MAX_RESULT:
        raise RefusedError(
            "TOO_LARGE", f"the result is {len(text)} bytes as JSON; at most {MAX_RESULT}"
        )
    write_bytes(run_dir / "result.json", text.encode("ascii"))


def _finish(
    process: _context.Process,
    committer: _store.LocalCommitter,
    status: str,
    exit_code: int,
    code: str | None,
    message: str | None,
) -> int:
    """The uploader's last commits, then the `status` event (R4.5); the exit code. A SIGINT now
    changes nothing (`_on_sigint`): the function is done, and the parent gets its status. In a
    rehearsal, any bypass ends the run `failed` with REHEARSAL_UNVERIFIED (H5's end check)."""
    process.close(CLOSE_TIMEOUT)
    count = _env.bypass_count()
    process.note_unverified(count)
    if count > 0 and _rehearse.active() is not None:
        if code != "REHEARSAL_UNVERIFIED":
            message = _short(str(_rehearse.unverified(count)))
        status, exit_code, code = "failed", 2, "REHEARSAL_UNVERIFIED"
    committed = [record.step for record in committer.committed()]
    process.events.emit(
        "status",
        {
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
        },
    )
    return exit_code


if __name__ == "__main__":  # pragma: no cover (run as a process: tests/runtime/test_local.py)
    sys.exit(main())
