"""`@cq.runtime(...)` and `train.local(cfg)` (contracts R4, R2.6's parent side).

`train.local` packs the function's source as a remote run would ship it, unpacks it into
`<run_dir>/code/`, and runs it in a fresh child process (`python -m cosmiq.runtime._entry`),
whose events it copies to `<run_dir>/events.jsonl`. It ends with `<run_dir>/status.json`. With
`resume_from=`, it picks the newest committed checkpoint of that run (or of the runs it resumed
from) that verifies, and the child restores it before its first step. With `rehearse=`, the run
is a rehearsal against the virtual QPU (7a-2, `_rehearse`)."""

import dataclasses
import functools
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Generic, ParamSpec, TypeVar, cast

from cosmiq._errors import FormatError
from cosmiq.runtime import _checkpoint, _env, _pack, _rehearse, _store
from cosmiq.runtime._checkpoint import Checkpoint
from cosmiq.runtime._errors import RefusedError
from cosmiq.runtime._manifest import ImageManifest
from cosmiq.runtime._rehearse import Rehearsal
from cosmiq.runtime._uploader import CommitRecord

if TYPE_CHECKING:
    from cosmiq.remote import RemoteSession, TargetStatus
    from cosmiq.runtime._remote import RemoteRun

P = ParamSpec("P")
R = TypeVar("R")

TARGETS = ("emu:gpu",)
"""The targets a runtime takes in v1."""
MAX_CFG = 64 * 1024
GRACE = 110.0
"""Seconds the parent waits for the child after a first Ctrl+C, before SIGKILL (`lost`)."""
POLL = 0.1
SECRET = re.compile(
    "TOKEN|KEY|SECRET|PASSWORD|PASSWD|AUTH|CREDENTIAL|COOKIE|PRIVATE|(^|_)PASS($|_)",
    re.IGNORECASE,
)
"""Environment names the child doesn't get (R4.2, widened after the code audit)."""
CREDENTIALED_URL = re.compile(r"://[^/?#\s@]+@")
"""A value holding a URL with credentials in it (`scheme://user:password@host`, or a token as
the user): the child doesn't get the variable. It starts at the literal `://`, so it's linear in
the value's length (a leading scheme pattern rescanned from every position: m18)."""


class _NoDeps:
    def __repr__(self) -> str:
        return "<no deps>"


_NO_DEPS: Any = _NoDeps()


def runtime(
    target: str = "emu:gpu",
    *,
    max_minutes: int,
    include: Sequence[str] = (),
    deps: object = _NO_DEPS,
) -> Callable[[Callable[P, R]], "Runtime[P, R]"]:
    """Make a module-level training function a runtime, shipped as source:

        @cq.runtime(target="emu:gpu", max_minutes=60, include=["mymodels"])
        def train(cfg): ...

    - `target`: "emu:gpu", the only one in v1 (NOT_IN_V1 otherwise);
    - `max_minutes`: the longest the run may take;
    - `include`: directories (their `.py` files) and files to ship with the function's own file,
      relative to its root (the directory its top-level package is in).
    - `deps=` is refused (NO_DEPS_IN_V1): a runtime's image is fixed.

    `train(cfg)` calls the function as it is; `train.local(cfg)` runs it as a runtime, here."""
    if deps is not _NO_DEPS:
        raise RefusedError(
            "NO_DEPS_IN_V1", "a runtime runs on a fixed image: v1 installs no packages (deps=)"
        )
    if target not in TARGETS:
        raise RefusedError(
            "NOT_IN_V1", f"target {target!r}: a runtime runs on 'emu:gpu' only in v1"
        )
    if isinstance(max_minutes, bool) or not isinstance(max_minutes, int) or max_minutes < 1:
        raise FormatError(f"max_minutes is a whole number of minutes >= 1, not {max_minutes!r}")
    if isinstance(include, str) or not all(isinstance(item, str) for item in include):
        raise FormatError(f"include is a list of paths (str), not {include!r}")
    paths = tuple(include)

    def wrap(function: Callable[P, R]) -> "Runtime[P, R]":
        return Runtime(function, target, max_minutes, paths)

    return wrap


class Runtime(Generic[P, R]):
    """A training function made a runtime: call it as the function, or `.local(cfg)`."""

    def __init__(
        self, function: Callable[P, R], target: str, max_minutes: int, include: tuple[str, ...]
    ) -> None:
        _check_function(function)
        self.function = function
        self.target = target
        self.max_minutes = max_minutes
        self.include = include
        functools.update_wrapper(self, function)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self.function(*args, **kwargs)

    def local(
        self,
        cfg: object,
        *,
        run_dir: str | os.PathLike[str] | None = None,
        resume_from: str | os.PathLike[str] | None = None,
        rehearse: str | None = None,
        rehearse_seed: int | None = None,
        rehearse_snapshot: "TargetStatus | str | os.PathLike[str] | None" = None,
    ) -> "LocalRun":
        """Run the function as a runtime in a fresh local process, from its packed source, with
        `cfg` (JSON, at most 64 KiB) as its argument. Blocks until it ends; Ctrl+C asks it to
        stop at its next step boundary (a second one stops it at once).

        - `run_dir`: where the run's files go (default: a new temporary directory);
        - `resume_from`: a stopped or lost run's directory, to go on from its last committed
          checkpoint;
        - `rehearse`: a `vqpu:*` target, to rehearse the run against the virtual QPU (see
          "Practice runs before the virtual QPU" in the runtime guide): its
          `cq.remote.session(rehearse)` jobs run here, each checked as the site checks it and
          booked with the site's projected seconds; no job leaves this machine, and nothing is
          priced. `LocalRun.rehearsal` holds the report;
        - `rehearse_seed`: the root seed of the jobs' shots, an int in [0, 2**63) (default:
          drawn, and recorded in the report);
        - `rehearse_snapshot`: the target's numbers: None fetches them (one `GET /v1/targets`),
          or a `cq.remote.TargetStatus`, or a snapshot file (a run's `rehearsal-snapshot.json`).

        ALREADY_ON_A_BOX inside a runtime; REHEARSAL_TARGET, REHEARSAL_SNAPSHOT, and NOT_IN_V1
        for `rehearse=` with `resume_from=`."""
        if _env.in_runtime():
            raise RefusedError(
                "ALREADY_ON_A_BOX", "train.local inside a runtime: a runtime doesn't start another"
            )
        _rehearse.check(rehearse, rehearse_seed, rehearse_snapshot, resume_from)
        return _run(self, cfg, run_dir, resume_from, rehearse, rehearse_seed, rehearse_snapshot)

    def submit(
        self,
        cfg: object,
        *,
        session: "RemoteSession | None" = None,
        tier: str | None = None,
        idempotency_key: str | None = None,
        api_key: str | None = None,
        url: str | None = None,
        rehearse: object = None,
        resume_from: object = None,
    ) -> "RemoteRun":
        """Run the function on your own GPU box (see the runtime guide): pack its source
        against the site's pinned image, upload it, and queue the run, with `cfg` (a JSON object,
        at most 64 KiB). Returns at once, with the run `queued`; it prints the run's id.

        - `session`: a `cq.remote.session("emu:gpu", ..., keep=True)` of yours to run in (it
          stays yours: the run never ends it); default: the site opens one for the run and
          ends it with the run;
        - `tier`: the GPU tier of the session the site opens (not with `session=`);
        - `idempotency_key`: 8-128 characters of [A-Za-z0-9_-], so the same call after a crash
          gives the same run;
        - `api_key`, `url`: as `cq.remote.session`'s.

        ALREADY_ON_A_BOX on a box; NOT_IN_V1 for `rehearse=` and `resume_from=` (use
        `run.resume()`); NOT_JSON for a cfg that isn't an object; IMAGE_UNPINNED when the site has
        no pinned image; the packer's codes;
        the site's (PLAN_LIMIT, SESSION_TOO_SHORT, QUOTA, IMAGE_CHANGED, ...)."""
        from cosmiq.runtime import _remote  # lazily: the remote client is heavy to import

        return _remote.submit(
            self,
            cfg,
            session=session,
            tier=tier,
            idempotency_key=idempotency_key,
            api_key=api_key,
            url=url,
            rehearse=rehearse,
            resume_from=resume_from,
        )


def _check_function(function: object) -> None:
    qualname = getattr(function, "__qualname__", None)
    module = sys.modules.get(str(getattr(function, "__module__", None)))
    file = getattr(module, "__file__", None)
    if not callable(function) or not isinstance(qualname, str):
        raise RefusedError("NOT_A_MODULE", f"{function!r} isn't a function")
    if "<locals>" in qualname:
        raise RefusedError(
            "NOT_A_MODULE",
            f"{qualname} is defined inside a function: a runtime runs a module-level function",
        )
    if not isinstance(file, str) or not file.endswith(".py"):
        raise RefusedError(
            "NOT_A_MODULE",
            f"{qualname} isn't in a .py file (a notebook or the REPL): a runtime ships source",
        )


@dataclass(frozen=True)
class LocalRun:
    """How a `train.local` run ended.

    - `status`: "completed", "stopped" (Ctrl+C or a stop), "failed" (the function raised) or
      "lost" (the process ended without a status: killed, crashed);
    - `exit_code`: the child's (0, 130 stopped, 2 a refusal, 1 another error; < 0 a signal);
    - `result`: what the function returned (JSON), or None;
    - `run_dir`: its files (code/, cfg.json, events.jsonl, log.txt, status.json, .ckpt/);
    - `events`: the events, in order;
    - `unverified`: True when an emulator call bypassed a refusal in the run;
    - `rehearsal`: a rehearsal's report (`rehearse=`), else None."""

    status: str
    exit_code: int
    result: Any
    run_dir: Path
    events: tuple[dict[str, Any], ...]
    unverified: bool
    rehearsal: Rehearsal | None = None

    def checkpoint(self) -> Checkpoint | None:
        """The run's latest committed checkpoint, decoded on the CPU; None when it has none.
        CHECKPOINT_SHA256 when the file doesn't match its marker."""
        records = _store.markers(self.run_dir / ".ckpt")
        if not records:
            return None
        return _checkpoint.decode(_verified(self.run_dir, records[-1]))


def _verified(run_dir: Path, record: CommitRecord) -> bytes:
    data = _checkpoint.read(run_dir / ".ckpt" / _store.checkpoint_name(record.step))
    if len(data) != record.nbytes or hashlib.sha256(data).hexdigest() != record.sha256:
        raise RefusedError(
            "CHECKPOINT_SHA256",
            f"{run_dir}'s checkpoint at step {record.step} doesn't match its commit marker",
        )
    return data


def _cfg_text(cfg: object) -> str:
    try:
        text = json.dumps(cfg, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise RefusedError("NOT_JSON", f"cfg isn't JSON: {error}") from None
    if len(text) > MAX_CFG:
        raise RefusedError("TOO_LARGE", f"cfg is {len(text)} bytes as JSON; at most {MAX_CFG}")
    return text


def _new_run_dir(run_dir: str | os.PathLike[str] | None) -> Path:
    if run_dir is None:
        return Path(tempfile.mkdtemp(prefix="cosmiq-run-"))
    path = Path(os.path.abspath(run_dir))
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FormatError(f"run_dir {path} isn't an empty directory: each run needs its own")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _run(
    runtime: Runtime[..., Any],
    cfg: object,
    run_dir: str | os.PathLike[str] | None,
    resume_from: str | os.PathLike[str] | None,
    rehearse: str | None = None,
    rehearse_seed: int | None = None,
    rehearse_snapshot: object = None,
) -> "LocalRun":
    text = _cfg_text(cfg)
    plan = None
    if rehearse is not None:
        plan = _rehearse.prepare(rehearse, rehearse_seed, rehearse_snapshot)
    resume = pick(Path(os.path.abspath(resume_from))) if resume_from is not None else None
    package = _pack.pack(runtime.function, runtime.include, ImageManifest.local())
    _pack.listing(package, sys.stderr)
    directory = _new_run_dir(run_dir)
    _pack.unpack(package.data, directory / "code")
    (directory / "cfg.json").write_text(text, encoding="utf-8")
    env = child_env(directory)
    if resume is not None:
        source = resume.pop("path")
        shutil.copyfile(source, directory / "resume.ckpt")
        _checkpoint.write_bytes(directory / "resume.json", json.dumps(resume).encode("utf-8"))
        env[_env.RESUME] = str(directory / "resume.ckpt")
    if plan is None:
        return _supervise(directory, package.entry, env)
    _rehearse.start(plan, directory, env)
    run = _supervise(directory, package.entry, env)
    report = _rehearse.finish(plan, directory, run.status, run.events)
    return dataclasses.replace(run, rehearsal=report)


def child_env(directory: Path) -> dict[str, str]:
    """The child's environment (R4.2): this one, less secret-looking names, values holding a
    URL with credentials, PYTHONPATH, and the runtime's own `COSMIQ_RESUME` and
    `COSMIQ_REHEARSE*`."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not SECRET.search(name)
        and not CREDENTIALED_URL.search(value)
        and name not in ("PYTHONPATH", _env.RESUME)
        and not name.startswith(_env.REHEARSE)
    }
    env[_env.RUNTIME] = "local"
    env[_env.RUNTIME_DIR] = str(directory)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


# --- resume (R2.6) ---------------------------------------------------------------------------


def _status_of(run_dir: Path) -> object:
    try:
        return json.loads((run_dir / "status.json").read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError, AttributeError):
        return None


def _resumed_from(run_dir: Path) -> Path | None:
    try:
        source = json.loads((run_dir / "resume.json").read_text(encoding="utf-8"))["from"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return Path(source) if isinstance(source, str) else None


def _problem(run_dir: Path, record: CommitRecord) -> str | None:
    """Why a committed checkpoint can't be resumed from (a code), or None when it verifies."""
    try:
        _checkpoint.decode(_verified(run_dir, record))
    except FileNotFoundError:
        return "CHECKPOINT_TRUNCATED"
    except RefusedError as error:
        return error.code
    except Exception:  # anything else a malformed file raises: not a checkpoint to resume from
        return "CHECKPOINT_HEADER"
    return None


def pick(source: Path) -> dict[str, Any]:
    """The checkpoint a resume from `source` starts from: the newest committed one that
    verifies (re-hashed against its marker, decoded), in `source`, else in the run it resumed
    from, and so on. RESUME_COMPLETED for a completed run; CHECKPOINT_NONE when nothing
    verifies. Returns resume.json's fields, plus "path"."""
    if _status_of(source) == "completed":
        raise RefusedError("RESUME_COMPLETED", f"{source} completed; a completed run isn't resumed")
    fallbacks: list[dict[str, Any]] = []
    seen: set[Path] = set()
    here: Path | None = source
    while here is not None and here not in seen:
        seen.add(here)
        for record in reversed(_store.markers(here / ".ckpt")):
            code = _problem(here, record)
            if code is None:
                return {
                    "from": str(source),
                    "step": record.step,
                    "sha256": record.sha256,
                    "fallbacks": fallbacks,
                    "path": here / ".ckpt" / _store.checkpoint_name(record.step),
                }
            fallbacks.append({"run_dir": str(here), "step": record.step, "code": code})
        here = _resumed_from(here)
    tried = "; ".join(f"{f['run_dir']} step {f['step']}: {f['code']}" for f in fallbacks)
    raise RefusedError(
        "CHECKPOINT_NONE",
        f"no committed checkpoint of {source} or the runs it resumed from verifies"
        + (f" ({tried})" if tried else ""),
    )


# --- the child -------------------------------------------------------------------------------


class _Waiter:
    """Waits for the child (R4.6). Its SIGINT handler (main thread only): the first gives the
    child 110 s to stop, then SIGKILL; each later one is forwarded to the child."""

    def __init__(self, child: "subprocess.Popen[bytes]") -> None:
        self.child = child
        self.deadline: float | None = None

    def on_sigint(self, signum: int, frame: object) -> None:
        if self.deadline is None:
            self.deadline = time.monotonic() + GRACE
        else:
            self.child.send_signal(signal.SIGINT)

    def wait(self) -> int:
        main = threading.current_thread() is threading.main_thread()
        previous = signal.signal(signal.SIGINT, self.on_sigint) if main else None
        try:
            while True:
                try:
                    return self.child.wait(timeout=POLL)
                except subprocess.TimeoutExpired:
                    if self.deadline is not None and time.monotonic() >= self.deadline:
                        self.child.kill()
                        return self.child.wait()
        finally:
            if main:
                signal.signal(signal.SIGINT, previous if previous is not None else signal.SIG_DFL)


def _copy_events(stream: IO[bytes], path: Path, events: list[dict[str, Any]]) -> None:
    with stream, path.open("ab") as out:
        for raw in stream:
            out.write(raw)
            out.flush()
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if isinstance(event, dict):
                events.append(event)


def _supervise(directory: Path, entry: str, env: Mapping[str, str]) -> "LocalRun":
    command = [
        sys.executable,
        "-P",  # nothing of the package's on sys.path while cosmiq and torch import
        "-m",
        "cosmiq.runtime._entry",
        entry,
        "--cfg",
        str(directory / "cfg.json"),
        "--run-dir",
        str(directory),
    ]
    events: list[dict[str, Any]] = []
    child = subprocess.Popen(  # noqa: S603 (this interpreter, cosmiq's own entry)
        command,
        cwd=directory / "code",
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
    )
    stream = cast(IO[bytes], child.stdout)  # a pipe: stdout=PIPE
    reader = threading.Thread(
        target=_copy_events, args=(stream, directory / "events.jsonl", events), daemon=True
    )
    reader.start()
    code = _Waiter(child).wait()
    reader.join()
    return _outcome(directory, code, events)


def _outcome(directory: Path, code: int, events: list[dict[str, Any]]) -> "LocalRun":
    statuses = [event for event in events if event.get("type") == "status"]
    last = statuses[-1] if statuses else {}
    status = str(last.get("status")) if statuses and code >= 0 else "lost"
    unverified = bool(last.get("unverified")) or any(e.get("type") == "unverified" for e in events)
    result = None
    result_path = directory / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
    record = {
        "status": status,
        "exit_code": code,
        "code": last.get("code"),
        "final_commit": last.get("final_commit"),
        "unverified": unverified,
    }
    _checkpoint.write_bytes(directory / "status.json", json.dumps(record).encode("utf-8"))
    return LocalRun(status, code, result, directory, tuple(events), unverified)
