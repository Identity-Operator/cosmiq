"""Rehearsal (7a-2 contracts; docs/runtime.md, "Rehearsal"): `train.local(cfg, rehearse=target)`
runs the function as a local runtime in which `cq.remote.session(target)` is a
`RehearsalSession`. Each of its jobs is checked against the site's modelled rules (the job's
own rules, the site's caps of 256 rows and 100,000 shots x rows, and the target's atom cap),
booked with the site's projected seconds, and run at once on this machine along the pool box's
own path (`execute` with a lease). No job leaves the machine, and nothing is priced.

- **The parent** checks the arguments, builds the snapshot (one `GET /v1/targets`, a supplied
  `TargetStatus`, or a snapshot file, each checked) and the root seed (given, or drawn), writes
  `rehearsal-snapshot.json`, and, after the child ends, `rehearsal.json` from the job log.
- **The child** opens `RehearsalSession`s through `cq.remote.session`'s hook (`_env`). Each
  booked job is a booking line of `rehearsal-jobs.jsonl` when it's booked, then its outcome
  line, each written with a single `os.write`.

The site's rules modelled are exactly these: the job's own rules (`dump_document`), the site's
request caps on a vQPU job (at most 256 rows, at most 100,000 shots x rows) and the target's atom
cap. No queue, window, credential, plan limit, wall-time limit, cancellation or money figure."""

import dataclasses
import json
import math
import os
import re
import secrets
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from cosmiq._errors import FormatError
from cosmiq._version import __version__
from cosmiq.emulator._noise import child_seed
from cosmiq.formats import _canonical
from cosmiq.formats import dumps as dump_document
from cosmiq.remote import RemoteError, RemoteJob, RemoteSession, TargetStatus, _http, _vqpu
from cosmiq.remote._budget import projected_seconds
from cosmiq.remote._build import Target
from cosmiq.remote._execute import execute
from cosmiq.remote._session import VQPU_TARGETS, _LocalTicket, _Ticket, digest_of
from cosmiq.runtime import _checkpoint, _env
from cosmiq.runtime._errors import RefusedError
from cosmiq.runtime._events import Events

SNAPSHOT_FORMAT = "cosmiq.rehearsal-snapshot/1"
REPORT_FORMAT = "cosmiq.rehearsal/1"
SNAPSHOT_FILE = _env.SNAPSHOT_FILE
JOBS_FILE = "rehearsal-jobs.jsonl"
REPORT_FILE = "rehearsal.json"
KEYS = ("format", "values", "snapshot_id", "source", "fetched_at", "url")
"""A snapshot file's keys, exactly (H2)."""
VALUES = ("target", "status", "calibration_id", "shot_rate_hz", "job_overhead_s", "max_atoms")
"""The snapshot's values, exactly: what a rehearsal reads of the target, nothing else."""
SOURCES = ("site", "supplied", "file")
MAX_ATOMS = 64
"""The site's cap on a target's `max_atoms` (its column's rule)."""
MAX_SEED = 2**63
SEED = re.compile(r"0|[1-9][0-9]{0,18}")
NOTICE = "no job leaves this machine, and nothing is priced"
BOOKED = "booked"
"""A job's outcome in its booking line, and after, if it was cut short while it ran."""
MAX_ROWS = 256
"""The site's cap on a vQPU job's rows (`validate.ts`, `MAX_VQPU_ROWS`)."""
MAX_SHOTS_TOTAL = 100_000
"""The site's cap on a vQPU job's shots x rows (`validate.ts`, `MAX_VQPU_SHOTS_TOTAL`)."""


# --- the snapshot (H2) -------------------------------------------------------------------------


@dataclass(frozen=True)
class Snapshot:
    """The target as a rehearsal sees it: H2's six checked values and where they came from."""

    target: str
    status: str
    calibration_id: str | None
    shot_rate_hz: float
    job_overhead_s: float
    max_atoms: int
    source: str
    fetched_at: str | None
    url: str | None

    @property
    def values(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in VALUES}

    @property
    def snapshot_id(self) -> str:
        """The digest of the values: the same numbers give the same id."""
        return _canonical.sha256(self.values)

    def report(self) -> dict[str, Any]:
        """What `rehearsal.json` holds of it (H3)."""
        return {
            "values": self.values,
            "snapshot_id": self.snapshot_id,
            "source": self.source,
            "fetched_at": self.fetched_at,
            "url": self.url,
        }

    def document(self) -> dict[str, Any]:
        """`rehearsal-snapshot.json`."""
        return {"format": SNAPSHOT_FORMAT, **self.report()}


def _refused(detail: str) -> RefusedError:
    return RefusedError("REHEARSAL_SNAPSHOT", detail)


def _number(values: Mapping[str, Any], name: str, *, least: str) -> float:
    value = values[name]
    rule = f"{name} is a finite number {least} 0"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _refused(f"{rule}, not {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise _refused(f"{rule}, not an integer of {len(str(value))} digits") from None
    if not math.isfinite(number) or (number <= 0 if least == ">" else number < 0):
        raise _refused(f"{rule}, not {value!r}")
    return number


def checked(values: Mapping[str, Any], target: str) -> dict[str, Any]:
    """H2's checks on the six values, for every source (the site's column rules): the values,
    their numbers as floats; REHEARSAL_SNAPSHOT otherwise."""
    if values["target"] != target:
        raise _refused(f"the snapshot is of {values['target']!r}, not of {target}")
    status = values["status"]
    if not isinstance(status, str) or status not in _vqpu.STATUSES:
        raise _refused(f"status is one of {', '.join(_vqpu.STATUSES)}, not {status!r}")
    calibration = values["calibration_id"]
    if calibration is not None and not isinstance(calibration, str):
        raise _refused(f"calibration_id is a string or null, not {calibration!r}")
    atoms = values["max_atoms"]
    if isinstance(atoms, bool) or not isinstance(atoms, int) or not 1 <= atoms <= MAX_ATOMS:
        raise _refused(f"max_atoms is a whole number from 1 to {MAX_ATOMS}, not {atoms!r}")
    return {
        "target": target,
        "status": status,
        "calibration_id": calibration,
        "shot_rate_hz": _number(values, "shot_rate_hz", least=">"),
        "job_overhead_s": _number(values, "job_overhead_s", least=">="),
        "max_atoms": atoms,
    }


def _of(
    values: Mapping[str, Any], source: str, fetched_at: str | None, url: str | None
) -> Snapshot:
    return Snapshot(**values, source=source, fetched_at=fetched_at, url=url)


def _status_values(status: TargetStatus) -> dict[str, Any]:
    return {
        "target": status.id,
        "status": status.status,
        "calibration_id": status.calibration_id,
        "shot_rate_hz": status.shot_rate_hz,
        "job_overhead_s": status.job_overhead_s,
        "max_atoms": status.max_atoms,
    }


def snapshot_of(given: object, target: str) -> Snapshot:
    """The snapshot of `target`: fetched (`given` None: one `GET /v1/targets`, its errors raised
    as `session()` raises them), a supplied `TargetStatus`, or a snapshot file's path."""
    if given is None:
        url = _http.resolve_url(None)
        client = _http.Client(url, _http.resolve_key(None))
        entry = _vqpu.target_entry(client.request("GET", "/v1/targets").data, target)
        fetched = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return _of(checked(_status_values(entry), target), "site", fetched, url)
    if isinstance(given, TargetStatus):
        return _of(checked(_status_values(given), target), "supplied", None, None)
    if isinstance(given, str | os.PathLike):
        _, values = read_file(Path(given), target)
        return _of(values, "file", None, None)
    raise _refused(
        "rehearse_snapshot is None (fetched), a cq.remote.TargetStatus or a snapshot file's "
        f"path, not a {type(given).__name__}"
    )


def read_file(path: Path, target: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A snapshot file, checked in H2's order (M2): JSON; exactly its keys, at both levels, with
    their types; the values' checks; its id the digest of its values. The document and the
    checked values; REHEARSAL_SNAPSHOT otherwise."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as error:
        raise _refused(f"{path} isn't a readable snapshot file: {error}") from None
    if not isinstance(doc, dict) or set(doc) != set(KEYS):
        raise _refused(f"{path}: a snapshot file's keys are exactly {', '.join(KEYS)}")
    values = doc["values"]
    if not isinstance(values, dict) or set(values) != set(VALUES):
        raise _refused(f"{path}: its values' keys are exactly {', '.join(VALUES)}")
    if (
        doc["format"] != SNAPSHOT_FORMAT
        or not isinstance(doc["snapshot_id"], str)
        or not isinstance(doc["source"], str)
        or doc["source"] not in SOURCES
        or not all(isinstance(doc[name], str | None) for name in ("fetched_at", "url"))
    ):
        raise _refused(
            f"{path}: format is {SNAPSHOT_FORMAT!r}, snapshot_id a string, source one of "
            f"{', '.join(SOURCES)}, and fetched_at and url strings or null"
        )
    found = checked(values, target)
    if doc["snapshot_id"] != _canonical.sha256(found):  # the values as the run uses them
        raise _refused(
            f"{path}: its snapshot_id isn't the digest of its values, so it doesn't name the "
            "numbers in it (were they edited?)"
        )
    return doc, found


# --- the parent ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """A rehearsal as the parent starts it: its target, snapshot and root seed."""

    target: str
    snapshot: Snapshot
    seed: int
    seed_source: str


def check(rehearse: object, seed: object, snapshot: object, resume_from: object) -> None:
    """`train.local`'s rehearsal arguments, before anything is read or sent (H6)."""
    if rehearse is None:
        if seed is not None or snapshot is not None:
            raise FormatError(
                "rehearse_seed= and rehearse_snapshot= go with rehearse=, the target to rehearse"
            )
        return
    if not isinstance(rehearse, str) or rehearse not in VQPU_TARGETS:
        targets = ", ".join(repr(t) for t in VQPU_TARGETS)
        raise RefusedError("REHEARSAL_TARGET", f"rehearse is one of {targets}, not {rehearse!r}")
    if resume_from is not None:
        raise RefusedError(
            "NOT_IN_V1",
            "rehearse= with resume_from=: a rehearsal's job counter and seeds aren't in its "
            "checkpoints, so a rehearsal always starts from the beginning",
        )
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < MAX_SEED
    ):
        raise FormatError(f"rehearse_seed is a whole number in [0, 2**63), or None, not {seed!r}")


def prepare(rehearse: str, seed: int | None, snapshot: object) -> Plan:
    """The snapshot (H2) and the root seed (H4): `seed`, or 63 bits drawn here."""
    found = snapshot_of(snapshot, rehearse)
    if seed is None:
        return Plan(rehearse, found, secrets.randbits(63), "drawn")
    return Plan(rehearse, found, seed, "given")


def _json(doc: object) -> bytes:
    return json.dumps(doc, indent=2, allow_nan=False).encode("ascii")


def start(plan: Plan, directory: Path, env: dict[str, str]) -> None:
    """The snapshot file, the child's environment, and the one line on stderr (H1)."""
    _checkpoint.write_bytes(directory / SNAPSHOT_FILE, _json(plan.snapshot.document()))
    env[_env.REHEARSE] = plan.target
    env[_env.REHEARSE_SEED] = str(plan.seed)
    print(
        f"rehearsing {plan.target} under {plan.snapshot.snapshot_id} (seed {plan.seed}): {NOTICE}",
        file=sys.stderr,
        flush=True,
    )


@dataclass(frozen=True)
class Rehearsal:
    """A rehearsal's report (`LocalRun.rehearsal`; also `<run_dir>/rehearsal.json`,
    `cosmiq.rehearsal/1`).

    - `target`, `snapshot` (its values, `snapshot_id`, `source`, `fetched_at`, `url`), `cosmiq`;
    - `seed` (a decimal string: pass it back as `rehearse_seed=` to repeat the run), and
      `seed_source`, "given" or "drawn";
    - `status`: "complete" (the run completed), "partial" (stopped, failed or lost), or
      "refused" (an emulator call bypassed a refusal: REHEARSAL_UNVERIFIED, its `code`);
    - `jobs`, `jobs_completed`, `jobs_failed` (every other outcome, a job cut short while it ran
      included), `shots` (shots * rows, summed) and
      `projected_seconds` (the site's formula, summed with `math.fsum`): over the jobs booked,
      up to the end or the refusal, always numbers;
    - `executed_calibration_ids`: the calibrations the jobs ran under (shown, not checked
      against the snapshot's);
    - `priced`: always False, nothing is; `path_dependent`: always True, since a loop whose jobs
      depend on its results gives totals for this run's path only;
    - `log`: the job log, one line per booked job."""

    target: str
    snapshot: dict[str, Any]
    cosmiq: str
    seed: str
    seed_source: str
    status: str
    code: str | None
    jobs: int
    jobs_completed: int
    jobs_failed: int
    shots: int
    projected_seconds: float
    executed_calibration_ids: tuple[str, ...]
    priced: bool
    path_dependent: bool
    log: str


def read_log(path: Path) -> list[dict[str, Any]]:
    """The booked jobs, in order, each its booking line updated by its outcome line (the same `k`
    and `job_digest`). A job cut short while it ran keeps the outcome "booked". A last line that
    doesn't parse (a SIGKILL mid-write) is dropped; any other is a ValueError, since each line is
    written whole."""
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return []
    lines = text.splitlines()
    records = []
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        if not isinstance(record, dict):
            if number == len(lines):
                break
            raise ValueError(f"{path}: line {number} isn't a job record")
        records.append(record)
    jobs: list[dict[str, Any]] = []
    for record in records:
        if "rows" in record:  # a booking
            jobs.append(dict(record))
            continue
        key = (record.get("k"), record.get("job_digest"))
        for job in jobs:  # its booking: the first of that k and digest still open
            if job["outcome"] == BOOKED and (job["k"], job["job_digest"]) == key:
                job.update(record)
                break
    return jobs


def finish(
    plan: Plan, directory: Path, status: str, events: Sequence[Mapping[str, Any]]
) -> Rehearsal:
    """The report (H3), from the child's job log and its `status` event; written as
    `rehearsal.json`."""
    lines = read_log(directory / JOBS_FILE)
    statuses = [event for event in events if event.get("type") == "status"]
    code = statuses[-1].get("code") if statuses else None
    refused = code == "REHEARSAL_UNVERIFIED"
    completed = sum(1 for line in lines if line["outcome"] == "completed")
    ids = (line["calibration_id"] for line in lines if line["calibration_id"] is not None)
    report = Rehearsal(
        target=plan.target,
        snapshot=plan.snapshot.report(),
        cosmiq=__version__,
        seed=str(plan.seed),
        seed_source=plan.seed_source,
        status="refused" if refused else "complete" if status == "completed" else "partial",
        code="REHEARSAL_UNVERIFIED" if refused else None,
        jobs=len(lines),
        jobs_completed=completed,
        jobs_failed=len(lines) - completed,
        shots=sum(int(line["shots_total"]) for line in lines),
        projected_seconds=math.fsum(float(line["projected_seconds"]) for line in lines),
        executed_calibration_ids=tuple(dict.fromkeys(ids)),
        priced=False,
        path_dependent=True,
        log=JOBS_FILE,
    )
    doc = {"format": REPORT_FORMAT, **dataclasses.asdict(report)}
    _checkpoint.write_bytes(directory / REPORT_FILE, _json(doc))
    return report


# --- the child -------------------------------------------------------------------------------


_LOCK = threading.Lock()
"""One lock over every rehearsed job in this process: its booking, run and log line (H1)."""


@dataclass
class _Child:
    """This process's rehearsal: read once from its run directory and environment."""

    run_dir: Path
    target: str
    snapshot: Snapshot
    seed: int
    jobs: int = 0
    """The next job's number, k: across all rehearsed sessions, in the order of booking."""
    sessions: int = 0


_held: list[_Child | None] = [None]


def reset() -> None:
    """Forget this process's rehearsal (the entry, at a run's start and end)."""
    _held[0] = None


def active() -> _Child | None:
    """The rehearsal read in this run (by the entry, or a session), if any."""
    return _held[0]


def _child_for(target: str) -> _Child:
    """The rehearsal of `target` (`_env.rehearsed_target()` said so): REHEARSAL_SNAPSHOT when
    its snapshot file or seed was damaged after the parent wrote them."""
    directory = Path(os.environ[_env.RUNTIME_DIR])
    with _LOCK:
        held = _held[0]
        if held is not None and held.run_dir == directory and held.target == target:
            return held
        doc, values = read_file(directory / SNAPSHOT_FILE, target)
        raw = os.environ.get(_env.REHEARSE_SEED, "")
        if SEED.fullmatch(raw) is None or int(raw) >= MAX_SEED:
            raise _refused(f"this run's {_env.REHEARSE_SEED} isn't a 63-bit decimal seed")
        snapshot = _of(values, doc["source"], doc["fetched_at"], doc["url"])
        held = _Child(directory, target, snapshot, int(raw))
        _held[0] = held
        return held


def current() -> _Child | None:
    """This process's rehearsal, or None when it isn't one (H1.4)."""
    target = _env.rehearsed_target()
    return None if target is None else _child_for(target)


def announce(events: Events) -> None:
    """The entry's `rehearsal` event, after `start` (H1.5), in a rehearsal."""
    child = current()
    if child is not None:
        snapshot_id, seed = child.snapshot.snapshot_id, str(child.seed)
        events.emit("rehearsal", {"target": child.target, "snapshot_id": snapshot_id, "seed": seed})


def unverified(count: int) -> RefusedError:
    """H5's refusal."""
    return RefusedError(
        "REHEARSAL_UNVERIFIED",
        f"an emulator call in this run bypassed a refusal ({count} so far): a rehearsal books "
        "no job after any bypass, and the run ends failed",
    )


def hooked(target: object, rehearsed: str, *, keep: bool) -> "RehearsalSession | None":
    """`cq.remote.session(target, keep=...)` in a rehearsal of `rehearsed` (H1.4): its own
    target's session; REHEARSAL_TARGET for another `vqpu:*` target; None for any other target,
    which `session()` then refuses as it would anywhere (m3)."""
    if not isinstance(target, str) or target not in VQPU_TARGETS:
        return None
    if target != rehearsed:
        raise RefusedError(
            "REHEARSAL_TARGET",
            f"cq.remote.session({target!r}) in a rehearsal of {rehearsed}: a rehearsal runs one "
            "target's jobs, under that target's snapshot",
        )
    return RehearsalSession(_child_for(rehearsed), keep=keep)


class RehearsedJob(RemoteJob):
    """A rehearsed session's submitted job: it already ran, here. No site saw it, so it has no
    receipt, and no queue holds it, so it can't be cancelled (REHEARSAL_NO_SITE)."""

    def receipt(self, *, verify: bool = True) -> dict[str, Any]:
        raise RefusedError(
            "REHEARSAL_NO_SITE",
            "a rehearsed job has no receipt: no site saw it, so nothing signed it",
        )

    def cancel(self) -> str:
        raise RefusedError(
            "REHEARSAL_NO_SITE",
            "a rehearsed job ran at once on this machine: there's no queue to cancel it from",
        )


class RehearsalSession(RemoteSession):
    """`cq.remote.session(target)` inside a rehearsal of `target` (7a-2 H1): a vQPU session with
    no client. Its runs take what a real one takes (`shots`, `clock`), and each job goes through
    `_start`: the job's rules, the snapshot's atom cap, the booking, the pool box's own run
    (`execute` with a lease), and one line of the job log. `status()` is the snapshot's, with no
    network; `close()` and the `with` block are a vQPU session's."""

    def __init__(self, child: _Child, *, keep: bool) -> None:
        super().__init__(
            cast(_http.Client, None),  # no client: nothing here talks to the site
            None,
            target=cast(Target, child.target),
            keep=keep,
            max_minutes=None,
        )
        self._child = child
        with _LOCK:
            self._number = child.sessions
            child.sessions += 1

    def submit(self, *args: Any, **kwargs: Any) -> RemoteJob:
        """`RemoteSession.submit`'s job, run at once; its `receipt()` and `cancel()` are
        REHEARSAL_NO_SITE."""
        job = super().submit(*args, **kwargs)
        return RehearsedJob(job._ticket, job._request)

    def status(self) -> TargetStatus:
        """The snapshot as a `TargetStatus`: no queue (0), no window and no keys, since a
        rehearsal makes no queue, window or receipt claim."""
        snapshot = self._child.snapshot
        return TargetStatus(
            id=snapshot.target,
            status=snapshot.status,
            queue_depth=0,
            next_window=None,
            calibration_id=snapshot.calibration_id,
            shot_rate_hz=snapshot.shot_rate_hz,
            job_overhead_s=snapshot.job_overhead_s,
            max_atoms=snapshot.max_atoms,
            keys=(),
        )

    def _start(self, job: dict[str, Any], *, wait: bool) -> _Ticket:
        child = self._child
        snapshot = child.snapshot
        with _LOCK:
            if self._closed:
                raise RemoteError(f"session {self.target} is closed", code="session_closed")
            count = _env.bypass_count()
            if count > 0:
                raise unverified(count)
            text = dump_document(job)  # the job's own rules, as the client and the box check them
            doc = json.loads(text)
            if doc["payload"].get("digital") is not None:  # 8.1b: before booking, k unchanged
                detail = "a digital job isn't rehearsed (deferred): run it on the vQPU or local()"
                raise RefusedError("REHEARSAL_DIGITAL", detail)
            schedule = doc["payload"]["schedule"]
            rows = len(schedule["rows"])
            shots = int(doc["shots"])
            total = shots * rows
            if rows > MAX_ROWS:  # the site's request caps (validate.ts), with its text
                message = f"A job has at most {MAX_ROWS} rows; this one has {rows}."
                raise RemoteError(message, code="invalid_job")
            if total > MAX_SHOTS_TOTAL:
                message = "A vQPU job takes at most 100,000 shots in all (shots \u00d7 rows)."
                raise RemoteError(message, code="invalid_job")
            atoms = len(schedule["skeleton"]["register"]["labels"])
            if atoms > snapshot.max_atoms:
                cap = snapshot.max_atoms
                raise RemoteError(
                    f"the schedule has {atoms} atoms, above the {cap} that {self.target} allows "
                    "(its snapshot's max_atoms): the site would refuse the job; fix: fewer atoms",
                    code="invalid_job",
                )
            rng = _checkpoint.capture_rng()
            k = child.jobs
            child.jobs += 1
            projected = projected_seconds(total, snapshot.shot_rate_hz, snapshot.job_overhead_s)
            lease = child_seed(child.seed, "rehearsal", k)
            digest = digest_of(text)
            booking = {
                "k": k,
                "session": self._number,
                "target": self.target,
                "clock": doc["vqpu"]["clock"],
                "rows": rows,
                "shots": shots,
                "shots_total": total,
                "projected_seconds": projected,
                "lease_seed": str(lease),
                "job_digest": digest,
                "outcome": BOOKED,
                "result_shots_total": None,
                "calibration_id": None,
            }
            _log(child.run_dir, booking)  # booked at submission, as the site books it
            try:  # synchronously, whatever the clock: a realistic clock is recorded, not waited
                answer = execute(doc, lease={"seed": str(lease), "max_atoms": snapshot.max_atoms})
            finally:  # the user's generators, as a real remote job leaves them
                _checkpoint.restore_rng(rng)
            answer = json.loads(_canonical.encode(answer))
            failed = answer.get("error")
            block = None if failed is not None else answer["vqpu"]
            outcome = {
                "k": k,
                "job_digest": digest,
                "outcome": "completed" if failed is None else failed["code"],
                "result_shots_total": None if block is None else block["shots_total"],
                "calibration_id": None if block is None else block["calibration_id"],
            }
            _log(child.run_dir, outcome)
            return _LocalTicket(answer, digest)

    def __repr__(self) -> str:
        return (
            f"RehearsalSession(target={self.target!r}, "
            f"snapshot_id={self._child.snapshot.snapshot_id!r})"
        )


def _log(directory: Path, record: Mapping[str, Any]) -> None:
    """One line of the job log (a booking, or an outcome), with a single `os.write`, appended."""
    data = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")
    fd = os.open(directory / JOBS_FILE, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
