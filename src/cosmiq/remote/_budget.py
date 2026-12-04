"""A vQPU session's caps (Stage 8.5; docs/remote.md, "Caps"): `cq.remote.session("vqpu:...",
max_vqpu_seconds=..., max_shots=..., max_jobs=...)` checks each job before it's sent, in vQPU
seconds, shots and jobs. There are no money units (D54).

- **The projection** is the site's own formula (`sdk_vqpu_fixes_2.sql:520`), with the same
  float64 operations in the same order: `job_overhead_s + shots_total / shot_rate_hz`. The
  target's shot clock is read from `status()` when the session opens. `projected_seconds` is
  the one copy: 7a-2's rehearsal books with it too.
- **`shots_total`** is `formats/_digital.py`'s (8.1b), re-exported here: shots x rows, for an
  analog job (its schedule's rows) and a digital one (its parameter rows), as
  `validateDigital.ts` counts them.
- **The site's request caps** on a vQPU job (`validate.ts`) are at most 256 rows and at most
  100,000 shots x rows. `check_request` refuses a job past them before it's sent, with the
  site's code and text, as a rehearsal does.
- **The ledger** reserves each job's projection, shots and count before the job is sent (a
  batch all at once, or none of it), under one lock, so the threads of one process never pass a
  cap together. Once the site accepts a job, the ledger counts the job view's
  `projected_seconds` instead. The caps hold within one process only: they aren't enforced
  across processes, or by the site.
"""

import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

from cosmiq._errors import FormatError
from cosmiq.formats._digital import MAX_ROWS, MAX_SHOTS_TOTAL, rows, shots_total
from cosmiq.remote._errors import RemoteError

__all__ = [
    "Budget",
    "Entry",
    "Ledger",
    "booked",
    "caps",
    "check_request",
    "projected_seconds",
    "shots_total",
]

CODE = "vqpu_budget"
"""The RemoteError code of a job a cap refuses."""


def projected_seconds(shots: int, shot_rate_hz: float, job_overhead_s: float) -> float:
    """The vQPU seconds the site books for a job of `shots` shots in all (shots x rows): its
    formula (`sdk_vqpu_fixes_2.sql:520`), with the same float64 operations in the same order."""
    return job_overhead_s + float(shots) / shot_rate_hz


def check_request(job: Mapping[str, Any]) -> None:
    """The site's request caps on a vQPU job (`validate.ts`; a digital job's rows text is
    `validateDigital.ts`'s), checked before it's sent: RemoteError("invalid_job") with the
    site's text. A rehearsal calls this same check."""
    count = rows(job)
    if count > MAX_ROWS:
        kind = "A digital job" if job["payload"].get("digital") is not None else "A job"
        message = f"{kind} has at most {MAX_ROWS} rows; this one has {count}."
        raise RemoteError(message, code="invalid_job")
    if shots_total(job) > MAX_SHOTS_TOTAL:
        message = "A vQPU job takes at most 100,000 shots in all (shots \u00d7 rows)."
        raise RemoteError(message, code="invalid_job")


def caps(
    max_vqpu_seconds: object, max_shots: object, max_jobs: object
) -> tuple[float | None, int | None, int | None] | None:
    """`session()`'s cap arguments, checked: None when none is set. FormatError for a cap that
    isn't a finite number of seconds > 0, or a whole number of shots or jobs >= 1."""
    if max_vqpu_seconds is None and max_shots is None and max_jobs is None:
        return None
    seconds = None if max_vqpu_seconds is None else _seconds(max_vqpu_seconds)
    return seconds, _count("max_shots", max_shots), _count("max_jobs", max_jobs)


def _count(name: str, value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise FormatError(f"{name} is a whole number >= 1, or None, not {value!r}")
    return value


def _seconds(value: object) -> float:
    rule = f"max_vqpu_seconds is a finite number of vQPU seconds > 0, or None, not {value!r}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FormatError(rule)
    try:
        number = float(value)
    except OverflowError:
        raise FormatError(rule) from None
    if not (math.isfinite(number) and number > 0):
        raise FormatError(rule)
    return number


def booked(value: object) -> float | None:
    """A job view's `projected_seconds` (what the site booked), when it's a finite number >= 0;
    else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


@dataclass(frozen=True)
class Budget:
    """A capped vQPU session's caps and what it has counted (`session.budget()`). A cap is None
    when it isn't set.

    - `spent_vqpu_seconds`: the job views' `projected_seconds` (what the site booked), summed
      with `math.fsum`;
    - `spent_shots`: shots x rows, summed;
    - `jobs`: the jobs counted.

    A job is counted once the site accepts it, and stays counted unless it was cancelled while
    queued. A job still being sent isn't in it yet."""

    max_vqpu_seconds: float | None
    spent_vqpu_seconds: float
    max_shots: int | None
    spent_shots: int
    max_jobs: int | None
    jobs: int


@dataclass(eq=False)
class Entry:
    """One job in the ledger: its seconds (projected, then booked), its shots, and whether the
    site accepted it (`counted`)."""

    seconds: float
    shots: int
    counted: bool = False


class Ledger:
    """A capped session's counts, under one lock (the module's rules)."""

    def __init__(
        self,
        limits: tuple[float | None, int | None, int | None],
        *,
        shot_rate_hz: float,
        job_overhead_s: float,
    ) -> None:
        self.max_vqpu_seconds, self.max_shots, self.max_jobs = limits
        self.shot_rate_hz = shot_rate_hz
        self.job_overhead_s = job_overhead_s
        self._lock = threading.Lock()
        self._entries: list[Entry] = []

    def projected(self, job: Mapping[str, Any]) -> float:
        """A job's projection, on the shot clock read when the session opened."""
        return projected_seconds(shots_total(job), self.shot_rate_hz, self.job_overhead_s)

    def reserve(self, jobs: Sequence[Mapping[str, Any]]) -> list[Entry]:
        """Reserve every job of a batch at once, or none: RemoteError("vqpu_budget") naming the
        projection and what's left when the batch would pass a cap. Nothing is sent before."""
        new = [Entry(self.projected(job), shots_total(job)) for job in jobs]
        with self._lock:
            held = self._entries
            if self.max_jobs is not None and len(held) + len(new) > self.max_jobs:
                left = max(0, self.max_jobs - len(held))
                _over(f"{len(new)} job(s), and {left} of max_jobs={self.max_jobs} are left")
            shots = sum(e.shots for e in new)
            if self.max_shots is not None and sum(e.shots for e in held) + shots > self.max_shots:
                left = max(0, self.max_shots - sum(e.shots for e in held))
                _over(
                    f"{shots} shots (shots x rows), and {left} of max_shots={self.max_shots} are "
                    "left"
                )
            cap = self.max_vqpu_seconds
            if cap is not None and math.fsum(e.seconds for e in [*held, *new]) > cap:
                projected = math.fsum(e.seconds for e in new)
                left_seconds = max(0.0, cap - math.fsum(e.seconds for e in held))
                _over(
                    f"{projected!r} vQPU seconds projected (job_overhead_s + shots_total / "
                    f"shot_rate_hz = {self.job_overhead_s!r} + shots_total / "
                    f"{self.shot_rate_hz!r}), and {left_seconds!r} of "
                    f"max_vqpu_seconds={cap!r} are left"
                )
            held.extend(new)
        return new

    def accept(self, entry: Entry, seconds: float) -> bool:
        """Count an accepted job at what the site booked: False when that passes the seconds cap
        (the job stays counted until it's released)."""
        with self._lock:
            entry.seconds, entry.counted = seconds, True
            cap = self.max_vqpu_seconds
            return cap is None or math.fsum(e.seconds for e in self._entries) <= cap

    def left(self, entry: Entry) -> float:
        """The vQPU seconds left beside `entry` (none when there's no seconds cap)."""
        with self._lock:
            spent = math.fsum(e.seconds for e in self._entries if e is not entry)
        return max(0.0, (self.max_vqpu_seconds or 0.0) - spent)

    def release(self, entry: Entry) -> None:
        """Forget a job that wasn't sent, or was cancelled while queued."""
        with self._lock:
            self._entries.remove(entry)

    def budget(self) -> Budget:
        with self._lock:
            counted = [e for e in self._entries if e.counted]
        return Budget(
            max_vqpu_seconds=self.max_vqpu_seconds,
            spent_vqpu_seconds=math.fsum(e.seconds for e in counted),
            max_shots=self.max_shots,
            spent_shots=sum(e.shots for e in counted),
            max_jobs=self.max_jobs,
            jobs=len(counted),
        )


def _over(what: str) -> NoReturn:
    raise RemoteError(
        f"this would pass the session's cap, so nothing was sent: {what} (the caps are this "
        "session's, in this process; see 'Caps' in the Remote jobs guide)",
        code=CODE,
    )
