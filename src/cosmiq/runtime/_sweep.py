"""Sweeps (Stage 8.5; docs/runtime.md, "Sweeps"): `cq.runtime.sweep(train, cfgs, boxes=k)`,
with one 7b remote run per point and at most `boxes` of them at once, on emu:gpu.

    sw = cq.runtime.sweep(train, [{"lr": 1e-3}, {"lr": 3e-3}], boxes=2, key="lr-scan-1")
    for i, event in sw.events(): ...     # tagged with the point's index; Ctrl+C detaches
    out = sw.results()                   # point order: each the run's result or its error

It's client-side, over 7b's `submit`, `events`, `result` and `stop`: no site change, and no
job-level pool (D86(3)). The scheduler lives in this process, on daemon threads that `sweep()`
starts:

- **Starts** go in point order, one at a time, while fewer than `boxes` of the sweep's runs are
  active. Point i's idempotency key is derived from `key` and i, so the same sweep run again
  with the same key replays the started points' runs. A changed request (an edited function,
  include or cfg) is SWEEP_CHANGED, naming the point.
- **PLAN_LIMIT** on a start, with a run of the sweep active, waits for one to end (said once).
  With none active, it's raised. A 429 that outlasts the client's own retries (each waits its
  `Retry-After`) waits a minute, and the start is tried again.
- **Any other start error** stops the starts and is raised by `events()` and `results()`; its
  point stays pending.
- **Ctrl+C** in `events()` or `results()` detaches: the started runs go on, and nothing more
  starts. An exit of the process does the same.
"""

import queue
import secrets
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from cosmiq._errors import FormatError
from cosmiq.remote import _http
from cosmiq.remote._errors import RemoteError
from cosmiq.runtime import _local, _remote
from cosmiq.runtime._errors import RefusedError
from cosmiq.runtime._local import Runtime
from cosmiq.runtime._remote import RemoteRun

TARGET = "emu:gpu"
"""The target a sweep runs on: remote GPU boxes (remote CPU boxes aren't offered yet)."""
MAX_POINTS = 16
MAX_BOXES = 3
RATE_WAIT = _http.RETRY_AFTER_MAX
"""Seconds a start waits after a 429 outlasted the client's retries, before it's tried again."""
POLL = 0.25
"""Seconds between checks while `events()` or `results()` waits (so Ctrl+C is prompt)."""


def sweep(
    train: Runtime[..., Any],
    cfgs: Sequence[dict[str, Any]],
    *,
    boxes: int,
    key: str | None = None,
    session: object = None,
) -> "Sweep":
    """Run `train` once per cfg, each point as its own remote run (`train.submit(cfg)`), with
    at most `boxes` of them at once; returns a `Sweep` at once, its points starting.

    - `cfgs`: 1 to 16 cfgs, each a JSON object (SWEEP_SIZE; the cfg's own refusals, naming
      the point);
    - `boxes`: 1 to 3 runs at once (SWEEP_BOXES); your plan's jobs-at-once limit holds too:
      a start it refuses waits for one of the sweep's runs to end;
    - `key`: 8-128 characters of [A-Za-z0-9_-]: the same sweep run again with the same key
      replays the points it started (none: a fresh key);
    - `session=` isn't taken (SWEEP_SESSION): every point boots its own box.

    SWEEP_TARGET for a runtime whose target isn't emu:gpu; ALREADY_ON_A_BOX inside a run."""
    _remote._on_a_box("sweep")
    if not isinstance(train, Runtime):
        raise TypeError(
            f"sweep takes a @cq.runtime function (a Runtime), not {type(train).__name__}"
        )
    if train.target != TARGET:
        raise RefusedError(
            "SWEEP_TARGET", f"a sweep runs on {TARGET!r} only, not on {train.target!r}"
        )
    if session is not None:
        raise RefusedError(
            "SWEEP_SESSION",
            "session= isn't taken: each point is its own run, and boots its own box",
        )
    if not isinstance(cfgs, list | tuple):
        raise FormatError(f"cfgs is a list of cfgs (JSON objects), not a {type(cfgs).__name__}")
    if not 1 <= len(cfgs) <= MAX_POINTS:
        raise RefusedError("SWEEP_SIZE", f"a sweep has 1 to {MAX_POINTS} points, not {len(cfgs)}")
    if isinstance(boxes, bool) or not isinstance(boxes, int) or not 1 <= boxes <= MAX_BOXES:
        raise RefusedError(
            "SWEEP_BOXES", f"boxes is a whole number from 1 to {MAX_BOXES}, not {boxes!r}"
        )
    found = _remote._key(key)
    for i, cfg in enumerate(cfgs):
        try:
            _local._cfg_text(cfg)
        except RefusedError as error:
            raise RefusedError(error.code, f"point {i}: {error.detail}") from None
        if not isinstance(cfg, dict):  # as submit refuses it (Part B R3.4)
            detail = f"point {i}: a remote run's cfg is a JSON object (a dict), not a"
            raise RefusedError("NOT_JSON", f"{detail} {type(cfg).__name__}")
    return Sweep(train, list(cfgs), boxes, secrets.token_hex(16) if found is None else found)


class Sweep:
    """A sweep (`cq.runtime.sweep`): one remote run per point, started in point order while
    fewer than `boxes` of them are active.

    - `events()`: each started point's events as `(i, event)`, until every point has ended;
    - `results()`: waits for that, then each point's outcome in point order: what its function
      returned, or the error its run ended with (RUN_ENDED_WITHOUT_RESULT); a point that never
      started (after `stop()` or a detach) holds RemoteError("not_started");
    - `runs`: each point's `RemoteRun`, or None before it started; `pending`: the points not
      started;
    - `stop()`: start nothing more, and stop the started runs that haven't ended.

    A start error that isn't waited out stops the starts, and `events()` and `results()` raise
    it. Ctrl+C in either detaches: the started runs go on, nothing more starts."""

    def __init__(
        self, train: Runtime[..., Any], cfgs: list[dict[str, Any]], boxes: int, key: str
    ) -> None:
        self._train = train
        self._cfgs = cfgs
        self._boxes = boxes
        self._keys = [_remote._derived("s-", key, str(i)) for i in range(len(cfgs))]
        self._cond = threading.Condition()
        self._runs: list[RemoteRun | None] = [None] * len(cfgs)
        self._outcomes: list[tuple[Any] | None] = [None] * len(cfgs)
        self._active = 0
        self._ended = 0
        self._halted = False
        """Nothing more starts: after `stop()`, a detach, or an error."""
        self._stopped = False
        self._scheduling = True
        self._error: BaseException | None = None
        self._said = False
        self._queue: queue.Queue[tuple[int, dict[str, Any]]] = queue.Queue()
        threading.Thread(target=self._schedule, name="cosmiq-sweep", daemon=True).start()

    def __repr__(self) -> str:
        started = sum(run is not None for run in self._runs)
        return f"Sweep(points={len(self._cfgs)}, boxes={self._boxes}, started={started})"

    @property
    def runs(self) -> list[RemoteRun | None]:
        """Each point's run, or None while it hasn't started."""
        with self._cond:
            return list(self._runs)

    @property
    def pending(self) -> list[int]:
        """The points not started, in order."""
        with self._cond:
            return [i for i, run in enumerate(self._runs) if run is None]

    # --- the scheduler (its own thread) --------------------------------------------------------

    def _schedule(self) -> None:
        try:
            for i in range(len(self._cfgs)):
                with self._cond:
                    self._cond.wait_for(lambda: self._halted or self._active < self._boxes)
                    if self._halted:
                        return
                try:
                    run = self._start(i)
                except Exception as error:
                    error.add_note(f"(point {i}'s start: the sweep starts nothing more)")
                    raise
                if run is None:
                    return
                with self._cond:
                    self._runs[i] = run
                    self._active += 1
                    stop = self._stopped
                    self._cond.notify_all()
                if stop:  # stop() came while this start was in flight
                    run.stop()
                threading.Thread(target=self._read, args=(i, run), daemon=True).start()
        except Exception as error:
            self._fail(error)
        finally:
            with self._cond:
                self._scheduling = False
                self._cond.notify_all()

    def _start(self, i: int) -> RemoteRun | None:
        """Point i's run, through 7b's `submit` with its own key; None when the sweep halted
        while the start waited."""
        while True:
            with self._cond:
                ended = self._ended
            try:
                return self._train.submit(self._cfgs[i], idempotency_key=self._keys[i])
            except RefusedError as error:
                if error.code != "PLAN_LIMIT" or not self._waits_for_an_end(i, ended):
                    raise
            except RemoteError as error:
                if error.code == "IDEMPOTENCY_MISMATCH":
                    raise RefusedError(
                        "SWEEP_CHANGED",
                        f"point {i} was started under this key with another request (an edited "
                        "function, include or cfg): use a new key for the changed sweep",
                    ) from None
                if error.status != 429:
                    raise
                if self._wait(lambda: self._halted, RATE_WAIT):
                    return None
            with self._cond:
                if self._halted:
                    return None

    def _waits_for_an_end(self, i: int, ended: int) -> bool:
        """PLAN_LIMIT on point i's start: with a run of the sweep active, wait for one to end
        (True); with none, False (it's raised)."""
        with self._cond:
            if self._active == 0:
                return False
            if not self._said:
                self._said = True
                print(
                    f"cosmiq.runtime: sweep: your plan runs fewer boxes at once than boxes="
                    f"{self._boxes} (PLAN_LIMIT): point {i} waits for a run to end (said once)",
                    file=sys.stderr,
                )
            self._cond.wait_for(lambda: self._halted or self._ended > ended)
        return True

    def _wait(self, done: Callable[[], bool], seconds: float) -> bool:
        with self._cond:
            return self._cond.wait_for(done, seconds)

    def _fail(self, error: BaseException) -> None:
        with self._cond:
            self._error = error if self._error is None else self._error  # the first one stays
            self._halted = True
            self._cond.notify_all()

    # --- a run's reader (one thread per started run) -------------------------------------------

    def _read(self, i: int, run: RemoteRun) -> None:
        try:
            for event in run.events():
                self._queue.put((i, event))
            try:
                outcome: tuple[Any] = (run.result(),)
            except (RefusedError, RemoteError) as error:
                outcome = (error,)
        except Exception as error:  # the run can't be followed: the sweep stops starting
            error.add_note(f"(following point {i}'s run {run.id}, which goes on)")
            self._fail(error)
            return
        with self._cond:
            self._outcomes[i] = outcome
            self._active -= 1
            self._ended += 1
            self._cond.notify_all()

    # --- what the caller sees ------------------------------------------------------------------

    def _check(self) -> bool:
        """True once nothing more will happen: no start in flight or to come, and every started
        run ended. Raises the error that stopped the starts."""
        if self._error is not None:
            raise self._error
        started = [o for run, o in zip(self._runs, self._outcomes, strict=True) if run is not None]
        everything = len(started) == len(self._runs)
        return (everything or not self._scheduling) and all(o is not None for o in started)

    def events(self) -> Iterator[tuple[int, dict[str, Any]]]:
        """Each started point's events as `(i, event)` (each as `RemoteRun.events()` gives
        it), as they come, until every point has ended. Ctrl+C detaches."""
        return self._events()

    def _events(self) -> Iterator[tuple[int, dict[str, Any]]]:
        try:
            while True:
                try:
                    yield self._queue.get(timeout=POLL)
                    continue
                except queue.Empty:
                    pass
                with self._cond:
                    if self._check() and self._queue.empty():
                        return
        except KeyboardInterrupt:
            self._detach()
            raise KeyboardInterrupt from None

    def results(self) -> list[Any]:
        """Wait until every point has ended; each point's outcome, in point order: what the
        function returned, or its run's error. Ctrl+C detaches."""
        try:
            with self._cond:
                while not self._check():
                    self._cond.wait(POLL)
                outcomes = list(self._outcomes)
        except KeyboardInterrupt:
            self._detach()
            raise KeyboardInterrupt from None
        return [
            _not_started(i) if outcome is None else outcome[0] for i, outcome in enumerate(outcomes)
        ]

    def _detach(self) -> None:
        with self._cond:
            self._halted = True
            self._cond.notify_all()
            started = [run.id for run in self._runs if run is not None]
        print(
            f"cosmiq.runtime: sweep detached: {len(started)} started run(s) go on (sw.runs), "
            "and nothing more starts; run the sweep again with the same key to go on",
            file=sys.stderr,
        )

    def stop(self) -> None:
        """Start nothing more, and stop each started run that hasn't ended (7b's
        `RemoteRun.stop()`: at its next step boundary)."""
        with self._cond:
            self._halted = self._stopped = True
            self._cond.notify_all()
            live = [
                run
                for run, outcome in zip(self._runs, self._outcomes, strict=True)
                if run is not None and outcome is None
            ]
        for run in live:
            run.stop()


def _not_started(i: int) -> RemoteError:
    return RemoteError(
        f"point {i} wasn't started (the sweep was stopped or detached first): run the sweep "
        "again with the same key to start it",
        code="not_started",
    )
