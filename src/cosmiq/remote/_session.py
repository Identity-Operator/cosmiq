"""Sessions and jobs (contracts §6): `session()` on the user's own box through the site,
`local()` in this process through `execute`, with one API.

A run builds a `cosmiq.job/1` (`_build`), sends it (one `POST /v1/jobs?wait=25`, or an
`execute` call), reads the result (`_decode`) and, when a gradient came back or will, attaches
the expectations to the caller's graph (`_bridge`).
"""

import dataclasses
import hashlib
import json
import logging
import math
import re
import time
import urllib.parse
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal

import torch

from cosmiq._errors import ConstraintError, FormatError, Violation
from cosmiq._schedule import Schedule
from cosmiq._wire import ScheduleData
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import EmulationResult, Emulator
from cosmiq.emulator._api import Noise
from cosmiq.emulator._observables import Observable
from cosmiq.formats import _canonical, _jobs
from cosmiq.formats import dumps as dump_document
from cosmiq.remote import _bridge, _http
from cosmiq.remote._build import Request, Target, build, circuits_job
from cosmiq.remote._decode import Decoded, decode, per_group
from cosmiq.remote._errors import RemoteError
from cosmiq.remote._execute import execute
from cosmiq.remote._http import (
    WAIT,
    Client,
    idempotency_key,
    printable,
    resolve_key,
    resolve_url,
)

TERMINAL = ("completed", "failed", "cancelled", "expired")
"""A job's final statuses."""
ENDED = ("stopping", "stopped", "failed")
"""A session's states after which it won't become ready."""
TARGETS = ("emu:cpu", "emu:gpu")
QUICK = 1.0
"""Seconds: a long-poll answered faster than this with nothing new means the next one waits."""
PACE_FIRST = 0.25
PACE_MAX = 2.0

log = logging.getLogger("cosmiq.remote")


# --- tickets: a sent job, waited for -----------------------------------------------------------


def digest_of(text: str) -> str:
    """The `job_digest` a box writes for the canonical job `text`."""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Pace:
    """No spinning (contracts §9): when a long-poll comes back in under a second with nothing
    new, the next request waits first, 0.25 s doubling up to 2 s; anything new resets it."""

    def __init__(self) -> None:
        self.delay = 0.0

    def after(self, began: float, changed: bool) -> None:
        if changed or time.monotonic() - began >= QUICK:
            self.delay = 0.0
            return
        self.delay = PACE_FIRST if self.delay == 0 else min(PACE_MAX, 2 * self.delay)
        _http._sleep(self.delay)


class _Ticket(ABC):
    """A job that was sent: its id, its status, and its outcome (the result document, or the
    failure raised). Every result is checked against the job (contracts §9): its `job_digest`
    must be the digest of the bytes sent."""

    id: str
    digest: str

    def checked(self, result: dict[str, Any], status: str) -> dict[str, Any]:
        if result.get("job_digest") != self.digest:
            raise RemoteError(
                "the result's job_digest isn't the digest of the job sent: it belongs to another "
                "job, so it isn't used",
                code="mismatched_result",
                job_id=self.id,
                status=status,
            )
        return result

    @abstractmethod
    def status(self) -> str: ...

    @abstractmethod
    def outcome(self, timeout: float | None) -> dict[str, Any]: ...

    @abstractmethod
    def cancel(self) -> str: ...


class _LocalTicket(_Ticket):
    """A job `execute` already answered."""

    def __init__(self, answer: dict[str, Any], digest: str) -> None:
        self.id = str(uuid.uuid4())
        self.digest = digest
        self._answer = answer

    def status(self) -> str:
        return "failed" if "error" in self._answer else "completed"

    def outcome(self, timeout: float | None) -> dict[str, Any]:
        if "error" in self._answer:
            raise failure(self._answer["error"], self.id, "failed")
        return self.checked(self._answer, "completed")

    def cancel(self) -> str:
        return self.status()


class _RemoteTicket(_Ticket):
    """A job on the site: waited for with long-polls only."""

    def __init__(self, client: Client, view: dict[str, Any], replayed: bool, digest: str) -> None:
        job_id = view.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise RemoteError("the site's job view has no id", code="bad_response")
        self.id = job_id
        self.digest = digest
        self._client = client
        self._view = view
        self._replayed = replayed

    def _get(self, method: str, path: str) -> dict[str, Any]:
        """A view of this job, refused when it's another job's (contracts §9)."""
        view = self._client.request(method, path).data
        if view.get("id") != self.id:
            raise RemoteError(
                f"the site answered for job {printable(str(view.get('id')), 64)!r} while job "
                f"{self.id} was awaited, so the answer isn't used",
                code="mismatched_result",
                job_id=self.id,
            )
        self._view = view
        return view

    def status(self) -> str:
        return str(self._get("GET", f"/v1/jobs/{self.id}").get("status"))

    def outcome(self, timeout: float | None) -> dict[str, Any]:
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        view, stale = self._view, self._replayed  # a replay is the creation's view: ask again
        pace = _Pace()
        while stale or view.get("status") not in TERMINAL:
            status = str(view.get("status"))
            wait = WAIT
            if deadline is not None:
                wait = min(WAIT, max(0, math.ceil(deadline - time.monotonic())))
            if status in TERMINAL:
                wait, since = 0, ""
            else:
                since = f"&since={urllib.parse.quote(status)}"
            began = time.monotonic()
            view = self._get("GET", f"/v1/jobs/{self.id}?wait={wait}{since}")
            self._replayed, stale = False, False
            if view.get("status") in TERMINAL:
                break
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"job {self.id} hasn't finished within {timeout} s; it keeps running: call "
                    "result() again, or cancel() it"
                )
            pace.after(began, view.get("status") != status)
        return self.checked(finished(view, self.id), "completed")

    def cancel(self) -> str:
        return str(self._get("POST", f"/v1/jobs/{self.id}/cancel").get("status"))


def finished(view: Mapping[str, Any], job_id: str) -> dict[str, Any]:
    """A terminal job view's result, or its failure raised."""
    status = str(view.get("status"))
    if status == "completed":
        result = view.get("result")
        if not isinstance(result, dict):
            raise RemoteError(
                "the job completed, but its result is gone (results are kept 24 hours after "
                "they are first fetched)",
                code="result_gone",
                job_id=job_id,
                status=status,
            )
        return result
    error = view.get("error")
    raise failure(error if isinstance(error, Mapping) else {}, job_id, status)


def failure(error: Mapping[str, Any], job_id: str, status: str) -> Exception:
    """A job's error as the client raises it: ConstraintError for the device check (D25),
    else RemoteError with the job's code."""
    code = error.get("code")
    if not isinstance(code, str) or not code:
        code = status if status in ("cancelled", "expired") else "failed"
    message = error.get("message")
    if not isinstance(message, str) or not message:
        message = f"the job {status}" if status != "failed" else "the job failed"
    code, message = printable(code, 64), printable(message)
    if code == "constraint":
        return ConstraintError(_violations(error.get("details"), message))
    return RemoteError(message, code=code, job_id=job_id, status=status)


_FIELDS = {f.name for f in dataclasses.fields(Violation)}


def _violations(details: object, message: str) -> list[Violation]:
    """The box's violations (its details), or else the ones its message lists."""
    items = details.get("violations") if isinstance(details, Mapping) else None
    if isinstance(items, list) and items:
        try:
            rebuilt = []
            for item in items:
                fields: dict[str, Any] = {
                    key: tuple(value) if key in ("atoms", "parameters") else value
                    for key, value in item.items()
                    if key in _FIELDS
                }
                rebuilt.append(Violation(**fields))
            return rebuilt
        except (TypeError, AttributeError):
            pass
    found: list[Violation] = []
    for line in message.splitlines():
        text = line.strip()
        rule = re.match(r"^\[([^\]]+)\] (.*)$", text)
        if rule:
            found.append(Violation(rule=rule.group(1), message=rule.group(2)))
        elif text.startswith("fix: ") and found:
            found[-1] = dataclasses.replace(found[-1], fix=text.removeprefix("fix: "))
    return found or [Violation(rule="?", message=message)]


# --- jobs ------------------------------------------------------------------------------------


class RemoteJob:
    """A submitted job (`submit`): `result()` waits for it and returns the `EmulationResult`,
    detached from any graph."""

    def __init__(self, ticket: _Ticket, request: Request) -> None:
        self._ticket = ticket
        self._request = request

    @property
    def id(self) -> str:
        """The job's id (a UUID)."""
        return self._ticket.id

    def status(self) -> str:
        """`queued`, `running`, `completed`, `failed`, `cancelled` or `expired`."""
        return self._ticket.status()

    def result(self, timeout: float | None = None) -> EmulationResult:
        """Wait (long-polls, at most `timeout` seconds, else as long as it takes) and return
        the result. Raises ConstraintError when the box's device check refused the program,
        RemoteError for any other failure, TimeoutError when `timeout` passed first."""
        return decode(self._ticket.outcome(timeout), self._request).result

    def cancel(self) -> str:
        """Cancel the job: a queued one at once, a running one at its next heartbeat. Returns
        its status."""
        return self._ticket.cancel()

    def __repr__(self) -> str:
        return f"RemoteJob(id={self.id!r})"


@dataclass(frozen=True)
class SessionStatus:
    """A session as the site sees it (contracts §3.1, `SessionView`). `state` is
    `provisioning`, `booting`, `ready`, `stopping`, `stopped` or `failed`; `marks` are the
    boot marks, (mark, ISO time); times are ISO 8601 UTC strings."""

    id: str
    target: str
    tier: str | None
    state: str
    marks: tuple[tuple[str, str], ...]
    max_until: str | None
    idle_minutes: int | None
    created_at: str | None
    ready_at: str | None
    ended_at: str | None
    end_reason: str | None

    @classmethod
    def _from_view(cls, view: Mapping[str, Any]) -> "SessionStatus":
        def text(key: str) -> str | None:
            value = view.get(key)
            return None if value is None else str(value)

        marks = view.get("marks")
        idle = view.get("idle_minutes")
        return cls(
            id=str(view.get("id")),
            target=str(view.get("target")),
            tier=text("tier"),
            state=str(view.get("state")),
            marks=tuple(
                (str(m.get("mark")), str(m.get("at")))
                for m in (marks if isinstance(marks, list) else [])
                if isinstance(m, Mapping)
            ),
            max_until=text("max_until"),
            idle_minutes=idle if isinstance(idle, int) and not isinstance(idle, bool) else None,
            created_at=text("created_at"),
            ready_at=text("ready_at"),
            ended_at=text("ended_at"),
            end_reason=text("end_reason"),
        )


# --- sessions --------------------------------------------------------------------------------


class _Session(ABC):
    """What both sessions share: `run`, `submit` and the default emulator."""

    def __init__(self, emulator: Emulator | None) -> None:
        self.emulator = Emulator() if emulator is None else emulator
        self._warned: set[str] = set()

    @property
    def emulator(self) -> Emulator:
        """The emulator whose options a run takes when it's given none (its torch device
        means nothing remotely: the target decides). `cq.gradients.estimate(...,
        emulator=session)` reads its `observable` and `samples_only`."""
        return self._emulator

    @emulator.setter
    def emulator(self, emulator: Emulator) -> None:
        if not isinstance(emulator, Emulator):
            raise TypeError(f"emulator must be a cq.Emulator, not {type(emulator).__name__}")
        self._emulator = emulator

    @abstractmethod
    def _target(self, emulator: Emulator) -> Target: ...

    @abstractmethod
    def _identity(self) -> tuple[str | None, int]:
        """The job's session id and `limits.max_seconds`."""

    @abstractmethod
    def _start(self, job: dict[str, Any], *, wait: bool) -> _Ticket: ...

    def _request(self, schedule: object, arguments: dict[str, Any], detached: bool) -> Request:
        emulator = arguments.pop("emulator") or self.emulator
        if not isinstance(emulator, Emulator):
            raise TypeError(f"emulator must be a cq.Emulator, not {type(emulator).__name__}")
        session_id, max_seconds = self._identity()
        return build(
            schedule,  # type: ignore[arg-type]  # build checks it
            target=self._target(emulator),
            session_id=session_id,
            max_seconds=max_seconds,
            emulator=emulator,
            detached=detached,
            warned=self._warned,
            **arguments,
        )

    def run(
        self,
        schedule: Schedule | ScheduleData,
        *,
        observables: Sequence[Observable] | Observable | None = None,
        shots: int | None = None,
        seed: int | None = None,
        emulator: Emulator | None = None,
        noise: Noise = None,
        trajectories: int | None = None,
        dt: float | None = None,
        spec: DeviceSpec | None = None,
        gradient: Literal["auto", "jacobian", "vjp", "none"] = "auto",
        initial: torch.Tensor | None = None,
        keep_state: bool = False,
    ) -> EmulationResult:
        """`Emulator.run(schedule, ...)`, on the session's box. The arguments are
        `Emulator.run`'s, with `emulator` for its options (default: the session's).

        When the schedule's slots carry a gradient (a program's output, grad on), the
        expectations come back attached to its graph, so `loss.backward()` gives exactly
        local autograd's gradient. `gradient`: "auto" takes the Jacobian in the same job while
        O <= 64 scalar outputs a row and B·O·S <= 524,288, else (warning once) the vjp path, a
        second job in the backward pass; "jacobian" or "vjp" choose; "none" asks for no
        gradient. Shot mode, samples-only mode and `gradient="none"` emulators bring no
        gradient back.

        Not carried yet (NotImplementedError, with the local alternative): `initial`,
        `keep_state`, NoiseModel objects (`noise="device"` is), `diagonal(fn)`."""
        request = self._request(
            schedule,
            {
                "observables": observables,
                "shots": shots,
                "seed": seed,
                "emulator": emulator,
                "noise": noise,
                "trajectories": trajectories,
                "dt": dt,
                "spec": spec,
                "gradient": gradient,
                "initial": initial,
                "keep_state": keep_state,
            },
            detached=False,
        )
        decoded = decode(self._start(request.job, wait=True).outcome(None), request)
        result = decoded.result
        # On the schedule's torch device, as a local run's values are.
        device = (
            schedule.channels["amplitude"].values.device
            if isinstance(schedule, Schedule)
            else torch.device("cpu")
        )
        values = {name: value.to(device) for name, value in result.expectations.items()}
        if request.slots is not None:
            if request.gradient == "jacobian":
                if decoded.jacobian is None:
                    raise RemoteError("the box sent no Jacobian", code="bad_response")
                pullback = _bridge.jacobian(request.names, decoded.jacobian)
            else:
                pullback = self._vjp(request, decoded)
            values = _bridge.attach(request.slots, values, pullback)
        return EmulationResult(
            None,
            values,
            result.shots,
            result.report,
            probabilities=values.get("probabilities"),
            samples_only=request.samples_only,
        )

    def submit(
        self,
        schedule: Schedule | ScheduleData,
        *,
        observables: Sequence[Observable] | Observable | None = None,
        shots: int | None = None,
        seed: int | None = None,
        emulator: Emulator | None = None,
        noise: Noise = None,
        trajectories: int | None = None,
        dt: float | None = None,
        spec: DeviceSpec | None = None,
        gradient: Literal["auto", "jacobian", "vjp", "none"] = "auto",
        initial: torch.Tensor | None = None,
        keep_state: bool = False,
    ) -> RemoteJob:
        """`run`'s job, sent without waiting: a `RemoteJob`, whose `result()` is detached
        from any graph (so no gradient is asked for)."""
        request = self._request(
            schedule,
            {
                "observables": observables,
                "shots": shots,
                "seed": seed,
                "emulator": emulator,
                "noise": noise,
                "trajectories": trajectories,
                "dt": dt,
                "spec": spec,
                "gradient": gradient,
                "initial": initial,
                "keep_state": keep_state,
            },
            detached=True,
        )
        return RemoteJob(self._start(request.job, wait=False), request)

    def _vjp(self, request: Request, forward: Decoded) -> _bridge.Pullback:
        """The vjp path's backward pass: a second job, the cotangents in, ∂L/∂slots back,
        seeded as the forward run drew."""

        def pullback(grads: Sequence[torch.Tensor]) -> torch.Tensor:
            cotangents = {}
            for name, grad in zip(request.names, grads, strict=True):
                values = grad.detach().to(device="cpu", dtype=torch.float64)
                if not bool(torch.isfinite(values).all()):
                    raise FormatError(
                        f"the gradient reaching {name!r} isn't finite, and a vjp job carries "
                        "finite cotangents only"
                    )
                cotangents[name] = values.numpy()
            job = request.vjp_job(cotangents, forward.seeds)
            backward = dataclasses.replace(request, job=job)
            answer = decode(self._start(job, wait=True).outcome(None), backward)
            if answer.vjp is None:
                raise RemoteError("the box sent no vjp", code="bad_response")
            # The certificate and the gradient mode arrive with the backward pass, as locally.
            before, after = forward.result.report.engines, answer.result.report.engines
            if len(before) == len(after):
                for mine, theirs in zip(before, after, strict=True):
                    mine.certificate, mine.gradient_mode = theirs.certificate, theirs.gradient_mode
            return answer.vjp

        return pullback

    def _circuits_job(
        self,
        circuits: Sequence[Mapping[str, Any]],
        *,
        emulator: Emulator,
        spec: DeviceSpec | None,
        jacobian: bool,
        frontend: str,
    ) -> dict[str, Any]:
        """A job of circuits for this session (cosmiq.pennylane.RemoteDevice; contracts §10)."""
        session_id, max_seconds = self._identity()
        return circuits_job(
            circuits,
            target=self._target(emulator),
            session_id=session_id,
            max_seconds=max_seconds,
            emulator=emulator,
            spec=spec,
            jacobian=jacobian,
            frontend=frontend,
        )

    def _send(self, job: dict[str, Any]) -> dict[str, Any]:
        """Send a job and wait for it: its result document, checked against the job (its
        digest). Raises as `run` does when it fails."""
        return self._start(job, wait=True).outcome(None)

    def _send_all(self, jobs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """`_send` for several jobs: all are sent before any is waited for."""
        if len(jobs) == 1:
            return [self._send(jobs[0])]
        tickets = [self._start(job, wait=False) for job in jobs]
        return [ticket.outcome(None) for ticket in tickets]

    def _evaluate(self, jobs: list[tuple[Request, dict[str, Any]]]) -> list[list[EmulationResult]]:
        """Send several jobs at once, then wait for each: one EmulationResult per row group
        of each (remote `estimate`)."""
        tickets = [self._start(job, wait=len(jobs) == 1) for _, job in jobs]
        return [
            per_group(ticket.outcome(None), request)
            for (request, _), ticket in zip(jobs, tickets, strict=True)
        ]


class LocalSession(_Session):
    """`session()`'s API in this process: each job goes through `execute`, as on a box, with
    no HTTP (`cq.remote.local()`)."""

    def _target(self, emulator: Emulator) -> Target:
        device = emulator.device
        return "emu:gpu" if device is not None and device.type == "cuda" else "emu:cpu"

    def _identity(self) -> tuple[str | None, int]:
        return None, _jobs.MAX_SECONDS

    def _start(self, job: dict[str, Any], *, wait: bool) -> _Ticket:
        text = dump_document(job)  # checked as the site and the box would
        answer = execute(json.loads(text))
        return _LocalTicket(json.loads(_canonical.encode(answer)), digest_of(text))

    def __enter__(self) -> "LocalSession":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def __repr__(self) -> str:
        return f"LocalSession(emulator={self.emulator!r})"


class RemoteSession(_Session):
    """A session on the user's own box (`cq.remote.session(...)`): a context manager that
    stops the box on exit unless `keep=True`."""

    def __init__(
        self,
        client: Client,
        view: dict[str, Any],
        *,
        target: Target,
        keep: bool,
        max_minutes: int,
    ) -> None:
        super().__init__(None)
        session_id = view.get("id")
        if not isinstance(session_id, str) or not session_id:
            raise RemoteError("the site's session view has no id", code="bad_response")
        self._client = client
        self._view = view
        self._keep = keep
        self._max_seconds = min(_jobs.MAX_SECONDS, max_minutes * 60)
        self._closed = False
        self._id = session_id
        self._target_name: Target = target

    @property
    def id(self) -> str:
        """The session's id (a UUID)."""
        return self._id

    @property
    def target(self) -> Target:
        """ "emu:cpu" or "emu:gpu"."""
        return self._target_name

    def _target(self, emulator: Emulator) -> Target:
        return self.target

    def _identity(self) -> tuple[str | None, int]:
        return self.id, self._max_seconds

    def _start(self, job: dict[str, Any], *, wait: bool) -> _Ticket:
        if self._closed:
            raise RemoteError(f"session {self.id} is closed", code="session_closed")
        text = dump_document(job)  # checked before it leaves: a refusal here costs nothing
        response = self._client.request(
            "POST", f"/v1/jobs?wait={WAIT if wait else 0}", body=text, idempotency=idempotency_key()
        )
        return _RemoteTicket(self._client, response.data, response.replayed, digest_of(text))

    def status(self) -> SessionStatus:
        """The session as the site sees it now."""
        self._view = self._client.request("GET", f"/v1/sessions/{self.id}").data
        return SessionStatus._from_view(self._view)

    def close(self) -> None:
        """Stop the session's box (`DELETE /v1/sessions/{id}`). Jobs can't be sent after."""
        if self._closed:
            return
        self._view = self._client.request("DELETE", f"/v1/sessions/{self.id}").data
        self._closed = True
        log.info("session %s: stopping", self.id)

    def _wait_ready(self) -> None:
        """Long-poll the session until it's ready, logging each boot mark."""
        view, shown = self._view, 0
        pace = _Pace()
        state: str | None = None
        began: float | None = None  # the last long-poll's start (None before the first)
        while True:
            marks = view.get("marks")
            marks = marks if isinstance(marks, list) else []
            for mark in marks[shown:]:
                name = mark.get("mark") if isinstance(mark, Mapping) else mark
                log.info("session %s: %s", self.id, printable(str(name), 200))
            changed = len(marks) != shown or str(view.get("state")) != state
            shown = len(marks)
            state = str(view.get("state"))
            if state == "ready":
                self._view = view
                return
            if state in ENDED:
                reason = view.get("end_reason")
                raise RemoteError(
                    f"session {self.id} ended before it was ready ({printable(state, 64)}"
                    + (f": {printable(str(reason), 500)})" if reason else ")"),
                    code="session_failed",
                    status=state,
                )
            if began is not None:
                pace.after(began, changed)
            since = urllib.parse.quote(f"{state}:{len(marks)}")
            began = time.monotonic()
            view = self._client.request(
                "GET", f"/v1/sessions/{self.id}?wait={WAIT}&since={since}"
            ).data

    def __enter__(self) -> "RemoteSession":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._keep:
            return
        try:
            self.close()
        except RemoteError:
            if value is None:
                raise
            log.warning("session %s: couldn't stop it after an error", self.id)

    def __repr__(self) -> str:
        state = self._view.get("state")
        return f"RemoteSession(id={self.id!r}, target={self.target!r}, state={state!r})"


def session(
    target: Target,
    *,
    max_minutes: int,
    idle_minutes: int | None = None,
    tier: str | None = None,
    keep: bool = False,
    api_key: str | None = None,
    url: str | None = None,
) -> RemoteSession:
    """Open (or reuse) a session on your own box and wait until it's ready, logging its boot
    marks on the "cosmiq.remote" logger (D45: no job runs without one).

    - `target`: "emu:cpu" or "emu:gpu";
    - `max_minutes`: the longest it may run (your plan's limit caps it); `idle_minutes`: stop
      it after that long without a job (your plan's idle stop caps it); `tier`: a GPU tier
      (default: your plan's lowest);
    - `keep`: leave the box running when the `with` block ends (default: stop it);
    - `api_key`: else `COSMIQ_API_KEY`, else ~/.config/cosmiq/credentials (mode 600);
    - `url`: the site, else `COSMIQ_URL`, else https://identityoperator.com.

    The box is billed in minutes, as Code Studio's are; a job that runs again after its worker
    was lost costs the minutes it takes again (docs/remote.md)."""
    if target not in TARGETS:
        raise FormatError(f"target is 'emu:cpu' or 'emu:gpu', not {target!r}")
    max_minutes = _minutes(max_minutes, "max_minutes")
    body: dict[str, Any] = {"target": target, "max_minutes": max_minutes}
    if idle_minutes is not None:
        body["idle_minutes"] = _minutes(idle_minutes, "idle_minutes")
    if tier is not None:
        if not isinstance(tier, str) or not tier:
            raise FormatError(f"tier is a GPU tier's name, not {tier!r}")
        body["tier"] = tier
    if not isinstance(keep, bool):
        raise FormatError(f"keep must be True or False, not {keep!r}")
    client = Client(resolve_url(url), resolve_key(api_key))
    response = client.request("POST", "/v1/sessions", body=body, idempotency=idempotency_key())
    if response.data.get("target") != target:
        found = printable(str(response.data.get("target")), 64)
        raise RemoteError(
            f"the site answered with a session for {found}, not {target}: it isn't used (no "
            "job would run on it)",
            code="bad_response",
        )
    remote = RemoteSession(client, response.data, target=target, keep=keep, max_minutes=max_minutes)
    log.info("session %s: %s for %d minutes", remote.id, target, max_minutes)
    try:
        remote._wait_ready()
    except BaseException:
        if not keep:
            try:
                remote.close()
            except RemoteError:
                log.warning("session %s: couldn't stop it", remote.id)
        raise
    return remote


def local(*, emulator: Emulator | None = None) -> LocalSession:
    """The remote API in this process: each job is checked and run by `execute`, as a box
    would, without HTTP. For tests and offline work; `emulator` is the default for runs."""
    return LocalSession(emulator)


def _minutes(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise FormatError(f"{name} is a whole number of minutes >= 1, not {value!r}")
    return value
