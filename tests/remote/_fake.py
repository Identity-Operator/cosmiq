"""An in-process fake of the site's `/v1` (Stage 4 contracts §3), on a threaded `http.server`
bound to 127.0.0.1: sessions that boot through marks, jobs run by `cosmiq.remote.execute`,
idempotency (required, replayed, refused when reused, in flight), long-polls, cancel and
error bodies. Knobs drop a response after the request was processed, or answer a request
with an error before it is, so the client's retries can be tested.

Stage 5 (contracts §A7): vQPU jobs (no session; run with a lease whose seed the site draws),
`GET /v1/targets`, and receipts beside each vQPU result, signed with a test ed25519 key.

Stage 8.5: a vQPU job's view has its `clock` and `projected_seconds`, booked as the site books it
(`sdk_vqpu_fixes_2.sql:520`) on its target's shot clock in `targets` when the job is created (a
test changes the rate there), and `vqpu_spent()` sums what the site counts.
"""

import base64
import hashlib
import json
import math
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from cosmiq.formats import _canonical, _digital
from cosmiq.remote import execute

KEY = "cq_abcd1234_" + "s3cr3t-" * 6 + "X"  # 43 characters of secret
SIGNING = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
"""The test site's receipt key (a fixed one: never a real key)."""
KEY_ID = "test-key-1"
PUBLIC = base64.b64encode(
    SIGNING.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
).decode()
ROTATED = Ed25519PrivateKey.from_private_bytes(bytes(range(32, 64)))
"""A second test key, for rotation: listed only once a test adds it."""


def listed(key_id: str, private: Ed25519PrivateKey, valid_from: str) -> dict[str, Any]:
    """A `/v1/targets` key entry for a private key."""
    public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return {
        "key_id": key_id,
        "public_key": base64.b64encode(public).decode(),
        "valid_from": valid_from,
        "valid_until": None,
    }


def target(device: str = "cosmiq-ref-1") -> dict[str, Any]:
    """A `/v1/targets` entry (contracts §A7)."""
    return {
        "id": f"vqpu:{device}",
        "status": "online",
        "queue_depth": 0,
        "next_window": {"start": "2026-11-02T00:00:00Z", "end": "2026-11-02T01:00:00Z"},
        "calibration_id": f"{device}/2026-10-31T00:00Z",
        "shot_rate_hz": 2.0,
        "job_overhead_s": 2.0,
        "max_atoms": 20,
        "keys": [
            {
                "key_id": "old-key",
                "public_key": base64.b64encode(bytes(32)).decode(),
                "valid_from": "2026-01-01T00:00:00Z",
                "valid_until": "2026-06-01T00:00:00Z",
            },
            {
                "key_id": KEY_ID,
                "public_key": PUBLIC,
                "valid_from": "2026-10-01T00:00:00Z",
                "valid_until": None,
            },
        ],
    }


TERMINAL = ("completed", "failed", "cancelled", "expired")
BOOT = (("booting", "rented"), ("booting", "image pulled"), ("ready", "worker up"))
"""Each GET of a booting session moves it one step: (state, the mark it adds)."""


@dataclass
class Failure:
    """Answer the next request matching `method` and `route` (a path prefix) with this,
    before processing it."""

    method: str
    route: str
    status: int
    body: dict[str, Any] | None = None
    headers: dict[str, str] = field(default_factory=dict)


class FakeSite:
    def __init__(self, *, wait_cap: float = 0.3) -> None:
        self.wait_cap = wait_cap
        self.requests: list[tuple[str, str]] = []
        self.headers: list[dict[str, str]] = []
        self.sessions: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.idempotency: dict[str, tuple[str, int, dict[str, Any]]] = {}
        self.failures: list[Failure] = []
        self.drops: list[tuple[str, str]] = []
        self.in_flight: set[str] = set()
        self.run_jobs = True
        self.boot: tuple[tuple[str, str], ...] = BOOT
        self.on_job: Callable[[dict[str, Any]], None] | None = None
        self.tamper: Callable[[dict[str, Any]], dict[str, Any]] | None = None
        """Changes every job view before it's sent (a buggy or hostile site)."""
        self.script: dict[int, str] | None = None
        """Waits answered at once: on the n-th GET of a job, its status becomes this ("run"
        runs it)."""
        self.polls = 0
        self.lease_seed = 1234567890123456789
        """The seed the next vQPU job's lease carries (each job takes the next)."""
        self.max_atoms = 20
        self.signer: tuple[str, Ed25519PrivateKey] = (KEY_ID, SIGNING)
        """The key the site signs receipts with now."""
        self.targets: list[dict[str, Any]] = [
            target(d) for d in ("cosmiq-ref-1", "cosmiq-ref-1-ideal")
        ]
        self.stall = 0
        """The first `stall` session long-polls answer at once with nothing new."""
        self.condition = threading.Condition()
        site = self

        class Handler(_Handler):
            fake = site

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host!s}:{port}"

    def __enter__(self) -> "FakeSite":
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()

    # --- what tests read and do ---------------------------------------------------------------

    def count(self, method: str, route: str) -> int:
        return sum(1 for m, p in self.requests if m == method and p.startswith(route))

    def finish(self, job_id: str) -> None:
        """Run a queued job now (with run_jobs off)."""
        with self.condition:
            job = self.jobs[job_id]
        self._execute(job)

    def vqpu_spent(self) -> tuple[float, int, int]:
        """What the site counts of its vQPU jobs, cancelled ones left out: their projected
        seconds (`math.fsum`), their shots x rows, and their number."""
        with self.condition:
            jobs = [
                j
                for j in self.jobs.values()
                if str(j["target"]).startswith("vqpu:") and j["status"] != "cancelled"
            ]
            seconds = math.fsum(j["projected_seconds"] for j in jobs)
            return seconds, sum(_digital.shots_total(j["_body"]) for j in jobs), len(jobs)

    def ready_session(self, target: str = "emu:cpu") -> str:
        """A session that is ready already."""
        session = self._new_session(target, 30, None)
        session["state"] = "ready"
        return str(session["id"])

    # --- behind the routes --------------------------------------------------------------------

    def _new_session(self, target: str, minutes: int, tier: str | None) -> dict[str, Any]:
        session: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "target": target,
            "tier": tier,
            "state": "provisioning",
            "marks": [],
            "max_until": "2026-11-01T01:00:00Z",
            "idle_minutes": 10,
            "created_at": "2026-11-01T00:00:00Z",
            "ready_at": None,
            "ended_at": None,
            "end_reason": None,
            "_step": 0,
            "_minutes": minutes,
        }
        self.sessions[str(session["id"])] = session
        return session

    def _advance(self, session: dict[str, Any]) -> None:
        if session["state"] in ("ready", "stopping", "stopped", "failed"):
            return
        step = session["_step"]
        if step < len(self.boot):
            state, mark = self.boot[step]
            session["state"] = state
            session["marks"].append({"mark": mark, "at": f"2026-11-01T00:00:0{step}Z"})
            session["_step"] = step + 1
            if state == "ready":
                session["ready_at"] = "2026-11-01T00:00:09Z"

    def _execute(self, job: dict[str, Any]) -> None:
        with self.condition:
            if job["status"] not in ("queued", "running"):
                return
            job["status"] = "running"
            job["attempt"] += 1
        if self.on_job is not None:
            self.on_job(job)
        vqpu = str(job["target"]).startswith("vqpu:")
        lease = None
        if vqpu:
            with self.condition:
                lease = {"seed": str(self.lease_seed), "max_atoms": self.max_atoms}
                self.lease_seed += 1
        answer = execute(job["_body"], lease=lease)
        with self.condition:
            if job["status"] == "running":
                if "error" in answer:
                    error = answer["error"]
                    job["status"] = "failed"
                    job["error"] = {
                        "code": error["code"],
                        "message": error["message"],
                        "details": error["details"],
                    }
                else:
                    job["status"] = "completed"
                    job["result"] = answer
                    if vqpu:
                        job["receipt"], job["signature"] = receipt(job, answer, self.signer)
                job["completed_at"] = "2026-11-01T00:00:10Z"
            self.condition.notify_all()

    def view(self, job: dict[str, Any], *, result: bool = True) -> dict[str, Any]:
        out = {k: v for k, v in job.items() if not k.startswith("_")}
        if not result:
            out["result"] = None
        session = self.sessions.get(str(job["session_id"]))
        out["session_state"] = None if session is None else session["state"]
        return out if self.tamper is None else self.tamper(json.loads(json.dumps(out)))


def _error(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": details or {}}}


class _Handler(BaseHTTPRequestHandler):
    fake: FakeSite

    def log_message(self, format: str, *args: Any) -> None:  # quiet
        return

    def do_GET(self) -> None:
        self._serve("GET")

    def do_POST(self) -> None:
        self._serve("POST")

    def do_DELETE(self) -> None:
        self._serve("DELETE")

    # --- plumbing -----------------------------------------------------------------------------

    def _serve(self, method: str) -> None:
        site = self.fake
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        with site.condition:
            site.requests.append((method, self.path))
            site.headers.append(dict(self.headers.items()))
            failure = next(
                (
                    f
                    for f in site.failures
                    if f.method == method and urlsplit(self.path).path.startswith(f.route)
                ),
                None,
            )
            if failure is not None:
                site.failures.remove(failure)
        if failure is not None:
            self._send(failure.status, failure.body, failure.headers)
            return
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            self._send(401, _error("UNAUTHORIZED", "this API key isn't valid"))
            return
        if method == "GET" and urlsplit(self.path).path == "/v1/targets":
            self._send(200, {"targets": site.targets})
            return
        parts = urlsplit(self.path)
        query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        status, body, headers = self._route(method, parts.path, query, raw)
        drop = (method, parts.path)
        with site.condition:
            dropped = any(m == method and parts.path.startswith(r) for m, r in site.drops)
            if dropped:
                site.drops.remove(
                    next((m, r) for m, r in site.drops if m == method and drop[1].startswith(r))
                )
        if dropped:
            self.close_connection = True  # processed, but the answer never arrives
            return
        self._send(status, body, headers)

    def _send(
        self, status: int, body: dict[str, Any] | None, headers: dict[str, str] | None = None
    ) -> None:
        data = b"" if body is None else json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _route(
        self, method: str, path: str, query: dict[str, str], raw: bytes
    ) -> tuple[int, dict[str, Any] | None, dict[str, str]]:
        site = self.fake
        segments = path.strip("/").split("/")
        if segments[:1] != ["v1"]:
            return 404, _error("NOT_FOUND", "no such route"), {}
        rest = segments[1:]
        cancel = len(rest) == 3 and rest[0] == "jobs" and rest[2] == "cancel"
        if method == "POST" and (rest in (["sessions"], ["jobs"]) or cancel):
            return self._idempotent(method, path, query, raw, rest)
        if method == "GET" and len(rest) == 2 and rest[0] == "sessions":
            return self._session(rest[1], query)
        if method == "DELETE" and len(rest) == 2 and rest[0] == "sessions":
            with site.condition:
                session = site.sessions.get(rest[1])
                if session is None:
                    return 404, _error("NOT_FOUND", "no such session"), {}
                session["state"] = "stopping"
                session["end_reason"] = "stopped by the user"
                return 200, _public(session), {}
        if method == "GET" and len(rest) == 2 and rest[0] == "jobs":
            return self._job(rest[1], query)
        if method == "GET" and rest == ["jobs"]:
            with site.condition:
                jobs = [site.view(j, result=False) for j in site.jobs.values()]
            return 200, {"jobs": jobs, "next_cursor": None}, {}
        return 404, _error("NOT_FOUND", "no such route"), {}

    def _idempotent(
        self, method: str, path: str, query: dict[str, str], raw: bytes, rest: list[str]
    ) -> tuple[int, dict[str, Any] | None, dict[str, str]]:
        site = self.fake
        key = self.headers.get("Idempotency-Key")
        if not key or not 8 <= len(key) <= 128:
            return 400, _error("IDEMPOTENCY_KEY_REQUIRED", "send an Idempotency-Key"), {}
        digest = hashlib.sha256(path.encode() + b"\n" + raw).hexdigest()
        with site.condition:
            if key in site.in_flight:
                site.in_flight.discard(key)
                return (
                    409,
                    _error("IN_FLIGHT", "that request is still running"),
                    {"Retry-After": "2"},
                )
            stored = site.idempotency.get(key)
        if stored is not None:
            if stored[0] != digest:
                return (
                    422,
                    _error("IDEMPOTENCY_KEY_REUSED", "that key was used for another body"),
                    {},
                )
            return 200, stored[2], {"Idempotent-Replayed": "true"}
        if rest == ["sessions"]:
            status, body = self._start_session(raw)
        elif rest == ["jobs"]:
            if len(raw) > 2**20:
                return 413, _error("TOO_LARGE", "the job is larger than 1 MiB"), {}
            status, body, job = self._create_job(raw)
            if job is not None:
                with site.condition:
                    site.idempotency[key] = (digest, status, site.view(job))
                if site.run_jobs:
                    site._execute(job)
                wait = min(float(query.get("wait", "0")), site.wait_cap)
                if wait > 0:
                    with site.condition:
                        site.condition.wait_for(lambda: job["status"] in TERMINAL, timeout=wait)
                        body = site.view(job)
                return status, body, {}
            return status, body, {}
        else:
            status, body = self._cancel(rest[1])
        if status < 400:
            with site.condition:
                site.idempotency[key] = (digest, status, body)
        return status, body, {}

    def _start_session(self, raw: bytes) -> tuple[int, dict[str, Any]]:
        site = self.fake
        body = json.loads(raw)
        if body.get("target") not in ("emu:cpu", "emu:gpu") or not isinstance(
            body.get("max_minutes"), int
        ):
            return 400, _error("BAD_REQUEST", "target and max_minutes, please")
        with site.condition:
            for session in site.sessions.values():
                if session["target"] == body["target"] and session["state"] in (
                    "provisioning",
                    "booting",
                    "ready",
                ):
                    return 200, _public(session)
            session = site._new_session(body["target"], body["max_minutes"], body.get("tier"))
            return 201, _public(session)

    def _session(
        self, session_id: str, query: dict[str, str]
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        site = self.fake
        with site.condition:
            session = site.sessions.get(session_id)
            if session is None:
                return 404, _error("NOT_FOUND", "no such session"), {}
            since = query.get("since")
            if since == f"{session['state']}:{len(session['marks'])}" and query.get("wait"):
                if site.stall > 0:
                    site.stall -= 1
                else:
                    site._advance(session)
            return 200, _public(session), {}

    def _create_job(self, raw: bytes) -> tuple[int, dict[str, Any], dict[str, Any] | None]:
        site = self.fake
        try:
            body = json.loads(raw)
        except ValueError:
            return 400, _error("INVALID_JOB", "not JSON"), None
        if body.get("format") != "cosmiq.job/1":
            return 400, _error("INVALID_JOB", "format must be cosmiq.job/1"), None
        with site.condition:
            session = site.sessions.get(str(body.get("session_id")))
            vqpu = str(body.get("target")).startswith("vqpu:")
            if vqpu and body.get("session_id") is not None:
                return 400, _error("INVALID_JOB", "a vqpu job has no session"), None
            if not vqpu and (
                session is None
                or session["state"] != "ready"
                or session["target"] != body.get("target")
            ):
                return 409, _error("NO_SESSION", "no live session of yours with that id"), None
            job = {
                "id": str(uuid.uuid4()),
                "session_id": None if session is None else session["id"],
                "target": body["target"],
                "status": "queued",
                "attempt": 0,
                "created_at": "2026-11-01T00:00:05Z",
                "started_at": None,
                "completed_at": None,
                "error": None,
                "result": None,
                "metadata": body.get("metadata", {}),
                "_body": body,
                "_digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
            }
            if vqpu:
                job["clock"] = (body.get("vqpu") or {}).get("clock")
                job["projected_seconds"] = _booked(site.targets, body)
            site.jobs[job["id"]] = job
            return 201, site.view(job), job

    def _job(
        self, job_id: str, query: dict[str, str]
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        site = self.fake
        with site.condition:
            job = site.jobs.get(job_id)
            if job is None:
                return 404, _error("NOT_FOUND", "no such job"), {}
            wait = min(float(query.get("wait", "0")), site.wait_cap)
            since = query.get("since")
            if site.script is not None:
                site.polls += 1
                step = site.script.get(site.polls)
                if step == "run":
                    site._execute(job)  # the condition's lock is re-entrant
                elif step is not None:
                    job["status"] = step
                return 200, site.view(job), {}
            if wait > 0 and since == job["status"]:
                started = time.monotonic()
                site.condition.wait_for(
                    lambda: job["status"] != since,
                    timeout=max(0.0, wait - (time.monotonic() - started)),
                )
            return 200, site.view(job), {}

    def _cancel(self, job_id: str) -> tuple[int, dict[str, Any]]:
        site = self.fake
        with site.condition:
            job = site.jobs.get(job_id)
            if job is None:
                return 404, _error("NOT_FOUND", "no such job")
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["error"] = {"code": "interrupted", "message": "cancelled before it started"}
                site.condition.notify_all()
            return 200, site.view(job)


def _booked(targets: list[dict[str, Any]], body: dict[str, Any]) -> float | None:
    """A vQPU job's projected seconds as the site books it: its target's job_overhead_s +
    shots_total / shot_rate_hz now (None for a target not listed, or a body without shots)."""
    entry = next((t for t in targets if t["id"] == body["target"]), None)
    try:
        shots = _digital.shots_total(body)
    except (KeyError, TypeError, ValueError):
        return None
    if entry is None:
        return None
    return float(entry["job_overhead_s"] + float(shots) / entry["shot_rate_hz"])


def _public(session: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in session.items() if not k.startswith("_")}


def receipt(
    job: dict[str, Any],
    result: dict[str, Any],
    signer: tuple[str, Ed25519PrivateKey] = (KEY_ID, SIGNING),
) -> tuple[dict[str, Any], str]:
    """A vQPU job's receipt and its signature (contracts §A7), as the site writes them."""
    block = result["vqpu"]
    body = job["_body"]
    written = {
        "domain": "cosmiq.vqpu-receipt/1",
        "key_id": signer[0],
        "job_id": job["id"],
        "target": job["target"],
        "device_id": block["device_id"],
        "capabilities_version": block["capabilities_version"],
        "calibration_id": block["calibration_id"],
        "emulator": block["emulator"],
        "job_digest": result["job_digest"],
        "result_digest": _canonical.sha256(json.loads(json.dumps(result))),
        "queued_at": "2026-11-01T00:00:05Z",
        "started_at": "2026-11-01T00:00:06Z",
        "released_at": "2026-11-01T00:00:10Z",
        "projected_seconds": 2.0 + block["shots_total"] / 2.0,
        "clock": (body.get("vqpu") or {}).get("clock", "fast"),
    }
    signed = signer[1].sign(_canonical.encode(written).encode("utf-8"))
    return written, base64.b64encode(signed).decode()
