"""An in-process fake of the site's runtime routes (7b contracts: B R3 with section 1's changes,
L2-L12) and of its storage's signed URLs, on a threaded `http.server` at 127.0.0.1.

- **Key routes** (`Authorization: Bearer KEY`): the image, uploads, create (fresh and resume,
  idempotent), a run's view (`?wait=`, `?urls=1`), its events, stop, the active list; and the
  virtual QPU's `GET /v1/targets` (`targets`, for a rehearsal's snapshot, 7a-2).
- **Runtime routes** (`Authorization: Runtime <the run's token>`): events, objects, commit,
  result. Each run's token is its own.
- **Storage**: a signed PUT stores the bytes once (a second PUT to the path is refused as the
  local stack refuses it, a 400 whose body says 409); a signed GET returns them.
- **Rules** answer a matching request with a status, or with no answer at all, before it's
  processed or after (a dropped response); `down` drops every request (an outage).

Tests play the worker's part with `lease` and `finish`.

Stage 8.5 (sweeps): `jobs_at_once` is the plan's limit on runs at once, a fresh run's create past
it answered 403 PLAN_LIMIT as the site's session start answers it; `timeline` holds the number of
runs not ended after each create and each end. A 429 on a start is a `Rule`, and a changed
request under a used key is the site's 409 IDEMPOTENCY_MISMATCH."""

import hashlib
import json
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from cosmiq.runtime._manifest import ImageManifest

KEY = "cq_abcd1234_" + "s3cr3t-" * 6 + "X"
IMAGE_ID = "ab" * 32
TERMINAL = ("completed", "failed", "stopped", "lost")
KEEP = 3


@dataclass
class Rule:
    """Answer the next `times` requests whose method is `method` and whose path matches the
    regex `route`: with `status` (and `body`, `headers`), or with no answer when `status` is 0.
    `after`: the request is processed first, and its answer replaced (or dropped)."""

    method: str
    route: str
    status: int = 0
    body: object = None
    headers: dict[str, str] = field(default_factory=dict)
    times: int = 1
    after: bool = False


def error(code: str, message: str = "refused") -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


MAX_CFG_JS = 256 * 1024
"""L19: the site's cfg cap, on `JSON.stringify(cfg)` in UTF-8 (4 times cosmiq's 64 KiB)."""
MAX_BODY_JS = 16384
"""L13 (corrected): the site's per-event cap, on `JSON.stringify(body)` in UTF-8: 4 times
cosmiq's 4,096, since JavaScript writes a float up to 22/6 times as long (`1e+20` as 21 digits)."""


def js_number(x: float) -> str:
    """A number as JavaScript's `String(x)` writes it (ECMA-262 Number::toString): the same
    shortest digits as Python's `repr`, placed as JavaScript places them."""
    if x == 0:
        return "0"
    exponent = Decimal(repr(abs(float(x)))).normalize().as_tuple()
    digits = "".join(str(d) for d in exponent.digits)
    k, n = len(digits), len(digits) + int(exponent.exponent)
    if k <= n <= 21:
        text = digits + "0" * (n - k)
    elif 0 < n <= 21:
        text = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        text = "0." + "0" * -n + digits
    else:
        mantissa = digits[0] + ("." + digits[1:] if k > 1 else "")
        text = f"{mantissa}e{'+' if n - 1 >= 0 else '-'}{abs(n - 1)}"
    return ("-" if x < 0 else "") + text


def js_stringify(value: object) -> str:
    """`JSON.stringify(value)` as the site's JavaScript writes it (no spaces, raw non-ASCII)."""
    if isinstance(value, dict):
        items = (f"{json.dumps(k, ensure_ascii=False)}:{js_stringify(v)}" for k, v in value.items())
        return "{" + ",".join(items) + "}"
    if isinstance(value, list):
        return "[" + ",".join(js_stringify(v) for v in value) + "]"
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int) and abs(value) < 2**53:
        return str(value)
    if isinstance(value, int | float):
        return js_number(float(value))
    raise TypeError(f"not JSON: {type(value).__name__}")


class FakeRuntimeSite:
    def __init__(self, *, wait_cap: float = 0.2) -> None:
        self.wait_cap = wait_cap
        self.cond = threading.Condition()
        self.rules: list[Rule] = []
        self.requests: list[dict[str, Any]] = []
        self.down = False
        self.storage_delay = 0.0
        """Seconds storage waits before it answers (a slow tunnel)."""
        self.storage_trickle = 0.0
        """Seconds between the bytes of a download's body, sent one by one (a slow link)."""
        self.trickled = 0
        """Bytes sent so far that way."""
        self.image: dict[str, Any] = {
            "image_id": IMAGE_ID,
            "image": "vastai/pytorch@sha256:" + "cd" * 32,
            "lock_sha256": "ef" * 32,
            "wheel_sha256": "01" * 32,
            "versions": {"python": "3.12.9", "torch": "2.8.0", "cosmiq": "x", "cuda": "12.9"},
            "manifest": {**ImageManifest.local().to_json(), "image_id": IMAGE_ID},
        }
        self.runtimes: dict[str, dict[str, Any]] = {}
        self.targets: list[dict[str, Any]] = []
        """`GET /v1/targets`'s entries."""
        self.tokens: dict[str, str] = {}
        self.uploads: dict[str, dict[str, Any]] = {}
        self.objects: dict[str, dict[str, Any]] = {}
        self.storage: dict[str, bytes] = {}
        self.grants: dict[str, str] = {}
        self.events: dict[str, dict[int, dict[str, Any]]] = {}
        self.idempotency: dict[str, tuple[str, int, dict[str, Any]]] = {}
        self.jobs_at_once: int | None = None
        """The plan's runs at once (None: no limit)."""
        self.timeline: list[int] = []
        """Runs not ended, after each create and each end."""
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

    def __enter__(self) -> "FakeRuntimeSite":
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()

    # --- what tests read and do -----------------------------------------------------------------

    def add(self, *rules: Rule) -> None:
        with self.cond:
            self.rules.extend(rules)

    def count(self, method: str, route: str) -> int:
        """Requests whose method is `method` and whose path matches the regex `route`."""
        with self.cond:
            return sum(
                1 for r in self.requests if r["method"] == method and re.fullmatch(route, r["path"])
            )

    def runtime(
        self,
        *,
        status: str = "running",
        lineage: str | None = None,
        resumed_from: str | None = None,
        session: str | None = None,
        opened: bool = True,
        max_minutes: int = 30,
        entry: str = "m:f",
    ) -> tuple[str, str]:
        """A runtime record as if created and leased: its id and its token."""
        with self.cond:
            rid = self._new_runtime(
                entry=entry,
                cfg={},
                max_minutes=max_minutes,
                upload=None,
                sha256="00" * 32,
                session=session or str(uuid.uuid4()),
                opened=opened,
                lineage=lineage,
                resumed_from=resumed_from,
            )
            token = self.lease(rid, status)
        return rid, token

    def lease(self, rid: str, status: str = "running") -> str:
        """The worker's lease: the run `starting` or `running`, with a fresh token."""
        with self.cond:
            token = secrets.token_urlsafe(32)
            self.tokens[token] = rid
            run = self.runtimes[rid]
            run["status"] = status
            run["started_at"] = "2026-11-10T00:00:01.000Z"
            self.cond.notify_all()
        return token

    def finish(self, rid: str, status: str, **detail: Any) -> None:
        """The worker's complete: a terminal status and its detail."""
        with self.cond:
            run = self.runtimes[rid]
            run["status"] = status
            run["status_detail"] = detail or None
            run["ended_at"] = "2026-11-10T00:01:00.000Z"
            run["box_seconds"] = 59.25  # the site serves a float (cM1)
            if status != "completed":
                run["result"] = None
                run["_has_result"] = False
            self.timeline.append(self.live())
            self.cond.notify_all()

    def live(self) -> int:
        """Runs not ended (under self.cond)."""
        return sum(1 for r in self.runtimes.values() if r["status"] not in TERMINAL)

    def objects_of(self, rid: str, kind: str = "checkpoint") -> list[dict[str, Any]]:
        with self.cond:
            return [o for o in self.objects.values() if o["runtime"] == rid and o["kind"] == kind]

    def committed(self, rid: str) -> list[int]:
        return sorted(o["step"] for o in self.objects_of(rid) if o["state"] == "committed")

    def stored_events(self, rid: str) -> list[dict[str, Any]]:
        with self.cond:
            return [self.events.get(rid, {})[s] for s in sorted(self.events.get(rid, {}))]

    def put_event(self, rid: str, seq: int, kind: str, **body: Any) -> None:
        with self.cond:
            self.events.setdefault(rid, {})[seq] = {
                "seq": seq,
                "t": 1.0,
                "type": kind,
                "body": body,
            }
            self.cond.notify_all()

    def checkpoint(self, rid: str, step: int, data: bytes, *, count: int = 0) -> str:
        """A committed checkpoint of `rid`, as if its box uploaded it: its object id."""
        with self.cond:
            oid = self._object(rid, "checkpoint", step, hashlib.sha256(data).hexdigest(), len(data))
            self.objects[oid]["state"] = "committed"
            self.objects[oid]["count"] = count
            self.storage[self.objects[oid]["path"]] = data
        return oid

    def log(self, rid: str, data: bytes) -> str:
        """A committed log object of `rid`: its object id."""
        with self.cond:
            oid = self._object(rid, "log", None, hashlib.sha256(data).hexdigest(), len(data))
            self.objects[oid]["state"] = "committed"
            self.storage[self.objects[oid]["path"]] = data
        return oid

    def get_url(self, path: str) -> str:
        """A signed GET of a storage path."""
        grant = secrets.token_urlsafe(16)
        with self.cond:
            self.grants[grant] = path
        return f"{self.url}/storage/v1/object/sign/sdk-runtime/{path}?token={grant}"

    def put_url(self, path: str) -> str:
        grant = secrets.token_urlsafe(16)
        with self.cond:
            self.grants[grant] = path
        return f"{self.url}/storage/v1/object/upload/sign/sdk-runtime/{path}?token={grant}"

    # --- behind the routes (all under self.cond) ------------------------------------------------

    def _new_runtime(
        self,
        *,
        entry: str,
        cfg: object,
        max_minutes: int,
        upload: str | None,
        sha256: str,
        session: str,
        opened: bool,
        lineage: str | None,
        resumed_from: str | None,
    ) -> str:
        rid = str(uuid.uuid4())
        self.runtimes[rid] = {
            "id": rid,
            "lineage_id": lineage or rid,
            "resumed_from": resumed_from,
            "session_id": session,
            "session_opened_by_runtime": opened,
            "status": "queued",
            "status_detail": None,
            "entry": entry,
            "max_minutes": max_minutes,
            "image_id": None,
            "created_at": "2026-11-10T00:00:00.000Z",
            "started_at": None,
            "deadline_at": None,
            "ended_at": None,
            "box_seconds": None,
            "unverified": False,
            "unverified_bypass_count": 0,
            "resume_step": None,
            "result": None,
            "_has_result": False,
            "_cfg": cfg,
            "_upload": upload,
            "_sha256": sha256,
            "_stop": False,
        }
        return rid

    def _object(self, rid: str, kind: str, step: int | None, sha256: str, nbytes: int) -> str:
        run = self.runtimes[rid]
        oid = str(uuid.uuid4())
        name = "final" if step is None else str(step)
        self.objects[oid] = {
            "id": oid,
            "runtime": rid,
            "lineage": run["lineage_id"],
            "kind": kind,
            "step": step,
            "sha256": sha256,
            "bytes": nbytes,
            "state": "pending",
            "path": f"u/{run['lineage_id']}/{rid}/{kind}-{name}-{oid}",
            "count": 0,
        }
        return oid

    def _lineage_committed(self, lineage: str) -> list[dict[str, Any]]:
        found = [
            o
            for o in self.objects.values()
            if o["lineage"] == lineage and o["kind"] == "checkpoint" and o["state"] == "committed"
        ]
        return sorted(found, key=lambda o: o["step"])

    def view(self, rid: str, *, urls: bool = False) -> dict[str, Any]:
        run = self.runtimes[rid]
        out = {k: v for k, v in run.items() if not k.startswith("_")}
        last = max(self.events.get(rid, {}), default=0)
        out["events"] = {"last_seq": last, "dropped": 0}
        out["checkpoints"] = []
        for o in sorted(self.objects.values(), key=lambda o: o["step"] or 0):
            if o["runtime"] == rid and o["kind"] == "checkpoint" and o["state"] == "committed":
                entry = {
                    "object_id": o["id"],
                    "step": o["step"],
                    "bytes": o["bytes"],
                    "sha256": o["sha256"],
                    "committed_at": "2026-11-10T00:00:30.000Z",
                    "unverified_bypass_count": o["count"],
                }
                if urls:
                    entry["url"] = self.get_url(o["path"])
                    entry["url_expires_at"] = "2026-11-10T02:00:00.000Z"
                out["checkpoints"].append(entry)
        logs = [
            o
            for o in self.objects.values()
            if o["runtime"] == rid and o["kind"] == "log" and o["state"] == "committed"
        ]
        out["log"] = None
        if logs:
            log = logs[0]
            out["log"] = {"bytes": log["bytes"], "sha256": log["sha256"]}
            if urls:
                out["log"]["url"] = self.get_url(log["path"])
                out["log"]["url_expires_at"] = "2026-11-10T02:00:00.000Z"
        if run["status"] != "completed":
            out["result"] = None
        return out

    def _ready(self, rid: str) -> None:
        """A runtime's lineage: the latest 3 committed checkpoints kept (R3)."""
        lineage = self.runtimes[rid]["lineage_id"]
        for old in self._lineage_committed(lineage)[:-KEEP]:
            old["state"] = "deleted"
            self.storage.pop(old["path"], None)


class _Handler(BaseHTTPRequestHandler):
    fake: FakeRuntimeSite
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # quiet
        return

    def do_GET(self) -> None:
        self._serve("GET")

    def do_POST(self) -> None:
        self._serve("POST")

    def do_PUT(self) -> None:
        self._serve("PUT")

    def _serve(self, method: str) -> None:
        site = self.fake
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        parts = urlsplit(self.path)
        query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        with site.cond:
            site.requests.append(
                {
                    "method": method,
                    "path": parts.path,
                    "query": query,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": raw,
                }
            )
            rule = next(
                (
                    r
                    for r in site.rules
                    if r.method == method and re.fullmatch(r.route, parts.path) and r.times > 0
                ),
                None,
            )
            if rule is not None:
                rule.times -= 1
                if rule.times == 0:
                    site.rules.remove(rule)
            down = site.down
        if down or (rule is not None and not rule.after):
            if down or rule is None or rule.status == 0:
                self.close_connection = True
                return
            self._send(rule.status, rule.body, rule.headers)
            return
        status, body, headers = self._route(method, parts.path, query, raw)
        if rule is not None:  # processed, then the rule's answer instead
            if rule.status == 0:
                self.close_connection = True
                return
            status, body, headers = rule.status, rule.body, rule.headers
        self._send(status, body, headers)

    def _trickle(self, data: bytes) -> None:
        """A download's body a byte at a time, until it ends or the client goes."""
        site = self.fake
        for i in range(len(data)):
            try:
                self.wfile.write(data[i : i + 1])
                self.wfile.flush()
            except OSError:
                return
            with site.cond:
                site.trickled += 1
            time.sleep(site.storage_trickle)

    def _send(self, status: int, body: object, headers: dict[str, str] | None = None) -> None:
        if isinstance(body, bytes):
            data, kind = body, "application/octet-stream"
        else:
            data, kind = (
                (b"" if body is None else json.dumps(body).encode("utf-8")),
                "application/json",
            )
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if isinstance(body, bytes) and self.fake.storage_trickle:
            self._trickle(data)
            return
        self.wfile.write(data)

    # --- routes ----------------------------------------------------------------------------------

    def _route(
        self, method: str, path: str, query: dict[str, str], raw: bytes
    ) -> tuple[int, object, dict[str, str]]:
        site = self.fake
        segments = path.strip("/").split("/")
        if segments[:1] == ["storage"]:
            return self._storage(method, segments, query, raw)
        auth = self.headers.get("Authorization", "")
        if method == "GET" and segments == ["v1", "targets"]:
            if auth != f"Bearer {KEY}":
                return 401, error("UNAUTHORIZED"), {}
            with site.cond:
                return 200, {"targets": list(site.targets)}, {}
        if segments[:2] != ["v1", "runtimes"]:
            return 404, error("NOT_FOUND"), {}
        rest = segments[2:]
        if auth.startswith("Runtime "):
            with site.cond:
                rid = site.tokens.get(auth.removeprefix("Runtime "))
            if rid is None:
                return 401, error("UNAUTHORIZED"), {}
            if len(rest) < 2 or rest[0] != rid:
                return 404, error("NOT_FOUND"), {}
            with site.cond:
                if site.runtimes[rid]["status"] in TERMINAL:
                    return 410, error("RUNTIME_GONE"), {}
                return self._runtime_route(method, rid, rest[1:], raw)
        if auth != f"Bearer {KEY}":
            return 401, error("UNAUTHORIZED"), {}
        with site.cond:
            return self._key_route(method, rest, query, raw)

    def _key_route(
        self, method: str, rest: list[str], query: dict[str, str], raw: bytes
    ) -> tuple[int, object, dict[str, str]]:
        site = self.fake
        if method == "GET" and rest == ["image"]:
            return 200, site.image, {}
        if method == "GET" and rest == [] and query.get("active") == "1":
            live = [
                site.view(r) for r, run in site.runtimes.items() if run["status"] not in TERMINAL
            ]
            return 200, {"runtimes": live}, {}
        if method == "POST" and rest in (["uploads"], []):
            return self._idempotent(rest, raw)
        if not rest or rest[0] not in site.runtimes:
            return 404, error("NOT_FOUND", "no such runtime"), {}
        rid = rest[0]
        if method == "GET" and len(rest) == 1:
            wait = min(float(query.get("wait", 0)), site.wait_cap)
            before = json.dumps(site.view(rid))
            if site.runtimes[rid]["status"] not in TERMINAL and wait > 0:
                site.cond.wait_for(lambda: json.dumps(site.view(rid)) != before, wait)
            return 200, site.view(rid, urls=query.get("urls") == "1"), {}
        if method == "GET" and rest[1:] == ["events"]:
            after = int(query.get("after", 0))
            wait = min(float(query.get("wait", 0)), site.wait_cap)

            def found() -> list[dict[str, Any]]:
                stored = site.events.get(rid, {})
                return [stored[s] for s in sorted(stored) if s > after][:1000]

            if not found() and site.runtimes[rid]["status"] not in TERMINAL and wait > 0:
                site.cond.wait_for(lambda: bool(found()), wait)
            page = found()
            stored = site.events.get(rid, {})
            last = page[-1]["seq"] if page else after
            done = site.runtimes[rid]["status"] in TERMINAL and not any(s > last for s in stored)
            return (
                200,
                {
                    "events": page,
                    "last_seq": last,
                    "status": site.runtimes[rid]["status"],
                    "dropped": 0,
                    "done": done,
                },
                {},
            )
        if method == "POST" and rest[1:] == ["stop"]:
            run = site.runtimes[rid]
            if run["status"] == "queued":
                run["status"], run["ended_at"] = "stopped", "2026-11-10T00:00:05.000Z"
                run["status_detail"] = {
                    "code": "STOPPED",
                    "message": "stopped",
                    "final_commit": False,
                }
            elif run["status"] not in TERMINAL:
                run["_stop"] = True
            site.cond.notify_all()
            return 200, {"runtime": site.view(rid)}, {}
        return 404, error("NOT_FOUND"), {}

    def _idempotent(self, rest: list[str], raw: bytes) -> tuple[int, object, dict[str, str]]:
        site = self.fake
        key = self.headers.get("Idempotency-Key")
        if key is None:
            return 400, error("BAD_REQUEST", "no Idempotency-Key"), {}
        text = raw.decode("utf-8")
        stored = site.idempotency.get(key)
        if stored is not None:
            if stored[0] != text:
                return 409, error("IDEMPOTENCY_MISMATCH"), {}
            if rest == ["uploads"]:  # L18: the real site's replay shapes
                return 200, self._upload_again(str(stored[2]["upload_id"])), {}
            return 200, stored[2], {"Idempotent-Replayed": "true"}
        body = json.loads(text)
        status, answer = self._upload(body) if rest == ["uploads"] else self._create(body)
        if status < 300:
            site.idempotency[key] = (text, status, answer)
        return status, answer, {}

    def _upload_again(self, upload_id: str) -> dict[str, Any]:
        """A same-key replay of an upload (L18): its bytes stored, even once a runtime used them,
        "uploaded" with no URL; else a fresh signed URL (a URL is single-use)."""
        site = self.fake
        path = site.uploads[upload_id]["path"]
        if path in site.storage:
            return {
                "upload_id": upload_id,
                "url": None,
                "expires_at": None,
                "max_bytes": 16 * 1024 * 1024,
                "state": "uploaded",
            }
        return {
            "upload_id": upload_id,
            "url": site.put_url(path),
            "expires_at": "2026-11-10T02:00:00.000Z",
            "max_bytes": 16 * 1024 * 1024,
        }

    def _upload(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        site = self.fake
        upload_id = str(uuid.uuid4())
        path = f"u/uploads/{upload_id}.tar.gz"
        site.uploads[upload_id] = {"path": path, "bytes": body["bytes"], "sha256": body["sha256"]}
        return 200, {
            "upload_id": upload_id,
            "url": site.put_url(path),
            "expires_at": "2026-11-10T02:00:00.000Z",
            "max_bytes": 16 * 1024 * 1024,
        }

    def _create(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        site = self.fake
        session = body.get("session") or {}
        session_id = session.get("id")
        opened = session_id is None
        if "upload_id" not in body:  # a resume (P4): the source's code and cfg
            source = site.runtimes.get(str(body.get("resume_from")))
            if source is None or set(body) != {"resume_from", "max_minutes", "session"}:
                return 404, error("NOT_FOUND")
            if source["status"] == "completed":
                return 409, error("RESUME_COMPLETED")
            lineage = source["lineage_id"]
            if any(
                r["lineage_id"] == lineage and r["status"] not in TERMINAL
                for r in site.runtimes.values()
            ):
                return 409, error("LINEAGE_BUSY")
            kept = site._lineage_committed(lineage)
            if not kept:
                return 409, error("NOTHING_TO_RESUME")
            rid = site._new_runtime(
                entry=source["entry"],
                cfg=source["_cfg"],
                max_minutes=body["max_minutes"],
                upload=source["_upload"],
                sha256=source["_sha256"],
                session=session_id or str(uuid.uuid4()),
                opened=opened,
                lineage=lineage,
                resumed_from=source["id"],
            )
            site.runtimes[rid]["resume_step"] = kept[-1]["step"]
        else:
            if opened and site.jobs_at_once is not None and site.live() >= site.jobs_at_once:
                return 403, error("PLAN_LIMIT", "Your plan runs fewer jobs at once.")
            if not isinstance(body.get("cfg"), dict):  # L19: an object, or 400 NOT_JSON
                return 400, error("NOT_JSON", "cfg is a JSON object")
            if len(js_stringify(body["cfg"]).encode("utf-8")) > MAX_CFG_JS:
                return 413, error("TOO_LARGE", "cfg is over 256 KiB")
            upload = site.uploads.get(str(body["upload_id"]))
            if upload is None:
                return 404, error("NOT_FOUND")
            if body["image_id"] != site.image["image_id"]:
                return 409, error("IMAGE_CHANGED", "the image changed")
            stored = site.storage.get(upload["path"])
            if stored is None:
                return 409, error("UPLOAD_MISSING")
            if len(stored) != upload["bytes"] or body["sha256"] != upload["sha256"]:
                return 409, error("CODE_MISMATCH")
            rid = site._new_runtime(
                entry=body["entry"],
                cfg=body["cfg"],
                max_minutes=body["max_minutes"],
                upload=body["upload_id"],
                sha256=body["sha256"],
                session=session_id or str(uuid.uuid4()),
                opened=opened,
                lineage=None,
                resumed_from=None,
            )
        site.timeline.append(site.live())
        run_view = site.view(rid)
        return 201, {
            "runtime": run_view,
            "session": {"id": run_view["session_id"], "status": "provisioning", "opened": opened},
        }

    def _runtime_route(
        self, method: str, rid: str, rest: list[str], raw: bytes
    ) -> tuple[int, object, dict[str, str]]:
        site = self.fake
        run = site.runtimes[rid]
        if method == "POST" and rest == ["events"]:
            batch = json.loads(raw)["events"]
            if len(raw) > 256 * 1024 or len(batch) > 1000:
                return 413, error("TOO_LARGE"), {}
            for event in batch:  # L13: JSON.stringify(body), at most 16,384 bytes in UTF-8
                if len(js_stringify(event["body"]).encode("utf-8")) > MAX_BODY_JS:
                    return 413, error("TOO_LARGE", "an event's body is over 16 KiB"), {}
            stored = site.events.setdefault(rid, {})
            fresh = [e for e in batch if e["seq"] not in stored]
            for event in fresh:
                stored[event["seq"]] = event
                if event["type"] == "start" and run["image_id"] is None:
                    run["image_id"] = event["body"].get("image_id")
                if event["type"] in ("unverified", "status"):
                    count = event["body"].get("unverified_bypass_count", 0)
                    run["unverified_bypass_count"] = max(run["unverified_bypass_count"], count)
                    run["unverified"] = run["unverified_bypass_count"] > 0
            site.cond.notify_all()
            return (
                200,
                {
                    "accepted": len(fresh),
                    "duplicates": len(batch) - len(fresh),
                    "last_seq": max(stored, default=0),
                    "dropped": 0,
                },
                {},
            )
        if method == "POST" and rest == ["objects"]:
            body = json.loads(raw)
            kind, count = body.get("kind"), body.get("unverified_bypass_count")
            if type(count) is not int or count < 0 or kind not in ("checkpoint", "log"):
                return 400, error("BAD_REQUEST"), {}
            if (kind == "checkpoint") != ("step" in body):  # L5: a log has no step
                return 400, error("BAD_REQUEST", "step"), {}
            step = body.get("step")
            same = [
                o
                for o in site.objects.values()
                if o["runtime"] == rid
                and o["kind"] == kind
                and o["step"] == step
                and o["state"] != "deleted"
            ]
            if same and same[0]["sha256"] != body["sha256"]:
                return 409, error("OBJECT_CONFLICT"), {}
            if same and same[0]["state"] == "committed":
                return 200, {"object_id": same[0]["id"], "state": "committed"}, {}
            if same:
                o = same[0]
                return (
                    200,
                    {"object_id": o["id"], "url": site.put_url(o["path"]), "expires_at": ""},
                    {},
                )
            oid = site._object(rid, kind, step, body["sha256"], body["bytes"])
            site.objects[oid]["count"] = count
            path = site.objects[oid]["path"]
            return 201, {"object_id": oid, "url": site.put_url(path), "expires_at": ""}, {}
        if method == "POST" and len(rest) == 3 and rest[0] == "objects" and rest[2] == "commit":
            found = site.objects.get(rest[1])
            if found is None or found["runtime"] != rid or found["state"] == "deleted":
                return 404, error("NOT_FOUND"), {}
            if found["state"] != "committed":
                data = site.storage.get(found["path"])
                if data is None:
                    return 409, error("NOT_UPLOADED"), {}
                if len(data) != found["bytes"]:
                    found["state"] = "deleted"
                    site.storage.pop(found["path"], None)
                    return 409, error("SIZE_MISMATCH"), {}
                found["state"] = "committed"
                site._ready(rid)
                site.cond.notify_all()
            return 200, {"object_id": found["id"], "state": "committed", "step": found["step"]}, {}
        if method == "POST" and rest == ["result"]:
            if len(raw) > 1024 * 1024:
                return 413, error("TOO_LARGE"), {}
            text = raw.decode("utf-8")
            json.loads(text)  # L10: the value's JSON, any value
            if run["_has_result"] and run["_result_text"] != text:
                return 409, error("RESULT_CONFLICT"), {}
            run["_has_result"], run["_result_text"], run["result"] = True, text, json.loads(text)
            return 200, {"stored": True}, {}
        return 404, error("NOT_FOUND"), {}

    def _storage(
        self, method: str, segments: list[str], query: dict[str, str], raw: bytes
    ) -> tuple[int, object, dict[str, str]]:
        site = self.fake
        if site.storage_delay:
            time.sleep(site.storage_delay)
        if "Authorization" in self.headers:  # a signed URL carries its own grant
            return 400, {"statusCode": "403", "error": "Authorization sent"}, {}
        with site.cond:
            path = site.grants.get(query.get("token", ""))
            if method == "PUT" and segments[1:5] == ["v1", "object", "upload", "sign"]:
                if path is None or "/".join(segments[6:]) != path:
                    return 400, {"statusCode": "403", "error": "Unauthorized"}, {}
                if path in site.storage:
                    return 400, {"statusCode": "409", "error": "Duplicate"}, {}
                site.storage[path] = raw
                return 200, {"Key": f"sdk-runtime/{path}"}, {}
            if method == "GET" and segments[1:4] == ["v1", "object", "sign"]:
                if path is None or "/".join(segments[5:]) != path:
                    return 400, {"statusCode": "403", "error": "Unauthorized"}, {}
                data = site.storage.get(path)
                if data is None:
                    return 404, {"statusCode": "404", "error": "not_found"}, {}
                return 200, data, {}
        return 404, error("NOT_FOUND"), {}
