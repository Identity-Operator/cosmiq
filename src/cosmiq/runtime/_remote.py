"""Remote runs from your machine (Stage 7b; Part A R1, the protocol of B R3 with section 1's
changes, section 3's refusal map, L2-L10): `train.submit(cfg)`, `cq.runtime.attach(id)`,
`cq.runtime.list(active=True)`, and the `RemoteRun` they give.

    run = train.submit({"steps": 2000})     # packed, uploaded, queued; it doesn't wait
    for event in run.events():              # Ctrl+C detaches; the run goes on
        ...
    result = run.result()                   # waits for the end; RUN_ENDED_WITHOUT_RESULT if
                                            # it didn't complete
    run = cq.runtime.attach(run_id)         # from another process

`submit`, in order: the image (`GET /v1/runtimes/image`: IMAGE_UNPINNED without one), the
package packed against its manifest (7a's packer, plus the box's caps, L7), the upload
(`POST /v1/runtimes/uploads`, then a signed PUT), and the run (`POST /v1/runtimes`). A session
the run opens ends with it; one you pass (`session=`) is never ended by the run. Nothing restarts
or resumes a run by itself (D70): `run.resume()` does, with the same code and cfg (P4)."""

import contextlib
import copy
import hashlib
import json
import math
import random
import re
import signal
import sys
import tarfile
import threading
import time
from collections.abc import Iterator, Mapping
from io import BytesIO
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, cast

from cosmiq._errors import FormatError
from cosmiq.remote import RemoteSession, _http
from cosmiq.remote._errors import RemoteError
from cosmiq.runtime import _checkpoint, _env, _local, _pack
from cosmiq.runtime._checkpoint import Checkpoint
from cosmiq.runtime._errors import RefusedError
from cosmiq.runtime._manifest import ImageManifest

if TYPE_CHECKING:
    from cosmiq.runtime._local import Runtime

STATUSES = ("queued", "starting", "running", "completed", "failed", "stopped", "lost")
TERMINAL = ("completed", "failed", "stopped", "lost")
REFUSALS = frozenset(
    {
        "PLAN_LIMIT",
        "SESSION_TOO_SHORT",
        "LINEAGE_BUSY",
        "CODE_MISMATCH",
        "QUOTA",
        "RESUME_COMPLETED",
        "IMAGE_CHANGED",
        "NOT_IN_V1",
        "RUNTIME_LOCAL_ONLY",
        "NOTHING_TO_RESUME",
    }
)
"""The site's codes cosmiq raises as `RefusedError`s of the same name (section 3, L8); any
other code stays a `RemoteError`, with the site's code and message."""
RENAMED = {"RUNTIME_TOKEN": "ALREADY_ON_A_BOX"}
BOX_FILES = 1997
"""Package files a box run takes: the executor's 2,000, less package.json, the entry file and
cfg.json (L7)."""
BOX_FILE_BYTES = 16 * 1024 * 1024
"""The largest file a box run takes (the executor's text-file cap, L7)."""
BOX_UNPACKED = 64 * 1024 * 1024
"""The box's unpacked cap, package.json included (L7)."""
BOX_PATH_BYTES = 1024
"""The longest package path a box run takes, in UTF-8 bytes (L22): under the box's run
directory, a much longer one unpacks, then fails at the start (ENAMETOOLONG)."""
KEY = re.compile(r"[A-Za-z0-9_-]{8,128}")
MAX_LOG = 32 * 1024 * 1024


# --- refusals ----------------------------------------------------------------------------------


def _refusal(error: RemoteError, *, run_route: bool) -> RefusedError | RemoteError:
    """Section 3's fixed map: the listed codes as refusals, RUNTIME_TOKEN as ALREADY_ON_A_BOX, and
    a 404 on a run's own routes as RUN_NOT_FOUND; anything else as it came."""
    if error.code in REFUSALS:
        return RefusedError(error.code, error.message)
    if error.code in RENAMED:
        return RefusedError(RENAMED[error.code], error.message)
    if run_route and error.status == 404:
        return RefusedError("RUN_NOT_FOUND", f"no run of yours has that id ({error.message})")
    return error


@contextlib.contextmanager
def _mapped(*, run_route: bool = False) -> Iterator[None]:
    try:
        yield
    except RemoteError as error:
        found = _refusal(error, run_route=run_route)
        if found is error:
            raise
        raise found from None


def _bad(what: str) -> RemoteError:
    return RemoteError(f"the site's answer has {what}", code="bad_response")


def _run_id(run_id: object) -> str:
    if not isinstance(run_id, str) or _http.UUID.fullmatch(run_id.strip().lower()) is None:
        raise FormatError(f"a run's id is a UUID, like those submit prints, not {run_id!r}")
    return run_id.strip().lower()


def _session_id(session: object) -> str | None:
    if session is None:
        return None
    if not isinstance(session, RemoteSession) or session.target != "emu:gpu":
        raise FormatError(
            f"session is a cq.remote.session('emu:gpu', ...) of yours, not {session!r}"
        )
    return session.id


def _key(idempotency_key: object) -> str | None:
    if idempotency_key is None:
        return None
    if not isinstance(idempotency_key, str) or KEY.fullmatch(idempotency_key) is None:
        raise FormatError(
            "idempotency_key is 8 to 128 characters of letters, digits, _ and -, not "
            f"{idempotency_key!r}"
        )
    return idempotency_key


def _derived(prefix: str, *parts: str) -> str:
    return prefix + hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:40]


def _on_a_box(what: str) -> None:
    if _env.on_a_box():
        raise RefusedError(
            "ALREADY_ON_A_BOX", f"{what} inside a run on a box: a run doesn't start another"
        )


# --- submit (R1.2) -----------------------------------------------------------------------------


def submit(
    runtime: "Runtime[..., Any]",
    cfg: object,
    *,
    session: RemoteSession | None = None,
    tier: str | None = None,
    idempotency_key: str | None = None,
    api_key: str | None = None,
    url: str | None = None,
    rehearse: object = None,
    resume_from: object = None,
) -> "RemoteRun":
    """`Runtime.submit`: see its docstring."""
    _on_a_box("submit")
    if rehearse is not None:
        raise RefusedError("NOT_IN_V1", "submit(rehearse=) isn't in v1")
    if resume_from is not None:
        raise RefusedError(
            "NOT_IN_V1",
            "submit(resume_from=) isn't in v1: run.resume() resumes a run with its own code and "
            "cfg",
        )
    text = _local._cfg_text(cfg)
    if not isinstance(cfg, dict):  # Part B R3.4: the site takes an object (L19)
        raise RefusedError(
            "NOT_JSON", f"a remote run's cfg is a JSON object (a dict), not a {type(cfg).__name__}"
        )
    session_id = _session_id(session)
    if tier is not None and (session is not None or not isinstance(tier, str) or not tier):
        raise FormatError(f"tier names a GPU tier for a session the run opens, not {tier!r}")
    key = _key(idempotency_key)
    client = _http.Client(_http.resolve_url(url), _http.resolve_key(api_key))
    image_id, manifest = _image(client)
    package = _pack.pack(runtime.function, runtime.include, manifest)
    _pack.listing(package, sys.stderr)
    _box_caps(package)
    upload = _upload(client, package, key)
    body = {
        "upload_id": upload,
        "sha256": package.sha256,
        "entry": package.entry,
        "cfg": json.loads(text),
        "max_minutes": runtime.max_minutes,
        "image_id": image_id,
        "resume_from": None,
        "session": {"id": session_id, "tier": tier},
    }
    return _create(client, body, _http.idempotency_key() if key is None else _derived("r-", key))


def _image(client: _http.Client) -> tuple[str, ImageManifest]:
    """The site's current image: its id and manifest (P2). IMAGE_UNPINNED without an id."""
    with _mapped():
        answer = client.request("GET", "/v1/runtimes/image").data
    image_id = answer.get("image_id")
    if image_id is None:
        raise RefusedError(
            "IMAGE_UNPINNED",
            "the site has no pinned box image yet, so no remote run starts on an unidentified one",
        )
    if not isinstance(image_id, str) or _http.HEX64.fullmatch(image_id) is None:
        raise _bad(f"an image_id that isn't 64 hex digits ({_http.printable(str(image_id), 80)})")
    try:
        manifest = ImageManifest.from_json(cast(Mapping[str, Any], answer.get("manifest")))
    except FormatError as error:
        raise _bad(f"an image manifest that isn't one: {error}") from None
    if manifest.image_id is not None and manifest.image_id != image_id:
        raise _bad("an image manifest for another image")
    return image_id, manifest


def _box_caps(package: _pack.Package) -> None:
    """L7: what the box's executor and unpacker would refuse after the box is billed, refused
    here instead: past 1,997 files, a file over 16 MiB, past 64 MiB unpacked with package.json,
    a path component with leading or trailing whitespace, and a path over 1,024 bytes (L22)."""
    files = package.manifest["files"]
    if len(files) > BOX_FILES:
        raise RefusedError(
            "PACK_TOO_MANY_FILES", f"{len(files)} files; a remote run takes at most {BOX_FILES}"
        )
    with tarfile.open(fileobj=BytesIO(package.data), mode="r:gz") as tar:
        first = tar.next()
    manifest_bytes = 0 if first is None else first.size
    total = manifest_bytes + sum(f["bytes"] for f in files)
    if total > BOX_UNPACKED:
        raise RefusedError(
            "PACK_TOO_LARGE",
            f"{total} bytes unpacked with {_pack.MANIFEST}; a remote run takes at most "
            f"{BOX_UNPACKED}",
        )
    for f in files:
        if f["bytes"] > BOX_FILE_BYTES:
            raise RefusedError(
                "PACK_TOO_LARGE",
                f"{f['path']} is {f['bytes']} bytes; a remote run takes files of at most "
                f"{BOX_FILE_BYTES}",
            )
        if any(part != part.strip() for part in PurePosixPath(f["path"]).parts):
            raise RefusedError(
                "BAD_PATH", f"{f['path']!r}: a name with leading or trailing whitespace"
            )
        size = len(f["path"].encode("utf-8"))
        if size > BOX_PATH_BYTES:
            raise RefusedError(
                "BAD_PATH",
                f"{f['path'][:60]!r}...: a path of {size} bytes; a remote run takes paths of at "
                f"most {BOX_PATH_BYTES} bytes",
            )


def _upload(client: _http.Client, package: _pack.Package, key: str | None) -> str:
    """The package's upload (P1): its URL, then one PUT, retried; once with a new upload if
    storage refuses it. The upload's id. A same-key replay whose bytes are stored answers
    `state: "uploaded"` with no URL, so a resubmit after a crash skips the PUT (L18)."""
    for attempt in range(2):
        fresh = key is None or attempt > 0
        k1 = _http.idempotency_key() if fresh else _derived("u-", str(key), package.sha256)
        body = {"sha256": package.sha256, "bytes": len(package.data)}
        with _mapped():
            answer = client.request("POST", "/v1/runtimes/uploads", body=body, idempotency=k1)
        upload_id, put = answer.data.get("upload_id"), answer.data.get("url")
        if not isinstance(upload_id, str) or not upload_id:
            raise _bad("no upload_id")
        if answer.data.get("state") == "uploaded":  # a replay, its bytes stored: no PUT (L18)
            return upload_id
        if not isinstance(put, str) or not put:
            raise _bad("no upload URL")
        if _put(put, package):
            return upload_id
    raise RemoteError("the box's storage refused the package's upload twice", code="upload")


def _backoff(attempt: int, jitter: random.Random) -> None:
    """The client's jittered backoff (`_http`), between a signed transfer's attempts."""
    top = min(_http.BACKOFF_MAX, _http.BACKOFF * 2 ** (attempt - 1))
    _http._sleep(jitter.uniform(_http.BACKOFF / 2, top))


def _put(url: str, package: _pack.Package) -> bool:
    """PUT the package: True once it's stored (or storage says the path exists, which only a
    PUT that worked makes); False when storage refuses it."""
    jitter = random.Random()  # noqa: S311 (backoff jitter)
    for attempt in range(1, _http.RETRIES + 2):
        done = _http.put_signed(url, package.data, package.sha256, len(package.data))
        if done.ok or done.exists:
            return True
        if done.status != 0 and done.status < 500:
            return False
        if attempt <= _http.RETRIES:
            _backoff(attempt, jitter)
    raise RemoteError(
        "the package's upload failed (no answer from the box's storage); check your network and "
        "try again",
        code="network",
    )


def _create(client: _http.Client, body: dict[str, Any], key: str) -> "RemoteRun":
    """`POST /v1/runtimes` (P3, P4, P5), with SIGINT held while it's in flight (R10), so a
    Ctrl+C then can't leave a billed run unseen: the id is printed first, then the
    KeyboardInterrupt raised."""
    held: list[int] = []

    def keep(signum: int, frame: object) -> None:
        held.append(signum)

    main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGINT, keep) if main else None
    try:
        text = json.dumps(body, separators=(",", ":"), allow_nan=False)  # compact: R3.4's 96 KiB
        with _mapped():
            answer = client.request("POST", "/v1/runtimes", body=text, idempotency=key)
    except RemoteError as error:
        if error.code == "network":
            print(
                "cosmiq.runtime: the run may have been created (the site's answer was lost); "
                "cq.runtime.list(active=True) shows your live runs",
                file=sys.stderr,
            )
        raise
    finally:
        if main:
            signal.signal(signal.SIGINT, previous if previous is not None else signal.SIG_DFL)
    view = answer.data.get("runtime")
    if not isinstance(view, dict):
        raise _bad("no runtime view")
    run = RemoteRun(client, view)
    how = "opened" if run.session_opened else "reused"
    print(
        f"cosmiq.runtime: run {run.id} queued (session {run.session_id}, {how}); "
        f'cq.runtime.attach("{run.id}")',
        file=sys.stderr,
    )
    if held:
        raise KeyboardInterrupt
    return run


# --- attach, list (R1.4, P15) ------------------------------------------------------------------


def attach(run_id: str, *, api_key: str | None = None, url: str | None = None) -> "RemoteRun":
    """The run with this id, from any process: one GET. RUN_NOT_FOUND when no run of yours has
    it."""
    found = _run_id(run_id)
    client = _http.Client(_http.resolve_url(url), _http.resolve_key(api_key))
    with _mapped(run_route=True):
        view = client.request("GET", f"/v1/runtimes/{found}").data
    return RemoteRun(client, view)


def list_runs(
    *, active: bool = True, api_key: str | None = None, url: str | None = None
) -> list["RemoteRun"]:
    """Your runs that haven't ended (`active=True`, the only listing in v1), at most 50: a run
    left by a Ctrl+C during `submit` is found here (P15)."""
    if active is not True:
        raise RefusedError("NOT_IN_V1", "only active runs are listed in v1 (active=True)")
    client = _http.Client(_http.resolve_url(url), _http.resolve_key(api_key))
    with _mapped():
        answer = client.request("GET", "/v1/runtimes?active=1").data
    runs = answer.get("runtimes")
    if not isinstance(runs, list) or not all(isinstance(view, dict) for view in runs):
        raise _bad("no list of runtimes")
    return [RemoteRun(client, view) for view in runs]


# --- the run ---------------------------------------------------------------------------------


def _detached(run_id: str) -> None:
    print(
        f'cosmiq.runtime: detached; run {run_id} goes on: cq.runtime.attach("{run_id}")',
        file=sys.stderr,
    )


def _event(wire: object) -> dict[str, Any]:
    """A site event (P10, `{seq, t, type, body}`) as the box wrote it: `{seq, t, type, ...}`."""
    if not isinstance(wire, dict):
        raise _bad("an event that isn't an object")
    seq, kind, body = wire.get("seq"), wire.get("type"), wire.get("body")
    if type(seq) is not int or seq < 1 or not isinstance(kind, str) or not isinstance(body, dict):
        raise _bad("an event without a seq, a type and a body")
    event: dict[str, Any] = {"seq": seq, "t": wire.get("t"), "type": kind}
    event.update({k: v for k, v in body.items() if k not in event})
    return event


def _fetch(url: str, cap: int) -> bytes:
    """A signed GET from the laptop (a checkpoint, the log): retried as the client's requests."""
    jitter = random.Random()  # noqa: S311 (backoff jitter)
    for attempt in range(1, _http.RETRIES + 2):
        done = _http.get_signed(url, cap)
        if done.ok:
            return done.body
        if done.status != 0 and done.status < 500:
            raise RemoteError(
                f"the box's storage refused the download (HTTP {done.status})", code="storage"
            )
        if attempt <= _http.RETRIES:
            _backoff(attempt, jitter)
    raise RemoteError(
        "the download failed (no answer from the box's storage); try again", code="network"
    )


class RemoteRun:
    """A remote run, as the site last showed it (`refresh()` asks again). Only the site sets
    its status: `queued` (no box yet), `starting` (leased, unpacking), `running`, then one of
    `completed`, `failed`, `stopped` or `lost` (no clean end)."""

    def __init__(self, client: _http.Client, view: dict[str, Any]) -> None:
        self._client = client
        self._view = self._checked(view)
        self._unverified_seen = False

    @staticmethod
    def _checked(view: object) -> dict[str, Any]:
        if not isinstance(view, dict):
            raise _bad("a run view that isn't an object")
        run_id, status = view.get("id"), view.get("status")
        if not isinstance(run_id, str) or _http.UUID.fullmatch(run_id) is None:
            raise _bad("a run view without an id")
        if status not in STATUSES:
            raise _bad(f"a run view with no known status ({_http.printable(str(status), 64)})")
        return view

    def _get(self, name: str) -> Any:
        return self._view.get(name)

    def _text(self, name: str) -> str | None:
        value = self._get(name)
        return value if isinstance(value, str) else None

    def _detail(self, name: str) -> Any:
        detail = self._get("status_detail")
        return detail.get(name) if isinstance(detail, dict) else None

    @property
    def id(self) -> str:
        return str(self._view["id"])

    @property
    def status(self) -> str:
        return str(self._view["status"])

    @property
    def lineage_id(self) -> str | None:
        return self._text("lineage_id")

    @property
    def code(self) -> str | None:
        """The end's code (`status_detail.code`): STOPPED, DEADLINE, RESULT_MISSING, ..."""
        found = self._detail("code")
        return _http.printable(found, 64) if isinstance(found, str) else None

    @property
    def message(self) -> str | None:
        found = self._detail("message")
        return _http.printable(found) if isinstance(found, str) else None

    @property
    def final_commit(self) -> bool | None:
        """For a stopped run: whether its last save was committed."""
        found = self._detail("final_commit")
        return found if isinstance(found, bool) else None

    @property
    def events_refused(self) -> int | None:
        """Events the site refused and the box dropped, never retried (L4), as the run's status
        detail reports them (L20); None when it doesn't say."""
        found = self._detail("events_refused")
        return found if type(found) is int and found >= 0 else None

    @property
    def session_id(self) -> str | None:
        return self._text("session_id")

    @property
    def session_opened(self) -> bool:
        """True when the run opened its session (it ends with the run)."""
        return self._get("session_opened_by_runtime") is True

    @property
    def image_id(self) -> str | None:
        return self._text("image_id")

    @property
    def entry(self) -> str | None:
        return self._text("entry")

    @property
    def max_minutes(self) -> int | None:
        found = self._get("max_minutes")
        return found if type(found) is int else None

    @property
    def box_seconds(self) -> float | None:
        """The box time the run took, in seconds, unrounded (P8, R12): for a session it opened,
        the session's billed span; for a reused one, the run's lease to its end. None until it's
        known."""
        found = self._get("box_seconds")
        number = isinstance(found, int | float) and not isinstance(found, bool)
        return float(found) if number and math.isfinite(found) and found >= 0 else None

    @property
    def box_minutes(self) -> float | None:
        """`box_seconds` / 60, unrounded (billing itself counts started minutes)."""
        seconds = self.box_seconds
        return None if seconds is None else seconds / 60

    @property
    def unverified(self) -> bool:
        """True when the run reported bypassing an emulator refusal (self-reported: R4)."""
        return self._get("unverified") is True or self._unverified_seen

    def _bypasses(self) -> int:
        found = self._get("unverified_bypass_count")
        return found if type(found) is int else 0

    unverified_bypass_count = property(
        _bypasses, doc="The largest bypass count the run reported (self-reported, R4)."
    )

    @property
    def resume_from(self) -> str | None:
        """The run this one resumed."""
        return self._text("resumed_from")

    @property
    def resume_step(self) -> int | None:
        """The step of the checkpoint the resume started from (chosen at its create)."""
        found = self._get("resume_step")
        return found if type(found) is int else None

    @property
    def created_at(self) -> str | None:
        return self._text("created_at")

    @property
    def started_at(self) -> str | None:
        return self._text("started_at")

    @property
    def deadline_at(self) -> str | None:
        return self._text("deadline_at")

    @property
    def ended_at(self) -> str | None:
        return self._text("ended_at")

    def __repr__(self) -> str:
        return f"RemoteRun(id={self.id!r}, status={self.status!r})"

    # --- requests ------------------------------------------------------------------------------

    def _fetch_view(self, query: str = "") -> dict[str, Any]:
        with _mapped(run_route=True):
            view = self._client.request("GET", f"/v1/runtimes/{self.id}{query}").data
        return self._checked(view)

    def refresh(self) -> "RemoteRun":
        """Ask the site for the run's view again (one GET); the run itself."""
        self._view = self._fetch_view()
        return self

    def events(self, after: int = 0) -> Iterator[dict[str, Any]]:
        """The run's events after `after`, in `seq` order, each once, as the box wrote them
        (`{"seq", "t", "type", ...}`; unknown types too), by long-polls, until the run ended and
        every stored event was given. A `lost` run's end adds one `{"seq": None, "type":
        "status", "status": "lost", "source": "site"}`. Ctrl+C detaches: the run goes on."""
        if isinstance(after, bool) or not isinstance(after, int) or after < 0:
            raise FormatError(f"after is a seq (an int >= 0), not {after!r}")
        return self._events(after)

    def _events(self, after: int) -> Iterator[dict[str, Any]]:
        last = after
        try:
            while True:
                route = f"/v1/runtimes/{self.id}/events?after={last}&wait={_http.WAIT}"
                with _mapped(run_route=True):
                    page = self._client.request("GET", route).data
                found = page.get("events")
                if not isinstance(found, list):
                    raise _bad("no list of events")
                for wire in found:
                    event = _event(wire)
                    if event["seq"] <= last:
                        continue
                    last = event["seq"]
                    if event["type"] == "unverified":
                        self._unverified_seen = True
                    yield event
                if page.get("done") is True:
                    status = page.get("status")
                    self._view = self._fetch_view()  # the ended run's view: its result, its detail
                    if status == "lost":
                        yield {"seq": None, "type": "status", "status": "lost", "source": "site"}
                    return
        except KeyboardInterrupt:
            _detached(self.id)
            raise KeyboardInterrupt from None

    def stop(self) -> str:
        """Ask the run to stop at its next step boundary (its box gets a SIGINT within a
        heartbeat, about 10 s); the status. A run that ended stays as it is."""
        route = f"/v1/runtimes/{self.id}/stop"
        with _mapped(run_route=True):
            answer = self._client.request(
                "POST", route, body={}, idempotency=_http.idempotency_key()
            )
        view = answer.data.get("runtime")
        if isinstance(view, dict):
            self._view = self._checked(view)
        return self.status

    def resume(
        self,
        *,
        max_minutes: int | None = None,
        session: RemoteSession | None = None,
        idempotency_key: str | None = None,
    ) -> "RemoteRun":
        """A new run that goes on from this one's newest committed checkpoint (its lineage's),
        with the same code and cfg (P4). RESUME_COMPLETED for a completed run; the site refuses
        LINEAGE_BUSY while a run of the lineage is live, and NOTHING_TO_RESUME when the lineage
        committed nothing. `session=` resumes on that session's box (the only way back to the
        same box, which the CPU claim needs)."""
        _on_a_box("run.resume()")
        if self.status == "completed":
            raise RefusedError("RESUME_COMPLETED", f"run {self.id} completed; it isn't resumed")
        minutes = self.max_minutes if max_minutes is None else max_minutes
        if isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 1:
            raise FormatError(f"max_minutes is a whole number of minutes >= 1, not {minutes!r}")
        session_id = _session_id(session)
        key = _key(idempotency_key)
        body = {
            "resume_from": self.id,
            "max_minutes": minutes,
            "session": {"id": session_id, "tier": None},
        }
        k2 = _http.idempotency_key() if key is None else _derived("r-", key)
        return _create(self._client, body, k2)

    def result(self, timeout: float | None = None) -> Any:
        """Wait (long-polls) for the run's end; what the function returned, when it completed.
        RUN_ENDED_WITHOUT_RESULT for any other end; TimeoutError past `timeout` seconds.
        Ctrl+C detaches: the run goes on."""
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout < 0
        ):
            raise FormatError(f"timeout is a number of seconds >= 0, or None, not {timeout!r}")
        end = None if timeout is None else time.monotonic() + timeout
        try:
            while self.status not in TERMINAL:
                left = math.inf if end is None else end - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"run {self.id} is still {self.status}")
                wait = _http.WAIT if left == math.inf else min(_http.WAIT, math.ceil(left))
                self._view = self._fetch_view(f"?wait={wait}")
        except KeyboardInterrupt:
            _detached(self.id)
            raise KeyboardInterrupt from None
        if self.status == "completed":
            return copy.deepcopy(self._get("result"))
        raise RefusedError(
            "RUN_ENDED_WITHOUT_RESULT",
            f"run {self.id} ended {self.status} ({self.code}: {self.message}); only a completed "
            "run has a result",
        )

    def _checkpoints(self, view: dict[str, Any]) -> list[dict[str, Any]]:
        found = view.get("checkpoints")
        if not isinstance(found, list):
            return []
        return [
            c
            for c in found
            if isinstance(c, dict)
            and type(c.get("step")) is int
            and type(c.get("bytes")) is int
            and isinstance(c.get("sha256"), str)
        ]

    def checkpoint(self, step: int | None = None) -> "RemoteCheckpoint | None":
        """A committed checkpoint the site still keeps (the latest 3 of the lineage): the newest,
        or the one of `step`; None when there's none."""
        records = self._checkpoints(self._view)
        if step is not None:
            records = [c for c in records if c["step"] == step]
        if not records:
            return None
        newest = max(records, key=lambda c: c["step"])
        bypasses = newest.get("unverified_bypass_count")
        unverified = type(bypasses) is int and bypasses > 0
        return RemoteCheckpoint(self, newest["step"], newest["sha256"], newest["bytes"], unverified)

    def logs(self) -> str | None:
        """The run's final `log.txt` (its last 32 MiB), or None when it wasn't uploaded."""
        found = self._fetch_view("?urls=1").get("log")
        url = found.get("url") if isinstance(found, dict) else None
        if not isinstance(url, str) or not url:
            return None
        data = _fetch(url, MAX_LOG)
        want = found.get("sha256") if isinstance(found, dict) else None
        wrong = isinstance(want, str) and hashlib.sha256(data).hexdigest() != want
        if len(data) > MAX_LOG or wrong:
            raise RemoteError("the run's log isn't the one the site recorded", code="bad_response")
        return data.decode("utf-8", "replace")


class RemoteCheckpoint:
    """A committed checkpoint at the site: `step`, `sha256`, `nbytes`, and `unverified` (the
    site's label, from the run's report; the decoded header's is the authoritative one)."""

    def __init__(
        self, run: RemoteRun, step: int, sha256: str, nbytes: int, unverified: bool
    ) -> None:
        self.run = run
        self.step = step
        self.sha256 = sha256
        self.nbytes = nbytes
        self.unverified = unverified

    def __repr__(self) -> str:
        return f"RemoteCheckpoint(run={self.run.id!r}, step={self.step})"

    def load(self) -> Checkpoint:
        """Download it (a fresh signed URL), check its length and sha256 against the record
        (CHECKPOINT_SHA256), and decode it on the CPU."""
        view = self.run._fetch_view("?urls=1")
        matches = [
            c
            for c in self.run._checkpoints(view)
            if c["step"] == self.step and c["sha256"] == self.sha256
        ]
        url = matches[0].get("url") if matches else None
        if not isinstance(url, str) or not url:
            raise RefusedError(
                "CHECKPOINT_NONE", f"run {self.run.id}'s step {self.step} is no longer kept"
            )
        data = _fetch(url, _checkpoint.MAX_BYTES)
        if len(data) != self.nbytes or hashlib.sha256(data).hexdigest() != self.sha256:
            raise RefusedError(
                "CHECKPOINT_SHA256",
                f"the download of run {self.run.id}'s step {self.step} isn't the committed bytes",
            )
        return _checkpoint.load_checkpoint(data)
