"""The `/v1` client (contracts §3), on the standard library only (`urllib.request`; D5: no new
runtime dependency, so no certifi).

- **TLS** verification is always on. A python.org macOS build without its CA certificates
  gets an error naming the fix.
- **Plain HTTP** only with `COSMIQ_INSECURE_HTTP_FOR_TESTS=1`, and only to localhost or a
  private address (the local Docker stack).
- **The API key**: the argument, then `COSMIQ_API_KEY`, then `~/.config/cosmiq/credentials`
  (refused unless mode 0600). Masked in `repr`, never logged, never put in an error. No
  redirect is followed, so the key can't be sent anywhere else.
- **Retries**: connection errors, 502, 503 and 429, waiting `Retry-After` or a jittered
  backoff, up to RETRIES times; an idempotency key still in flight (409 `IN_FLIGHT`) for at least
  70 s, longer than the site's 60 s window; a long-poll route past its open-wait cap (503 `BUSY`)
  for up to 5 minutes, after its `Retry-After`. Never 504. Every POST carries an
  `Idempotency-Key`, one per logical request, reused on its retries.
- **No key in a traceback**: the request that carries the key lives in one frame, which raises
  nothing; errors are raised from frames that never held the key.
- **Long-polls only** (`?wait=25`): no timers between polls.
- **The request log**: every attempt is logged at DEBUG on "cosmiq.remote.http" as
  "METHOD path -> status (seconds)", without the key or any body.

**On a box** (a remote run's process, `COSMIQ_RUNTIME=box`; Stage 7b P16): the key is the run's
own token, read once from its access file (`COSMIQ_RUNTIME_ACCESS`: mode 0600, this user's, a
`cosmiq.runtime-access/1` document; RUNTIME_ACCESS otherwise), sent as `Authorization: Runtime
<token>`, and the site is the file's `site_url`. An explicit `api_key=` or `url=` still wins.
`Client.once` makes one attempt, for the box's uploader and poster, which retry on their own.

**Signed storage URLs** (`put_signed`, `get_signed`): the same TLS rule and test hatch, no
redirect, and never an Authorization header: the URL carries its own grant, and is never
logged.
"""

import contextlib
import hashlib
import http.client
import ipaddress
import json
import logging
import os
import random
import re
import secrets
import socket
import ssl
import stat
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from email.message import Message
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from cosmiq._version import __version__
from cosmiq.formats._jobs import MAX_RESULT_BYTES
from cosmiq.remote._errors import RemoteError

if TYPE_CHECKING:
    from cosmiq.runtime._errors import RefusedError

DEFAULT_URL = "https://identityoperator.com"
WAIT = 25
"""Seconds of every long-poll: the site's cap (contracts §3)."""
TIMEOUT = 60.0
"""Seconds a request may take: a long-poll's 25 and a margin."""
RETRIES = 8
IN_FLIGHT_SECONDS = 75.0
"""How long a key the site reports in flight is retried: its in-flight window is 60 s."""
BUSY_SECONDS = 300.0
"""How long a long-poll answered `503 BUSY` (past the site's open-wait cap) is retried."""
BACKOFF = 0.5
BACKOFF_MAX = 30.0
RETRY_AFTER_MAX = 60.0
MAX_BODY = MAX_RESULT_BYTES + 2**20
"""Bytes of a response: a job view with an inline result (8 MiB) and its envelope."""
INSECURE = "COSMIQ_INSECURE_HTTP_FOR_TESTS"
SIGNED_TIMEOUT = 120.0
"""Seconds a signed upload or download may take: a 32 MiB PUT took 70 s through F6's tunnel."""
SIGNED_ANSWER = 64 * 1024
"""Bytes of a storage answer read on an upload, or on a refused download."""

log = logging.getLogger("cosmiq.remote")
requests_log = logging.getLogger("cosmiq.remote.http")


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


# --- the key ---------------------------------------------------------------------------------


class ApiKey:
    """An API key, masked everywhere but the Authorization header."""

    def __init__(self, value: str, source: str) -> None:
        if (
            not value.startswith("cq_")
            or len(value) > 256
            or not all(c.isascii() and (c.isalnum() or c in "_-") for c in value)
        ):
            raise RemoteError(
                f"the API key from {source} isn't a cosmiq key (they look like cq_<prefix>_<secret>"
                "); fix: copy it again from your account page",
                code="credentials",
            )
        self._value = value
        self.source = source

    @property
    def prefix(self) -> str:
        """The key's public prefix (8 characters of [a-z0-9]), or "" when it has none."""
        parts = self._value.split("_")
        return parts[1] if len(parts) >= 3 and re.fullmatch(r"[a-z0-9]{8}", parts[1]) else ""

    def header(self) -> str:
        return f"Bearer {self._value}"

    def __repr__(self) -> str:
        prefix = self.prefix
        return f"ApiKey('cq_{prefix}_…')" if prefix else "ApiKey('cq_…')"

    __str__ = __repr__


class RuntimeToken(ApiKey):
    """A remote run's own token on its box (7b P16), masked everywhere but its header,
    `Authorization: Runtime <token>`: 43 characters of [A-Za-z0-9_-]."""

    def __init__(self, value: str, source: str) -> None:  # not ApiKey's: no cq_ rule
        if not isinstance(value, str) or TOKEN.fullmatch(value) is None:
            raise RemoteError(f"the runtime token from {source} isn't one", code="credentials")
        self._value = value
        self.source = source

    @property
    def prefix(self) -> str:
        return ""

    def header(self) -> str:
        return f"Runtime {self._value}"

    def __repr__(self) -> str:
        return "RuntimeToken('...')"

    __str__ = __repr__


TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


def credentials_path() -> Path:
    return Path.home() / ".config" / "cosmiq" / "credentials"


def resolve_key(api_key: str | None) -> ApiKey:
    """The key: the argument, then (on a box) the run's token, then COSMIQ_API_KEY, then the
    credentials file (mode 0600)."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError(f"api_key is a string, not {type(api_key).__name__}")
        return ApiKey(api_key.strip(), "the api_key argument")
    access = runtime_access()
    if access is not None:
        return access.token
    found = os.environ.get("COSMIQ_API_KEY", "").strip()
    if found:
        return ApiKey(found, "COSMIQ_API_KEY")
    path = credentials_path()
    if not path.exists():
        raise RemoteError(
            "no API key: pass api_key=, set COSMIQ_API_KEY, or put the key in "
            "~/.config/cosmiq/credentials (chmod 600); make one on your account page",
            code="credentials",
        )
    mode = stat.S_IMODE(path.stat().st_mode)
    if os.name == "posix" and mode & 0o077:
        raise RemoteError(
            f"~/.config/cosmiq/credentials is readable by others (mode {mode:o}), so it isn't "
            "used; fix: chmod 600 ~/.config/cosmiq/credentials",
            code="credentials",
        )
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text and not text.startswith("#"):
            return ApiKey(text.partition("=")[2].strip() if "=" in text else text, str(path.name))
    raise RemoteError("~/.config/cosmiq/credentials holds no key", code="credentials")


# --- the base URL ----------------------------------------------------------------------------


def resolve_url(url: str | None) -> str:
    """The site's base URL: the argument, then (on a box) the access file's, then COSMIQ_URL,
    then the production site. HTTPS, or plain HTTP to a local address under the test hatch."""
    if url is None and (access := runtime_access()) is not None:
        url = access.site_url
    raw = url if url is not None else (os.environ.get("COSMIQ_URL", "").strip() or DEFAULT_URL)
    if not isinstance(raw, str):
        raise TypeError(f"url is a string, not {type(raw).__name__}")
    parts = urllib.parse.urlsplit(raw)
    host = parts.hostname
    if not host or parts.username or parts.password or parts.query or parts.fragment:
        raise RemoteError(f"{raw!r} isn't a site URL like {DEFAULT_URL}", code="bad_url")
    if parts.scheme == "http":
        if os.environ.get(INSECURE) != "1" or not _local(host):
            raise RemoteError(
                f"{raw!r} is plain HTTP, which would send your key unencrypted; cosmiq talks "
                f"to the site over HTTPS only (tests against a local stack may set {INSECURE}=1 "
                "for localhost or a private address)",
                code="bad_url",
            )
    elif parts.scheme != "https":
        raise RemoteError(f"{raw!r} isn't an https:// URL", code="bad_url")
    return raw.rstrip("/")


_LOCAL_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "::1/128",
        "fc00::/7",
    )
)
"""Loopback, RFC 1918 and IPv6 unique-local addresses: what the test hatch allows."""


def _local(host: str) -> bool:
    """localhost, a loopback or RFC 1918 address, or a name that resolves only to those."""
    if host == "localhost":
        return True
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            found = socket.getaddrinfo(host, None)
        except OSError:
            return False
        addresses = [ipaddress.ip_address(str(entry[4][0]).split("%")[0]) for entry in found]
    return bool(addresses) and all(
        any(a in network for network in _LOCAL_NETWORKS if network.version == a.version)
        for a in addresses
    )


# --- a remote run's access file, on its box (7b P16) -----------------------------------------

RUNTIME = "COSMIQ_RUNTIME"
ACCESS = "COSMIQ_RUNTIME_ACCESS"
ACCESS_FORMAT = "cosmiq.runtime-access/1"
ACCESS_KEYS = (
    "format",
    "runtime_id",
    "site_url",
    "token",
    "image_id",
    "deadline_monotonic",
    "resume_from",
    "resume",
)
"""The access file's keys (P16, with L8's `resume_from`), all required, no others."""
CANDIDATE_KEYS = ("object_id", "step", "sha256", "bytes", "url")
"""Each resume candidate's keys (P14, P16)."""
MAX_ACCESS = 64 * 1024
MAX_CANDIDATES = 3
MAX_OBJECT = 32 * 1024 * 1024
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
HEX64 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Candidate:
    """A committed checkpoint a resume may start from, as the site listed it (newest first)."""

    object_id: str
    step: int
    sha256: str
    nbytes: int
    url: str = field(repr=False)
    """A signed GET: never logged or shown."""


@dataclass(frozen=True)
class RuntimeAccess:
    """A remote run's access file, read once (P16): its id, the site, its token, the box's
    image id (None off the pinned image, L12), the deadline on the box's monotonic clock, the
    run it resumes (L8) and the checkpoints it may resume from."""

    runtime_id: str
    site_url: str
    token: RuntimeToken
    image_id: str | None
    deadline_monotonic: float
    resume_from: str | None
    resume: tuple[Candidate, ...]


_access: list[RuntimeAccess] = []


def runtime_access() -> RuntimeAccess | None:
    """This process's access file when it's a remote run's on its box (`COSMIQ_RUNTIME=box`),
    read once; None anywhere else. RUNTIME_ACCESS when it's missing, not this user's, readable
    by others, or not a `cosmiq.runtime-access/1` document."""
    if os.environ.get(RUNTIME) != "box":
        return None
    if not _access:
        _access.append(read_access(os.environ.get(ACCESS, "")))
    return _access[0]


def forget_access() -> None:
    """Read the access file again next time (tests)."""
    _access.clear()


def _refused_access(why: str) -> "RefusedError":
    from cosmiq.runtime._errors import RefusedError  # lazily: the runtime imports this module

    return RefusedError("RUNTIME_ACCESS", f"the runtime access file {why}")


def read_access(path: str) -> RuntimeAccess:
    """Read and check an access file (P16): RUNTIME_ACCESS for anything wrong with it."""
    if not path:
        raise _refused_access(f"isn't named ({ACCESS} is unset)")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as error:
        raise _refused_access(f"{path} can't be opened ({error.strerror})") from None
    try:  # checked on the descriptor before any read: a directory opens too
        info = os.fstat(fd)
        mode = stat.S_IMODE(info.st_mode)
        if not stat.S_ISREG(info.st_mode):
            why = f"{path} isn't a regular file"
        elif info.st_uid != os.getuid():
            why = f"{path} isn't this user's (owner {info.st_uid})"
        elif mode & 0o077:
            why = f"{path} is open to others (mode {mode:o}); it must be 0600"
        else:
            why = ""
        raw = b"" if why else _read_fd(fd, MAX_ACCESS + 1)
    finally:
        os.close(fd)
    if why:
        raise _refused_access(why)
    if len(raw) > MAX_ACCESS:
        raise _refused_access(f"{path} is over {MAX_ACCESS} bytes")
    try:
        doc = json.loads(raw.decode("utf-8"), parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError):
        raise _refused_access(f"{path} isn't JSON") from None
    return _access_doc(doc)


def _read_fd(fd: int, limit: int) -> bytes:
    """At most `limit` bytes from a descriptor, to its end."""
    chunks: list[bytes] = []
    size = 0
    while size < limit and (chunk := os.read(fd, limit - size)):
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)


def _access_doc(doc: object) -> RuntimeAccess:
    if not isinstance(doc, dict) or set(doc) != set(ACCESS_KEYS):
        found = sorted(doc) if isinstance(doc, dict) else type(doc).__name__
        raise _refused_access(f"holds {found}, not the keys {list(ACCESS_KEYS)}")
    if doc["format"] != ACCESS_FORMAT:
        raise _refused_access(f"is {printable(str(doc['format']), 64)!r}, not {ACCESS_FORMAT}")
    runtime_id, token, image_id = doc["runtime_id"], doc["token"], doc["image_id"]
    if not isinstance(runtime_id, str) or UUID.fullmatch(runtime_id) is None:
        raise _refused_access("has no runtime id (a lower-case UUID)")
    if not isinstance(token, str) or TOKEN.fullmatch(token) is None:
        raise _refused_access("has no token (43 characters of [A-Za-z0-9_-])")
    if image_id is not None and (not isinstance(image_id, str) or not HEX64.fullmatch(image_id)):
        raise _refused_access("has an image_id that's neither null nor 64 hex digits")
    deadline = doc["deadline_monotonic"]
    if isinstance(deadline, bool) or not isinstance(deadline, int | float):
        raise _refused_access("has no deadline_monotonic (seconds on the box's monotonic clock)")
    resume_from = doc["resume_from"]
    if resume_from is not None and (
        not isinstance(resume_from, str) or UUID.fullmatch(resume_from) is None
    ):
        raise _refused_access("has a resume_from that's neither null nor a runtime id")
    site = doc["site_url"]
    try:
        site_url = resolve_url(site) if isinstance(site, str) else None
    except RemoteError:
        site_url = None
    if site_url is None:
        raise _refused_access("has no site_url the client may use (https, or the test hatch)")
    return RuntimeAccess(
        runtime_id=runtime_id,
        site_url=site_url,
        token=RuntimeToken(token, "the runtime access file"),
        image_id=image_id,
        deadline_monotonic=float(deadline),
        resume_from=resume_from,
        resume=_candidates(doc["resume"], resume_from),
    )


def _candidates(found: object, resume_from: str | None) -> tuple[Candidate, ...]:
    if not isinstance(found, list) or len(found) > MAX_CANDIDATES:
        raise _refused_access(f"has a resume that isn't a list of at most {MAX_CANDIDATES}")
    if found and resume_from is None:
        raise _refused_access("lists checkpoints to resume from, but resume_from is null")
    out: list[Candidate] = []
    for item in found:
        if not isinstance(item, dict) or set(item) != set(CANDIDATE_KEYS):
            raise _refused_access(f"has a resume candidate without exactly {list(CANDIDATE_KEYS)}")
        step, nbytes = item["step"], item["bytes"]
        valid = (
            isinstance(item["object_id"], str)
            and UUID.fullmatch(item["object_id"]) is not None
            and type(step) is int
            and step >= 0
            and type(nbytes) is int
            and 1 <= nbytes <= MAX_OBJECT
            and isinstance(item["sha256"], str)
            and HEX64.fullmatch(item["sha256"]) is not None
            and isinstance(item["url"], str)
            and bool(item["url"])
        )
        if not valid:
            raise _refused_access("has a resume candidate that isn't one")
        out.append(Candidate(item["object_id"], step, item["sha256"], nbytes, item["url"]))
    return tuple(out)


# --- requests --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Response:
    status: int
    data: dict[str, Any]
    replayed: bool
    """`Idempotent-Replayed: true`: the site replayed a stored response."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Redirects are answered as errors: following one would send the key elsewhere."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


@dataclass(frozen=True)
class _Exchange:
    """One attempt: the answer (status, headers, body), or why there was none (`failure`,
    retried), or an error not worth retrying (`fatal`)."""

    status: int = 0
    headers: Message | None = None
    raw: bytes = b""
    failure: str | None = None
    fatal: RemoteError | None = None


def idempotency_key() -> str:
    """32 characters of [A-Za-z0-9_-] (contracts §3: 8-128)."""
    return secrets.token_urlsafe(24)


class Client:
    """Requests to `${url}/v1` with the key, retried as the module docstring says."""

    def __init__(self, url: str, key: ApiKey) -> None:
        self.url = url
        self.key = key
        context = ssl.create_default_context()
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=context), _NoRedirect()
        )
        self._random = random.Random()  # noqa: S311 (backoff jitter, not a secret)

    def __repr__(self) -> str:
        return f"Client({self.url!r}, {self.key!r})"

    def request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | str | None = None,
        idempotency: str | None = None,
    ) -> Response:
        """One logical request, retried; raises RemoteError for an error answer. `body` is a
        JSON object, or its text (sent as it is)."""
        if isinstance(body, str):
            data: bytes | None = body.encode("utf-8")
        else:
            data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
        if method == "POST" and idempotency is None:
            idempotency = idempotency_key()
        began = time.monotonic()
        counted = 0
        last = "no answer"
        answered: tuple[int, bytes] | None = None
        while True:
            exchange = self._exchange(method, path, data, idempotency)
            if exchange.fatal is not None:
                raise exchange.fatal
            if exchange.failure is not None:
                last, answered = exchange.failure, None
                counted += 1
                again = counted <= RETRIES
                delay = self._backoff(counted)
            else:
                status, raw = exchange.status, exchange.raw
                code = _code(raw) if status in (409, 503) else None
                if 200 <= status < 300:
                    replayed = (exchange.headers or Message()).get("Idempotent-Replayed", "")
                    return Response(status, _json(raw, status), replayed.lower() == "true")
                if status == 409 and code == "IN_FLIGHT":
                    again = time.monotonic() - began < IN_FLIGHT_SECONDS
                elif status == 503 and code == "BUSY":
                    again = time.monotonic() - began < BUSY_SECONDS
                elif status in (429, 502, 503):
                    counted += 1
                    again = counted <= RETRIES
                else:  # an error, or a redirect not followed
                    _refused(status, raw)
                last, answered = f"HTTP {status}", (status, raw)
                delay = _retry_after(exchange.headers) or self._backoff(counted)
            if not again:
                break
            log.info("retrying %s %s in %.1f s (%s)", method, _route(path), delay, last)
            _sleep(delay)
        if answered is not None:
            _refused(*answered)
        raise RemoteError(
            f"{method} {_route(path)} failed {counted} times ({last}); check your network, "
            "or the site's status, and try again",
            code="network",
        )

    def _prepared(
        self, method: str, path: str, data: bytes | None, idempotency: str | None
    ) -> urllib.request.Request:
        headers = {
            "Authorization": self.key.header(),
            "Accept": "application/json",
            "User-Agent": f"cosmiq/{__version__}",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        if idempotency is not None:
            headers["Idempotency-Key"] = idempotency
        return urllib.request.Request(  # noqa: S310 (the URL was checked: https, or local http)
            self.url + path, data=data, method=method, headers=headers
        )

    def once(
        self,
        method: str,
        path: str,
        *,
        body: str | None = None,
        idempotency: str | None = None,
        timeout: float = TIMEOUT,
    ) -> "Attempt":
        """One attempt, never retried (a box's uploader and poster retry on their own, within
        their budgets): the answer, or why there was none. `body` is JSON text, sent as is."""
        data = None if body is None else body.encode("utf-8")
        if method == "POST" and idempotency is None:
            idempotency = idempotency_key()
        exchange = self._exchange(method, path, data, idempotency, timeout)
        if exchange.fatal is not None:
            return Attempt(0, {}, None, None, exchange.fatal.code)
        if exchange.failure is not None:
            return Attempt(0, {}, None, None, exchange.failure)
        if 200 <= exchange.status < 300:
            try:
                answer = _json(exchange.raw, exchange.status)
            except RemoteError:
                return Attempt(0, {}, None, None, "bad_response")
            return Attempt(exchange.status, answer, None, None, None)
        retry = _retry_after(exchange.headers)
        return Attempt(exchange.status, {}, _code(exchange.raw), retry, None)

    def _exchange(
        self,
        method: str,
        path: str,
        data: bytes | None,
        idempotency: str | None,
        timeout: float = TIMEOUT,
    ) -> _Exchange:
        """One attempt. The request, which carries the key, lives in this frame alone, and this
        frame raises nothing: no exception's frames can keep the key."""
        request = self._prepared(method, path, data, idempotency)
        began = time.perf_counter()
        try:
            with self._opener.open(request, timeout=timeout) as response:
                status, headers = response.status, response.headers
                raw = response.read(MAX_BODY + 1)
        except urllib.error.HTTPError as failure:
            status, headers = failure.code, failure.headers
            try:
                raw = failure.read(MAX_BODY + 1)
            except (http.client.HTTPException, OSError):
                raw = b""
        except urllib.error.URLError as failure:
            reason = failure.reason
            requests_log.debug("%s %s -> no answer (%s)", method, path, type(reason).__name__)
            if isinstance(reason, ssl.SSLCertVerificationError):
                return _Exchange(fatal=_tls(self.url, reason.verify_message))
            return _Exchange(failure=str(reason))
        except (http.client.HTTPException, OSError, ValueError) as failure:
            requests_log.debug("%s %s -> no answer (%s)", method, path, type(failure).__name__)
            if isinstance(failure, ssl.SSLCertVerificationError):
                return _Exchange(fatal=_tls(self.url, failure.verify_message))
            return _Exchange(failure=type(failure).__name__)
        finally:
            del request
        requests_log.debug(
            "%s %s -> %s (%.3f s)", method, path, status, time.perf_counter() - began
        )
        if len(raw) > MAX_BODY:
            return _Exchange(
                fatal=RemoteError(
                    f"the site's answer is larger than {MAX_BODY} bytes", code="bad_response"
                )
            )
        return _Exchange(status, headers, raw)

    def _backoff(self, attempt: int) -> float:
        return self._random.uniform(
            BACKOFF / 2, min(BACKOFF_MAX, BACKOFF * 2 ** max(0, attempt - 1))
        )


@dataclass(frozen=True)
class Attempt:
    """One attempt's outcome (`Client.once`): an answer's status (0 when there was none), its
    JSON object when it succeeded, the site's error code and `Retry-After` when it didn't, or
    why no answer came (`failure`)."""

    status: int
    data: dict[str, Any]
    code: str | None
    retry_after: float | None
    failure: str | None

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


# --- signed storage URLs (7b: the package, checkpoints, the log) -----------------------------


@dataclass(frozen=True)
class Transfer:
    """A signed upload's or download's outcome: the status (0 when no answer came, so an upload's
    outcome is unknown), the answer's bytes (a download's, at most its cap plus one), or why
    there was none (`failure`). `sent` is False when nothing left: the bytes to upload weren't
    the ones named."""

    status: int
    body: bytes
    failure: str | None = None
    sent: bool = True

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def exists(self) -> bool:
        """Storage refused an upload because its path exists (a 409, or a 400 whose body says
        409, as the local stack's storage answers): only an upload that worked makes one."""
        if self.status == 409:
            return True
        if self.status != 400:
            return False
        try:
            found = json.loads(self.body.decode("utf-8")).get("statusCode")
        except (UnicodeDecodeError, ValueError, AttributeError):
            return False
        return str(found) == "409"


def signed_url(url: str) -> str:
    """A signed URL, checked as a site URL is (https, or plain http to a local address under the
    test hatch); RemoteError("bad_url") otherwise. Its query (the grant) is kept."""
    parts = urllib.parse.urlsplit(url) if isinstance(url, str) else None
    host = None if parts is None else parts.hostname
    if parts is None or not host or parts.username or parts.password or parts.fragment:
        raise RemoteError("a signed storage URL from the site isn't one", code="bad_url")
    if parts.scheme == "http" and os.environ.get(INSECURE) == "1" and _local(host):
        return url
    if parts.scheme != "https":
        raise RemoteError(
            "a signed storage URL from the site isn't https (plain http only to a local "
            f"address under {INSECURE}=1)",
            code="bad_url",
        )
    return url


def _storage_opener() -> urllib.request.OpenerDirector:
    context = ssl.create_default_context()
    return urllib.request.build_opener(urllib.request.HTTPSHandler(context=context), _NoRedirect())


def put_signed(
    url: str,
    source: Path | bytes,
    sha256: str,
    nbytes: int,
    *,
    timeout: float = SIGNED_TIMEOUT,
    total: float | None = None,
) -> Transfer:
    """PUT `source` (a file's bytes, or bytes) to a signed upload URL, with no Authorization
    header, once they're checked against `sha256` and `nbytes` (else nothing is sent: `sent`
    False). A failure means the outcome is unknown: the bytes may be stored. One attempt;
    RemoteError("bad_url") for a URL that isn't one, before anything is sent. `timeout` bounds
    each socket operation; `total`, when given (the box's budgeted calls), the whole."""
    target = signed_url(url)
    try:
        data = source.read_bytes() if isinstance(source, Path) else source
    except OSError as error:
        return Transfer(0, b"", f"unreadable: {error.strerror}", sent=False)
    if len(data) != nbytes or hashlib.sha256(data).hexdigest() != sha256:
        return Transfer(0, b"", "changed: the bytes aren't the ones named", sent=False)
    abort = _Abort()
    request = urllib.request.Request(  # noqa: S310 (checked: https, or local http)
        target,
        data=_Body(data, abort),
        method="PUT",
        headers={"Content-Type": "application/octet-stream", "Content-Length": str(nbytes)},
    )
    return _transfer(request, "PUT", SIGNED_ANSWER, timeout, total, abort)


def get_signed(
    url: str, max_bytes: int, *, timeout: float = SIGNED_TIMEOUT, total: float | None = None
) -> Transfer:
    """GET a signed download URL, with no Authorization header, reading at most `max_bytes` + 1
    bytes (so a longer object shows as longer). One attempt. `timeout` bounds each socket
    operation; `total`, when given (the box's budgeted calls), the whole."""
    target = signed_url(url)
    request = urllib.request.Request(target, method="GET")  # noqa: S310 (checked above)
    return _transfer(request, "GET", max_bytes, timeout, total, _Abort())


class _Abort:
    """A signed transfer's switch (nm3): set once its total time is up, so its body stops being
    sent or read, its connection is shut, and its thread ends instead of streaming on."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._response: Any = None

    def hold(self, response: Any) -> None:
        with self._lock:
            self._response = response

    def check(self) -> None:
        if self.event.is_set():
            raise OSError("the transfer was abandoned at its total time")

    def abort(self) -> None:
        with self._lock:
            self.event.set()
            response = self._response
        if response is not None:  # shut, not closed: a read blocked in another thread wakes
            with contextlib.suppress(OSError, ValueError, AttributeError):  # (it may be done)
                sock = socket.socket(fileno=response.fileno())
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                finally:
                    sock.detach()


class _Body:
    """An upload's bytes, which http.client reads a block at a time; it stops at an abort."""

    def __init__(self, data: bytes, abort: _Abort) -> None:
        self._data = memoryview(data)
        self._at = 0
        self._abort = abort

    def read(self, size: int = -1) -> bytes:
        self._abort.check()
        end = len(self._data) if size < 0 else min(len(self._data), self._at + size)
        chunk = bytes(self._data[self._at : end])
        self._at = end
        return chunk


def _transfer(
    request: urllib.request.Request,
    method: str,
    cap: int,
    timeout: float,
    total: float | None,
    abort: _Abort,
) -> Transfer:
    """One signed transfer. With no `total` (the laptop's), urllib's `timeout` bounds each socket
    operation, so a slow link that keeps moving completes (nM1). With a `total` (the box's
    budgeted calls: the uploader, the resume, the end's log; cm2), it runs on a thread of its own
    and is waited for at most `total` in all; past it the outcome is unknown ("no answer"), and
    the transfer is aborted, so it stops streaming (nm3). An upload abandoned so may still have
    landed: the uploader commits first after an unknown outcome."""
    if total is None:
        return _attempt(request, method, cap, timeout, abort)
    done: list[Transfer] = []
    worker = threading.Thread(
        target=lambda: done.append(_attempt(request, method, cap, timeout, abort)),
        name="cosmiq-transfer",
        daemon=True,
    )
    worker.start()
    worker.join(total)
    if not done:
        abort.abort()
        requests_log.debug("%s <signed> -> no answer (over %.3f s in all)", method, total)
        return Transfer(0, b"", f"no answer: over its {total:.3f} s in all")
    return done[0]


def _read(response: Any, limit: int, abort: _Abort) -> bytes:
    """At most `limit` bytes of an answer, a block at a time, stopping at an abort."""
    chunks: list[bytes] = []
    size = 0
    while size < limit:
        abort.check()
        chunk = response.read1(min(1 << 16, limit - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)


def _attempt(
    request: urllib.request.Request, method: str, cap: int, timeout: float, abort: _Abort
) -> Transfer:
    began = time.perf_counter()
    try:
        with _storage_opener().open(request, timeout=timeout) as response:
            abort.hold(response)
            status, body = response.status, _read(response, cap + 1, abort)
    except urllib.error.HTTPError as failure:
        status = failure.code
        try:
            body = failure.read(SIGNED_ANSWER)
        except (http.client.HTTPException, OSError):
            body = b""
    except urllib.error.URLError as failure:
        requests_log.debug("%s <signed> -> no answer (%s)", method, type(failure.reason).__name__)
        return Transfer(0, b"", f"no answer: {type(failure.reason).__name__}")
    except (http.client.HTTPException, OSError, ValueError) as failure:
        requests_log.debug("%s <signed> -> no answer (%s)", method, type(failure).__name__)
        return Transfer(0, b"", f"no answer: {type(failure).__name__}")
    requests_log.debug("%s <signed> -> %s (%.3f s)", method, status, time.perf_counter() - began)
    return Transfer(status, body)


def _json(raw: bytes, status: int) -> dict[str, Any]:
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_no_constant) if raw else {}
    except (UnicodeDecodeError, ValueError):
        raise RemoteError(
            f"the site's answer (HTTP {status}) isn't JSON", code="bad_response", status=status
        ) from None
    if not isinstance(data, dict):
        raise RemoteError(
            f"the site's answer (HTTP {status}) isn't a JSON object",
            code="bad_response",
            status=status,
        )
    return data


def _no_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} isn't JSON")


def _code(raw: bytes) -> str | None:
    try:
        found = json.loads(raw.decode("utf-8")).get("error", {}).get("code")
    except (UnicodeDecodeError, ValueError, AttributeError):
        return None
    return printable(found, 64) if isinstance(found, str) else None  # bounded, as _refused's (cm1)


def _refused(status: int, raw: bytes) -> NoReturn:
    """An error answer as a RemoteError: the site's code and user-facing message."""
    try:
        found = json.loads(raw.decode("utf-8"))["error"]
        code, message = printable(str(found["code"]), 64), printable(str(found["message"]))
    except (UnicodeDecodeError, ValueError, KeyError, TypeError):
        code, message = f"HTTP_{status}", f"the site answered HTTP {status}"
    raise RemoteError(message, code=code, status=status)


def printable(text: str, limit: int = 2000) -> str:
    """Text from the site, safe to show: control characters (terminal escapes) replaced, and
    at most `limit` characters."""
    shown = "".join(c if c.isprintable() or c == "\n" else "?" for c in text)
    return shown if len(shown) <= limit else shown[: limit - 1] + "…"


def _retry_after(headers: Message | None) -> float | None:
    if headers is None:
        return None
    value = headers.get("Retry-After")
    try:
        seconds = float(value) if value is not None else None
    except ValueError:
        return None
    if seconds is None or not seconds >= 0:
        return None
    return min(seconds, RETRY_AFTER_MAX)


def _route(path: str) -> str:
    return path.partition("?")[0]


def _tls(url: str, reason: str | None) -> RemoteError:
    """The TLS error, naming its fix (returned, to be raised where the key isn't)."""
    host = urllib.parse.urlsplit(url).hostname
    paths = ssl.get_default_verify_paths()
    no_store = not (
        (paths.cafile and os.path.exists(paths.cafile))
        or (paths.capath and os.path.isdir(paths.capath))
    )
    if sys.platform == "darwin" and no_store:
        return RemoteError(
            f"Python couldn't verify {host}'s certificate: this Python has no CA certificates "
            "(python.org's macOS installer leaves them out); fix: run 'Install "
            "Certificates.command' in your Python's folder under /Applications, or set "
            "SSL_CERT_FILE to a CA bundle",
            code="tls",
        )
    return RemoteError(
        f"{host}'s certificate couldn't be verified ({reason}); cosmiq never turns verification "
        "off: check the URL, your clock, or SSL_CERT_FILE",
        code="tls",
    )
