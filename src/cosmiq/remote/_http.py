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
"""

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
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import Any, NoReturn

from cosmiq._version import __version__
from cosmiq.formats._jobs import MAX_RESULT_BYTES
from cosmiq.remote._errors import RemoteError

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


def credentials_path() -> Path:
    return Path.home() / ".config" / "cosmiq" / "credentials"


def resolve_key(api_key: str | None) -> ApiKey:
    """The key: the argument, then COSMIQ_API_KEY, then the credentials file (mode 0600)."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError(f"api_key is a string, not {type(api_key).__name__}")
        return ApiKey(api_key.strip(), "the api_key argument")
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
    """The site's base URL: the argument, then COSMIQ_URL, then the production site. HTTPS,
    or plain HTTP to a local address under the test hatch."""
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

    def _exchange(
        self, method: str, path: str, data: bytes | None, idempotency: str | None
    ) -> _Exchange:
        """One attempt. The request, which carries the key, lives in this frame alone, and this
        frame raises nothing: no exception's frames can keep the key."""
        request = self._prepared(method, path, data, idempotency)
        began = time.perf_counter()
        try:
            with self._opener.open(request, timeout=TIMEOUT) as response:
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
    return found if isinstance(found, str) else None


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
