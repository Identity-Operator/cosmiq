"""The client's remote-runtime additions (7b P1, P13, P16, L8, L12; Part A R3.2, R3.4): the run's
own token and its scheme, the access file and every way it's refused, one-attempt requests, and
the signed transfers, which never send an Authorization header."""

import email.message
import hashlib
import http.client
import io
import json
import os
import ssl
import threading
import time
import urllib.error
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cosmiq.remote import RemoteError, _http
from cosmiq.runtime import RefusedError

from ._fake_site import FakeRuntimeSite

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]

TOKEN = "Ab3_-" * 8 + "xyz"
RID = "0f1e2d3c-4b5a-4968-8776-a5b4c3d2e1f0"  # letters, so an upper-case one differs


def access_doc(**more: object) -> dict[str, Any]:
    """A valid access file's document (P16, L8, L12), with `more` changed."""
    doc: dict[str, Any] = {
        "format": "cosmiq.runtime-access/1",
        "runtime_id": RID,
        "site_url": "https://identityoperator.com",
        "token": TOKEN,
        "image_id": "ab" * 32,
        "deadline_monotonic": 12345.5,
        "resume_from": None,
        "resume": [],
    }
    doc.update(more)
    return doc


def candidate(n: int, **more: object) -> dict[str, Any]:
    found: dict[str, Any] = {
        "object_id": str(uuid.UUID(int=n + 1)),
        "step": n,
        "sha256": "cd" * 32,
        "bytes": 100,
        "url": "https://storage.example/x?token=secret",
    }
    found.update(more)
    return found


def write(path: Path, doc: object, mode: int = 0o600) -> Path:
    path.write_text(json.dumps(doc) if not isinstance(doc, str) else doc, encoding="utf-8")
    os.chmod(path, mode)
    return path


@pytest.fixture
def box(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """This process as a remote run's on its box, its access file at the returned path."""
    path = tmp_path / "access" / "runtime.json"
    path.parent.mkdir()
    monkeypatch.setenv("COSMIQ_RUNTIME", "box")
    monkeypatch.setenv(_http.ACCESS, str(path))
    monkeypatch.delenv("COSMIQ_API_KEY", raising=False)
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    _http.forget_access()
    yield path
    _http.forget_access()


def refused(path: Path, doc: object, *, mode: int = 0o600) -> str:
    write(path, doc, mode)
    _http.forget_access()
    with pytest.raises(RefusedError) as caught:
        _http.runtime_access()
    assert caught.value.code == "RUNTIME_ACCESS"
    return caught.value.detail


def test_the_runtime_token_is_masked_and_sent_as_its_own_scheme() -> None:
    token = _http.RuntimeToken(TOKEN, "a test")
    assert token.header() == f"Runtime {TOKEN}"
    assert repr(token) == str(token) == "RuntimeToken('...')"
    assert token.prefix == ""
    assert TOKEN not in repr(_http.Client("https://identityoperator.com", token))
    for bad in ("short", TOKEN + "x", TOKEN[:-1] + "!"):
        with pytest.raises(RemoteError, match="isn't one"):
            _http.RuntimeToken(bad, "a test")


def test_on_a_box_the_token_and_the_site_come_from_the_access_file(box: Path) -> None:
    write(box, access_doc())
    access = _http.runtime_access()
    assert access is not None
    assert access is _http.runtime_access()  # read once
    assert (access.runtime_id, access.site_url, access.image_id) == (
        RID,
        "https://identityoperator.com",
        "ab" * 32,
    )
    assert access.deadline_monotonic == 12345.5
    assert (access.resume_from, access.resume) == (None, ())
    assert _http.resolve_key(None) is access.token
    assert _http.resolve_key("cq_abcd1234_secret").header() == "Bearer cq_abcd1234_secret"
    assert _http.resolve_url(None) == "https://identityoperator.com"
    assert _http.resolve_url("https://example.com/") == "https://example.com"


def test_off_a_box_nothing_reads_an_access_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(_http.ACCESS, str(tmp_path / "missing.json"))
    _http.forget_access()
    for kind in (None, "local"):
        if kind is None:
            monkeypatch.delenv("COSMIQ_RUNTIME", raising=False)
        else:
            monkeypatch.setenv("COSMIQ_RUNTIME", kind)
        assert _http.runtime_access() is None


def test_a_null_image_id_and_a_resume_are_read(box: Path) -> None:
    source = str(uuid.UUID(int=99))
    resume = [candidate(300), candidate(200), candidate(100)]
    write(box, access_doc(image_id=None, resume_from=source, resume=resume, deadline_monotonic=5))
    access = _http.runtime_access()
    assert access is not None
    assert access.image_id is None  # L12: a box off the pinned image
    assert access.deadline_monotonic == 5.0
    assert access.resume_from == source
    assert [c.step for c in access.resume] == [300, 200, 100]
    assert "secret" not in repr(access.resume[0])


BAD_DOCS: list[tuple[str, object]] = [
    ("not an object", [1]),
    ("a key missing", {k: v for k, v in access_doc().items() if k != "resume_from"}),
    ("a key more", access_doc(lineage_id=RID)),
    ("another format", access_doc(format="cosmiq.runtime-access/2")),
    ("no runtime id", access_doc(runtime_id="RUN")),
    ("an upper-case id", access_doc(runtime_id=RID.upper())),
    ("no token", access_doc(token="x" * 42)),
    ("a token of another type", access_doc(token=7)),
    ("an image id that isn't one", access_doc(image_id="AB" * 32)),
    ("an image id of another type", access_doc(image_id=7)),
    ("a deadline that's a bool", access_doc(deadline_monotonic=True)),
    ("a deadline that's text", access_doc(deadline_monotonic="5")),
    ("a resume_from that isn't an id", access_doc(resume_from="x")),
    ("a resume_from of another type", access_doc(resume_from=5)),
    ("a site URL of another type", access_doc(site_url=5)),
    ("a site URL in plain http", access_doc(site_url="http://identityoperator.com")),
    ("a site URL that isn't one", access_doc(site_url="ftp://x")),
    ("a resume that isn't a list", access_doc(resume={"a": 1})),
    (
        "more than 3 candidates",
        access_doc(resume_from=RID, resume=[candidate(i) for i in range(4)]),
    ),
    ("candidates without resume_from", access_doc(resume=[candidate(1)])),
    ("a candidate with a key missing", access_doc(resume_from=RID, resume=[{"step": 1}])),
    ("a candidate that's a list", access_doc(resume_from=RID, resume=[[1]])),
    ("a candidate's bad id", access_doc(resume_from=RID, resume=[candidate(1, object_id="x")])),
    ("a candidate's id type", access_doc(resume_from=RID, resume=[candidate(1, object_id=1)])),
    ("a negative step", access_doc(resume_from=RID, resume=[candidate(1, step=-1)])),
    ("a step that's a bool", access_doc(resume_from=RID, resume=[candidate(1, step=True)])),
    ("no bytes", access_doc(resume_from=RID, resume=[candidate(1, bytes=0)])),
    ("too many bytes", access_doc(resume_from=RID, resume=[candidate(1, bytes=2**25 + 1)])),
    ("bytes as text", access_doc(resume_from=RID, resume=[candidate(1, bytes="1")])),
    ("a bad sha256", access_doc(resume_from=RID, resume=[candidate(1, sha256="x")])),
    ("a sha256's type", access_doc(resume_from=RID, resume=[candidate(1, sha256=1)])),
    ("an empty url", access_doc(resume_from=RID, resume=[candidate(1, url="")])),
    ("a url's type", access_doc(resume_from=RID, resume=[candidate(1, url=1)])),
]


@pytest.mark.parametrize(("why", "doc"), BAD_DOCS, ids=[why for why, _ in BAD_DOCS])
def test_an_access_document_that_isnt_one_is_refused(box: Path, why: str, doc: object) -> None:
    refused(box, doc)


def test_the_access_file_itself_is_checked(
    box: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert "can't be opened" in refused(box.parent / "elsewhere.json", access_doc())
    assert "open to others (mode 644)" in refused(box, access_doc(), mode=0o644)
    assert "over 65536 bytes" in refused(box, "x" * 65537)
    assert "isn't JSON" in refused(box, "{")
    assert "isn't JSON" in refused(box, "NaN")
    box.write_bytes(b"\xff\xfe")
    _http.forget_access()
    with pytest.raises(RefusedError, match="isn't JSON"):
        _http.runtime_access()
    write(box, access_doc())
    real = os.getuid
    monkeypatch.setattr(os, "getuid", lambda: os.stat(box).st_uid + 1)
    _http.forget_access()
    with pytest.raises(RefusedError, match="isn't this user's"):
        _http.runtime_access()
    monkeypatch.setattr(os, "getuid", real)
    directory = tmp_path / "a-directory"
    directory.mkdir()
    link = tmp_path / "link.json"
    link.symlink_to(box)
    for path, why in ((directory, "isn't a regular file"), (link, "can't be opened")):
        monkeypatch.setenv("COSMIQ_RUNTIME", "box")
        monkeypatch.setenv(_http.ACCESS, str(path))
        _http.forget_access()
        with pytest.raises(RefusedError, match=why):
            _http.runtime_access()
    monkeypatch.setenv("COSMIQ_RUNTIME", "box")
    monkeypatch.delenv(_http.ACCESS)
    _http.forget_access()
    with pytest.raises(RefusedError, match="isn't named"):
        _http.runtime_access()


# --- one attempt ------------------------------------------------------------------------------


class _Answer:
    def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self._body = body
        self.headers = email.message.Message()
        for name, value in (headers or {}).items():
            self.headers[name] = value

    def read(self, limit: int) -> bytes:
        return self._body[:limit]

    def __enter__(self) -> "_Answer":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _Opener:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.timeouts: list[float] = []
        self.requests: list[Any] = []

    def open(self, request: Any, timeout: float) -> Any:
        self.timeouts.append(timeout)
        self.requests.append(request)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def http_error(status: int, body: bytes, headers: dict[str, str] | None = None) -> Exception:
    message = email.message.Message()
    for name, value in (headers or {}).items():
        message[name] = value
    return urllib.error.HTTPError("https://x", status, "error", message, io.BytesIO(body))


def once_with(outcome: object, **kwargs: Any) -> _http.Attempt:
    client = _http.Client("https://identityoperator.com", _http.RuntimeToken(TOKEN, "test"))
    opener = _Opener(outcome)
    client._opener = opener  # type: ignore[assignment]
    answer = client.once("POST", "/v1/runtimes/x/events", body="{}", **kwargs)
    assert opener.timeouts == [kwargs.get("timeout", _http.TIMEOUT)]
    assert opener.requests[0].get_header("Authorization") == f"Runtime {TOKEN}"
    assert opener.requests[0].get_header("Idempotency-key")
    return answer


def test_one_attempt_gives_its_answer_or_why_none_came() -> None:
    ok = once_with(_Answer(200, b'{"accepted": 3}'), timeout=7.5)
    assert (ok.ok, ok.status, ok.data, ok.code, ok.failure) == (
        True,
        200,
        {"accepted": 3},
        None,
        None,
    )
    broken = once_with(_Answer(200, b"not json"))
    assert (broken.ok, broken.status, broken.failure) == (False, 0, "bad_response")
    refused = once_with(http_error(429, b'{"error": {"code": "RATE"}}', {"Retry-After": "2"}))
    assert (refused.status, refused.code, refused.retry_after) == (429, "RATE", 2.0)
    assert not refused.ok
    long_code = json.dumps({"error": {"code": "X" * 5000}}).encode()
    bounded = once_with(http_error(400, long_code))
    assert bounded.code is not None
    assert len(bounded.code) == 64  # bounded, as a refusal's is (cm1)
    gone = once_with(urllib.error.URLError(ConnectionRefusedError("refused")))
    assert (gone.status, gone.failure) == (0, "refused")
    tls = ssl.SSLCertVerificationError("bad")
    tls.verify_message = "self-signed"
    fatal = once_with(urllib.error.URLError(tls))
    assert (fatal.status, fatal.failure) == (0, "tls")
    client = _http.Client("https://identityoperator.com", _http.RuntimeToken(TOKEN, "test"))
    client._opener = _Opener(_Answer(204, b""))  # type: ignore[assignment]
    assert client.once("GET", "/v1/x").data == {}


# --- signed transfers ----------------------------------------------------------------------------


def test_signed_urls_are_checked_as_site_urls_are(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_http.INSECURE, raising=False)
    good = "https://s.example/object/upload/sign/b/p?token=abc"
    assert _http.signed_url(good) == good
    for bad in (
        "ftp://s.example/x",
        "https://user:pw@s.example/x",
        "https:///x",
        "https://s.example/x#frag",
        "http://127.0.0.1/x",
        5,
    ):
        with pytest.raises(RemoteError) as caught:
            _http.signed_url(bad)  # type: ignore[arg-type]
        assert caught.value.code == "bad_url"
    monkeypatch.setenv(_http.INSECURE, "1")
    assert _http.signed_url("http://127.0.0.1:9/x?token=t") == "http://127.0.0.1:9/x?token=t"
    with pytest.raises(RemoteError, match="isn't https"):
        _http.signed_url("http://example.com/x")


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeRuntimeSite]:
    monkeypatch.setenv(_http.INSECURE, "1")
    with FakeRuntimeSite() as fake:
        yield fake


def test_signed_transfers_send_no_authorization(site: FakeRuntimeSite, tmp_path: Path) -> None:
    data = b"checkpoint bytes" * 100
    sha = hashlib.sha256(data).hexdigest()
    stored = _http.put_signed(site.put_url("u/a"), data, sha, len(data), timeout=5.0)
    assert (stored.ok, stored.sent, site.storage["u/a"]) == (True, True, data)
    again = _http.put_signed(site.put_url("u/a"), data, sha, len(data))
    assert (again.status, again.exists, again.ok) == (400, True, False)  # F4's 409 in a 400
    file = tmp_path / "f.ckpt"
    file.write_bytes(data)
    assert _http.put_signed(site.put_url("u/b"), file, sha, len(data)).ok
    assert site.storage["u/b"] == data
    gone = _http.put_signed(site.put_url("u/c"), tmp_path / "missing", sha, len(data))
    assert (gone.sent, gone.status, "u/c" in site.storage) == (False, 0, False)
    assert gone.failure is not None
    assert gone.failure.startswith("unreadable")
    changed = _http.put_signed(site.put_url("u/c"), data + b"x", sha, len(data))
    assert (changed.sent, "u/c" in site.storage) == (False, False)
    fetched = _http.get_signed(site.get_url("u/a"), len(data))
    assert (fetched.ok, fetched.body) == (True, data)
    capped = _http.get_signed(site.get_url("u/a"), 10)
    assert capped.body == data[:11]  # its cap plus one: longer shows as longer
    missing = _http.get_signed(site.get_url("u/none"), 10)
    assert (missing.status, missing.ok) == (404, False)
    storage = [r for r in site.requests if r["path"].startswith("/storage/")]
    assert len(storage) == 6  # the two refused before sending never left
    assert all("authorization" not in r["headers"] for r in storage)
    puts = [r for r in storage if r["method"] == "PUT"]
    assert all(r["headers"]["content-type"] == "application/octet-stream" for r in puts)
    closed = _http.get_signed("http://127.0.0.1:9/x", 10, timeout=2.0)  # nothing listens
    assert closed.status == 0
    assert closed.failure is not None
    assert closed.failure.startswith("no answer")


def test_a_storage_answer_that_breaks_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Unreadable(io.BytesIO):
        def read(self, *args: Any) -> bytes:
            raise http.client.IncompleteRead(b"")

    outcomes: list[Exception] = [
        urllib.error.HTTPError("https://x", 503, "busy", email.message.Message(), _Unreadable()),
        http.client.RemoteDisconnected("gone"),
    ]

    def opener() -> Any:
        return _Opener(outcomes.pop(0))

    monkeypatch.setattr(_http, "_storage_opener", opener)
    broken = _http.get_signed("https://s.example/x", 10)
    assert (broken.status, broken.body) == (503, b"")
    dropped = _http.get_signed("https://s.example/x", 10)
    assert (dropped.status, dropped.failure) == (0, "no answer: RemoteDisconnected")


def transfer_threads() -> int:
    return sum(1 for t in threading.enumerate() if t.name == "cosmiq-transfer")


def test_a_box_transfer_is_bounded_in_total_time_and_stops_streaming(
    site: FakeRuntimeSite,
) -> None:
    """cm2, nm2, nm3: a download that keeps trickling (a byte every 0.1 s, never idle as long as
    its 1 s per-read timeout) is cut at its 0.5 s total, as "no answer", by the total and not by
    the per-read timeout; then its connection is shut, so its thread ends and storage stops
    sending. Without the total it would have run on to the end."""
    site.storage["u/slow"] = b"x" * 40
    site.storage_trickle = 0.1
    before = transfer_threads()
    began = time.monotonic()
    cut = _http.get_signed(site.get_url("u/slow"), 100, timeout=1.0, total=0.5)
    took = time.monotonic() - began
    assert (cut.status, cut.failure) == (0, "no answer: over its 0.500 s in all")
    assert 0.5 <= took < 1.0
    end = time.monotonic() + 3.0
    while transfer_threads() > before and time.monotonic() < end:
        time.sleep(0.02)
    assert transfer_threads() <= before  # the abandoned transfer's thread ended
    time.sleep(0.4)
    sent = site.trickled
    time.sleep(0.4)
    assert site.trickled == sent  # and storage stopped sending
    assert sent < 40


def test_an_aborted_transfer_sends_and_reads_no_further_block() -> None:
    """nm3, each side at its next block: once the total is up, the upload's body gives no more
    bytes and the answer is read no further. The trickle test above can't show this side every
    time: on Linux the shut socket usually ends the read first (the 11 Nov re-gate's coverage)."""
    abort = _http._Abort()
    body = _http._Body(b"abcdef", abort)
    assert body.read(2) == b"ab"
    abort.abort()  # nothing held yet: only the switch is set
    with pytest.raises(OSError, match="abandoned at its total time"):
        body.read(2)
    with pytest.raises(OSError, match="abandoned at its total time"):
        _http._read(io.BytesIO(b"answer"), 100, abort)


def test_a_laptop_transfer_has_only_its_per_read_timeout(site: FakeRuntimeSite) -> None:
    """nM1: the laptop's transfers (the package, a checkpoint's load, the log) carry no total:
    a slow link that keeps moving completes, here 1 s of trickle against a 0.5 s per-read
    timeout. A silent PUT with a total is cut at it, as "no answer"."""
    site.storage["u/slow"] = b"y" * 10
    site.storage_trickle = 0.1
    done = _http.get_signed(site.get_url("u/slow"), 100, timeout=0.5)
    assert (done.status, done.body) == (200, b"y" * 10)
    site.storage_trickle = 0.0
    site.storage_delay = 1.5
    began = time.monotonic()
    put = _http.put_signed(site.put_url("u/new"), b"data", SHA_DATA, 4, timeout=1.0, total=0.3)
    assert (put.status, put.failure) == (0, "no answer: over its 0.300 s in all")
    assert time.monotonic() - began < 1.0
    site.storage_delay = 0.0


SHA_DATA = hashlib.sha256(b"data").hexdigest()


def test_what_counts_as_storage_saying_the_path_exists() -> None:
    assert _http.Transfer(409, b"").exists
    assert _http.Transfer(400, b'{"statusCode": "409"}').exists
    assert _http.Transfer(400, b'{"statusCode": 409}').exists
    for status, body in ((400, b'{"statusCode": "403"}'), (400, b"x"), (400, b"[1]"), (500, b"")):
        assert not _http.Transfer(status, body).exists
    assert _http.Transfer(204, b"").ok
