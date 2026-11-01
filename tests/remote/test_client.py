"""The `/v1` client against an in-process fake site (Stage 4 exits 2-4 and 6, client side):
sessions, one request per warm step, retries that never duplicate a job, long-polls, error
mapping, and the key and transport rules."""

import json
import logging
import os
import socket
import ssl
import sys
import urllib.error
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

import cosmiq as cq
from cosmiq import ConstraintError, FormatError
from cosmiq.emulator import Emulator, density, probabilities, projector
from cosmiq.remote import RemoteError, RemoteSession, SessionStatus, _http, _session, session
from reference._schedules import amplitude, schedule

from ._fake import KEY, Failure, FakeSite
from ._problems import F64, Problem, make, problems
from .test_local import grads, loss_of, same_result

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(_http, "_sleep", slept.append)
    return slept


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch, sleeps: list[float]) -> Iterator[FakeSite]:
    monkeypatch.setenv("COSMIQ_INSECURE_HTTP_FOR_TESTS", "1")
    monkeypatch.delenv("COSMIQ_API_KEY", raising=False)
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    with FakeSite() as fake:
        yield fake


def open_box(site: FakeSite, **options: Any) -> RemoteSession:
    return session("emu:cpu", max_minutes=5, api_key=KEY, url=site.url, **options)


# --- sessions --------------------------------------------------------------------------------


def test_a_session_boots_logs_its_marks_and_stops_on_exit(
    site: FakeSite, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="cosmiq.remote")
    with open_box(site, idle_minutes=3, tier="rtx3090") as box:
        assert box.target == "emu:cpu"
        status = box.status()
        assert isinstance(status, SessionStatus)
        assert status.state == "ready"
        assert [mark for mark, _ in status.marks] == ["rented", "image pulled", "worker up"]
        assert status.tier == "rtx3090"
        assert status.idle_minutes == 10
        assert repr(box) == f"RemoteSession(id={box.id!r}, target='emu:cpu', state='ready')"
    assert site.count("DELETE", f"/v1/sessions/{box.id}") == 1
    logged = [r.getMessage() for r in caplog.records if r.name == "cosmiq.remote"]
    assert f"session {box.id}: rented" in logged
    assert f"session {box.id}: worker up" in logged
    body = json.loads(site.sessions[box.id]["id"] and "{}")
    assert body == {}
    with pytest.raises(RemoteError, match="is closed") as caught:
        box.run(make(1)(), observables=[density()])
    assert caught.value.code == "session_closed"
    box.close()  # again: nothing more is sent
    assert site.count("DELETE", "/v1/sessions") == 1


def test_keep_leaves_the_box_running_and_a_live_session_is_reused(site: FakeSite) -> None:
    with open_box(site, keep=True) as box:
        pass
    assert site.count("DELETE", "/v1/sessions") == 0
    again = open_box(site)
    assert again.id == box.id  # reused: 200, not a second box
    assert site.count("POST", "/v1/sessions") == 2


def test_a_session_that_fails_to_boot_is_stopped(site: FakeSite) -> None:
    site.boot = (("booting", "rented"), ("failed", "no capacity"))
    with pytest.raises(RemoteError, match="ended before it was ready") as caught:
        open_box(site)
    assert caught.value.code == "session_failed"
    assert caught.value.status == "failed"
    assert site.count("DELETE", "/v1/sessions") == 1
    site.sessions.clear()
    with pytest.raises(RemoteError):
        open_box(site, keep=True)
    assert site.count("DELETE", "/v1/sessions") == 1


def test_session_arguments_are_checked_before_any_request(site: FakeSite) -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        ({"target": "qpu"}, "target is 'emu:cpu' or 'emu:gpu'"),
        ({"max_minutes": 0}, "max_minutes is a whole number"),
        ({"max_minutes": True}, "max_minutes is a whole number"),
        ({"idle_minutes": 1.5}, "idle_minutes is a whole number"),
        ({"tier": ""}, "tier is a GPU tier's name"),
        ({"keep": "yes"}, "keep must be True or False"),
    ]
    for change, text in cases:
        options: dict[str, Any] = {"target": "emu:cpu", "max_minutes": 5, **change}
        with pytest.raises(FormatError, match=text):
            session(api_key=KEY, url=site.url, **options)
    assert site.requests == []


# --- one round trip per warm step (exit 4) ---------------------------------------------------


def test_one_post_and_nothing_else_per_warm_step(
    site: FakeSite, caplog: pytest.LogCaptureFixture
) -> None:
    program = make(3, "nonaffine")
    optimizer = torch.optim.SGD(program.parameters(), lr=0.05)
    with open_box(site) as box:
        caplog.set_level(logging.DEBUG, logger="cosmiq.remote.http")
        before = len(site.requests)
        for step in range(20):
            optimizer.zero_grad()
            result = box.run(program(), observables=[density()])
            loss = -result.expectations["density"][0].mean()
            loss.backward()  # type: ignore[no-untyped-call,unused-ignore]
            optimizer.step()
            assert site.requests[before + step :] == [("POST", "/v1/jobs?wait=25")]
        client_log = [r.getMessage() for r in caplog.records if r.name == "cosmiq.remote.http"]
    steps = client_log[:20]
    assert all(line.startswith("POST /v1/jobs?wait=25 -> 201") for line in steps)
    assert len([line for line in client_log if "/v1/jobs" in line]) == 20


# --- the same answers, and exact gradients, through the site ---------------------------------


@pytest.mark.parametrize("problem", problems()[::4], ids=lambda p: p.name)
def test_a_session_equals_the_emulator_bitwise(site: FakeSite, problem: Problem) -> None:
    with open_box(site) as box, torch.no_grad():
        schedule_ = problem.schedule()
        remote = box.run(schedule_, emulator=problem.emulator, **problem.options)
        direct = problem.emulator.run(schedule_, **problem.options)
    same_result(direct, remote)


@pytest.mark.parametrize("drive", ["affine", "nonaffine"])
@pytest.mark.parametrize("gradient", ["auto", "vjp"])
def test_backward_through_a_session_is_local_autograd(
    site: FakeSite, drive: str, gradient: str
) -> None:
    program = make(3, drive)
    inputs = (torch.tensor([1.0, 0.75], dtype=F64),)
    observables = [density(), projector(["101", "010"], name="p")]
    emulator = Emulator(precision="double", tol=1e-9)
    loss_of(emulator.run(program(*inputs), observables=observables)).backward()  # type: ignore[no-untyped-call,unused-ignore]
    want = grads(program)
    with open_box(site) as box:
        box.emulator = emulator
        result = box.run(program(*inputs), observables=observables, gradient=gradient)  # type: ignore[arg-type]
        loss_of(result).backward()  # type: ignore[no-untyped-call,unused-ignore]
    for a, b in zip(grads(program), want, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)
    assert site.count("POST", "/v1/jobs") == (2 if gradient == "vjp" else 1)


# --- retries, idempotency and long-polls -----------------------------------------------------


def test_a_dropped_answer_is_retried_without_a_second_job(site: FakeSite) -> None:
    with open_box(site) as box:
        site.drops.append(("POST", "/v1/jobs"))
        result = box.run(make(2)(), observables=[density()])
        assert result.expectations["density"].shape == (1, 2)
    assert len(site.jobs) == 1
    posts = [
        h
        for (m, p), h in zip(site.requests, site.headers, strict=True)
        if p.startswith("/v1/jobs?")
    ]
    assert len(posts) == 2
    assert posts[0]["Idempotency-Key"] == posts[1]["Idempotency-Key"]
    (job_id,) = site.jobs
    assert site.count("GET", f"/v1/jobs/{job_id}?wait=25&since=queued") == 1  # after the replay


def test_retries_wait_retry_after_or_a_jittered_backoff(
    site: FakeSite, sleeps: list[float]
) -> None:
    with open_box(site) as box:
        site.failures += [
            Failure("POST", "/v1/jobs", 503),
            Failure("POST", "/v1/jobs", 502),
            Failure(
                "POST",
                "/v1/jobs",
                429,
                {"error": {"code": "RATE_LIMITED", "message": "slow down"}},
                {"Retry-After": "3"},
            ),
        ]
        sleeps.clear()
        box.run(make(2)(), observables=[density()])
        assert len(sleeps) == 3
        assert 0.25 <= sleeps[0] <= 0.5
        assert 0.25 <= sleeps[1] <= 1.0
        assert sleeps[2] == 3.0
        site.failures.append(Failure("POST", "/v1/jobs", 504))
        with pytest.raises(RemoteError, match="HTTP 504") as caught:
            box.run(make(2)(), observables=[density()])
        assert (caught.value.code, caught.value.status) == ("HTTP_504", 504)
    assert len(site.jobs) == 1


def test_an_idempotency_key_in_flight_is_retried(site: FakeSite, sleeps: list[float]) -> None:
    keys: list[str] = []
    real = _http.idempotency_key

    def remembered() -> str:
        keys.append(real())
        site.in_flight.add(keys[-1])
        return keys[-1]

    with open_box(site) as box, pytest.MonkeyPatch.context() as patch:
        patch.setattr(_session, "idempotency_key", remembered)
        sleeps.clear()
        box.run(make(2)(), observables=[density()])
    assert sleeps == [2.0]


def test_errors_keep_the_sites_code(site: FakeSite) -> None:
    with open_box(site) as box:
        site.sessions[box.id]["state"] = "stopping"
        with pytest.raises(RemoteError, match="no live session") as caught:
            box.run(make(2)(), observables=[density()])
        assert (caught.value.code, caught.value.status, caught.value.job_id) == (
            "NO_SESSION",
            409,
            None,
        )
        site.sessions[box.id]["state"] = "ready"
        too_strong = amplitude(values=[0.0, 40.0, 40.0, 0.0])
        import dataclasses

        data = dataclasses.replace(
            schedule(), channels={**schedule().channels, "amplitude": too_strong}
        )
        with pytest.raises(ConstraintError) as refused:
            box.run(data, observables=[density()])
        assert refused.value.violations[0].rule == "R6"
        with pytest.raises(RemoteError, match="not a whole number of dt") as failed:
            box.run(make(2)(), observables=[density()], dt=0.003)
        assert failed.value.code == "run_error"
        assert failed.value.status == "failed"
        assert failed.value.job_id in site.jobs
    with pytest.raises(RemoteError, match="isn't valid") as caught:
        session("emu:cpu", max_minutes=5, api_key=KEY.replace("s3cr3t", "wr0ng0"), url=site.url)
    assert caught.value.code == "UNAUTHORIZED"


def test_a_submitted_job_is_waited_for_with_long_polls(site: FakeSite) -> None:
    site.run_jobs = False
    with open_box(site) as box:
        job = box.submit(make(2)(), observables=[density()])
        assert job.status() == "queued"
        with pytest.raises(TimeoutError, match=r"hasn't finished within 0\.4 s"):
            job.result(timeout=0.4)
        gets = [p for m, p in site.requests if m == "GET" and p.startswith(f"/v1/jobs/{job.id}?")]
        assert gets
        assert all("wait=1&since=queued" in p for p in gets)
        site.finish(job.id)
        result = job.result()
        assert not result.expectations["density"].requires_grad
        assert job.status() == "completed"
        late = box.submit(make(2)(), observables=[density()])
        assert late.cancel() == "cancelled"
        with pytest.raises(RemoteError, match="cancelled before it started") as caught:
            late.result()
        assert (caught.value.code, caught.value.status) == ("interrupted", "cancelled")
        site.run_jobs = True
        several = [box.submit(make(2)(), observables=[density()]) for _ in range(2)]
        site.jobs[several[0].id]["result"] = None  # deleted 24 hours after delivery
        with pytest.raises(RemoteError, match="its result is gone"):
            several[0].result(timeout=5)
        assert several[1].result().expectations["density"].shape == (1, 2)


def test_a_replayed_finished_job_is_read_once_more(site: FakeSite) -> None:
    from cosmiq.remote._session import _RemoteTicket

    with open_box(site) as box:
        job = box.submit(make(2)(), observables=[density()])
        job.result()
        client = box._client
        view = dict(site.view(site.jobs[job.id]))
        ticket = _RemoteTicket(client, view, replayed=True)
        before = len(site.requests)
        ticket.outcome(None)
        assert site.requests[before:] == [("GET", f"/v1/jobs/{job.id}?wait=0")]


# --- the key -----------------------------------------------------------------------------------


def test_the_key_is_masked_and_never_logged_or_raised(
    site: FakeSite, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    secret = KEY.split("_", 2)[2]
    with open_box(site) as box:
        assert secret not in repr(box)
        assert secret not in repr(box._client)
        assert repr(box._client.key) == "ApiKey('cq_abcd1234_…')"
        assert str(box._client.key) == repr(box._client.key)
        box.run(make(2)(), observables=[density()])
        site.failures.append(Failure("POST", "/v1/jobs", 500))
        with pytest.raises(RemoteError) as caught:
            box.run(make(2)(), observables=[density()])
        assert secret not in str(caught.value)
        assert caught.value.code == "HTTP_500"
    assert all(secret not in record.getMessage() for record in caplog.records)
    assert all(h["Authorization"] == f"Bearer {KEY}" for h in site.headers)
    with pytest.raises(RemoteError) as bad:
        _http.ApiKey("cq_" + "x" * 300, "COSMIQ_API_KEY")
    assert "x" * 20 not in str(bad.value)
    with pytest.raises(RemoteError, match="isn't a cosmiq key"):
        _http.ApiKey("sk-abc", "the api_key argument")
    assert _http.ApiKey("cq_nounderscore", "here").prefix == ""


def test_the_key_comes_from_the_argument_the_environment_or_a_private_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("COSMIQ_API_KEY", raising=False)
    with pytest.raises(RemoteError, match="no API key") as missing:
        _http.resolve_key(None)
    assert missing.value.code == "credentials"
    with pytest.raises(TypeError, match="api_key is a string"):
        _http.resolve_key(123)  # type: ignore[arg-type]
    assert _http.resolve_key(f" {KEY} ").source == "the api_key argument"
    monkeypatch.setenv("COSMIQ_API_KEY", KEY)
    assert _http.resolve_key(None).source == "COSMIQ_API_KEY"
    monkeypatch.delenv("COSMIQ_API_KEY")
    path = tmp_path / ".config" / "cosmiq" / "credentials"
    path.parent.mkdir(parents=True)
    path.write_text(f"# my key\n\napi_key = {KEY}\n", encoding="utf-8")
    path.chmod(0o644)
    with pytest.raises(RemoteError, match=r"readable by others \(mode 644\)"):
        _http.resolve_key(None)
    path.chmod(0o600)
    assert _http.resolve_key(None).header() == f"Bearer {KEY}"
    path.write_text(KEY, encoding="utf-8")
    assert _http.resolve_key(None).source == "credentials"
    path.write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(RemoteError, match="holds no key"):
        _http.resolve_key(None)


# --- the transport -----------------------------------------------------------------------------


def test_plain_http_only_under_the_test_hatch_to_a_local_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COSMIQ_INSECURE_HTTP_FOR_TESTS", raising=False)
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    assert _http.resolve_url(None) == "https://identityoperator.com"
    monkeypatch.setenv("COSMIQ_URL", "https://staging.example.com/")
    assert _http.resolve_url(None) == "https://staging.example.com"
    with pytest.raises(RemoteError, match="plain HTTP") as caught:
        _http.resolve_url("http://127.0.0.1:3000")
    assert caught.value.code == "bad_url"
    monkeypatch.setenv("COSMIQ_INSECURE_HTTP_FOR_TESTS", "1")
    assert _http.resolve_url("http://127.0.0.1:3000") == "http://127.0.0.1:3000"
    assert _http.resolve_url("http://localhost:3000") == "http://localhost:3000"
    assert _http.resolve_url("http://[::1]:3000")
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port: [(0, 0, 0, "", ("10.1.2.3", 0))])
    assert _http.resolve_url("http://web:3000") == "http://web:3000"  # the Docker stack
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda host, port: [(0, 0, 0, "", ("93.184.216.34", 0))]
    )
    with pytest.raises(RemoteError, match="plain HTTP"):
        _http.resolve_url("http://example.com")
    with pytest.raises(RemoteError, match="plain HTTP"):
        _http.resolve_url("http://8.8.8.8")

    def unknown(host: str, port: Any) -> Any:
        raise OSError("no such host")

    monkeypatch.setattr(socket, "getaddrinfo", unknown)
    with pytest.raises(RemoteError, match="plain HTTP"):
        _http.resolve_url("http://nowhere:3000")
    for bad in (
        "ftp://example.com",
        "https://user:pw@example.com",
        "https://example.com/?q=1",
        "nothing",
    ):
        with pytest.raises(RemoteError, match="isn't"):
            _http.resolve_url(bad)
    with pytest.raises(TypeError, match="url is a string"):
        _http.resolve_url(3000)  # type: ignore[arg-type]


class _Opener:
    """Stands in for urllib's opener: raises, or answers with a body."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def open(self, request: Any, timeout: float) -> Any:
        self.calls += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _Answer:
    def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        import email.message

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


def client_with(*outcomes: Any) -> tuple[_http.Client, _Opener]:
    client = _http.Client("https://identityoperator.com", _http.ApiKey(KEY, "test"))
    opener = _Opener(*outcomes)
    client._opener = opener  # type: ignore[assignment]
    return client, opener


def test_the_backoff_really_sleeps() -> None:
    import time

    began = time.perf_counter()
    _http._sleep(0.01)
    assert time.perf_counter() - began >= 0.01


def test_connection_failures_are_retried_then_reported(sleeps: list[float]) -> None:
    import http.client

    client, opener = client_with(
        urllib.error.URLError(ConnectionRefusedError("refused")),
        http.client.RemoteDisconnected("gone"),
        TimeoutError("slow"),
        _Answer(200, b'{"ok": true}', {"Idempotent-Replayed": "true"}),
    )
    answer = client.request("POST", "/v1/jobs", body={"a": 1})
    assert answer.data == {"ok": True}
    assert answer.replayed
    assert len(sleeps) == 3
    client, opener = client_with(urllib.error.URLError(OSError("down")))
    with pytest.raises(RemoteError, match="failed 9 times") as caught:
        client.request("GET", "/v1/jobs/x?wait=25")
    assert caught.value.code == "network"
    assert opener.calls == 9
    client, opener = client_with(
        _Answer(503, b'{"error": {"code": "NO_CAPACITY", "message": "no box"}}')
    )
    with pytest.raises(RemoteError, match="no box") as busy:
        client.request("POST", "/v1/sessions", body={})
    assert (busy.value.code, busy.value.status, opener.calls) == ("NO_CAPACITY", 503, 9)


def test_answers_that_arent_json_objects_are_refused(sleeps: list[float]) -> None:
    for body, text in (
        (b"<html>", "isn't JSON"),
        (b"[1, 2]", "isn't a JSON object"),
        (b'{"x": NaN}', "isn't JSON"),
        (b"\xff\xfe", "isn't JSON"),
    ):
        client, _ = client_with(_Answer(200, body))
        with pytest.raises(RemoteError, match=text) as caught:
            client.request("GET", "/v1/sessions/x")
        assert caught.value.code == "bad_response"
    client, _ = client_with(_Answer(200, b""))
    assert client.request("DELETE", "/v1/sessions/x").data == {}
    client, _ = client_with(_Answer(200, b"{" + b" " * _http.MAX_BODY + b"}"))
    with pytest.raises(RemoteError, match="larger than"):
        client.request("GET", "/v1/jobs/x")
    for raw in (b"not json", b'{"error": {"code": 409}}', b'{"error": "x"}'):
        client, _ = client_with(urllib.error.HTTPError("u", 418, "teapot", None, None))  # type: ignore[arg-type]
        assert _http._code(raw) is None
    assert _http._retry_after(_Answer(429, b"", {"Retry-After": "soon"}).headers) is None
    assert _http._retry_after(_Answer(429, b"", {"Retry-After": "-1"}).headers) is None
    assert _http._retry_after(_Answer(429, b"", {"Retry-After": "600"}).headers) == 60.0


def test_a_redirect_is_never_followed(site: FakeSite) -> None:
    site.failures.append(
        Failure("POST", "/v1/sessions", 302, None, {"Location": "http://evil.example/"})
    )
    with pytest.raises(RemoteError, match="HTTP 302"):
        open_box(site)
    assert site.requests == [("POST", "/v1/sessions")]


def test_a_certificate_python_cant_verify_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    failure = ssl.SSLCertVerificationError(1, "certificate verify failed")
    failure.verify_message = "unable to get local issuer certificate"
    for raised in (urllib.error.URLError(failure), failure):
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(
            ssl,
            "get_default_verify_paths",
            lambda: ssl.DefaultVerifyPaths("/nowhere/cert.pem", "", "", "", "", ""),
        )
        client, opener = client_with(raised)
        with pytest.raises(RemoteError, match=r"Install Certificates\.command") as caught:
            client.request("GET", "/v1/sessions/x")
        assert caught.value.code == "tls"
        assert opener.calls == 1  # never retried
        monkeypatch.setattr(sys, "platform", "linux")
        client, _ = client_with(raised)
        with pytest.raises(RemoteError, match="never turns verification off"):
            client.request("GET", "/v1/sessions/x")
    here = os.path.dirname(__file__)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        ssl,
        "get_default_verify_paths",
        lambda: ssl.DefaultVerifyPaths("", here, "", "", "", ""),
    )
    client, _ = client_with(failure)
    with pytest.raises(RemoteError, match="unable to get local issuer certificate"):
        client.request("GET", "/v1/sessions/x")


# --- session logic, with a scripted client -----------------------------------------------------


class _Scripted:
    """A Client that answers from a script: (method, path prefix) -> a view or an error."""

    def __init__(self, answers: list[Any]) -> None:
        self.answers = answers
        self.sent: list[tuple[str, str]] = []

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        self.sent.append((method, path))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _http.Response(200, answer, False)


def scripted(answers: list[Any]) -> _http.Client:
    client: Any = _Scripted(answers)
    return client  # type: ignore[no-any-return]


def test_waiting_for_ready_reads_odd_views(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="cosmiq.remote")
    client = scripted(
        [
            {"id": "s1", "state": "booting", "marks": "garbled"},
            {"id": "s1", "state": "booting", "marks": ["plain mark"]},
            {"id": "s1", "state": "stopped", "marks": ["plain mark"], "end_reason": None},
        ]
    )
    box = RemoteSession(
        client, {"id": "s1", "state": "provisioning"}, target="emu:cpu", keep=True, max_minutes=1
    )
    with pytest.raises(RemoteError, match=r"ended before it was ready \(stopped\)"):
        box._wait_ready()
    assert "session s1: plain mark" in [r.getMessage() for r in caplog.records]
    with pytest.raises(RemoteError, match="has no id"):
        RemoteSession(client, {"state": "ready"}, target="emu:cpu", keep=False, max_minutes=1)
    from cosmiq.remote._session import _RemoteTicket

    with pytest.raises(RemoteError, match="job view has no id"):
        _RemoteTicket(client, {"status": "queued"}, False)


def test_a_failed_stop_on_exit(caplog: pytest.LogCaptureFixture) -> None:
    refused = RemoteError("gone", code="NOT_FOUND", status=404)
    box = RemoteSession(
        scripted([refused]),
        {"id": "s1", "state": "ready"},
        target="emu:gpu",
        keep=False,
        max_minutes=1,
    )
    with pytest.raises(RemoteError, match="gone"), box:
        pass
    box = RemoteSession(
        scripted([refused]),
        {"id": "s2", "state": "ready"},
        target="emu:gpu",
        keep=False,
        max_minutes=1,
    )
    with pytest.raises(ValueError, match="mine"), box:
        raise ValueError("mine")
    assert "session s2: couldn't stop it after an error" in [r.getMessage() for r in caplog.records]


def test_a_boot_failure_whose_stop_fails_too(
    site: FakeSite, caplog: pytest.LogCaptureFixture
) -> None:
    site.boot = (("failed", "no capacity"),)
    site.failures.append(
        Failure("DELETE", "/v1/sessions", 404, {"error": {"code": "NOT_FOUND", "message": "gone"}})
    )
    with pytest.raises(RemoteError, match="ended before it was ready"):
        open_box(site)
    assert any("couldn't stop it" in r.getMessage() for r in caplog.records)


def test_session_status_reads_any_view() -> None:
    status = SessionStatus._from_view(
        {
            "id": "s",
            "target": "emu:gpu",
            "state": "ready",
            "marks": [{"mark": "a", "at": "t"}, "junk"],
            "idle_minutes": True,
        }
    )
    assert status.marks == (("a", "t"),)
    assert status.idle_minutes is None
    assert status.tier is None
    assert SessionStatus._from_view({"marks": None}).marks == ()


def test_job_failures_map_to_the_clients_errors() -> None:
    from cosmiq.remote._session import failure, finished

    assert isinstance(
        failure(
            {
                "code": "constraint",
                "message": "1 device rule broken\n[R6] too big\n  fix: lower it",
            },
            "j",
            "failed",
        ),
        ConstraintError,
    )
    parsed = failure(
        {
            "code": "constraint",
            "message": "1 device rule broken\n[R6] too big\n  fix: lower it",
            "details": {"violations": [{"bogus": 1}]},
        },
        "j",
        "failed",
    )
    assert isinstance(parsed, ConstraintError)
    assert parsed.violations[0].rule == "R6"
    assert parsed.violations[0].fix == "lower it"
    lone = failure({"code": "constraint", "message": "broken"}, "j", "failed")
    assert isinstance(lone, ConstraintError)
    assert lone.violations[0].rule == "?"
    expired = failure({}, "j", "expired")
    assert isinstance(expired, RemoteError)
    assert (expired.code, expired.message) == ("expired", "the job expired")
    failed = failure({"code": 7}, "j", "failed")
    assert isinstance(failed, RemoteError)
    assert (failed.code, failed.message) == ("failed", "the job failed")
    with pytest.raises(RemoteError, match="the job failed"):
        finished({"status": "failed", "error": "junk"}, "j")
    assert str(RemoteError("x", code="c")) == "x (c)"
    assert cq.remote.local is not None
    assert probabilities is not None
