"""Remote runs from the laptop, against the fake site (7b Part A R1, P1-P15, section 3, L2-L10;
exit E5's in-process half): `submit` and what it checks before any request, the box's caps (L7),
the upload, the create and its held SIGINT, `attach` and `list`, the refusal map, and a run's
events, stop, resume, result, checkpoints and log."""

import hashlib
import io
import json
import os
import signal
import tarfile
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from cosmiq import FormatError
from cosmiq.remote import RemoteError, RemoteSession, _http
from cosmiq.runtime import RefusedError, RemoteRun, _checkpoint, _env, _pack, _remote, attach
from cosmiq.runtime import list as list_runs
from cosmiq.runtime._manifest import ImageManifest

from ._fake_site import IMAGE_ID, KEY, FakeRuntimeSite, Rule, error, js_stringify
from .fixtures import toy

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]

RUNS = r"/v1/runtimes"
ONE = r"/v1/runtimes/[^/]+"


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(_http, "_sleep", slept.append)
    return slept


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch, sleeps: list[float]) -> Iterator[FakeRuntimeSite]:
    monkeypatch.setenv(_http.INSECURE, "1")
    for name in ("COSMIQ_API_KEY", "COSMIQ_URL", _env.RUNTIME, _env.ON_BOX, _env.RESUME):
        monkeypatch.delenv(name, raising=False)
    _http.forget_access()
    with FakeRuntimeSite() as fake:
        yield fake


def submit(site: FakeRuntimeSite, cfg: object = None, **kwargs: Any) -> RemoteRun:
    return toy.train.submit(
        {"steps": 2} if cfg is None else cfg, api_key=KEY, url=site.url, **kwargs
    )


def body_of(site: FakeRuntimeSite, method: str, route: str, n: int = -1) -> dict[str, Any]:
    found = [r for r in site.requests if r["method"] == method and r["path"] == route]
    doc: dict[str, Any] = json.loads(found[n]["body"])
    return doc


def session_of(site: FakeRuntimeSite, target: str = "emu:gpu") -> RemoteSession:
    client = _http.Client(site.url, _http.ApiKey(KEY, "test"))
    sid = str(uuid.uuid4())
    view = {"id": sid, "target": target, "state": "ready"}
    return RemoteSession(client, view, target=target, keep=True, max_minutes=30)  # type: ignore[arg-type]


# --- submit --------------------------------------------------------------------------------


def test_submit_packs_uploads_and_queues_the_run(
    site: FakeRuntimeSite, capsys: pytest.CaptureFixture[str]
) -> None:
    run = submit(site)
    assert run.status == "queued"
    assert run.session_opened
    assert run.session_id is not None
    assert [(r["method"], r["path"].split("/sdk-runtime/")[0]) for r in site.requests] == [
        ("GET", "/v1/runtimes/image"),
        ("POST", "/v1/runtimes/uploads"),
        ("PUT", "/storage/v1/object/upload/sign"),
        ("POST", "/v1/runtimes"),
    ]
    create = body_of(site, "POST", RUNS)
    upload = site.uploads[create["upload_id"]]
    data = site.storage[upload["path"]]
    assert create["sha256"] == upload["sha256"] == hashlib.sha256(data).hexdigest()
    assert create == {
        "upload_id": create["upload_id"],
        "sha256": create["sha256"],
        "entry": "runtime.fixtures.toy:train",
        "cfg": {"steps": 2},
        "max_minutes": 10,
        "image_id": IMAGE_ID,
        "resume_from": None,
        "session": {"id": None, "tier": None},
    }
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        assert tar.getnames()[0] == ".cosmiq/package.json"
    posts = [r for r in site.requests if r["method"] == "POST"]
    assert all(r["headers"]["idempotency-key"] for r in posts)
    assert all(r["headers"]["authorization"] == f"Bearer {KEY}" for r in site.requests[:2])
    err = capsys.readouterr().err
    assert "runtime.fixtures.toy:train from" in err  # the packer's listing
    assert (
        f'run {run.id} queued (session {run.session_id}, opened); cq.runtime.attach("{run.id}")'
        in err
    )
    tiered = submit(site, tier="rtx-3090")
    assert body_of(site, "POST", RUNS)["session"] == {"id": None, "tier": "rtx-3090"}
    assert tiered.id != run.id


def test_submit_into_a_session_of_yours(
    site: FakeRuntimeSite, capsys: pytest.CaptureFixture[str]
) -> None:
    box = session_of(site)
    run = submit(site, session=box)
    assert body_of(site, "POST", RUNS)["session"] == {"id": box.id, "tier": None}
    assert run.session_id == box.id
    assert not run.session_opened
    assert "reused)" in capsys.readouterr().err


def test_the_same_idempotency_key_gives_the_same_run(site: FakeRuntimeSite) -> None:
    first = submit(site, idempotency_key="my-run-0001")
    again = submit(site, idempotency_key="my-run-0001")
    assert again.id == first.id
    keys = [r["headers"]["idempotency-key"] for r in site.requests if r["method"] == "POST"]
    assert keys[0] == keys[2]
    assert keys[0].startswith("u-")
    assert len(keys[0]) == 42
    assert keys[1] == keys[3]
    assert keys[1].startswith("r-")
    for bad in ("short", "x" * 129, "has space", 5):
        with pytest.raises(FormatError, match="idempotency_key"):
            submit(site, idempotency_key=bad)


KEY_ID = "crash-run-0001"


def test_a_resubmit_after_a_crash_before_the_put(
    site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L18's first crash point: the upload's URL was issued, its PUT never sent. The replay
    gets a fresh URL (a URL is single-use), and the resubmit PUTs and creates the one run."""
    real = _remote._put

    def crash(url: str, package: _pack.Package) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(_remote, "_put", crash)
    with pytest.raises(KeyboardInterrupt):
        submit(site, idempotency_key=KEY_ID)
    monkeypatch.setattr(_remote, "_put", real)
    run = submit(site, idempotency_key=KEY_ID)
    assert list(site.runtimes) == [run.id]
    assert site.count("PUT", r"/storage/.*") == 1
    assert len(site.uploads) == 1


def test_a_resubmit_after_a_crash_after_the_put(
    site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L18's second: the bytes are stored, the create never sent. The replay says "uploaded"
    with no URL, so the resubmit skips the PUT and creates the one run."""
    real = _remote._create

    def crash(client: _http.Client, body: dict[str, Any], key: str) -> RemoteRun:
        raise KeyboardInterrupt

    monkeypatch.setattr(_remote, "_create", crash)
    with pytest.raises(KeyboardInterrupt):
        submit(site, idempotency_key=KEY_ID)
    monkeypatch.setattr(_remote, "_create", real)
    run = submit(site, idempotency_key=KEY_ID)
    assert list(site.runtimes) == [run.id]
    assert site.count("PUT", r"/storage/.*") == 1  # the resubmit sent none


def test_a_resubmit_after_a_crash_after_the_create(
    site: FakeRuntimeSite, capsys: pytest.CaptureFixture[str]
) -> None:
    """L18's third: the create ran, its answer was lost. The upload's replay says "uploaded"
    (a runtime used it), and the create's replay returns the same run: the docs' recovery."""
    site.add(Rule("POST", RUNS + "$", 0, times=_http.RETRIES + 1, after=True))
    with pytest.raises(RemoteError) as lost:
        submit(site, idempotency_key=KEY_ID)
    assert lost.value.code == "network"
    (first,) = list(site.runtimes)
    run = submit(site, idempotency_key=KEY_ID)
    assert run.id == first
    assert list(site.runtimes) == [first]
    assert site.count("PUT", r"/storage/.*") == 1
    assert "cq.runtime.list(active=True)" in capsys.readouterr().err


def test_a_cfg_near_the_cap_in_floats_is_taken_by_the_sites_cap(site: FakeRuntimeSite) -> None:
    """L19: cosmiq caps cfg at 64 KiB of Python's compact JSON; the site caps JSON.stringify at
    256 KiB, so a cfg of 1e-05 floats (written longer by JavaScript) just under 64 KiB is
    taken."""
    values: list[float] = []
    cfg: dict[str, Any] = {"steps": 2, "x": values}
    while len(json.dumps(cfg, separators=(",", ":"))) < 64 * 1024 - 7:
        values.append(1e-05)
    assert len(js_stringify(cfg)) > 64 * 1024
    run = submit(site, cfg)
    assert body_of(site, "POST", RUNS)["cfg"] == cfg
    assert run.status == "queued"


def test_what_submit_refuses_before_any_request(
    site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_env.ON_BOX, "1")  # any run on a box (L6)
    with pytest.raises(RefusedError, match="ALREADY_ON_A_BOX"):
        submit(site)
    monkeypatch.delenv(_env.ON_BOX)
    monkeypatch.setenv(_env.RUNTIME, "local")
    with pytest.raises(RefusedError, match="ALREADY_ON_A_BOX"):
        submit(site)
    monkeypatch.delenv(_env.RUNTIME)
    with pytest.raises(RefusedError, match="NOT_IN_V1"):
        submit(site, rehearse="vqpu:cosmiq-ref-1")
    with pytest.raises(RefusedError, match="NOT_IN_V1"):
        submit(site, resume_from=str(uuid.uuid4()))
    with pytest.raises(RefusedError, match="NOT_JSON"):
        submit(site, {"x": float("nan")})
    for not_an_object in ([1, 2], None, "cfg", 5):  # L19: the site takes an object
        with pytest.raises(RefusedError, match="NOT_JSON"):
            toy.train.submit(not_an_object, api_key=KEY, url=site.url)
    with pytest.raises(RefusedError, match="TOO_LARGE"):
        submit(site, {"x": "y" * 70000})
    for bad in ("a session", session_of(site, "vqpu:cosmiq-ref-1")):
        with pytest.raises(FormatError, match="session is a"):
            submit(site, session=bad)
    with pytest.raises(FormatError, match="tier"):
        submit(site, session=session_of(site), tier="rtx-3090")
    with pytest.raises(FormatError, match="tier"):
        submit(site, tier="")
    assert site.requests == []


def test_an_unpinned_or_odd_image_is_refused(site: FakeRuntimeSite) -> None:
    site.image["image_id"] = None
    with pytest.raises(RefusedError, match="IMAGE_UNPINNED"):
        submit(site)
    site.image["image_id"] = "not hex"
    with pytest.raises(RemoteError, match="64 hex") as odd:
        submit(site)
    assert odd.value.code == "bad_response"
    site.image["image_id"] = IMAGE_ID
    site.image["manifest"] = {"format": "x"}
    with pytest.raises(RemoteError, match="manifest that isn't one"):
        submit(site)
    site.image["manifest"] = {**ImageManifest.local().to_json(), "image_id": "cd" * 32}
    with pytest.raises(RemoteError, match="another image"):
        submit(site)
    site.image["manifest"] = {**ImageManifest.local().to_json(), "cosmiq": "0.0.1"}
    with pytest.raises(RefusedError, match="VERSION_SKEW"):
        submit(site)
    assert site.count("POST", r".*") == 0


def test_the_manifest_format_is_pinned() -> None:
    """L1: B's committed manifest is `ImageManifest.local().to_json()` with the image id set,
    printed as compact JSON; `from_json` must read exactly that."""
    from cosmiq.runtime import _manifest

    assert _manifest.FORMAT == "cosmiq.image-manifest/1"
    assert _manifest.KEYS == (
        "format",
        "image_id",
        "python",
        "cosmiq",
        "torch",
        "modules",
        "stdlib",
    )
    doc = ImageManifest.local().to_json()
    doc["image_id"] = IMAGE_ID
    text = json.dumps(doc, separators=(",", ":"))
    read = ImageManifest.from_json(json.loads(text))
    assert read.image_id == IMAGE_ID
    assert read.to_json() == doc


def fake_package(files: list[tuple[str, int]], manifest_bytes: int = 100) -> _pack.Package:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tar:
        if manifest_bytes:
            info = tarfile.TarInfo(_pack.MANIFEST)
            info.size = manifest_bytes
            tar.addfile(info, io.BytesIO(b"x" * manifest_bytes))
    listed = [{"path": p, "bytes": n, "sha256": "0" * 64} for p, n in files]
    manifest = {"files": listed, "excluded": [], "gitignore": "not applied"}
    data = raw.getvalue()
    return _pack.Package("m:f", Path("/r"), data, "0" * 64, manifest)


def test_the_boxs_caps_are_refused_at_submit(
    site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L7: what the box's executor or unpacker would refuse after billing."""
    under = _remote.BOX_UNPACKED - 100
    full = [("a.bin", 16 << 20), ("b.bin", 16 << 20), ("c.bin", 16 << 20)]
    full.append(("d.bin", under - (48 << 20)))
    cases = [
        ([(f"f{i}.py", 1) for i in range(1998)], 100, "PACK_TOO_MANY_FILES"),
        (full, 101, "PACK_TOO_LARGE"),  # under 64 MiB alone, over it with package.json (L7)
        ([("big.bin", (16 << 20) + 1)], 100, "PACK_TOO_LARGE"),
        ([("pkg/ odd.py", 1)], 100, "BAD_PATH"),
        ([("pkg/odd.py ", 1)], 100, "BAD_PATH"),
        ([(LONG_PATH + "y" * 22 + ".py", 1)], 100, "BAD_PATH"),  # 1,025 bytes (L22)
    ]
    for files, manifest_bytes, code in cases:
        package = fake_package(files, manifest_bytes)
        monkeypatch.setattr(_pack, "pack", lambda *args, p=package: p)
        with pytest.raises(RefusedError) as caught:
            submit(site)
        assert caught.value.code == code, (code, caught.value)
    assert site.count("POST", r".*") == 0
    _remote._box_caps(fake_package([(f"f{i}", 1) for i in range(1997)]))
    _remote._box_caps(fake_package(full, 100))  # exactly 64 MiB with package.json
    _remote._box_caps(fake_package([("x", 1)], 0))  # no package.json member at all
    exactly = LONG_PATH + "y" * 21 + ".py"
    assert len(exactly.encode("utf-8")) == 1024
    _remote._box_caps(fake_package([(exactly, 1)]))  # 1,024 bytes: taken (L22)


LONG_PATH = ("x" * 99 + "/") * 10
"""1,000 bytes of path in components of 100 (each well under a name's 255)."""


def test_the_sites_codes_cosmiq_raises_as_refusals(site: FakeRuntimeSite) -> None:
    """Section 3's fixed map, and any other code as the site gave it (never a ValueError)."""
    for code in sorted(_remote.REFUSALS):
        site.add(Rule("POST", RUNS, 409, error(code, f"the site says {code}")))
        with pytest.raises(RefusedError) as caught:
            submit(site)
        assert (caught.value.code, caught.value.detail) == (code, f"the site says {code}")
    site.add(Rule("POST", RUNS, 403, error("RUNTIME_TOKEN")))
    with pytest.raises(RefusedError, match="ALREADY_ON_A_BOX"):
        submit(site)
    site.add(Rule("POST", RUNS, 409, error("SOMETHING_NEW", "a code cosmiq doesn't know")))
    with pytest.raises(RemoteError) as unknown:
        submit(site)
    assert (unknown.value.code, unknown.value.message) == (
        "SOMETHING_NEW",
        "a code cosmiq doesn't know",
    )
    site.add(Rule("POST", RUNS, 404, error("NOT_FOUND", "no such upload")))
    with pytest.raises(RemoteError) as missing:  # not RUN_NOT_FOUND: not a run's own route (n1)
        submit(site)
    assert missing.value.code == "NOT_FOUND"
    site.add(Rule("POST", RUNS + "/uploads", 403, error("QUOTA")))
    with pytest.raises(RefusedError, match="QUOTA"):
        submit(site)


def test_the_package_upload(site: FakeRuntimeSite, sleeps: list[float]) -> None:
    site.add(Rule("PUT", r"/storage/.*", 0), Rule("PUT", r"/storage/.*", 503))
    submit(site)  # no answer, then a 5xx: retried with the same URL
    assert len(sleeps) == 2
    site.add(Rule("PUT", r"/storage/.*", 400, {"statusCode": "403", "error": "expired"}))
    submit(site)  # refused: a fresh upload, once
    assert site.count("POST", RUNS + "/uploads") == 3
    site.add(Rule("PUT", r"/storage/.*", 403, {}, times=2))
    with pytest.raises(RemoteError, match="refused the package's upload twice"):
        submit(site)
    site.add(Rule("PUT", r"/storage/.*", 0, times=_http.RETRIES + 1))
    with pytest.raises(RemoteError) as down:
        submit(site)
    assert down.value.code == "network"
    site.add(Rule("POST", RUNS + "/uploads", 200, {"upload_id": "x"}))
    with pytest.raises(RemoteError, match="no upload URL"):
        submit(site)
    site.add(Rule("POST", RUNS + "/uploads", 200, {"url": "https://s/x", "state": "uploaded"}))
    with pytest.raises(RemoteError, match="no upload_id"):
        submit(site)


def test_a_ctrl_c_during_the_create_is_held_until_the_id_is_shown(
    site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R10: a billed run is never left unseen."""
    real = _http.Client.request

    def interrupted(self: _http.Client, method: str, path: str, **kwargs: Any) -> _http.Response:
        if method == "POST" and path == RUNS:
            os.kill(os.getpid(), signal.SIGINT)
        return real(self, method, path, **kwargs)

    monkeypatch.setattr(_http.Client, "request", interrupted)
    before = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):
        submit(site)
    assert signal.getsignal(signal.SIGINT) is before
    assert "queued (session" in capsys.readouterr().err
    assert len(site.runtimes) == 1
    with ThreadPoolExecutor(max_workers=1) as pool:  # off the main thread: nothing to hold
        monkeypatch.setattr(_http.Client, "request", real)
        assert pool.submit(submit, site).result().status == "queued"


def test_a_create_whose_answer_is_lost_says_where_to_look(
    site: FakeRuntimeSite, capsys: pytest.CaptureFixture[str]
) -> None:
    site.add(Rule("POST", RUNS + "$", 0, times=_http.RETRIES + 1, after=True))
    with pytest.raises(RemoteError) as lost:
        submit(site)
    assert lost.value.code == "network"
    assert "cq.runtime.list(active=True) shows your live runs" in capsys.readouterr().err
    site.add(Rule("POST", RUNS + "$", 201, {"session": {}}))
    with pytest.raises(RemoteError, match="no runtime view"):
        submit(site)
    assert [r.id for r in list_runs(api_key=KEY, url=site.url)] == list(site.runtimes)


# --- attach, list -------------------------------------------------------------------------------


def test_attach_and_list(site: FakeRuntimeSite) -> None:
    rid, _ = site.runtime(status="running")
    done, _ = site.runtime()
    site.finish(done, "completed")
    run = attach(rid.upper(), api_key=KEY, url=site.url)
    assert run.refresh() is run
    assert (run.id, run.status, repr(run)) == (
        rid,
        "running",
        f"RemoteRun(id={rid!r}, status='running')",
    )
    with pytest.raises(RefusedError, match="RUN_NOT_FOUND"):
        attach(str(uuid.uuid4()), api_key=KEY, url=site.url)
    for bad in ("../v1/sessions", "x", 5):
        with pytest.raises(FormatError, match="a run's id is a UUID"):
            attach(bad, api_key=KEY, url=site.url)  # type: ignore[arg-type]
    assert [r.id for r in list_runs(api_key=KEY, url=site.url)] == [rid]
    with pytest.raises(RefusedError, match="NOT_IN_V1"):
        list_runs(active=False, api_key=KEY, url=site.url)
    site.add(Rule("GET", RUNS, 200, {"runtimes": [5]}))
    with pytest.raises(RemoteError, match="no list of runtimes"):
        list_runs(api_key=KEY, url=site.url)


def test_a_run_view_is_read_defensively(site: FakeRuntimeSite) -> None:
    client = _http.Client(site.url, _http.ApiKey(KEY, "test"))
    rid = str(uuid.uuid4())
    full = {
        "id": rid,
        "lineage_id": rid,
        "status": "stopped",
        "status_detail": {
            "code": "STOPPED",
            "message": "a stop\u001b[2J",
            "final_commit": True,
            "events_refused": 3,
        },
        "session_id": "s",
        "session_opened_by_runtime": True,
        "image_id": IMAGE_ID,
        "entry": "m:f",
        "max_minutes": 30,
        "box_seconds": 90,
        "unverified": True,
        "unverified_bypass_count": 2,
        "resumed_from": "r0",
        "resume_step": 99,
        "created_at": "c",
        "started_at": "s",
        "deadline_at": "d",
        "ended_at": "e",
    }
    run = RemoteRun(client, full)
    assert (run.code, run.message, run.final_commit) == ("STOPPED", "a stop?[2J", True)
    assert (run.lineage_id, run.session_id, run.session_opened, run.image_id) == (
        rid,
        "s",
        True,
        IMAGE_ID,
    )
    assert (run.entry, run.max_minutes, run.box_seconds, run.box_minutes) == ("m:f", 30, 90, 1.5)
    assert run.events_refused == 3
    for served, seconds in ((1234.567891, 1234.567891), (0, 0.0), (True, None), (-1.0, None)):
        timed = RemoteRun(client, {"id": rid, "status": "completed", "box_seconds": served})
        assert timed.box_seconds == seconds  # a float, unrounded (cM1, P8)
    assert timed.box_minutes is None
    fractional = RemoteRun(client, {"id": rid, "status": "completed", "box_seconds": 90.5})
    assert fractional.box_minutes == 90.5 / 60
    infinite = RemoteRun(client, {"id": rid, "status": "completed", "box_seconds": float("inf")})
    assert infinite.box_seconds is None
    assert (run.unverified, run.unverified_bypass_count) == (True, 2)
    assert (run.resume_from, run.resume_step) == ("r0", 99)
    assert (run.created_at, run.started_at, run.deadline_at, run.ended_at) == ("c", "s", "d", "e")
    sparse = RemoteRun(client, {"id": rid, "status": "queued", "status_detail": "odd"})
    assert (sparse.code, sparse.message, sparse.final_commit, sparse.box_minutes) == (None,) * 4
    assert sparse.events_refused is None
    assert (sparse.lineage_id, sparse.max_minutes, sparse.resume_step) == (None, None, None)
    assert (sparse.unverified, sparse.unverified_bypass_count, sparse.session_opened) == (
        False,
        0,
        False,
    )
    assert sparse.checkpoint() is None
    for bad in ([1], {"id": "x", "status": "queued"}, {"id": rid, "status": "paused"}):
        with pytest.raises(RemoteError) as caught:
            RemoteRun(client, bad)  # type: ignore[arg-type]
        assert caught.value.code == "bad_response"


# --- a run's events, stop, resume, result ----------------------------------------------------


def test_events_come_in_order_each_once_and_a_lost_run_says_so(
    site: FakeRuntimeSite,
) -> None:
    rid, _ = site.runtime()
    run = attach(rid, api_key=KEY, url=site.url)
    site.put_event(rid, 1, "start", entry="m:f")
    site.put_event(rid, 2, "unverified", unverified_bypass_count=1)
    site.put_event(rid, 3, "something_new", x=1)
    page = {
        "events": [
            {"seq": 1, "t": 1.0, "type": "start", "body": {}},
            {"seq": 1, "t": 1.0, "type": "start", "body": {}},
        ],
        "done": False,
    }
    site.add(Rule("GET", ONE + "/events", 200, page))
    seen: list[dict[str, Any]] = []

    def finish_later() -> None:
        while len(seen) < 3:
            threading.Event().wait(0.01)
        site.finish(rid, "lost", code="LEASE_EXPIRED", message="the box stopped answering")

    threading.Thread(target=finish_later, daemon=True).start()
    for event in run.events():
        seen.append(event)
    assert [e["seq"] for e in seen] == [1, 2, 3, None]
    assert seen[0] == {"seq": 1, "t": 1.0, "type": "start"}
    assert seen[2] == {"seq": 3, "t": 1.0, "type": "something_new", "x": 1}
    assert seen[-1] == {"seq": None, "type": "status", "status": "lost", "source": "site"}
    assert run.unverified
    assert run.status == "lost"
    assert [e["seq"] for e in run.events(after=2)] == [3, None]
    done, _ = site.runtime()
    site.finish(done, "completed")
    assert list(attach(done, api_key=KEY, url=site.url).events()) == []
    for bad in (-1, True):
        with pytest.raises(FormatError):
            run.events(after=bad)


def test_events_that_arent_and_a_detach(
    site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rid, _ = site.runtime()
    run = attach(rid, api_key=KEY, url=site.url)
    for page in (
        {"events": 5},
        {"events": [5]},
        {"events": [{"seq": 0, "type": "x", "body": {}}]},
        {"events": [{"seq": 1, "type": "x", "body": []}]},
    ):
        site.add(Rule("GET", ONE + "/events", 200, page))
        with pytest.raises(RemoteError) as caught:
            list(run.events())
        assert caught.value.code == "bad_response"
    site.add(Rule("GET", ONE + "/events", 404, error("NOT_FOUND")))
    with pytest.raises(RefusedError, match="RUN_NOT_FOUND"):
        list(run.events())

    def interrupt(self: _http.Client, method: str, path: str, **kwargs: Any) -> _http.Response:
        raise KeyboardInterrupt

    monkeypatch.setattr(_http.Client, "request", interrupt)
    with pytest.raises(KeyboardInterrupt) as stopped:
        list(run.events())
    assert stopped.value.__cause__ is None
    assert stopped.value.__suppress_context__
    with pytest.raises(KeyboardInterrupt):
        run.result()
    err = capsys.readouterr().err
    assert err.count(f'detached; run {rid} goes on: cq.runtime.attach("{rid}")') == 2
    assert site.count("POST", r".*/stop") == 0  # a detach never stops the run


def test_stop(site: FakeRuntimeSite) -> None:
    rid, _ = site.runtime(status="running")
    run = attach(rid, api_key=KEY, url=site.url)
    assert run.stop() == "running"
    assert site.runtimes[rid]["_stop"]
    queued, _ = site.runtime(status="queued")
    assert attach(queued, api_key=KEY, url=site.url).stop() == "stopped"
    site.add(Rule("POST", ONE + "/stop", 200, {}))
    assert run.stop() == "running"
    site.add(Rule("POST", ONE + "/stop", 404, error("NOT_FOUND")))
    with pytest.raises(RefusedError, match="RUN_NOT_FOUND"):
        run.stop()


def checkpoint_bytes(step: int) -> bytes:
    state = _checkpoint.trees({"t": torch.full((2,), float(step))})
    return _checkpoint.encode(state, _checkpoint.capture_rng(), _checkpoint.header_fields(step, 0))


def test_resume_sends_only_the_source_and_its_limits(
    site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P4: the site copies the code and cfg; L8: NOTHING_TO_RESUME; LINEAGE_BUSY."""
    rid, _ = site.runtime(status="running", max_minutes=20)
    run = attach(rid, api_key=KEY, url=site.url)
    with pytest.raises(RefusedError, match="LINEAGE_BUSY"):
        run.resume()
    site.finish(rid, "stopped", code="STOPPED", final_commit=True)
    with pytest.raises(RefusedError, match="NOTHING_TO_RESUME"):
        run.resume()
    site.checkpoint(rid, 9, checkpoint_bytes(9))
    again = run.resume(idempotency_key="resume-0001")
    assert body_of(site, "POST", RUNS) == {
        "resume_from": rid,
        "max_minutes": 20,
        "session": {"id": None, "tier": None},
    }
    assert (again.resume_from, again.resume_step) == (rid, 9)
    site.finish(again.id, "lost")
    box = session_of(site)
    third = again.resume(max_minutes=5, session=box)
    assert body_of(site, "POST", RUNS)["session"] == {"id": box.id, "tier": None}
    assert body_of(site, "POST", RUNS)["max_minutes"] == 5
    assert third.lineage_id == rid
    for bad in (0, True, "5"):
        with pytest.raises(FormatError, match="max_minutes"):
            run.resume(max_minutes=bad)  # type: ignore[arg-type]
    done, _ = site.runtime()
    site.finish(done, "completed")
    completed = attach(done, api_key=KEY, url=site.url)
    count = len(site.requests)
    with pytest.raises(RefusedError, match="RESUME_COMPLETED"):
        completed.resume()
    monkeypatch.setenv(_env.ON_BOX, "1")
    with pytest.raises(RefusedError, match="ALREADY_ON_A_BOX"):
        run.resume()
    assert len(site.requests) == count  # neither sent anything


def test_result_waits_for_the_end(site: FakeRuntimeSite) -> None:
    rid, _ = site.runtime()
    run = attach(rid, api_key=KEY, url=site.url)

    def complete() -> None:
        threading.Event().wait(0.3)
        with site.cond:
            site.runtimes[rid]["result"] = {"loss": 0.25}
            site.runtimes[rid]["_has_result"] = True
        site.finish(rid, "completed")

    threading.Thread(target=complete, daemon=True).start()
    assert run.result() == {"loss": 0.25}
    waits = [r["query"].get("wait") for r in site.requests if r["path"] == f"/v1/runtimes/{rid}"]
    assert waits[-1] == "25"
    other, _ = site.runtime()
    slow = attach(other, api_key=KEY, url=site.url)
    with pytest.raises(TimeoutError, match="still running"):
        slow.result(timeout=0.3)
    with pytest.raises(TimeoutError):
        slow.result(timeout=0)
    for bad in (-1, True, "1"):
        with pytest.raises(FormatError, match="timeout"):
            slow.result(timeout=bad)  # type: ignore[arg-type]
    site.finish(other, "failed", code="USER_ERROR", message="ValueError: boom")
    with pytest.raises(RefusedError, match="RUN_ENDED_WITHOUT_RESULT") as ended:
        slow.result()
    assert "ended failed (USER_ERROR: ValueError: boom)" in ended.value.detail


def test_a_remote_checkpoint_and_the_log(site: FakeRuntimeSite) -> None:
    rid, _ = site.runtime()
    for step in (99, 199):
        site.checkpoint(rid, step, checkpoint_bytes(step), count=step // 100)
    run = attach(rid, api_key=KEY, url=site.url)
    newest = run.checkpoint()
    assert newest is not None
    assert (newest.step, newest.unverified, repr(newest)) == (
        199,
        True,
        f"RemoteCheckpoint(run={rid!r}, step=199)",
    )
    older = run.checkpoint(99)
    assert older is not None
    assert older.unverified is False
    assert run.checkpoint(5) is None
    loaded = newest.load()
    assert loaded.header["step"] == 199
    assert torch.equal(loaded.state["t"], torch.full((2,), 199.0))
    path = next(o["path"] for o in site.objects_of(rid) if o["step"] == 199)
    stored = site.storage[path]
    site.storage[path] = stored[:-1] + bytes([stored[-1] ^ 0xFF])  # always a different byte
    with pytest.raises(RefusedError, match="CHECKPOINT_SHA256"):
        newest.load()
    with site.cond:
        for o in site.objects_of(rid):
            o["state"] = "deleted"
    with pytest.raises(RefusedError, match="CHECKPOINT_NONE"):
        older.load()
    assert run.logs() is None
    site.log(rid, b"the log\n")
    assert run.logs() == "the log\n"
    log = site.objects_of(rid, "log")[0]
    site.storage[log["path"]] = b"another log\n"
    with pytest.raises(RemoteError, match="isn't the one the site recorded"):
        run.logs()


def test_a_signed_download_that_fails(site: FakeRuntimeSite, sleeps: list[float]) -> None:
    with pytest.raises(RemoteError) as refused:
        _remote._fetch(site.get_url("u/none"), 10)
    assert refused.value.code == "storage"
    site.add(Rule("GET", r"/storage/.*", 0, times=_http.RETRIES + 1))
    with pytest.raises(RemoteError) as down:
        _remote._fetch(site.get_url("u/none"), 10)
    assert down.value.code == "network"
    assert len(sleeps) == _http.RETRIES
    site.storage["u/x"] = b"data"
    site.add(Rule("GET", r"/storage/.*", 502))
    assert _remote._fetch(site.get_url("u/x"), 10) == b"data"
