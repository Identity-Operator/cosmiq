"""A remote run's process in this one, against the fake site over HTTP (7b R1, R4, R7, P10-P16,
L2-L10): what reaches the site from a completed, failed, stopped, refused and resumed run, and the
largest event 7a can write (L4)."""

import json
import os
import random
import signal
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

import cosmiq._entry
from cosmiq.remote import _http
from cosmiq.runtime import RefusedError, _box, _entry, _env, _steps, attach
from cosmiq.runtime._events import MAX_LINE, Events, line

from ._fake_site import IMAGE_ID, KEY, MAX_BODY_JS, FakeRuntimeSite, js_number, js_stringify
from .test_box import write_package

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]

FUNCTIONS = """
import time
import torch
from cosmiq.runtime import steps

def ok(cfg):
    state = {"t": torch.zeros(1)}
    for step in steps(cfg["steps"], state=state, save_every=1):
        state["t"].add_(1)
        time.sleep(cfg.get("pause", 0))  # each save committed before the next (no coalescing)
    return {"done": cfg["steps"], "t": state["t"].item()}

def nothing(cfg):
    return None

def boom(cfg):
    raise ValueError("boom")
"""


class BoxRun:
    """Runs of one module as a remote run's, each in a workdir of its own."""

    def __init__(self, base: Path, site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch) -> None:
        self.base = base
        self.site = site
        self.module = f"box_{uuid.uuid4().hex[:10]}"
        self.runs = 0
        self.access = base / "access" / "runtime.json"
        self.access.parent.mkdir()
        monkeypatch.setenv(_env.RUNTIME, "box")
        monkeypatch.setenv(_http.ACCESS, str(self.access))
        monkeypatch.setenv(_http.INSECURE, "1")
        monkeypatch.delenv(_env.RESUME, raising=False)
        monkeypatch.setattr(_env, "bypass_count", lambda: 0)

    def workdir(self, function: str, steps: int, pause: float = 0.0) -> Path:
        self.runs += 1
        work = self.base / f"work-{self.runs}"
        files = {f"{self.module}.py": FUNCTIONS.encode()}
        write_package(work / "code", files, self.entry(function))
        cfg = {"steps": steps, "pause": pause}
        (work / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
        (work / "log.txt").write_text("a line of the run's log\n", encoding="utf-8")
        os.environ[_env.RUNTIME_DIR] = str(work)
        return work

    def entry(self, function: str) -> str:
        return f"{self.module}:{function}"

    def __call__(
        self,
        function: str,
        rid: str,
        token: str,
        *,
        steps: int = 3,
        pause: float = 0.0,
        work: Path | None = None,
        resume_from: str | None = None,
        resume: list[dict[str, Any]] | None = None,
        mode: int = 0o600,
        deadline_in: float = 3600.0,
    ) -> tuple[int, list[dict[str, Any]], Path]:
        work = work or self.workdir(function, steps, pause)
        doc = {
            "format": "cosmiq.runtime-access/1",
            "runtime_id": rid,
            "site_url": self.site.url,
            "token": token,
            "image_id": IMAGE_ID,
            "deadline_monotonic": time.monotonic() + deadline_in,
            "resume_from": resume_from,
            "resume": resume or [],
        }
        self.access.write_text(json.dumps(doc), encoding="utf-8")
        os.chmod(self.access, mode)
        _http.forget_access()
        out = work / "stdout.out"
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            code = _entry.run(self.entry(function), work / "cfg.json", work, fd)
        finally:
            os.close(fd)
        lines = out.read_text(encoding="utf-8").splitlines()
        return code, [json.loads(text) for text in lines], work

    def clean(self) -> None:
        _box.cancel_guards()
        _http.forget_access()
        os.environ.pop(_env.RESUME, None)
        os.environ.pop(_env.RUNTIME_DIR, None)
        sys.modules.pop(self.module, None)


@pytest.fixture
def site() -> Iterator[FakeRuntimeSite]:
    with FakeRuntimeSite() as fake:
        yield fake


@pytest.fixture
def box(tmp_path: Path, site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch) -> Iterator[BoxRun]:
    made = BoxRun(tmp_path, site, monkeypatch)
    yield made
    made.clean()


def types(events: list[dict[str, Any]]) -> list[str]:
    return [event["type"] for event in events]


def test_a_completed_run_reaches_the_site_whole(box: BoxRun, site: FakeRuntimeSite) -> None:
    rid, token = site.runtime()
    code, stdout, work = box("ok", rid, token, pause=0.3)
    assert code == 0
    stored = site.stored_events(rid)
    assert [e["seq"] for e in stored] == list(range(1, len(stored) + 1))  # each once, from 1
    assert [e["seq"] for e in stdout] == [e["seq"] for e in stored]  # the worker sees them too
    assert stored[0]["type"] == "start"
    assert stored[-1]["type"] == "status"
    start, end = stored[0]["body"], stored[-1]["body"]
    assert (start["image_id"], start["device_count"]) == (IMAGE_ID, torch.cuda.device_count())
    assert (start["resume_step"], start["entry"]) == (None, box.entry("ok"))
    assert end["status"] == "completed"
    assert end["final_commit"] is True
    assert (end["image_id"], end["events_refused"], end["committed"]) == (IMAGE_ID, 0, [0, 1, 2])
    assert types(stored).count("checkpoint_committed") == 3
    assert site.committed(rid) == [0, 1, 2]
    assert site.runtimes[rid]["result"] == {"done": 3, "t": 3.0}
    logs = site.objects_of(rid, "log")
    assert [(o["state"], o["step"]) for o in logs] == [("committed", None)]
    assert site.storage[logs[0]["path"]] == b"a line of the run's log\n"
    requests = (work / "uploads.jsonl").read_text(encoding="utf-8").splitlines()
    kinds = [(json.loads(r)["kind"], json.loads(r)["request"]) for r in requests]
    assert kinds == [("checkpoint", r) for _ in range(3) for r in ("create", "put", "commit")] + [
        ("log", "create"),
        ("log", "put"),
        ("log", "commit"),
    ]
    text = "\n".join(requests)
    assert token not in text
    assert "token=" not in text
    assert site.url not in text
    assert site.count("POST", r"/v1/runtimes/[^/]+/objects") == 4  # exactly one create each
    assert site.count("POST", r"/v1/runtimes/[^/]+/result") == 1


def test_a_result_of_none_is_a_result(box: BoxRun, site: FakeRuntimeSite) -> None:
    """L10: JSON null is stored, and `result()` gives None, not RUN_ENDED_WITHOUT_RESULT."""
    rid, token = site.runtime()
    code, _, _ = box("nothing", rid, token)
    assert code == 0
    assert site.runtimes[rid]["_result_text"] == "null"
    site.finish(rid, "completed")
    run = attach(rid, api_key=KEY, url=site.url)
    assert run.result() is None


def test_a_failed_run_posts_no_result(box: BoxRun, site: FakeRuntimeSite) -> None:
    """L2: only a completed run has a result."""
    rid, token = site.runtime()
    code, _, _ = box("boom", rid, token)
    assert code == 1
    assert site.count("POST", r"/v1/runtimes/[^/]+/result") == 0
    end = site.stored_events(rid)[-1]["body"]
    assert (end["status"], end["exit_code"]) == ("failed", 1)


def test_a_stop_asked_for_before_the_run_took_over(box: BoxRun, site: FakeRuntimeSite) -> None:
    """A SIGINT the interpreter-start guard held: the run stops at its first boundary, its
    end budget counting from the SIGINT."""
    rid, token = site.runtime()
    # The budget counts from the earliest held time, so none may be left from another test: an
    # earlier test's left-over time made this run's stop minutes old, its budget spent, and the
    # run ended without waiting for the commit (final_commit False, on fresh 4-vCPU boxes).
    # tests/runtime/conftest.py now clears the hold around every test.
    assert not cosmiq._entry.held
    assert not cosmiq._entry.held_at
    cosmiq._entry.held.append(signal.SIGINT)
    began = time.monotonic()
    cosmiq._entry.held_at.append(began)
    try:
        code, _, work = box("ok", rid, token)
    finally:
        cosmiq._entry.held.clear()
        cosmiq._entry.held_at.clear()
    assert code == 130
    stored = site.stored_events(rid)
    end = stored[-1]["body"]
    # On a failure, say what the run did: its upload attempts, its events, the requests the site
    # saw and how long it took (a commit wait cut to nothing shows as no PUT within the run).
    evidence = {
        "seconds": round(time.monotonic() - began, 3),
        "uploads": (work / _box.UPLOADS).read_text(encoding="utf-8").splitlines(),
        "events": [(e["type"], e["body"].get("step")) for e in stored],
        "requests": [(r["method"], r["path"]) for r in site.requests],
    }
    assert (end["status"], end["final_commit"], end["last_save"]) == ("stopped", True, 0), evidence
    assert end["code"] is None  # a stop, not the deadline's: the site's STOPPED (L21)
    assert site.committed(rid) == [0]
    assert site.count("POST", r"/v1/runtimes/[^/]+/result") == 0


def test_a_stop_for_the_deadline_is_written_as_deadline(box: BoxRun, site: FakeRuntimeSite) -> None:
    """L21: the deadline guard asks for the stop at D - 120 s (here 0.5 s into the run); the run
    saves at its next boundary, exits 130, and its `status` event says `code: "DEADLINE"`."""
    rid, token = site.runtime()
    code, _, _ = box("ok", rid, token, steps=400, pause=0.02, deadline_in=120.5)
    assert code == 130
    end = site.stored_events(rid)[-1]["body"]
    assert (end["status"], end["code"], end["final_commit"]) == ("stopped", "DEADLINE", True)
    assert end["last_save"] < 399
    assert site.committed(rid)[-1] == end["last_save"]


def test_a_changed_file_is_code_mismatch_before_any_import(
    box: BoxRun, site: FakeRuntimeSite
) -> None:
    rid, token = site.runtime()
    work = box.workdir("ok", 3)
    (work / "code" / f"{box.module}.py").write_text("raise SystemExit('imported')\n")
    code, stdout, _ = box("ok", rid, token, work=work)
    assert code == 2
    stored = site.stored_events(rid)
    assert types(stored) == ["status"]  # no start: nothing of the package ran
    assert stored[0]["body"]["code"] == "CODE_MISMATCH"
    assert stdout[-1]["code"] == "CODE_MISMATCH"


def test_an_access_file_others_can_read_is_refused_with_no_request(
    box: BoxRun, site: FakeRuntimeSite
) -> None:
    rid, token = site.runtime()
    code, stdout, _ = box("ok", rid, token, mode=0o644)
    assert code == 2
    assert [(e["type"], e["code"]) for e in stdout] == [("status", "RUNTIME_ACCESS")]
    assert site.requests == []


def test_a_resume_with_nothing_listed_fails_unreachable(box: BoxRun, site: FakeRuntimeSite) -> None:
    rid, token = site.runtime()
    code, _, _ = box("ok", rid, token, resume_from=str(uuid.UUID(int=5)))
    assert code == 2
    assert site.stored_events(rid)[-1]["body"]["code"] == "CHECKPOINT_UNREACHABLE"


def test_a_resume_fetches_verifies_and_falls_back(box: BoxRun, site: FakeRuntimeSite) -> None:
    first, token = site.runtime()
    assert box("ok", first, token, pause=0.3)[0] == 0
    kept = sorted(site.objects_of(first), key=lambda o: o["step"], reverse=True)
    assert [o["step"] for o in kept] == [2, 1, 0]
    flipped = bytearray(site.storage[kept[0]["path"]])
    flipped[-1] ^= 1
    site.storage["u/flipped"] = bytes(flipped)
    resume = [
        {
            "object_id": o["id"],
            "step": o["step"],
            "sha256": o["sha256"],
            "bytes": o["bytes"],
            "url": site.get_url("u/flipped" if o["step"] == 2 else o["path"]),
        }
        for o in kept
    ]
    second, token2 = site.runtime(lineage=first, resumed_from=first)
    code, _, work = box("ok", second, token2, steps=5, resume_from=first, resume=resume)
    assert code == 0
    stored = site.stored_events(second)
    assert stored[0]["body"]["resume_step"] == 1
    fallbacks = [e["body"] for e in stored if e["type"] == "checkpoint_fallback"]
    assert fallbacks == [{"object_id": kept[0]["id"], "step": 2, "code": "CHECKPOINT_SHA256"}]
    assert site.runtimes[second]["result"] == {"done": 5, "t": 5.0}  # restored at t = 2
    record = json.loads((work / "resume.json").read_text(encoding="utf-8"))
    assert (record["from"], record["step"], record["object_id"]) == (first, 1, kept[1]["id"])


@pytest.mark.parametrize(("value", "js_bytes"), [(1e-05, 5452), (1e20, 14944)])
def test_a_4096_byte_body_of_floats_javascript_writes_longer_is_accepted(
    tmp_path: Path, site: FakeRuntimeSite, value: float, js_bytes: int
) -> None:
    """L13 (corrected): cosmiq's body is at most 4,096 bytes of Python's compact JSON.
    JavaScript writes some floats longer: `1e-05` as `0.00001`, and `1e+20` as 21 digits, up
    to 22/6 times as long. So the site caps `JSON.stringify(body)` at 16,384 bytes (4 times).
    A 4,096-byte body made of either float is accepted; the 1e+20 one is past the first
    proposal's 6,144."""
    assert (js_number(1e-05), js_number(1.5e-05), js_number(1e-07), js_number(-0.5)) == (
        "0.00001",
        "0.000015",
        "1e-7",
        "-0.5",
    )
    assert (js_number(1e16), js_number(1e20), js_number(123.0), js_number(2.5e21)) == (
        "10000000000000000",
        "100000000000000000000",
        "123",
        "2.5e+21",
    )
    values: list[float] = []
    body: dict[str, Any] = {"fields": {"x": values, "pad": ""}}
    while len(json.dumps(body, separators=(",", ":"))) <= 4096 - 6:
        values.append(value)
    body["fields"]["pad"] = "p" * (4096 - len(json.dumps(body, separators=(",", ":"))))
    text = json.dumps(body, separators=(",", ":"), ensure_ascii=True)
    assert len(text) == 4096
    assert len(js_stringify(body)) == js_bytes
    assert js_bytes <= MAX_BODY_JS
    rid, token = site.runtime()
    client = _http.Client(site.url, _http.RuntimeToken(token, "test"))
    spool = _box.Spool(tmp_path / "events.jsonl")
    poster = _box.EventPoster(client, rid, spool, rng=random.Random())  # noqa: S311
    raw = json.dumps({"seq": 1, "t": 1.0, "type": "log", **body}, separators=(",", ":"))
    spool.append((raw + "\n").encode("ascii"))
    assert poster.drain(1, 10.0)
    poster.close()
    spool.close()
    assert poster.refused == 0
    assert site.stored_events(rid)[0]["body"] == body


def test_the_largest_event_7a_writes_is_accepted(tmp_path: Path, site: FakeRuntimeSite) -> None:
    """L4: the site measures `body`, compact, at most 4,096 bytes; the largest line `log()`
    takes (its probe at the cap) gets through, as does any line at 7a's 4 KiB."""
    fill = 4096
    while True:
        fields = {"x": "a" * fill}
        probe = line({"seq": 10**15, "t": 1e12 + 0.123456, "type": "log", "fields": fields})
        if len(probe) <= MAX_LINE:
            break
        fill -= 1
    rid, token = site.runtime()
    client = _http.Client(site.url, _http.RuntimeToken(token, "test"))
    spool = _box.Spool(tmp_path / "events.jsonl")
    poster = _box.EventPoster(client, rid, spool, rng=random.Random())  # noqa: S311
    events = Events(None, sink=spool.append)
    seq = events.emit("log", {"fields": {"y": "b" * 4000}})  # a 7a line near 4 KiB
    assert seq is not None
    assert poster.drain(seq, 10.0)
    spool.append(probe)  # the probe's line itself (its seq is past Events' 20,000 cap)
    assert poster.drain(10**15, 10.0)
    poster.close()
    spool.close()
    assert poster.refused == 0
    assert len(probe) == MAX_LINE
    stored = site.stored_events(rid)  # by seq: the 7a line (1), then the probe's (10**15)
    assert [e["seq"] for e in stored] == [1, 10**15]
    assert stored[-1]["body"] == {"fields": fields}
    body = json.dumps(stored[-1]["body"], separators=(",", ":"))
    assert len(body) < MAX_LINE
    with pytest.raises(RefusedError, match="TOO_LARGE"):  # one byte more: log() refuses
        _steps.log(x="a" * (fill + 1))
