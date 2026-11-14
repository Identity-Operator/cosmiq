"""Rehearsal (7a-2 contracts H1-H7; exit E4-L): `train.local(cfg, rehearse=...)`.

E4-L's child runs all start at once, in `runs` (a module fixture): the loop of
`fixtures/rehearse_loop.py` under each snapshot source, seed, branch, bypass and signal, and once
per target. The tests read them cell by cell. The child's side (the hook, `RehearsalSession`,
the entry's event and end check) is also tested in this process, where coverage sees it."""

import contextlib
import dataclasses
import json
import math
import os
import random
import re
import signal
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import Emulator, density
from cosmiq.emulator._noise import child_seed
from cosmiq.formats import _canonical
from cosmiq.remote import RemoteError, RemoteSession, TargetStatus, _http, execute
from cosmiq.runtime import RefusedError, Rehearsal, _checkpoint, _entry, _env, _local, _rehearse
from cosmiq.runtime._local import LocalRun

from ._fake_site import KEY, FakeRuntimeSite
from ._helpers import marker_pid, status_event
from .fixtures import _hooks, rehearse_loop

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]

REF: Final = "vqpu:cosmiq-ref-1"
IDEAL: Final = "vqpu:cosmiq-ref-1-ideal"
FUTURE: Final = "vqpu:cosmiq-ref-1-future"
MONEY = ("price", "cost", "money", "credit", "vnd", "usd", "amount")
"""(c)'s stems, matched inside any key or string (m4)."""
REPORT_KEYS = {"values", "snapshot_id", "source", "fetched_at", "url"}
LINE_KEYS = {
    "k",
    "session",
    "target",
    "clock",
    "rows",
    "shots",
    "shots_total",
    "projected_seconds",
    "lease_seed",
    "job_digest",
    "outcome",
    "result_shots_total",
    "calibration_id",
}
ENTRY = f"{rehearse_loop.__name__}:train"


def status(
    target: str = REF,
    *,
    rate: object = 2.0,
    overhead: object = 2.0,
    atoms: object = 20,
    calibration: object = "cosmiq-ref-1/2026-11-14T00:00Z",
    state: object = "online",
    name: object = None,
) -> TargetStatus:
    """A supplied snapshot (its queue, window and keys aren't kept)."""
    fields: dict[str, Any] = {
        "id": target if name is None else name,
        "status": state,
        "queue_depth": 3,
        "next_window": ("2026-11-15T00:00:00Z", "2026-11-15T01:00:00Z"),
        "calibration_id": calibration,
        "shot_rate_hz": rate,
        "job_overhead_s": overhead,
        "max_atoms": atoms,
        "keys": ({"key_id": "k"},),
    }
    return TargetStatus(**fields)


def entry(target: str = REF, **changes: Any) -> dict[str, Any]:
    """A `GET /v1/targets` entry."""
    found = {
        "id": target,
        "status": "online",
        "queue_depth": 0,
        "next_window": None,
        "calibration_id": "cosmiq-ref-1/2026-11-14T00:00Z",
        "shot_rate_hz": 2.0,
        "job_overhead_s": 0.0,
        "max_atoms": 20,
        "keys": [],
    }
    return {**found, **changes}


def money(value: object) -> set[str]:
    """The money stems found inside a value's keys and strings, lowercased, with the word `priced`
    (the report's own label) set aside: (c)'s scan."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            found |= money(key) | money(item)
    elif isinstance(value, list | tuple):
        for item in value:
            found |= money(item)
    elif isinstance(value, str):
        text = re.sub(r"\bpriced\b", "", value.lower())
        found |= {stem for stem in MONEY if stem in text}
    return found


def lines_of(run: LocalRun) -> list[dict[str, Any]]:
    return _rehearse.read_log(run.run_dir / _rehearse.JOBS_FILE)


def report_of(run: LocalRun) -> Rehearsal:
    assert run.rehearsal is not None
    return run.rehearsal


def check_lines(lines: list[dict[str, Any]], values: dict[str, Any]) -> None:
    """(a), per log line, under the recorded snapshot."""
    for line in lines:
        assert line["shots_total"] == line["shots"] * line["rows"], line
        expected = values["job_overhead_s"] + line["shots_total"] / values["shot_rate_hz"]
        assert line["projected_seconds"] == expected, line
        if line["outcome"] == "completed":
            assert line["result_shots_total"] == line["shots_total"], line
            assert line["calibration_id"] is not None, line
    assert [line["k"] for line in lines] == list(range(len(lines)))


def check_totals(run: LocalRun, own: dict[str, Any] | None = None) -> None:
    """(a) and (b): the report's totals against its log, and the loop's own count."""
    report, lines = report_of(run), lines_of(run)
    check_lines(lines, report.snapshot["values"])
    assert report.jobs == len(lines)
    assert report.shots == sum(line["shots_total"] for line in lines)
    assert report.projected_seconds == math.fsum(line["projected_seconds"] for line in lines)
    assert report.jobs_completed + report.jobs_failed == report.jobs
    assert isinstance(report.projected_seconds, float)
    if own is not None:
        assert (report.jobs, report.shots) == (own["jobs"], own["shots"])
    written = json.loads((run.run_dir / _rehearse.REPORT_FILE).read_text())
    expected = json.loads(json.dumps(dataclasses.asdict(report)))
    assert written == {"format": "cosmiq.rehearsal/1", **expected}


# --- E4-L's child runs ---------------------------------------------------------------------------


S1 = status(rate=2.0, overhead=2.0)
S2 = status(rate=0.3, overhead=0.0)


@dataclass
class Runs:
    of: dict[str, LocalRun]
    requests: list[tuple[str, str]]
    url: str
    file: Path


def _file(path: Path) -> Path:
    """A snapshot file as a fetched run writes it (rate 0.3, overhead 2.0), with provenance."""
    values = _rehearse.checked(_rehearse._status_values(status(rate=0.3, overhead=2.0)), REF)
    snapshot = _rehearse._of(values, "site", "2026-11-14T00:00:00.000Z", "https://example.com")
    path.write_text(json.dumps(snapshot.document()))
    return path


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Runs:
    base = tmp_path_factory.mktemp("rehearse")
    file = _file(base / "snapshot.json")
    plans: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        "a": ({"audit": True, "audit_net": True}, {"rehearse_seed": 11, "rehearse_snapshot": S1}),
        "b": ({}, {"rehearse_seed": 11, "rehearse_snapshot": S1}),
        "c": ({"branch": True}, {"rehearse_seed": 12, "rehearse_snapshot": S2}),
        "fetched": (
            {"branch": True, "audit": True, "audit_net": True},
            {"rehearse_seed": 13, "rehearse_snapshot": None},
        ),
        "file": ({}, {"rehearse_snapshot": file}),
        "bypass3": ({"bypass_at": 3}, {"rehearse_snapshot": S1}),
        "bypass_after": ({"bypass_at": "after"}, {"rehearse_snapshot": S1}),
        "catch": ({"bypass_at": 3, "catch": True}, {"rehearse_snapshot": S1}),
        "ref": ({"one_job": True}, {"rehearse_snapshot": status(REF)}),
        "ideal": ({"one_job": True, "target": IDEAL}, {"rehearse_snapshot": status(IDEAL)}),
        "future": ({"one_job": True, "target": FUTURE}, {"rehearse_snapshot": status(FUTURE)}),
        "sigint": ({"marker_at": 3, "marker_when": "body", "swallow": True}, {}),
        "sigkill": ({"marker_at": 3, "marker_when": "body"}, {}),
    }

    def local(name: str) -> LocalRun:
        cfg, kwargs = plans[name]
        kwargs = {"rehearse_snapshot": S1, **kwargs}
        target = cfg.get("target", REF)
        return rehearse_loop.train.local(cfg, run_dir=base / name, rehearse=target, **kwargs)

    with (
        pytest.MonkeyPatch.context() as patch,
        FakeRuntimeSite() as site,
        ThreadPoolExecutor(max_workers=len(plans)) as pool,
    ):
        patch.setenv(_http.INSECURE, "1")
        patch.setenv("COSMIQ_URL", site.url)
        patch.setenv("COSMIQ_API_KEY", KEY)
        site.targets = [entry(REF, shot_rate_hz=2.0, job_overhead_s=0.0)]
        futures: dict[str, Future[LocalRun]] = {name: pool.submit(local, name) for name in plans}

        def signal_at_step_3(name: str, sig: int) -> None:
            os.kill(marker_pid(base / name, 3, ended=futures[name].done), sig)

        with ThreadPoolExecutor(max_workers=2) as signals:  # both at once: a marker waits 30 s
            sent = [
                signals.submit(signal_at_step_3, "sigint", signal.SIGINT),
                signals.submit(signal_at_step_3, "sigkill", signal.SIGKILL),
            ]
            for done in sent:
                done.result()
        found = {name: future.result() for name, future in futures.items()}
        requests = [(r["method"], r["path"]) for r in site.requests]
        url = site.url
    return Runs(found, requests, url, file)


def test_a_b_every_line_and_total_holds_with_each_snapshot_and_branch(runs: Runs) -> None:
    """(a), (b): rate 2.0 and 0.3, overhead 2.0 and 0.0, branch on and off."""
    seen: set[tuple[float, float]] = set()
    for name in ("a", "c", "fetched", "file"):
        run = runs.of[name]
        assert (run.status, run.exit_code) == ("completed", 0), name
        report = report_of(run)
        assert (report.status, report.code) == ("complete", None)
        check_totals(run, run.result)
        assert report.jobs_failed == 0
        assert report.jobs >= rehearse_loop.STEPS * 3
        values = report.snapshot["values"]
        seen.add((values["shot_rate_hz"], values["job_overhead_s"]))
        assert report.executed_calibration_ids == (get("cosmiq-ref-1").calibration.id,)
    assert seen == {(2.0, 2.0), (0.3, 0.0), (2.0, 0.0), (0.3, 2.0)}


def test_c_the_labels_and_no_money_word(runs: Runs) -> None:
    caught = {"costs": 1, "x": "pricing", "credits": [], "amounts": 2, "price_vnd": 3, "y": "Money"}
    assert money({**caught, "z": "usd"}) == set(MONEY)
    assert money({"priced": False, "line": "nothing is priced"}) == set()
    for name, run in runs.of.items():
        report = report_of(run)
        assert report.priced is False
        assert report.path_dependent is True
        assert report.log == "rehearsal-jobs.jsonl"
        assert report.cosmiq == cq.__version__
        assert report.snapshot["snapshot_id"] == _canonical.sha256(report.snapshot["values"])
        events = [event for event in run.events if event["type"] == "rehearsal"]
        texts = [
            json.loads((run.run_dir / "rehearsal.json").read_text()),
            json.loads((run.run_dir / "rehearsal-snapshot.json").read_text()),
            lines_of(run),
            events,
        ]
        assert not money(texts), name
        assert len(events) == 1
        assert run.events[1] is events[0]  # right after `start`
        assert (events[0]["target"], events[0]["seed"]) == (report.target, report.seed)
        assert events[0]["snapshot_id"] == report.snapshot["snapshot_id"]


def test_d_the_same_seed_and_snapshot_give_the_same_log(runs: Runs) -> None:
    a, b, c = runs.of["a"], runs.of["b"], runs.of["c"]
    log_a = (a.run_dir / "rehearsal-jobs.jsonl").read_bytes()
    assert log_a == (b.run_dir / "rehearsal-jobs.jsonl").read_bytes()
    assert a.result["labels"] == b.result["labels"]
    assert report_of(a).seed == "11"
    assert report_of(a).seed_source == "given"
    seeds_a = [line["lease_seed"] for line in lines_of(a)]
    assert seeds_a == [str(child_seed(11, "rehearsal", k)) for k in range(len(seeds_a))]
    seeds_c = [line["lease_seed"] for line in lines_of(c)]
    assert all(x != y for x, y in zip(seeds_a, seeds_c, strict=False))
    assert seeds_c == [str(child_seed(12, "rehearsal", k)) for k in range(len(seeds_c))]
    drawn = report_of(runs.of["file"])
    assert drawn.seed_source == "drawn"
    assert 0 <= int(drawn.seed) < 2**63


def test_e_no_network_in_the_child_and_one_get_in_a_fetching_parent(runs: Runs) -> None:
    assert runs.requests == [("GET", "/v1/targets")]  # the fetched run's; every other: none
    for name in ("a", "fetched"):
        run = runs.of[name]
        assert json.loads((run.run_dir / "audit.json").read_text())["events"] == 0
        assert run.result["audit_net"] == {}
    fetched = report_of(runs.of["fetched"]).snapshot
    assert (fetched["source"], fetched["url"]) == ("site", runs.url)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", fetched["fetched_at"])
    assert fetched["values"] == {
        "target": REF,
        "status": "online",
        "calibration_id": "cosmiq-ref-1/2026-11-14T00:00Z",
        "shot_rate_hz": 2.0,
        "job_overhead_s": 0.0,
        "max_atoms": 20,
    }


def test_h_a_clean_reload_keeps_only_the_snapshots_values(runs: Runs) -> None:
    run = runs.of["file"]
    snapshot = report_of(run).snapshot
    assert set(snapshot) == REPORT_KEYS
    assert (snapshot["source"], snapshot["fetched_at"], snapshot["url"]) == ("file", None, None)
    written = json.loads((run.run_dir / "rehearsal-snapshot.json").read_text())
    assert written == {"format": "cosmiq.rehearsal-snapshot/1", **snapshot}
    source = json.loads(runs.file.read_text())
    assert snapshot["values"] == source["values"]
    assert snapshot["snapshot_id"] == source["snapshot_id"]


def test_i_a_bypass_refuses_the_rehearsal_at_either_point(runs: Runs) -> None:
    per_step = 3
    for name, jobs in (("bypass3", 3 * per_step), ("bypass_after", 6 * per_step), ("catch", 9)):
        run = runs.of[name]
        assert (run.status, run.exit_code, run.unverified) == ("failed", 2, True), name
        assert status_event(run)["code"] == "REHEARSAL_UNVERIFIED"
        assert sum(1 for e in run.events if e["type"] == "unverified") == 1
        report = report_of(run)
        assert (report.status, report.code) == ("refused", "REHEARSAL_UNVERIFIED")
        assert report.jobs == jobs
        check_totals(run, run.result)
    assert runs.of["bypass3"].result is None  # it raised; the others returned (result.json stays)
    assert runs.of["bypass_after"].result is not None
    assert runs.of["catch"].result is not None
    plain = runs.of["a"]
    assert (plain.status, plain.exit_code, report_of(plain).status) == ("completed", 0, "complete")


def test_j_a_stopped_or_lost_run_is_partial(runs: Runs) -> None:
    stopped, lost = runs.of["sigint"], runs.of["sigkill"]
    assert (stopped.status, stopped.exit_code) == ("stopped", 130)
    assert report_of(stopped).status == "partial"
    check_totals(stopped, stopped.result)
    assert report_of(stopped).jobs == 4 * 3  # steps 0-3: the stop lands at step 3's boundary
    assert (lost.status, lost.exit_code) == ("lost", -signal.SIGKILL)
    assert report_of(lost).status == "partial"
    assert report_of(lost).code is None
    check_totals(lost)
    assert report_of(lost).jobs == 3 * 3


def test_k_each_target_runs_under_its_own_snapshot(runs: Runs) -> None:
    for name, target in (("ref", REF), ("ideal", IDEAL), ("future", FUTURE)):
        run = runs.of[name]
        assert (run.status, report_of(run).status) == ("completed", "complete"), name
        lines = lines_of(run)
        assert [line["target"] for line in lines] == [target]
        assert report_of(run).snapshot["values"]["target"] == target
        check_totals(run, run.result)
        device = target.removeprefix("vqpu:")
        assert report_of(run).executed_calibration_ids == (get(device).calibration.id,)


# --- in this process: the child's side -------------------------------------------------------


@contextlib.contextmanager
def rehearsing(
    run_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    target: str = REF,
    seed: str = "11",
    snapshot: TargetStatus | None = None,
) -> Iterator[list[int]]:
    """This process as a rehearsal's child: its environment and snapshot file. Yields the bypass
    count, which the test sets."""
    run_dir.mkdir(parents=True, exist_ok=True)
    found = _rehearse.snapshot_of(snapshot or status(target), target)
    (run_dir / _env.SNAPSHOT_FILE).write_bytes(_rehearse._json(found.document()))
    monkeypatch.setenv(_env.RUNTIME, "local")
    monkeypatch.setenv(_env.RUNTIME_DIR, str(run_dir))
    monkeypatch.setenv(_env.REHEARSE, target)
    monkeypatch.setenv(_env.REHEARSE_SEED, seed)
    monkeypatch.delenv(_env.RESUME, raising=False)
    bypasses = [0]
    monkeypatch.setattr(_env, "bypass_count", lambda: bypasses[0])
    _rehearse.reset()
    try:
        yield bypasses
    finally:
        _rehearse.reset()


def logged(run_dir: Path) -> list[dict[str, Any]]:
    return _rehearse.read_log(run_dir / _rehearse.JOBS_FILE)


def rng_digest() -> str:
    return _checkpoint.digest(_checkpoint.capture_rng(), "rng")


def test_a_rehearsed_session_books_each_job_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with rehearsing(tmp_path, monkeypatch):
        session = cq.remote.session(REF)
        assert isinstance(session, _rehearse.RehearsalSession)
        assert session.id == ""
        child = _rehearse.active()
        assert child is not None
        snapshot_id = child.snapshot.snapshot_id
        assert repr(session) == f"RehearsalSession(target={REF!r}, snapshot_id={snapshot_id!r})"
        assert session.status() == TargetStatus(
            REF, "online", 0, None, "cosmiq-ref-1/2026-11-14T00:00Z", 2.0, 2.0, 20, ()
        )
        count = rehearse_loop.Count()
        rehearse_loop.step_jobs({}, session, 1, count)  # run, submit, estimate
        with cq.remote.session(REF) as second:
            job = second.submit(rehearse_loop.schedule(), shots=4)
            assert job.result().shots is not None
            for call in (lambda: job.receipt(), lambda: job.receipt(verify=False), job.cancel):
                with pytest.raises(RefusedError, match="REHEARSAL_NO_SITE"):
                    call()
        lines = logged(tmp_path)
        assert [(line["k"], line["session"]) for line in lines] == [(0, 0), (1, 0), (2, 0), (3, 1)]
        assert [line["lease_seed"] for line in lines] == [
            str(child_seed(11, "rehearsal", k)) for k in range(4)
        ]
        check_lines(lines, {"shot_rate_hz": 2.0, "job_overhead_s": 2.0})
        assert [line["rows"] for line in lines] == [2, 2, 4, 2]
        assert count.jobs == 3
        assert all(set(line) == LINE_KEYS for line in lines)


def test_a_failed_job_raises_as_a_real_one_and_stays_booked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failure = {"error": {"code": "run_error", "message": "the box failed", "details": {}}}
    monkeypatch.setattr(_rehearse, "execute", lambda job, *, lease: failure)
    with rehearsing(tmp_path, monkeypatch), cq.remote.session(REF) as session:
        with pytest.raises(RemoteError, match="the box failed") as raised:
            session.run(rehearse_loop.schedule(), shots=3)
        assert raised.value.code == "run_error"
        job = session.submit(rehearse_loop.schedule(), shots=3)
        assert job.status() == "failed"
        with pytest.raises(RemoteError, match="the box failed"):
            job.result()
    lines = logged(tmp_path)
    assert [(line["k"], line["outcome"]) for line in lines] == [(0, "run_error"), (1, "run_error")]
    assert lines[0]["result_shots_total"] is None
    assert lines[0]["calibration_id"] is None


def test_f_a_rehearsed_job_leaves_the_global_generators_as_it_found_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, str]] = []
    original = _rehearse.RehearsalSession._start

    def watched(self: _rehearse.RehearsalSession, job: dict[str, Any], *, wait: bool) -> Any:
        before = rng_digest()
        ticket = original(self, job, wait=wait)
        seen.append((before, rng_digest()))
        return ticket

    def drawing(job: Any, *, lease: Any = None) -> dict[str, Any]:
        random.random()  # noqa: S311 (a test's draw)
        np.random.random()
        torch.rand(1)
        return execute(job, lease=lease)

    monkeypatch.setattr(_rehearse.RehearsalSession, "_start", watched)
    with rehearsing(tmp_path, monkeypatch), cq.remote.session(REF) as session:
        rehearse_loop.step_jobs({}, session, 0, rehearse_loop.Count())
        monkeypatch.setattr(_rehearse, "execute", drawing)
        rehearse_loop.step_jobs({}, session, 1, rehearse_loop.Count())
        assert len(seen) == 6
        assert all(before == after for before, after in seen)
        monkeypatch.setattr(_checkpoint, "restore_rng", lambda rng: None)  # a build without it
        session.run(rehearse_loop.schedule(), shots=2)
        assert seen[-1][0] != seen[-1][1]


def test_g_a_realistic_clock_is_recorded_not_waited_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with rehearsing(tmp_path, monkeypatch, snapshot=status(overhead=3600.0)):
        session = cq.remote.session(REF)
        began = time.monotonic()
        session.run(rehearse_loop.schedule(), shots=10, clock="realistic")
        assert time.monotonic() - began < 30.0
    (line,) = logged(tmp_path)
    assert line["clock"] == "realistic"
    assert line["projected_seconds"] == 3600.0 + 20 / 2.0


def test_h_targets_inside_a_rehearsal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with rehearsing(tmp_path, monkeypatch):
        with pytest.raises(RefusedError, match="RUNTIME_LOCAL_ONLY"):
            cq.remote.session("emu:gpu", max_minutes=1)
        with pytest.raises(RefusedError, match="REHEARSAL_TARGET"):
            cq.remote.session(IDEAL)
        for target in ("vqpu:cosmiq-ref-2", 5):
            with pytest.raises(cq.FormatError, match="target is one of"):
                cq.remote.session(target, max_minutes=1)  # type: ignore[arg-type]
        assert _rehearse.hooked(5, REF, keep=False) is None


def test_h_the_hook_needs_every_condition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """m5: a `COSMIQ_REHEARSE` alone (a user's shell) turns nothing into a rehearsal."""
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    monkeypatch.setenv("COSMIQ_API_KEY", KEY)
    (tmp_path / _env.SNAPSHOT_FILE).write_text("{}")
    monkeypatch.setenv(_env.REHEARSE, REF)
    monkeypatch.setenv(_env.REHEARSE_SEED, "11")
    for name in (_env.RUNTIME, _env.RUNTIME_DIR):
        monkeypatch.delenv(name, raising=False)

    def plain() -> None:
        assert _env.rehearsed_target() is None
        assert _env.session_hook(REF) is None
        assert type(cq.remote.session(REF)) is RemoteSession

    plain()  # outside a runtime
    monkeypatch.setenv(_env.RUNTIME, "box")
    monkeypatch.setenv(_env.RUNTIME_DIR, str(tmp_path))
    assert _env.rehearsed_target() is None  # a box's run
    assert _env.session_hook(REF) is None
    monkeypatch.setenv(_env.RUNTIME, "local")
    monkeypatch.delenv(_env.RUNTIME_DIR)
    plain()  # no run directory
    monkeypatch.setenv(_env.RUNTIME_DIR, str(tmp_path / "elsewhere"))
    with pytest.raises(RefusedError, match="REHEARSAL_SNAPSHOT"):  # its file gone: refused (m2)
        cq.remote.session(REF)
    monkeypatch.setenv(_env.RUNTIME_DIR, str(tmp_path))
    monkeypatch.setenv(_env.REHEARSE, "")
    plain()  # no target
    monkeypatch.setenv(_env.REHEARSE, REF)
    assert _env.rehearsed_target() == REF


def test_h_a_rehearsed_session_refuses_what_a_real_one_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    monkeypatch.setenv("COSMIQ_API_KEY", KEY)
    plan = rehearse_loop.schedule()
    bad: list[dict[str, Any]] = [
        {"observables": [density()]},
        {"seed": 1},
        {"noise": "device"},
        {"trajectories": 2},
        {"dt": 0.01},
        {"spec": get("cosmiq-ref-1")},
        {"initial": torch.zeros(8, dtype=torch.complex128)},
        {"keep_state": True},
        {"gradient": "vjp"},
        {"emulator": Emulator()},
        {"shots": None},
        {"shots": 0},
        {"shots": 1001},
        {"shots": True},
        {"clock": "slow"},
    ]
    keywords: list[dict[str, Any]] = [
        {"max_minutes": 1},
        {"idle_minutes": 1},
        {"tier": "rtx3090"},
        {"keep": 1},
        {"url": "http://example.com"},
        {"url": "https://user:secret@example.com"},
    ]

    def refusals(session: Callable[..., Any]) -> list[tuple[type[BaseException], str]]:
        found: list[tuple[type[BaseException], str]] = []
        opened = session(REF)
        cases: list[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]] = [
            (opened.run, (plan,), {"shots": 2, **options}) for options in bad
        ]
        cases += [(opened.submit, (plan,), {"shots": 2, **options}) for options in bad[:3]]
        cases.append((opened.run, (5,), {"shots": 2}))
        cases.append((opened.run, (rehearse_loop.schedule(IDEAL),), {"shots": 2}))
        cases += [(session, (REF,), options) for options in keywords]
        for call, args, options in cases:
            with pytest.raises((TypeError, cq.FormatError, RemoteError)) as raised:
                call(*args, **options)
            found.append((type(raised.value), str(raised.value)))
        return found

    real = refusals(cq.remote.session)
    with rehearsing(tmp_path, monkeypatch):
        assert refusals(cq.remote.session) == real
        assert logged(tmp_path) == []
    assert len(real) == len(bad) + 3 + 2 + len(keywords)


def test_h_a_closed_session_refuses_and_keep_leaves_it_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = rehearse_loop.schedule()
    with rehearsing(tmp_path, monkeypatch):
        with cq.remote.session(REF) as session:
            pass
        with pytest.raises(RemoteError, match="is closed") as raised:
            session.run(plan, shots=2)
        assert raised.value.code == "session_closed"
        with cq.remote.session(REF, keep=True) as kept:
            pass
        kept.run(plan, shots=2)  # as a real vQPU session's: keep=True doesn't close it
        kept.close()
        kept.close()
        with pytest.raises(RemoteError, match="is closed"):
            kept.submit(plan, shots=2)
    assert [(line["k"], line["session"]) for line in logged(tmp_path)] == [(0, 1)]


def test_h_what_the_site_would_refuse_isnt_booked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m8: the atom cap, the job's rules and a bypass refuse before booking: no line, and k
    doesn't advance."""
    with rehearsing(tmp_path, monkeypatch, snapshot=status(atoms=3)) as bypasses:
        session = cq.remote.session(REF)
        with pytest.raises(RemoteError, match="4 atoms, above the 3") as raised:
            session.run(rehearse_loop.schedule(atoms=4), shots=2)
        assert raised.value.code == "invalid_job"
        job = rehearse_loop.schedule()
        broken = session._request(job, {"shots": 2}, detached=True).job
        broken["shots"] = 0
        with pytest.raises(cq.FormatError):
            session._start(broken, wait=True)
        bypasses[0] = 2
        with pytest.raises(RefusedError, match=r"REHEARSAL_UNVERIFIED.*\(2 so far\)"):
            session.run(job, shots=2)
        bypasses[0] = 0
        assert logged(tmp_path) == []
        session.run(job, shots=2)
    (line,) = logged(tmp_path)
    assert (line["k"], line["lease_seed"]) == (0, str(child_seed(11, "rehearsal", 0)))


def test_h_the_sites_request_caps_refuse_unbooked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The site's caps on a vQPU job (validate.ts): more than 256 rows, or more than 100,000
    shots x rows, is refused with its text, unbooked; at the caps, a job is booked."""
    failure = {"error": {"code": "run_error", "message": "the box failed", "details": {}}}
    monkeypatch.setattr(_rehearse, "execute", lambda job, *, lease: failure)  # quick bookings
    model = rehearse_loop.program()

    def rows(count: int) -> cq.Schedule:
        with torch.no_grad():
            built: cq.Schedule = model(torch.linspace(0.5, 1.0, count, dtype=torch.float64))
        return built

    with rehearsing(tmp_path, monkeypatch), cq.remote.session(REF) as session:
        with pytest.raises(RemoteError, match="at most 256 rows; this one has 257") as raised:
            session.run(rows(257), shots=1)
        assert raised.value.code == "invalid_job"
        text = re.escape("A vQPU job takes at most 100,000 shots in all (shots \u00d7 rows).")
        with pytest.raises(RemoteError, match=text) as raised:
            session.submit(rows(201), shots=500)
        assert raised.value.code == "invalid_job"
        assert logged(tmp_path) == []
        for count, shots in ((256, 1), (200, 500)):
            with pytest.raises(RemoteError, match="the box failed"):
                session.run(rows(count), shots=shots)
    lines = logged(tmp_path)
    assert [(line["k"], line["rows"], line["shots_total"]) for line in lines] == [
        (0, 256, 256),
        (1, 200, 100_000),
    ]
    assert lines[0]["lease_seed"] == str(child_seed(11, "rehearsal", 0))


def test_a_job_cut_short_while_it_runs_stays_booked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m1: the site books at submission, so a job cut short is in the totals, as "booked"."""

    def interrupted(job: Any, *, lease: Any) -> dict[str, Any]:
        raise KeyboardInterrupt

    monkeypatch.setattr(_rehearse, "execute", interrupted)
    with rehearsing(tmp_path, monkeypatch), cq.remote.session(REF) as session:
        before = rng_digest()
        with pytest.raises(KeyboardInterrupt):
            session.run(rehearse_loop.schedule(), shots=3)
        assert rng_digest() == before
    (line,) = logged(tmp_path)
    assert (line["k"], line["outcome"], line["result_shots_total"]) == (0, "booked", None)
    report = _rehearse.finish(_rehearse.prepare(REF, 11, S1), tmp_path, "stopped", [])
    assert (report.jobs, report.jobs_completed, report.jobs_failed, report.shots) == (1, 0, 1, 6)


def test_h_a_snapshot_file_gone_mid_run_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m2: never a real, networked session in a rehearsal's place."""
    with rehearsing(tmp_path, monkeypatch):
        session = cq.remote.session(REF)
        (tmp_path / _env.SNAPSHOT_FILE).unlink()
        with pytest.raises(RefusedError, match=r"REHEARSAL_SNAPSHOT.*is gone"):
            cq.remote.session(REF)
        session.run(rehearse_loop.schedule(), shots=2)  # an open session keeps its snapshot
    assert len(logged(tmp_path)) == 1


def test_h_the_parents_refusals_come_before_anything_runs(tmp_path: Path) -> None:
    train = rehearse_loop.train
    run_dir = tmp_path / "never"
    cases: list[tuple[dict[str, Any], type[Exception], str]] = [
        ({"rehearse_seed": 1}, cq.FormatError, "go with rehearse="),
        ({"rehearse_snapshot": S1}, cq.FormatError, "go with rehearse="),
        ({"rehearse": "emu:gpu"}, RefusedError, "REHEARSAL_TARGET"),
        ({"rehearse": "vqpu:cosmiq-ref-2"}, RefusedError, "REHEARSAL_TARGET"),
        ({"rehearse": 5}, RefusedError, "REHEARSAL_TARGET"),
        ({"rehearse": REF, "resume_from": tmp_path}, RefusedError, "NOT_IN_V1"),
        ({"rehearse": REF, "rehearse_snapshot": 5}, RefusedError, "REHEARSAL_SNAPSHOT"),
        ({"rehearse": REF, "rehearse_snapshot": {}}, RefusedError, "REHEARSAL_SNAPSHOT"),
    ]
    for seed in (True, -1, 2**63, 1.5, "1"):
        cases.append(({"rehearse": REF, "rehearse_seed": seed}, cq.FormatError, "rehearse_seed"))
    for snapshot in (
        status(name=IDEAL),
        status(state="busy"),
        status(state=None),
        status(calibration=5),
        status(rate=0),
        status(rate=-1.0),
        status(rate=float("nan")),
        status(rate=float("inf")),
        status(rate=True),
        status(rate="2"),
        status(rate=10**400),
        status(overhead=-0.5),
        status(overhead=float("inf")),
        status(atoms=0),
        status(atoms=65),
        status(atoms=True),
        status(atoms=2.0),
    ):
        cases.append(({"rehearse": REF, "rehearse_snapshot": snapshot}, RefusedError, "SNAPSHOT"))
    for kwargs, kind, text in cases:
        with pytest.raises(kind, match=text):
            train.local({}, run_dir=run_dir, **kwargs)
        assert not run_dir.exists(), kwargs


def _snapshot_doc(**changes: Any) -> dict[str, Any]:
    values = _rehearse.checked(_rehearse._status_values(status()), REF)
    doc = _rehearse._of(values, "site", None, None).document()
    doc.update(changes)
    return doc


def test_h_a_snapshot_file_is_checked_and_only_its_values_are_kept(tmp_path: Path) -> None:
    good = _snapshot_doc()
    stale = json.loads(json.dumps(good))
    stale["values"]["shot_rate_hz"] = 3.0
    extra_value = json.loads(json.dumps(good))
    extra_value["values"]["queue_depth"] = 0
    missing_value = json.loads(json.dumps(good))
    del missing_value["values"]["max_atoms"]
    missing = dict(good)
    del missing["url"]
    atoms_true = json.loads(json.dumps(good))
    atoms_true["values"]["max_atoms"] = True
    rate_text = json.loads(json.dumps(good))
    rate_text["values"]["shot_rate_hz"] = "2"
    for name, doc in [
        ("stale", stale),
        ("extra_value", extra_value),
        ("extra_outer", {**good, "price_vnd": 1000}),
        ("missing", missing),
        ("missing_value", missing_value),
        ("atoms_true", atoms_true),
        ("rate_text", rate_text),
        ("a_list", [good]),
        ("values_list", {**good, "values": []}),
        ("format", {**good, "format": "cosmiq.rehearsal-snapshot/2"}),
        ("source", {**good, "source": "other"}),
        ("source_list", {**good, "source": ["site"]}),
        ("id", {**good, "snapshot_id": 5}),
        ("fetched_at", {**good, "fetched_at": 5}),
        ("target", {**good, "values": {**good["values"], "target": IDEAL}}),
    ]:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(doc))
        with pytest.raises(RefusedError, match="REHEARSAL_SNAPSHOT"):
            _rehearse.snapshot_of(path, REF)
    (tmp_path / "broken.json").write_text('{"format": ')
    for path in (tmp_path / "broken.json", tmp_path / "absent.json"):
        with pytest.raises(RefusedError, match="isn't a readable snapshot file"):
            _rehearse.snapshot_of(path, REF)
    path = tmp_path / "good.json"
    path.write_text(json.dumps({**good, "fetched_at": "2026-11-14T00:00:00Z", "url": "x"}))
    for given in (path, str(path)):
        found = _rehearse.snapshot_of(given, REF)
        assert (found.source, found.fetched_at, found.url) == ("file", None, None)
        assert found.values == good["values"]
        assert found.snapshot_id == good["snapshot_id"]
    whole = json.loads(json.dumps(good))
    whole["values"]["shot_rate_hz"] = 2  # an integer is a number: the same digest as 2.0
    whole["snapshot_id"] = _canonical.sha256(whole["values"])
    path.write_text(json.dumps(whole))
    assert _rehearse.snapshot_of(path, REF).shot_rate_hz == 2.0
    whole["values"]["job_overhead_s"] = 10**21  # the run's float writes 1e+21, not these digits
    whole["snapshot_id"] = _canonical.sha256(whole["values"])
    path.write_text(json.dumps(whole))
    with pytest.raises(RefusedError, match="snapshot_id isn't the digest"):
        _rehearse.snapshot_of(path, REF)
    whole["snapshot_id"] = _canonical.sha256({**whole["values"], "job_overhead_s": 1e21})
    path.write_text(json.dumps(whole))
    assert _rehearse.snapshot_of(path, REF).job_overhead_s == 1e21


def test_h_a_fetched_snapshot_is_checked_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m2: the site's entry passes `target_entry` with a rate of 0 or 65 atoms; H2 refuses it."""
    train = rehearse_loop.train
    with FakeRuntimeSite() as site:
        monkeypatch.setenv(_http.INSECURE, "1")
        monkeypatch.setenv("COSMIQ_URL", site.url)
        monkeypatch.setenv("COSMIQ_API_KEY", KEY)
        for changes in ({"shot_rate_hz": 0}, {"max_atoms": 65}):
            site.targets = [entry(REF, **changes)]
            with pytest.raises(RefusedError, match="REHEARSAL_SNAPSHOT"):
                train.local({}, run_dir=tmp_path / "never", rehearse=REF)
        site.targets = [entry(IDEAL)]
        with pytest.raises(RemoteError, match="doesn't list") as raised:
            train.local({}, run_dir=tmp_path / "never", rehearse=REF)
        assert raised.value.code == "bad_response"
        assert site.count("GET", "/v1/targets") == 3
    assert not (tmp_path / "never").exists()


def test_the_parent_prints_one_line_and_sets_the_childs_environment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _rehearse.prepare(REF, 7, S1)
    env: dict[str, str] = {}
    _rehearse.start(plan, tmp_path, env)
    snapshot_id = plan.snapshot.snapshot_id
    line = capsys.readouterr().err
    assert line == (
        f"rehearsing {REF} under {snapshot_id} (seed 7): no job leaves this machine, and "
        "nothing is priced\n"
    )
    assert not money(line)
    assert env == {_env.REHEARSE: REF, _env.REHEARSE_SEED: "7"}
    written = json.loads((tmp_path / "rehearsal-snapshot.json").read_text())
    assert set(written) == {"format", *REPORT_KEYS}
    assert written["values"] == {
        "target": REF,
        "status": "online",
        "calibration_id": "cosmiq-ref-1/2026-11-14T00:00Z",
        "shot_rate_hz": 2.0,
        "job_overhead_s": 2.0,
        "max_atoms": 20,
    }
    assert (written["source"], written["snapshot_id"]) == ("supplied", snapshot_id)
    assert _rehearse.prepare(REF, None, S1).seed_source == "drawn"


def test_the_child_drops_inherited_rehearsal_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (_env.REHEARSE, _env.REHEARSE_SEED, "COSMIQ_REHEARSE_OTHER"):
        monkeypatch.setenv(name, "x")
    env = _local.child_env(tmp_path)
    assert not [name for name in env if name.startswith("COSMIQ_REHEARSE")]


def test_j_the_report_reads_the_log_and_the_status(tmp_path: Path) -> None:
    plan = _rehearse.prepare(REF, 5, S1)

    def booking(k: int) -> dict[str, Any]:
        return {
            "k": k,
            "rows": 2,
            "job_digest": f"d{k}",
            "shots_total": 4,
            "projected_seconds": 4.0,
            "outcome": "booked",
            "result_shots_total": None,
            "calibration_id": None,
        }

    def outcome(k: int, result: str, calibration: str | None) -> dict[str, Any]:
        found = {"k": k, "job_digest": f"d{k}", "outcome": result, "calibration_id": calibration}
        return {**found, "result_shots_total": 4 if calibration else None}

    lines = [
        booking(0),
        outcome(0, "completed", "c1"),
        booking(1),
        outcome(1, "run_error", None),
        booking(2),
        outcome(9, "completed", "c9"),  # no booking of its own: ignored
        booking(3),  # cut short while it ran: no outcome line
        outcome(2, "completed", "c2"),
        booking(4),
        outcome(4, "completed", "c1"),
    ]
    text = "".join(json.dumps(item) + "\n" for item in lines)
    log = tmp_path / "rehearsal-jobs.jsonl"
    log.write_text(text + '{"k": 5, "outcome": "comp')  # a SIGKILL mid-line
    jobs = _rehearse.read_log(log)
    assert [(job["k"], job["outcome"]) for job in jobs] == [
        (0, "completed"),
        (1, "run_error"),
        (2, "completed"),
        (3, "booked"),
        (4, "completed"),
    ]
    end = [{"type": "status", "code": None}]
    report = _rehearse.finish(plan, tmp_path, "completed", end)
    assert (report.status, report.code, report.jobs) == ("complete", None, 5)
    assert (report.jobs_completed, report.jobs_failed, report.shots) == (3, 2, 20)
    assert report.projected_seconds == 20.0
    assert report.executed_calibration_ids == ("c1", "c2")
    refused = [{"type": "status", "code": "REHEARSAL_UNVERIFIED"}]
    assert _rehearse.finish(plan, tmp_path, "failed", refused).status == "refused"
    assert _rehearse.finish(plan, tmp_path, "failed", end).status == "partial"
    assert _rehearse.finish(plan, tmp_path, "lost", []).status == "partial"
    log.write_text(text + "[1]\n")  # a last line that isn't a record: dropped too
    assert len(_rehearse.read_log(log)) == 5
    log.write_text("not json\n" + text)
    with pytest.raises(ValueError, match="line 1 isn't a job record"):
        _rehearse.read_log(log)
    log.unlink()
    empty = _rehearse.finish(plan, tmp_path, "lost", [])
    assert (empty.jobs, empty.shots, empty.projected_seconds) == (0, 0, 0.0)
    assert empty.executed_calibration_ids == ()


# --- the entry, in this process ------------------------------------------------------------------


def entry_run(run_dir: Path, cfg: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    """The loop through the entry, in this process; its thread count and seeding undone."""
    (run_dir / "code").mkdir(exist_ok=True)
    (run_dir / "cfg.json").write_text(json.dumps(cfg))
    out = run_dir / "events.out"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    threads, rng = torch.get_num_threads(), _checkpoint.capture_rng()
    try:
        code = _entry.run(ENTRY, run_dir / "cfg.json", run_dir, fd)
    finally:
        os.close(fd)
        torch.set_num_threads(threads)
        _checkpoint.restore_rng(rng)
    return code, [json.loads(line) for line in out.read_text().splitlines()]


def test_the_entry_announces_and_checks_at_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with rehearsing(tmp_path, monkeypatch) as bypasses:
        code, events = entry_run(tmp_path, {"one_job": True})
        assert code == 0
        assert [e["type"] for e in events[:2]] == ["start", "rehearsal"]
        assert events[1]["target"] == REF
        assert events[1]["seed"] == "11"
        assert events[-1]["status"] == "completed"
        assert _rehearse.active() is None  # the entry forgets it at the end
        monkeypatch.setattr(_hooks, "bypass", lambda cfg, step: bypasses.__setitem__(0, 1))
        code, events = entry_run(tmp_path, {"one_job": True, "bypass_at": "after"})
        end = events[-1]
        assert (code, end["status"], end["exit_code"]) == (2, "failed", 2)
        assert end["code"] == "REHEARSAL_UNVERIFIED"
        assert "a rehearsal books no job after any bypass" in end["message"]
        assert [e for e in events if e["type"] == "unverified"]
        code, events = entry_run(tmp_path, {"one_job": True})  # refused at its first job
        assert (code, events[-1]["code"]) == (2, "REHEARSAL_UNVERIFIED")
        code, events = entry_run(tmp_path, {"one_job": True, "catch": True})  # caught: still
        end = events[-1]
        assert (code, end["code"], end["status"]) == (2, "REHEARSAL_UNVERIFIED", "failed")
        assert json.loads((tmp_path / "result.json").read_text())["jobs"] == 0
        monkeypatch.setenv(_env.REHEARSE_SEED, "x")  # damaged after the parent set it
        code, events = entry_run(tmp_path, {"one_job": True})
        assert (code, events[-1]["code"]) == (2, "REHEARSAL_SNAPSHOT")
        monkeypatch.setenv(_env.REHEARSE_SEED, str(2**63))
        code, events = entry_run(tmp_path, {"one_job": True})
        assert (code, events[-1]["code"]) == (2, "REHEARSAL_SNAPSHOT")
        monkeypatch.setenv(_env.REHEARSE_SEED, "11")
        (tmp_path / _env.SNAPSHOT_FILE).write_text("{}")
        code, events = entry_run(tmp_path, {"one_job": True})
        assert (code, events[-1]["code"]) == (2, "REHEARSAL_SNAPSHOT")
        monkeypatch.delenv(_env.REHEARSE)  # not a rehearsal: a bypass changes nothing
        code, events = entry_run(tmp_path, {"one_job": True, "target": "emu:x"})
        end = events[-1]
        assert (code, end["status"], end["code"]) == (2, "failed", "RUNTIME_LOCAL_ONLY")
        assert end["unverified_bypass_count"] == 1
        assert all(e["type"] != "rehearsal" for e in events)


def test_the_child_reads_its_rehearsal_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with rehearsing(tmp_path / "one", monkeypatch):
        first = _rehearse.current()
        assert first is not None
        assert _rehearse.current() is first
        assert (first.seed, first.target, first.snapshot.source) == (11, REF, "supplied")
        with rehearsing(tmp_path / "two", monkeypatch, seed="12"):
            second = _rehearse.current()
            assert second is not None
            assert second is not first
            assert second.seed == 12
    monkeypatch.delenv(_env.REHEARSE)
    assert _rehearse.current() is None
