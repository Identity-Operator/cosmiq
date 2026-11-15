"""Sweeps (Stage 8.5, notes/stage-8-contracts-b.md §8.5 S2), against the in-process fake site:
`cq.runtime.sweep(train, cfgs, boxes=k, key=...)`, one 7b remote run per point. The fake's
worker (here) leases each queued run and ends it with a result made from its cfg.

- S1: 7 points on 2 boxes: each result is that point's single submit's, in point order, and the
  fake's timeline never shows more than 2 runs;
- S2: the plan's jobsAtOnce = 1 under boxes = 3 (one PLAN_LIMIT line), and jobsAtOnce = 0;
- S3: a 429 on a start (the client's own retries, then the sweep's wait), and dropped creates;
- S4: a process killed after 3 starts, the sweep run again in a new process with the same key,
  then again after `train` was edited (SWEEP_CHANGED naming point 0);
- S5: a failing point's slot, and Ctrl+C in `events()` (no new start, no stop, `pending` exact
  within 2 s).

Plus the refusals, every start-error class (Q5), `stop()` and a run that can't be followed.
Tested against the in-process fake sites only: not run on real boxes."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.remote import RemoteError, _http
from cosmiq.runtime import RefusedError, Sweep, _env, _sweep, sweep
from cosmiq.runtime._local import Runtime

from ._fake_site import KEY, FakeRuntimeSite, Rule, error
from .fixtures import toy

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]

RUNS = r"/v1/runtimes"
WAIT = 60.0


class Worker:
    """The fake site's worker: each queued run is leased, held `hold` seconds (and while
    `paused`), given one event, then completed with {"echo": cfg}; a cfg with "fail" fails, and
    a run asked to stop stops."""

    def __init__(self, site: FakeRuntimeSite, hold: float = 0.05) -> None:
        self.site = site
        self.hold = hold
        self.paused = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> "Worker":
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.done.set()
        self.thread.join(10)

    def _loop(self) -> None:
        while not self.done.is_set():
            with self.site.cond:  # leased only while still queued (a stop may have ended it)
                queued = [r for r, run in self.site.runtimes.items() if run["status"] == "queued"]
                for rid in queued:
                    self.site.lease(rid)
            for rid in queued:
                threading.Thread(target=self._play, args=(rid,), daemon=True).start()
            time.sleep(0.005)

    def _play(self, rid: str) -> None:
        time.sleep(self.hold)
        site = self.site
        while self.paused.is_set() and not site.runtimes[rid]["_stop"]:
            time.sleep(0.005)
        cfg = site.runtimes[rid]["_cfg"]
        site.put_event(rid, 1, "log", step=0, cfg=cfg)
        if site.runtimes[rid]["_stop"]:
            site.finish(rid, "stopped", code="STOPPED", message="stopped", final_commit=False)
        elif cfg.get("fail"):
            site.finish(rid, "failed", code="RUN_ERROR", message="the function raised")
        else:
            with site.cond:
                run = site.runtimes[rid]
                run["result"], run["_has_result"] = {"echo": cfg}, True
            site.finish(rid, "completed")


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(_http, "_sleep", slept.append)
    return slept


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch, sleeps: list[float]) -> Iterator[FakeRuntimeSite]:
    monkeypatch.setenv(_http.INSECURE, "1")
    for name in (_env.RUNTIME, _env.ON_BOX, _env.RESUME):
        monkeypatch.delenv(name, raising=False)
    _http.forget_access()
    with FakeRuntimeSite() as fake:
        monkeypatch.setenv("COSMIQ_URL", fake.url)
        monkeypatch.setenv("COSMIQ_API_KEY", KEY)
        yield fake


@pytest.fixture
def worker(site: FakeRuntimeSite) -> Iterator[Worker]:
    with Worker(site) as playing:
        yield playing


def cfgs(n: int) -> list[dict[str, Any]]:
    return [{"lr": 10.0**-k, "k": k} for k in range(n)]


def until(check: Any, seconds: float = WAIT) -> None:
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() > deadline:
            raise TimeoutError("the condition never held")
        time.sleep(0.005)


def creates(site: FakeRuntimeSite) -> int:
    with site.cond:
        return len(site.runtimes)


def leased(site: FakeRuntimeSite, count: int) -> bool:
    """`count` runs created, each leased (running) by the worker."""
    with site.cond:
        found = list(site.runtimes.values())
    return len(found) == count and all(run["status"] == "running" for run in found)


# --- S1-S3 -----------------------------------------------------------------------------------


def test_s1_seven_points_on_two_boxes(site: FakeRuntimeSite, worker: Worker) -> None:
    points = cfgs(7)
    singles = [toy.train.submit(cfg).result() for cfg in points]
    with site.cond:
        site.timeline.clear()
    worker.hold = 0.5  # long enough that two runs overlap
    sw = sweep(toy.train, points, boxes=2, key="s1-scan-0001")
    seen = list(sw.events())
    out = sw.results()
    assert out == singles == [{"echo": cfg} for cfg in points]  # each point's own, in order
    assert sorted(i for i, _ in seen) == list(range(7))
    assert all(event["cfg"] == points[i] for i, event in seen)  # tagged with its point
    assert max(site.timeline) == 2  # never more than 2 runs at once
    assert sw.pending == []
    assert [run.status for run in sw.runs if run is not None] == ["completed"] * 7
    assert creates(site) == 14
    assert repr(sw) == "Sweep(points=7, boxes=2, started=7)"
    assert sw.results() == out  # asked again: the same
    assert list(sw.events()) == []  # and nothing new


def test_s2_the_plans_jobs_at_once(
    site: FakeRuntimeSite, worker: Worker, capsys: pytest.CaptureFixture[str]
) -> None:
    site.jobs_at_once = 1
    worker.hold = 0.5  # each run outlasts the next start, which the plan refuses
    sw = sweep(toy.train, cfgs(4), boxes=3)
    assert sw.results() == [{"echo": cfg} for cfg in cfgs(4)]
    assert max(site.timeline) == 1
    assert capsys.readouterr().err.count("(PLAN_LIMIT)") == 1  # said once
    site.jobs_at_once = 0
    before = creates(site)
    refused = sweep(toy.train, cfgs(4), boxes=3)
    with pytest.raises(RefusedError, match="PLAN_LIMIT") as raised:
        refused.results()
    assert "(point 0's start: the sweep starts nothing more)" in raised.value.__notes__
    with pytest.raises(RefusedError, match="PLAN_LIMIT"):
        list(refused.events())
    assert creates(site) == before  # 0 runs created
    assert refused.pending == [0, 1, 2, 3]


def test_s3_a_429_and_dropped_creates(
    site: FakeRuntimeSite,
    worker: Worker,
    sleeps: list[float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limited = Rule("POST", RUNS, 429, error("RATE_LIMITED"), {"Retry-After": "7"}, times=2)
    dropped = Rule("POST", RUNS, 0, after=True, times=2)
    site.add(limited, dropped)
    out = sweep(toy.train, cfgs(3), boxes=2).results()
    assert out == [{"echo": cfg} for cfg in cfgs(3)]
    assert creates(site) == 3  # runs created = points
    assert sleeps.count(7.0) == 2  # each 429 waited out its Retry-After
    # A 429 past the client's own retries: the sweep waits, then the start goes again.
    monkeypatch.setattr(_sweep, "RATE_WAIT", 0.01)
    site.add(Rule("POST", RUNS, 429, error("RATE_LIMITED"), times=_http.RETRIES + 1))
    assert sweep(toy.train, cfgs(2), boxes=1).results() == [{"echo": c} for c in cfgs(2)]
    assert creates(site) == 5


# --- S4: a killed process, the same key in a new one, then an edited function ----------------

MODULE = """
import cosmiq as cq


@cq.runtime(target="emu:gpu", max_minutes=10)
def train(cfg):
    return {"lr": cfg["lr"]}
"""
SCRIPT = """
import json
import sys

import cosmiq as cq
from sweepmod import train

cfgs = [{"lr": k / 10} for k in range(7)]
sw = cq.runtime.sweep(train, cfgs, boxes=3, key="s4-sweep-key")
try:
    print(json.dumps({"results": sw.results()}))
except cq.runtime.RefusedError as refused:
    print(json.dumps({"code": refused.code, "detail": refused.detail}))
"""


def test_s4_a_rerun_with_the_same_key_replays_and_an_edit_is_sweep_changed(
    site: FakeRuntimeSite, worker: Worker, tmp_path: Path
) -> None:
    (tmp_path / "sweepmod.py").write_text(MODULE, encoding="utf-8")
    (tmp_path / "sweeper.py").write_text(SCRIPT, encoding="utf-8")
    env = dict(os.environ)  # the fake site's URL and key, and the test hatch
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # the edited module is read again, not a cached one
    command = [sys.executable, str(tmp_path / "sweeper.py")]
    pipe = subprocess.PIPE

    def launch() -> subprocess.Popen[str]:
        # This test's own script, in a new process.
        return subprocess.Popen(command, env=env, cwd=tmp_path, stdout=pipe, stderr=pipe, text=True)  # noqa: S603

    worker.paused.set()  # the first process's runs don't end
    first = launch()
    until(lambda: creates(site) == 3)
    time.sleep(0.5)  # it starts nothing more while 3 run
    assert creates(site) == 3
    first.kill()
    first.communicate(timeout=WAIT)
    with site.cond:
        started = set(site.runtimes)
    worker.paused.clear()
    second = launch()
    out, err = second.communicate(timeout=WAIT)
    assert second.returncode == 0, err
    assert json.loads(out) == {"results": [{"echo": {"lr": k / 10}} for k in range(7)]}
    with site.cond:
        assert started < set(site.runtimes)
        assert len(site.runtimes) == 7  # 0 new runs for the 3 started points; the rest started
    (tmp_path / "sweepmod.py").write_text(MODULE.replace('{"lr"', '{"edited": 1, "lr"'))
    third = launch()
    out, err = third.communicate(timeout=WAIT)
    assert third.returncode == 0, err
    found = json.loads(out)
    assert found["code"] == "SWEEP_CHANGED"
    assert found["detail"].startswith("point 0 was started under this key")
    assert creates(site) == 7  # it created nothing


def test_s4_in_process_a_changed_cfg_under_a_used_key(
    site: FakeRuntimeSite, worker: Worker
) -> None:
    points = cfgs(3)
    assert sweep(toy.train, points, boxes=3, key="reuse-key-1").results()[2] == {"echo": points[2]}
    again = sweep(toy.train, points, boxes=3, key="reuse-key-1")
    assert again.results() == [{"echo": cfg} for cfg in points]  # replays
    assert creates(site) == 3
    changed = sweep(toy.train, [{"lr": 9.0}, *points[1:]], boxes=3, key="reuse-key-1")
    with pytest.raises(RefusedError, match=r"SWEEP_CHANGED.*point 0 was started under this key"):
        changed.results()
    assert creates(site) == 3
    assert changed.pending == [0, 1, 2]


# --- S5: a failing point, and Ctrl+C -----------------------------------------------------------


@pytest.fixture
def ctrl_c() -> Iterator[None]:
    """SIGINT raising KeyboardInterrupt, as CPython sets it up in a terminal: a process a
    non-interactive shell starts in the background (a gate box's run) inherits it ignored."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def interrupt_after(seconds: float) -> threading.Timer:
    timer = threading.Timer(seconds, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.start()
    return timer


def test_s5_a_failing_point_and_ctrl_c_in_events(
    site: FakeRuntimeSite, worker: Worker, capsys: pytest.CaptureFixture[str], ctrl_c: None
) -> None:
    points = cfgs(4)
    points[2]["fail"] = True
    out = sweep(toy.train, points, boxes=2).results()
    assert isinstance(out[2], RefusedError)
    assert out[2].code == "RUN_ENDED_WITHOUT_RESULT"
    assert [out[i] for i in (0, 1, 3)] == [{"echo": points[i]} for i in (0, 1, 3)]

    worker.paused.set()
    before = creates(site)
    sw = sweep(toy.train, cfgs(5), boxes=2)
    until(lambda: creates(site) == before + 2)
    interrupt_after(0.3)
    with pytest.raises(KeyboardInterrupt):
        list(sw.events())
    posts = site.count("POST", RUNS)
    time.sleep(2.0)
    assert site.count("POST", RUNS) == posts  # no new start
    assert site.count("POST", r".*/stop") == 0  # and no stop
    assert sw.pending == [2, 3, 4]
    assert creates(site) == before + 2  # pending is exact
    assert "sweep detached: 2 started run(s) go on" in capsys.readouterr().err
    worker.paused.clear()
    late = sw.results()  # the started runs, once they end; the rest weren't started
    assert late[:2] == [{"echo": cfg} for cfg in cfgs(2)]
    assert [(e.code, type(e)) for e in late[2:]] == [("not_started", RemoteError)] * 3
    assert "run the sweep again with the same key" in str(late[2])


def test_ctrl_c_in_results_while_a_start_waits_for_the_plan(
    site: FakeRuntimeSite, worker: Worker, capsys: pytest.CaptureFixture[str], ctrl_c: None
) -> None:
    site.jobs_at_once = 1
    worker.paused.set()
    sw = sweep(toy.train, cfgs(3), boxes=2)
    until(lambda: "(PLAN_LIMIT)" in capsys.readouterr().err)
    interrupt_after(0.2)
    with pytest.raises(KeyboardInterrupt):
        sw.results()
    worker.paused.clear()
    late = sw.results()  # the waiting start gave up at the detach
    assert late[0] == {"echo": cfgs(1)[0]}
    assert [e.code for e in late[1:]] == ["not_started"] * 2
    assert creates(site) == 1


# --- stop() --------------------------------------------------------------------------------------


def test_stop_stops_the_started_runs_and_starts_nothing_more(
    site: FakeRuntimeSite, worker: Worker
) -> None:
    worker.paused.set()
    sw = sweep(toy.train, cfgs(4), boxes=2)
    until(lambda: leased(site, 2) and len(sw.pending) == 2)
    sw.stop()
    assert site.count("POST", r".*/stop") == 2
    codes = [getattr(e, "code", None) for e in sw.results()]
    ended = "RUN_ENDED_WITHOUT_RESULT"
    assert codes == [ended, ended, "not_started", "not_started"]
    assert creates(site) == 2


def test_stop_during_an_in_flight_start_stops_that_run_too(
    site: FakeRuntimeSite, worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker.paused.set()
    real = Runtime.submit
    held: list[Sweep] = []
    ready = threading.Event()

    def submit(self: Runtime[..., Any], cfg: object, **kwargs: Any) -> Any:
        run = real(self, cfg, **kwargs)
        ready.wait(WAIT)
        held[0].stop()  # while this start is still in flight
        return run

    monkeypatch.setattr(Runtime, "submit", submit)
    held.append(sweep(toy.train, cfgs(2), boxes=1))
    ready.set()
    out = held[0].results()
    assert [getattr(e, "code", None) for e in out] == ["RUN_ENDED_WITHOUT_RESULT", "not_started"]
    assert site.count("POST", r".*/stop") == 1


def test_stop_during_the_sweeps_429_wait(
    site: FakeRuntimeSite, worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_sweep, "RATE_WAIT", WAIT)
    site.add(Rule("POST", RUNS, 429, error("RATE_LIMITED"), times=_http.RETRIES + 1))
    sw = sweep(toy.train, cfgs(2), boxes=1)
    until(lambda: site.count("POST", RUNS) == _http.RETRIES + 1)
    sw.stop()
    assert [e.code for e in sw.results()] == ["not_started"] * 2
    assert creates(site) == 0


# --- every start-error class (Q5), and a run that can't be followed ----------------------------


@pytest.mark.parametrize(
    ("rule", "kind", "code"),
    [
        (Rule("POST", RUNS, 409, error("CODE_MISMATCH")), RefusedError, "CODE_MISMATCH"),
        (Rule("POST", RUNS, 402, error("QUOTA")), RefusedError, "QUOTA"),
        (Rule("POST", RUNS, 500, error("INTERNAL")), RemoteError, "INTERNAL"),
        (Rule("GET", RUNS + "/image", 0, times=_http.RETRIES + 1), RemoteError, "network"),
    ],
)
def test_a_start_error_stops_the_starts_and_is_raised(
    site: FakeRuntimeSite, worker: Worker, rule: Rule, kind: type[Exception], code: str
) -> None:
    worker.paused.set()
    sw = sweep(toy.train, cfgs(3), boxes=1)  # point 1 starts once point 0's run ends
    until(lambda: leased(site, 1))
    site.add(rule)
    worker.paused.clear()
    with pytest.raises(kind) as raised:
        list(sw.events())
    assert getattr(raised.value, "code", None) == code
    assert "(point 1's start: the sweep starts nothing more)" in raised.value.__notes__
    with pytest.raises(kind):
        sw.results()
    assert sw.pending == [1, 2]
    assert creates(site) == 1


def test_a_run_that_cant_be_followed_stops_the_sweep(site: FakeRuntimeSite, worker: Worker) -> None:
    worker.paused.set()
    site.add(Rule("GET", RUNS + "/[^/]+/events", 404, error("NOT_FOUND")))
    sw = sweep(toy.train, cfgs(2), boxes=1)
    with pytest.raises(RefusedError, match="RUN_NOT_FOUND") as raised:
        sw.results()
    assert any("which goes on" in note for note in raised.value.__notes__)
    assert sw.pending == [1]
    worker.paused.clear()


# --- the refusals ------------------------------------------------------------------------------


def test_what_a_sweep_refuses_before_anything_is_sent(
    site: FakeRuntimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(code: str, *args: Any, **kwargs: Any) -> None:
        with pytest.raises(RefusedError, match=code):
            sweep(*args, **kwargs)

    with pytest.raises(TypeError, match=r"a @cq\.runtime function"):
        sweep(toy.train.function, cfgs(1), boxes=1)  # type: ignore[arg-type]
    cpu = Runtime(toy.train.function, "emu:cpu", 10, ())
    refused("SWEEP_TARGET", cpu, cfgs(1), boxes=1)
    refused("SWEEP_SESSION", toy.train, cfgs(1), boxes=1, session=object())
    with pytest.raises(FormatError, match="cfgs is a list"):
        sweep(toy.train, {"lr": 1}, boxes=1)  # type: ignore[arg-type]
    refused("SWEEP_SIZE.*not 0", toy.train, [], boxes=1)
    refused("SWEEP_SIZE.*not 17", toy.train, cfgs(17), boxes=1)
    for boxes in (0, 4, True, 1.5):
        refused("SWEEP_BOXES", toy.train, cfgs(1), boxes=boxes)
    with pytest.raises(FormatError, match="idempotency_key"):
        sweep(toy.train, cfgs(1), boxes=1, key="short")
    refused(r"NOT_JSON.*point 1: cfg isn't JSON", toy.train, [{}, {"x": {1, 2}}], boxes=1)
    refused(r"NOT_JSON.*point 0: a remote run's cfg is a JSON object", toy.train, [[1]], boxes=1)
    refused(r"TOO_LARGE.*point 0", toy.train, [{"x": "y" * 70_000}], boxes=1)
    monkeypatch.setattr(_env, "on_a_box", lambda: True)
    refused("ALREADY_ON_A_BOX", toy.train, cfgs(1), boxes=1)
    assert site.requests == []
    assert cq.runtime.sweep is sweep
