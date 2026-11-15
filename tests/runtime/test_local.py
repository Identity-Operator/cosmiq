"""`train.local` end to end, in real child processes (contracts R4, R2.6's parent side; exit
E5-L): the run's files and events, the child's environment, statuses and exit codes, Ctrl+C in
the parent, SIGINT outside the window, and the resume pick with its refusals."""

import io
import json
import os
import shutil
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import cosmiq as cq
from cosmiq.runtime import RefusedError, _checkpoint, _env, _local, _store, steps

from ._helpers import committed, in_thread, inside, marker_pid, status_event
from .fixtures import toy


def test_a_local_run_and_its_files(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    run = toy.train.local({"steps": 12}, run_dir=tmp_path / "run")
    assert (run.status, run.exit_code, run.unverified) == ("completed", 0, False)
    assert run.result is not None
    assert run.result["history"] == 12
    assert run.run_dir == tmp_path / "run"
    kinds = [e["type"] for e in run.events]
    assert kinds[0] == "start"
    assert kinds[-1] == "status"
    assert [e["step"] for e in run.events if e["type"] == "checkpoint_saved"] == [4, 9, 11]
    assert [e["fields"]["step"] for e in run.events if e["type"] == "log"] == list(range(12))
    assert committed(run.run_dir) == [4, 9, 11]
    end = status_event(run)
    assert end["final_commit"] is True
    assert end["committed"] == [4, 9, 11]
    lines = (run.run_dir / "events.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == list(run.events)
    assert json.loads((run.run_dir / "status.json").read_text())["status"] == "completed"
    assert json.loads((run.run_dir / "cfg.json").read_text()) == {"steps": 12}
    assert (run.run_dir / "code" / "runtime" / "fixtures" / "toy.py").exists()
    assert (run.run_dir / "log.txt").exists()
    checkpoint = run.checkpoint()
    assert checkpoint is not None
    assert checkpoint.header["step"] == 11
    err = capfd.readouterr().err
    assert "runtime.fixtures.toy:train" in err
    assert "runtime/fixtures/_hooks.py" in err


def test_the_childs_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_API_TOKEN", "x")
    monkeypatch.setenv("aws_secret_access_key", "x")
    monkeypatch.setenv("DB_PASSWORD", "x")
    monkeypatch.setenv("PYTHONPATH", "/nowhere")
    monkeypatch.setenv(_env.RESUME, "/nowhere")
    monkeypatch.setenv("COSMIQ_KEPT", "1")
    dropped = {
        "GH_AUTH": "x",
        "oauth_client": "x",
        "SERVICE_CREDENTIALS": "x",
        "MYSQL_PASSWD": "x",
        "SESSION_COOKIE": "x",
        "PRIVATE_THING": "x",
        "DB_PASS": "x",
        "DATABASE_URL": "postgres://user:hunter2@db.example.com/app",
        "REPO": "https://ghp_token123@github.com/org/repo.git",
    }
    kept = {"HOMEPAGE": "https://example.com/a@b", "COMPASS": "north", "BYPASS_CACHE": "1"}
    for name, value in {**dropped, **kept}.items():
        monkeypatch.setenv(name, value)
    env = _local.child_env(tmp_path)
    assert {"MY_API_TOKEN", "aws_secret_access_key", "DB_PASSWORD", "PYTHONPATH"}.isdisjoint(env)
    assert set(dropped).isdisjoint(env)
    assert all(env[name] == value for name, value in kept.items())
    assert env["COSMIQ_KEPT"] == "1"
    assert _env.RESUME not in env
    assert env[_env.RUNTIME] == "local"
    assert env[_env.RUNTIME_DIR] == str(tmp_path)
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    run = toy.train.local({"steps": 1, "env": True})
    try:
        assert run.status == "completed"
        assert run.result is not None
        names = set(run.result["env"])
        assert "MY_API_TOKEN" not in names
        assert "PYTHONPATH" not in names
        assert "COSMIQ_KEPT" in names
        assert run.result["path"] == str(run.run_dir / "code")
        assert run.result["count"] == 1  # -P: the package isn't on sys.path twice
        assert run.run_dir.name.startswith("cosmiq-run-")
    finally:
        shutil.rmtree(run.run_dir)


def test_the_url_scrub_is_linear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """m18: values of 131,072 characters (Linux's longest), letters only or after a `://`."""
    monkeypatch.setenv("LETTERS", "a" * 131_072)
    monkeypatch.setenv("AFTER_SCHEME", "x://" + "a" * 131_068)
    began = time.perf_counter()
    env = _local.child_env(tmp_path)
    took = time.perf_counter() - began
    assert took < 1.0, took
    assert "LETTERS" in env
    assert "AFTER_SCHEME" in env


def test_cfg_and_run_dir_are_checked_first(tmp_path: Path) -> None:
    with pytest.raises(RefusedError, match="NOT_JSON"):
        toy.train.local({"x": {1, 2}})
    with pytest.raises(RefusedError, match="NOT_JSON"):
        toy.train.local({"x": float("nan")})
    with pytest.raises(RefusedError, match="TOO_LARGE"):
        toy.train.local({"x": "y" * 65536})
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    (tmp_path / "file").write_text("x")
    for run_dir in (tmp_path / "full", tmp_path / "file"):
        with pytest.raises(cq.FormatError, match="isn't an empty directory"):
            toy.train.local({"steps": 1}, run_dir=run_dir)


def test_every_way_user_code_ends(tmp_path: Path) -> None:
    cases: list[tuple[str, str, int, str | None]] = [
        ("steps_twice", "failed", 2, "STEPS_ONCE"),
        ("nested_local", "failed", 2, "ALREADY_ON_A_BOX"),
        ("remote_session", "failed", 2, "RUNTIME_LOCAL_ONLY"),
        ("bad_result", "failed", 2, "NOT_JSON"),
        ("raise", "failed", 1, None),
    ]
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        runs = list(
            pool.map(
                lambda case: toy.train.local(
                    {"steps": 3, case[0]: True}, run_dir=tmp_path / case[0]
                ),
                cases,
            )
        )
    for (flag, state, code, refusal), run in zip(cases, runs, strict=True):
        found = (run.status, run.exit_code, status_event(run)["code"])
        assert found == (state, code, refusal), (flag, found)
    assert "ValueError: the toy was asked to fail" in (tmp_path / "raise" / "log.txt").read_text()


def stop_at(run_dir: Path, cfg: dict[str, Any], k: int, sig: int = signal.SIGINT) -> Any:
    future = in_thread(toy.train, cfg, run_dir=run_dir)
    os.kill(marker_pid(run_dir, k), sig)
    return future.result()


def test_sigint_outside_the_window_stops_from_the_last_committed_checkpoint(tmp_path: Path) -> None:
    body = {"steps": 20, "marker_at": 7, "marker_when": "body"}
    first = stop_at(tmp_path / "first", body, 7)
    assert first.status == "stopped"
    assert committed(first.run_dir)[-1] == 7
    before = {"steps": 20, "marker_at": 99, "marker_when": "before_steps"}
    future = in_thread(toy.train, before, run_dir=tmp_path / "second", resume_from=first.run_dir)
    os.kill(marker_pid(tmp_path / "second", 99), signal.SIGINT)
    second = future.result()
    assert (second.status, second.exit_code) == ("stopped", 130)
    assert committed(second.run_dir) == []
    assert status_event(second)["final_commit"] is False
    third = toy.train.local({"steps": 20}, run_dir=tmp_path / "third", resume_from=second.run_dir)
    assert third.status == "completed"
    assert third.events[0]["resume_step"] == 7
    after = {"steps": 20, "marker_at": 99, "marker_when": "after_steps"}
    last = stop_at(tmp_path / "last", after, 99)
    assert (last.status, last.exit_code) == ("stopped", 130)
    assert committed(last.run_dir)[-1] == 19
    assert status_event(last)["final_commit"] is True
    again = toy.train.local({"steps": 20}, run_dir=tmp_path / "again", resume_from=last.run_dir)
    assert again.status == "completed"
    assert again.events[0]["resume_step"] == 19


def test_a_swallowed_stop_is_still_stopped(tmp_path: Path) -> None:
    cfg = {"steps": 20, "marker_at": 5, "marker_when": "body", "swallow": True}
    run = stop_at(tmp_path / "run", cfg, 5)
    assert (run.status, run.exit_code) == ("stopped", 130)
    assert run.result is not None
    assert committed(run.run_dir)[-1] == 5


def test_the_parents_first_ctrl_c_waits_then_kills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_local, "GRACE", 1.0)
    original = signal.getsignal(signal.SIGINT)
    run_dir = tmp_path / "run"

    def interrupt() -> None:
        marker_pid(run_dir, 3)
        os.kill(os.getpid(), signal.SIGINT)  # the parent only: the child never hears of it

    thread = threading.Thread(target=interrupt)
    thread.start()
    run = toy.train.local({"steps": 20, "marker_at": 3, "marker_when": "body"}, run_dir=run_dir)
    thread.join()
    assert (run.status, run.exit_code) == ("lost", -signal.SIGKILL)
    assert json.loads((run_dir / "status.json").read_text())["status"] == "lost"
    assert signal.getsignal(signal.SIGINT) is original


def test_the_parents_second_ctrl_c_reaches_the_child(tmp_path: Path) -> None:
    original = signal.getsignal(signal.SIGINT)
    run_dir = tmp_path / "run"

    def interrupt() -> None:
        marker_pid(run_dir, 3)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGINT)

    thread = threading.Thread(target=interrupt)
    thread.start()
    run = toy.train.local({"steps": 20, "marker_at": 3, "marker_when": "body"}, run_dir=run_dir)
    thread.join()
    assert (run.status, run.exit_code) == ("stopped", 130)
    assert committed(run_dir)[-1] == 3
    assert signal.getsignal(signal.SIGINT) is original


def make_run(run_dir: Path, monkeypatch: pytest.MonkeyPatch, total: int = 6) -> None:
    """A run directory with committed checkpoints at 1, 3 and 5, made in this process."""
    run_dir.mkdir()
    with inside(run_dir, monkeypatch) as here:
        counts = [0]
        for _ in steps(total, state={"counts": counts}, save_every=2):
            counts[0] += 1
        here.process.close(10.0)


def test_a_completed_run_isnt_resumed(tmp_path: Path) -> None:
    done = toy.train.local({"steps": 2}, run_dir=tmp_path / "done")
    with pytest.raises(RefusedError, match="RESUME_COMPLETED"):
        toy.train.local({"steps": 2}, run_dir=tmp_path / "again", resume_from=done.run_dir)
    assert not (tmp_path / "again").exists()


def test_the_pick_falls_back_and_follows_the_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    make_run(source, monkeypatch)
    picked = _local.pick(source)
    assert (picked["step"], picked["fallbacks"]) == (5, [])
    assert picked["path"] == source / ".ckpt" / _store.checkpoint_name(5)
    damaged = source / ".ckpt" / _store.checkpoint_name(5)
    data = damaged.read_bytes()
    damaged.write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))  # always a different byte
    (source / ".ckpt" / _store.checkpoint_name(3)).unlink()
    picked = _local.pick(source)
    assert picked["step"] == 1
    assert picked["from"] == str(source)
    assert [(f["step"], f["code"]) for f in picked["fallbacks"]] == [
        (5, "CHECKPOINT_SHA256"),
        (3, "CHECKPOINT_TRUNCATED"),
    ]
    child = tmp_path / "child"
    child.mkdir()
    (child / "resume.json").write_text(json.dumps({"from": str(source)}))
    (child / "status.json").write_text("not json")
    assert _local.pick(child)["step"] == 1  # nothing committed of its own: its source's
    (child / "status.json").write_text("[]")
    assert _local.pick(child)["step"] == 1


def test_nothing_that_verifies_is_checkpoint_none(tmp_path: Path) -> None:
    lone = tmp_path / "lone"
    lone.mkdir()
    with pytest.raises(RefusedError, match=r"CHECKPOINT_NONE(?!.*step)"):
        _local.pick(lone)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "resume.json").write_text(json.dumps({"from": str(b)}))
    (b / "resume.json").write_text(json.dumps({"from": str(a)}))  # a loop ends
    with pytest.raises(RefusedError, match="CHECKPOINT_NONE"):
        _local.pick(a)
    (a / "resume.json").write_text(json.dumps({"from": 5}))
    with pytest.raises(RefusedError, match="CHECKPOINT_NONE"):
        _local.pick(a)
    (a / "resume.json").write_text(json.dumps({}))
    with pytest.raises(RefusedError, match="CHECKPOINT_NONE"):
        _local.pick(a)


def test_a_broken_newest_checkpoint_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    make_run(source, monkeypatch)
    for step in (1, 3, 5):
        path = source / ".ckpt" / _store.checkpoint_name(step)
        path.write_bytes(b"x" + path.read_bytes()[1:])
    with pytest.raises(RefusedError, match=r"CHECKPOINT_NONE.*step 5: CHECKPOINT_SHA256"):
        _local.pick(source)
    run = _local.LocalRun("lost", -9, None, source, (), False)
    with pytest.raises(RefusedError, match="CHECKPOINT_SHA256"):
        run.checkpoint()


def test_a_file_that_breaks_the_decoder_otherwise_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    make_run(source, monkeypatch)
    real = _checkpoint.decode
    calls: list[int] = []

    def decode(data: bytes) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("something a malformed file raises")
        return real(data)

    monkeypatch.setattr(_checkpoint, "decode", decode)
    picked = _local.pick(source)
    assert picked["step"] == 3
    assert [(f["step"], f["code"]) for f in picked["fallbacks"]] == [(5, "CHECKPOINT_HEADER")]


def test_a_bypassing_call_inside_a_run_sets_all_three_labels(tmp_path: Path) -> None:
    """R7's gate item: the checkpoints' header, the `unverified` event (once) and the status."""
    run = toy.train.local({"steps": 6, "bypass": True}, run_dir=tmp_path / "bypassed")
    assert run.status == "completed"
    assert run.unverified is True
    fired = [e for e in run.events if e["type"] == "unverified"]
    assert len(fired) == 1
    assert fired[0]["unverified_bypass_count"] >= 1
    end = status_event(run)
    assert end["unverified"] is True
    assert end["unverified_bypass_count"] >= 1
    checkpoint = run.checkpoint()
    assert checkpoint is not None
    assert checkpoint.header["unverified"] is True
    assert checkpoint.header["unverified_bypass_count"] >= 1
    plain = toy.train.local({"steps": 2}, run_dir=tmp_path / "plain")  # a spawned child: 0
    assert plain.unverified is False
    assert status_event(plain)["unverified_bypass_count"] == 0


def test_event_lines_that_arent_events_are_kept_but_skipped(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []
    stream = io.BytesIO(b'{"seq": 1, "type": "start"}\nnot json\n[1]\n')
    _local._copy_events(stream, tmp_path / "events.jsonl", events)
    assert events == [{"seq": 1, "type": "start"}]
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 3
