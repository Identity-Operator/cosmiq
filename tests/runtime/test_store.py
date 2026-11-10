"""The local store and `LocalCommitter` (contracts R2.3, R2.4): write then rename, commit markers
written by the committer only, the latest 3 kept, orphans cleaned at a run's start, the test
hook, and the event stream's rules (R4.4)."""

import hashlib
import json
import os
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from cosmiq.runtime import _events, _store
from cosmiq.runtime._events import Events
from cosmiq.runtime._uploader import CommitRecord


def events_in(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def committer(tmp_path: Path) -> tuple[_store.LocalCommitter, Path, Path, int]:
    store = tmp_path / ".ckpt"
    store.mkdir()
    out = tmp_path / "events.out"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
    return _store.LocalCommitter(store, Events(fd)), store, out, fd


def saved(store: Path, step: int, data: bytes = b"checkpoint") -> tuple[Path, str]:
    return _store.save(store, step, data), hashlib.sha256(data).hexdigest()


def test_commits_are_markers_and_the_latest_three_are_kept(tmp_path: Path) -> None:
    uploader, store, out, fd = committer(tmp_path)
    try:
        for step in (4, 9, 14, 19):
            path, sha = saved(store, step, f"step {step}".encode())
            uploader.submit(step, path, sha, path.stat().st_size)
            assert uploader.wait_committed(step, 10.0)
        uploader.close(10.0)
    finally:
        os.close(fd)
    assert [r.step for r in uploader.committed()] == [9, 14, 19]
    assert sorted(p.name for p in store.iterdir()) == [
        "0000000009.ckpt",
        "0000000009.commit",
        "0000000014.ckpt",
        "0000000014.commit",
        "0000000019.ckpt",
        "0000000019.commit",
    ]
    marker = json.loads((store / "0000000019.commit").read_text())
    assert list(marker) == ["step", "sha256", "bytes"]
    assert marker["step"] == 19
    assert [e["step"] for e in events_in(out)] == [4, 9, 14, 19]
    assert {e["type"] for e in events_in(out)} == {"checkpoint_committed"}
    assert _store.markers(store) == list(uploader.committed())


def test_a_wrong_or_missing_file_is_not_committed(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    uploader, store, _, fd = committer(tmp_path)
    try:
        path, sha = saved(store, 1)
        uploader.submit(1, path, "0" * 64, path.stat().st_size)
        uploader.submit(2, store / "missing.ckpt", sha, 3)
        assert not uploader.wait_committed(1, 0.5)
        assert not uploader.wait_committed(2, 0.1)
        uploader.close(10.0)
    finally:
        os.close(fd)
    assert uploader.committed() == []
    err = capfd.readouterr().err
    assert "step 1 not committed" in err
    assert "step 2 not committed" in err


def test_a_marker_that_cant_be_written_is_not_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    uploader, store, _, fd = committer(tmp_path)

    def full(path: Path, data: bytes) -> None:
        raise OSError(28, "No space left on device")

    path, sha = saved(store, 1)
    monkeypatch.setattr(_store, "write_bytes", full)
    try:
        uploader.submit(1, path, sha, path.stat().st_size)
        uploader.close(10.0)
    finally:
        os.close(fd)
    assert uploader.committed() == []
    assert "No space left" in capfd.readouterr().err


def test_fail_next_commits_skips_the_next_saves_markers(tmp_path: Path) -> None:
    uploader, store, _, fd = committer(tmp_path)
    try:
        _store.fail_next_commits(1)
        for step in (0, 1):
            path, sha = saved(store, step)
            uploader.submit(step, path, sha, path.stat().st_size)
        assert uploader.wait_committed(1, 10.0)
        assert not uploader.wait_committed(0, 0.1)
        uploader.close(10.0)
    finally:
        os.close(fd)
        _store.fail_next_commits(0)
    assert [r.step for r in uploader.committed()] == [1]
    assert (store / "0000000000.ckpt").exists()
    assert not (store / "0000000000.commit").exists()


def test_a_run_starts_by_cleaning_orphans(tmp_path: Path) -> None:
    store = tmp_path / ".ckpt"
    store.mkdir()
    for name in ("0000000001.ckpt", "0000000001.commit", "0000000002.ckpt", "0000000003.ckpt.tmp"):
        (store / name).write_text("x")
    (store / "0000000004.commit.tmp").write_text("x")
    _store.cleanup(store)
    assert sorted(p.name for p in store.iterdir()) == ["0000000001.ckpt", "0000000001.commit"]


def test_only_well_formed_markers_count(tmp_path: Path) -> None:
    store = tmp_path / ".ckpt"
    assert _store.markers(store) == []
    store.mkdir()
    (store / "0000000005.commit").write_text(json.dumps({"step": 5, "sha256": "a", "bytes": 1}))
    (store / "0000000006.commit").write_text("not json")
    (store / "0000000007.commit").write_text(json.dumps({"step": 8, "sha256": "a", "bytes": 1}))
    (store / "0000000009.commit").write_text(json.dumps({"step": 9, "sha256": 1, "bytes": 1}))
    (store / "0000000010.commit").write_text(json.dumps([10]))
    (store / "0000000011.commit").write_text(json.dumps({"step": "11", "sha256": "a", "bytes": 1}))
    assert _store.markers(store) == [CommitRecord(5, "a", 1)]
    uploader = _store.LocalCommitter(store, Events(None))
    assert list(uploader.committed()) == [CommitRecord(5, "a", 1)]
    uploader.close(1.0)


# --- events (R4.4) -----------------------------------------------------------------------------


def test_events_are_lines_with_seq_in_order_from_many_threads(tmp_path: Path) -> None:
    out = tmp_path / "events.out"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
    events = Events(fd, clock=lambda: 1.25)

    def writer(name: str) -> None:
        for i in range(200):
            events.emit("probe", {"who": name, "i": i})

    threads = [threading.Thread(target=writer, args=(str(n),)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    os.close(fd)
    found = events_in(out)
    assert [e["seq"] for e in found] == list(range(1, 801))
    assert all(list(e)[:3] == ["seq", "t", "type"] and e["t"] == 1.25 for e in found)


def test_logs_are_flushed_by_the_flusher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_events, "LOG_PERIOD", 0.05)
    out = tmp_path / "events.out"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
    events = Events(fd)
    events.stop_flusher()  # never started: nothing to stop
    events.start_flusher()
    events.log({"step": 0})
    for _ in range(400):
        if out.read_text():
            break
        threading.Event().wait(0.01)
    events.log({"step": 1})
    events.stop_flusher()
    os.close(fd)
    found = events_in(out)
    assert [(e["type"], e["fields"]) for e in found] == [("log", {"step": 0}), ("log", {"step": 1})]
    nowhere = Events(None)
    nowhere.log({"step": 0})
    nowhere.emit("probe", {})
    nowhere.flush_logs()


def test_after_20000_events_the_rest_are_dropped_but_the_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_events, "MAX_EVENTS", 3)
    out = tmp_path / "events.out"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
    events = Events(fd)
    for i in range(6):
        events.emit("probe", {"i": i})
    events.emit("status", {"status": "completed"})
    os.close(fd)
    found = events_in(out)
    assert [e["type"] for e in found] == ["probe"] * 3 + ["events_dropped", "status"]
    assert events.dropped == 3
    assert found[3]["after"] == 3


def test_an_event_too_long_is_an_internal_error_and_a_gone_parent_ends_the_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read, write = os.pipe()
    events = Events(write)
    with pytest.raises(ValueError, match="internal"):
        events.emit("probe", {"text": "x" * 5000})
    os.close(read)
    events.emit("probe", {})  # EPIPE: the parent is gone
    events.emit("probe", {})  # nowhere now
    os.close(write)
    pieces: list[bytes] = []

    def cut_short(fd: int, data: bytes) -> int:  # 5 bytes a call: a pipe write cut short
        pieces.append(bytes(data[:5]))
        return min(5, len(data))

    monkeypatch.setattr(_events, "os", types.SimpleNamespace(write=cut_short))
    Events(99).emit("probe", {})
    assert b"".join(pieces).endswith(b"}\n")
