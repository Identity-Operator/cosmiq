"""`cq.runtime.steps()` and `log()` in this process (contracts R2.1, R2.2, R2.5, R2.6's restore,
R7, A1.5): the boundaries, the saves, SIGINT's state machine, the restore and its refusals."""

import hashlib
import itertools
import json
import logging
import os
import random
import shutil
import signal
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq.runtime import (
    RefusedError,
    Stopped,
    _checkpoint,
    _context,
    _env,
    _steps,
    _store,
    log,
    steps,
)

from ._helpers import inside


def make_state() -> dict[str, Any]:
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 2, dtype=torch.float64)
    return {
        "model": model,
        "opt": torch.optim.Adam(model.parameters(), lr=0.1),
        "gen": torch.Generator().manual_seed(1),
        "np": np.random.default_rng(2),
        "d": {"seen": [0]},
        "l": [1],
        "t": torch.zeros(2),
        "a": np.zeros(2),
    }


def body(state: dict[str, Any], step: int) -> None:
    state["opt"].zero_grad()
    noise = torch.randn(4, 2, dtype=torch.float64) + torch.rand(1, generator=state["gen"]).item()
    loss = state["model"](noise + random.random() + np.random.random() + state["np"].random()).sum()  # noqa: S311
    loss.backward()
    state["opt"].step()
    state["t"].add_(1.0)
    state["a"] += 1
    state["l"].append(step)
    state["d"]["seen"].append(step)


def digests(state: dict[str, Any]) -> tuple[str, str]:
    return (
        _checkpoint.digest(_checkpoint.trees(state)),
        _checkpoint.digest(_checkpoint.capture_rng(), "rng"),
    )


def test_outside_a_runtime_steps_is_range_after_its_checks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    state = make_state()
    assert list(steps(3, state=state, save_every=1)) == [0, 1, 2]
    assert list(steps(1, state={}, save_every=5)) == [0]  # again: no STEPS_ONCE outside
    cases: list[tuple[Any, Any, Any]] = [
        (0, 1, {}),
        (True, 1, {}),
        (2, 0, {}),
        (2, 1.5, {}),
        (2, 1, []),
        (2, 1, {1: torch.zeros(1)}),
    ]
    for total, every, value in cases:
        with pytest.raises(cq.FormatError):
            steps(total, state=value, save_every=every)
    with pytest.raises(RefusedError, match="CHECKPOINT_TYPE"):
        steps(2, state={"bad": [object()]}, save_every=1)
    with caplog.at_level(logging.INFO, logger="cosmiq.runtime"):
        log(step=0, loss=0.5)
    assert '{"step":0,"loss":0.5}' in caplog.text
    assert not _steps.stop_requested()


def test_the_trial_encode_checks_nesting_and_size() -> None:
    deep: dict[str, Any] = {}
    here = deep
    for _ in range(21):  # 22 nested dicts in a state value: past 64 levels of JSON
        here["d"] = {}
        here = here["d"]
    with pytest.raises(RefusedError, match=r"CHECKPOINT_TYPE.*64 levels"):
        steps(1, state={"deep": deep}, save_every=1)
    with pytest.raises(RefusedError, match="CHECKPOINT_TOO_LARGE"):
        steps(1, state={"big": torch.zeros(33 * 2**20, dtype=torch.uint8)}, save_every=1)


def test_log_takes_json_only_and_at_most_4_kib() -> None:
    with pytest.raises(RefusedError, match="NOT_JSON"):
        log(loss=torch.tensor(1.0))
    with pytest.raises(RefusedError, match="NOT_JSON"):
        log(loss=float("nan"))
    with pytest.raises(RefusedError, match="TOO_LARGE"):
        log(text="x" * 4100)
    log(text="x" * 3900)


def test_inside_it_saves_at_each_boundary_and_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with inside(tmp_path, monkeypatch) as here:
        state = make_state()
        for step in steps(7, state=state, save_every=3):
            body(state, step)
            log(step=step)
        here.process.close(10.0)
        with pytest.raises(RefusedError, match="STEPS_ONCE"):
            steps(1, state=state, save_every=1)
        saves = here.of("checkpoint_saved")
        assert [e["step"] for e in saves] == [2, 5, 6]
        assert [e["step"] for e in here.of("checkpoint_committed")] == [2, 5, 6]
        assert [e["fields"]["step"] for e in here.of("log")] == list(range(7))
        last = saves[-1]
        assert (last["state_sha256"], last["rng_sha256"]) == digests(state)
        data = (tmp_path / ".ckpt" / "0000000006.ckpt").read_bytes()
        assert hashlib.sha256(data).hexdigest() == last["sha256"]
        assert len(data) == last["bytes"]
        loaded = cq.runtime.load_checkpoint(data)
        assert loaded.header["step"] == 6
        assert loaded.header["unverified"] is False
        assert _checkpoint.digest(loaded.state) == last["state_sha256"]
        assert here.of("unverified") == []
        assert here.of("slow_step") == []
        assert here.process.last_save == 6


def test_a_save_changes_no_generator_or_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with inside(tmp_path, monkeypatch):
        state = make_state()
        before: list[tuple[str, str]] = []
        after: list[tuple[str, str]] = []
        for step in steps(4, state=state, save_every=1):
            after.append(digests(state))  # after the save at the previous boundary
            body(state, step)
            before.append(digests(state))  # before this boundary's save
        assert before[:-1] == after[1:]


def signalled(state: dict[str, Any], at: int, signals: int) -> None:
    """A loop of 50 steps (saves every 10) that sends itself `signals` SIGINTs in step `at`."""
    for step in steps(50, state=state, save_every=10):
        body(state, step)
        if step == at:
            for _ in range(signals):
                os.kill(os.getpid(), signal.SIGINT)
            threading.Event().wait(0.5 if signals > 1 else 0.0)


def test_a_first_sigint_stops_at_the_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = signal.getsignal(signal.SIGINT)
    with inside(tmp_path, monkeypatch) as here:
        with pytest.raises(Stopped) as caught:
            signalled(make_state(), 3, 1)
        assert _steps.stop_requested()
        assert (caught.value.step, caught.value.committed) == (3, True)
        assert caught.value.sha256 == here.of("checkpoint_saved")[-1]["sha256"]
        assert isinstance(caught.value, KeyboardInterrupt)
        assert "after step 3" in str(caught.value)
    assert signal.getsignal(signal.SIGINT) is original


def test_a_second_sigint_interrupts_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = signal.getsignal(signal.SIGINT)
    with inside(tmp_path, monkeypatch) as here:
        with pytest.raises(KeyboardInterrupt) as caught:
            signalled(make_state(), 2, 2)
        assert not isinstance(caught.value, Stopped)
        assert here.of("checkpoint_saved") == []
    assert signal.getsignal(signal.SIGINT) is original


def test_a_stop_whose_commit_doesnt_come_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_steps, "STOP_WAIT", 0.2)
    with inside(tmp_path, monkeypatch):
        _store.fail_next_commits(1)
        with pytest.raises(Stopped) as caught:
            signalled(make_state(), 0, 1)
        assert (caught.value.step, caught.value.committed) == (0, False)


def test_off_the_main_thread_no_handler_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = signal.getsignal(signal.SIGINT)
    seen: list[object] = []
    with inside(tmp_path, monkeypatch):
        state = make_state()

        def loop() -> None:
            for step in steps(2, state=state, save_every=1):
                seen.append(signal.getsignal(signal.SIGINT))
                body(state, step)

        thread = threading.Thread(target=loop)
        thread.start()
        thread.join()
    assert seen == [original, original]


def test_a_slow_step_is_reported_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = itertools.chain([0.0, 61.5, 100.0, 200.0], itertools.count(1000.0, 1.0))
    monkeypatch.setattr(_steps, "clock", lambda: next(ticks))
    with inside(tmp_path, monkeypatch) as here:
        state = make_state()
        for step in steps(3, state=state, save_every=10):
            body(state, step)
        here.process.close(10.0)
        assert [(e["step"], e["seconds"], e["limit"]) for e in here.of("slow_step")] == [
            (0, 61.5, 60.0)
        ]


def test_a_bypass_marks_the_checkpoint_and_one_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with inside(tmp_path, monkeypatch, bypasses=2) as here:
        state = make_state()
        for step in steps(4, state=state, save_every=2):
            body(state, step)
        here.process.close(10.0)
        assert [e["unverified_bypass_count"] for e in here.of("unverified")] == [2]
        loaded = cq.runtime.load_checkpoint(tmp_path / ".ckpt" / "0000000003.ckpt")
        assert loaded.header["unverified"] is True
        assert loaded.header["unverified_bypass_count"] == 2


def run_to_end(run_dir: Path, monkeypatch: pytest.MonkeyPatch, total: int) -> tuple[str, str]:
    with inside(run_dir, monkeypatch):
        state = make_state()
        for step in steps(total, state=state, save_every=2):
            body(state, step)
        return digests(state)


def prepare_resume(source: Path, step: int, target: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = source / ".ckpt" / f"{step:010d}.ckpt"
    shutil.copyfile(checkpoint, target / "resume.ckpt")
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (target / "resume.json").write_text(
        json.dumps({"from": str(source), "step": step, "sha256": sha})
    )
    monkeypatch.setenv(_env.RESUME, str(target / "resume.ckpt"))


@pytest.fixture
def first_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, tuple[str, str]]:
    source = tmp_path / "a"
    source.mkdir()
    return source, run_to_end(source, monkeypatch, 6)


def test_a_resume_restores_everything_and_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_run: tuple[Path, tuple[str, str]]
) -> None:
    source, reference = first_run
    target = tmp_path / "b"
    target.mkdir()
    with inside(target, monkeypatch):
        prepare_resume(source, 3, target, monkeypatch)
        random.seed(99)  # anything: the restore sets every generator back
        state = make_state()
        loop = steps(6, state=state, save_every=2)
        assert torch.equal(state["t"], torch.full((2,), 4.0))
        assert state["l"] == [1, 0, 1, 2, 3]
        done = []
        for step in loop:
            done.append(step)
            body(state, step)
        assert done == [4, 5]
        assert digests(state) == reference


def test_a_resume_past_the_end_runs_no_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_run: tuple[Path, tuple[str, str]]
) -> None:
    source, _ = first_run
    target = tmp_path / "b"
    target.mkdir()
    with inside(target, monkeypatch):
        prepare_resume(source, 5, target, monkeypatch)
        assert list(steps(6, state=make_state(), save_every=2)) == []


def test_a_resume_checks_the_sha256_the_parent_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_run: tuple[Path, tuple[str, str]]
) -> None:
    source, _ = first_run
    for broken in ("wrong", "missing"):
        target = tmp_path / broken
        target.mkdir()
        with inside(target, monkeypatch):
            prepare_resume(source, 3, target, monkeypatch)
            if broken == "wrong":
                (target / "resume.json").write_text(json.dumps({"sha256": "0" * 64}))
            else:
                (target / "resume.json").unlink()
            with pytest.raises(RefusedError, match="CHECKPOINT_SHA256"):
                steps(6, state=make_state(), save_every=2)


def _mismatches() -> Iterator[tuple[str, object]]:
    yield "model", torch.nn.Linear(3, 3)  # load_state_dict refuses it
    yield "model", torch.Generator()
    yield "opt", torch.Generator()
    yield "gen", {"a": 1}
    yield "gen", torch.nn.Linear(2, 2)  # a module, where the checkpoint holds a generator
    yield "np", np.random.Generator(np.random.MT19937(1))
    yield "np", {"a": 1}
    yield "d", [1]
    yield "l", {"a": 1}
    yield "t", torch.zeros(3)
    yield "t", [1]
    yield "a", np.zeros(2, dtype=np.int64)
    yield "a", [1]


@pytest.mark.parametrize(("key", "value"), list(_mismatches()), ids=lambda x: str(x)[:20])
def test_a_state_that_doesnt_fit_the_checkpoint_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_run: tuple[Path, tuple[str, str]],
    key: str,
    value: object,
) -> None:
    source, _ = first_run
    target = tmp_path / "b"
    target.mkdir()
    with inside(target, monkeypatch):
        prepare_resume(source, 3, target, monkeypatch)
        state = make_state()
        state[key] = value
        with pytest.raises(RefusedError, match="RESUME_MISMATCH"):
            steps(6, state=state, save_every=2)


def test_a_resume_with_other_keys_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_run: tuple[Path, tuple[str, str]]
) -> None:
    source, _ = first_run
    target = tmp_path / "b"
    target.mkdir()
    with inside(target, monkeypatch):
        prepare_resume(source, 3, target, monkeypatch)
        state = make_state()
        del state["l"]
        with pytest.raises(RefusedError, match=r"RESUME_MISMATCH.*'l'"):
            steps(6, state=state, save_every=2)


def test_without_the_entry_a_runtime_process_is_made_on_first_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="internal"):
        _context.current()
    monkeypatch.setenv(_env.RUNTIME, "local")
    monkeypatch.setenv(_env.RUNTIME_DIR, str(tmp_path))
    monkeypatch.setattr(_env, "bypass_count", lambda: 0)
    try:
        state = make_state()
        for step in steps(2, state=state, save_every=1):
            body(state, step)
            log(step=step)  # its events go nowhere
        process = _context.current()
        assert process.uploader.wait_committed(1, 10.0)
        assert process.events.dropped == 0
    finally:
        _context.current().close(10.0)
        _context.reset()
