"""The exit fixtures' test hooks (contracts R6, M4), in the fixtures, not the library.

- `cfg["marker_at"] = k`, `cfg["marker_when"]`: at step k ("body": in step k's body;
  "after_save": in step k + 1's body, after boundary k's save; and, for the toy only,
  "before_steps" / "after_steps": before `steps()` / after the loop), write
  `<run_dir>/marker-<k>` with this pid, then poll up to 30 s for the test's signal.
- `cfg["fail_commits_at"] = k`: `_store.fail_next_commits(1)` before boundary k.
- `cfg["audit"]`: E2-L's audit hook over the loop; `<run_dir>/audit.json` holds what it saw.
- `cfg["f3"]`: the time a stop reaches its boundary, in `<run_dir>/boundary.json` (F3, A1.4).
- `cfg["digest_out"]`: the final state's digests, written there (E1e's plain run).
- Inside a runtime, `<run_dir>/restored.json` holds the state's digests right after `steps()`
  returned, so after any restore.

For the remote runtime (7b, Part A R5 and R6):
- `cfg["digest_at_start"]`: at the start of the first step's body (after any restore), one `log`
  event `{"digest_at_start": {"step", "state_sha256", "rng_sha256"}}` and
  `<run_dir>/digest_at_start.json`, so a resume's restored state can be checked against the
  `checkpoint_saved` event of its step;
- `cfg["audit_net"]`: E2 (i)'s socket audit over the loop, counted by thread name (the training
  thread, `cosmiq-uploader`, `cosmiq-events`, ...), in `<run_dir>/audit_net.json` and the result;
- `cfg["hold_commit_at"] = k`: the uploader stops between step k's PUT and its commit
  (`_box.hold_commit_at`), for E1c (ii).

On a box, the marker waits 120 s for the stop, not 30 s (7b audit m10): a stop there takes a
heartbeat (up to 10 s) plus the network."""

import contextlib
import json
import os
import socket
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from cosmiq.runtime import _checkpoint, _env, _steps, _store

POLL = 30.0
BOX_POLL = 120.0
AUDITED = frozenset(
    {"socket.__new__", "socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg"}
)


def write(path: Path, doc: object) -> None:
    """A JSON file, whole (written beside it, then renamed)."""
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(doc), encoding="utf-8")
    os.replace(temporary, path)


def digests(state: Mapping[str, object]) -> dict[str, str]:
    """The sha256 of the state's and the global generators' encodings, as a save records them."""
    return {
        "state_sha256": _checkpoint.digest(_checkpoint.trees(state)),
        "rng_sha256": _checkpoint.digest(_checkpoint.capture_rng(), "rng"),
    }


def marker(k: int) -> None:
    """Write `marker-<k>` with this pid, then wait (30 s at most) for a stop to be asked for; a
    SIGKILL ends the wait with the process, a SIGINT outside the window with an interrupt."""
    directory = _env.runtime_dir()
    if directory is None:
        return
    write(directory / f"marker-{k}", {"pid": os.getpid(), "t": time.time()})
    deadline = time.monotonic() + (BOX_POLL if _env.in_box() else POLL)
    while time.monotonic() < deadline and not _steps.stop_requested():
        time.sleep(0.002)


def point(cfg: Mapping[str, Any], when: str) -> None:
    """A marker outside the loop ("before_steps", "after_steps")."""
    if cfg.get("marker_when") == when:
        marker(int(cfg["marker_at"]))


def body(cfg: Mapping[str, Any], step: int) -> None:
    """At the start of step `step`'s body."""
    if cfg.get("fail_commits_at") == step:
        _store.fail_next_commits(1)
    k = cfg.get("marker_at")
    if not isinstance(k, int):
        return
    when = cfg.get("marker_when")
    if (when == "body" and step == k) or (when == "after_save" and step == k + 1):
        marker(k)


def end_of_body(cfg: Mapping[str, Any], step: int) -> None:
    """At the end of step `step`'s body: F3's boundary time, once a stop was asked for."""
    directory = _env.runtime_dir()
    if not cfg.get("f3") or directory is None or (directory / "boundary.json").exists():
        return
    if _steps.stop_requested():
        write(directory / "boundary.json", {"step": step, "t": time.time()})


def restored(state: Mapping[str, object]) -> None:
    """Right after `steps()` returned: the (restored) state's digests."""
    directory = _env.runtime_dir()
    if directory is not None:
        write(directory / "restored.json", {"pid": os.getpid(), **digests(state)})


def final(cfg: Mapping[str, Any], state: Mapping[str, object]) -> None:
    """After the loop: the final state's digests, when the cfg asks for them."""
    out = cfg.get("digest_out")
    if isinstance(out, str):
        write(Path(out), digests(state))


class _Audit:
    def __init__(self) -> None:
        self.active = False
        self.seen: list[str] = []
        self.main = threading.main_thread()

    def hook(self, name: str, args: tuple[Any, ...]) -> None:
        if self.active and name in AUDITED and threading.current_thread() is self.main:
            self.seen.append(name)


@contextlib.contextmanager
def audit(cfg: Mapping[str, Any]) -> Iterator[None]:
    """E2-L: socket audit events from this (the training) thread while the loop runs."""
    if not cfg.get("audit"):
        yield
        return
    watcher = _Audit()
    sys.addaudithook(watcher.hook)
    watcher.active = True
    try:
        yield
    finally:
        watcher.active = False
        directory = _env.runtime_dir()
        if directory is not None:
            write(directory / "audit.json", {"events": len(watcher.seen), "names": watcher.seen})


def start_digest(
    cfg: Mapping[str, Any], state: Mapping[str, object], step: int, first: int
) -> None:
    """At the start of the first step's body: the state's digests, after any restore (R5)."""
    if not cfg.get("digest_at_start") or step != first:
        return
    from cosmiq.runtime import log

    found = {"step": step, **digests(state)}
    log(digest_at_start=found)
    directory = _env.runtime_dir()
    if directory is not None:
        write(directory / "digest_at_start.json", found)


class _NetAudit:
    def __init__(self) -> None:
        self.active = False
        self.seen: dict[str, int] = {}
        self.lock = threading.Lock()

    def hook(self, name: str, args: tuple[Any, ...]) -> None:
        if self.active and name in AUDITED:
            thread = threading.current_thread()
            who = "main" if thread is threading.main_thread() else thread.name
            with self.lock:
                self.seen[who] = self.seen.get(who, 0) + 1


@contextlib.contextmanager
def audit_net(cfg: Mapping[str, Any], out: dict[str, Any]) -> Iterator[None]:
    """E2 (i): socket audit events over the loop, by thread name; `out["audit_net"]` gets them."""
    if not cfg.get("audit_net"):
        yield
        return
    watcher = _NetAudit()
    sys.addaudithook(watcher.hook)
    watcher.active = True
    try:
        yield
    finally:
        watcher.active = False
        with watcher.lock:
            out["audit_net"] = dict(watcher.seen)
        directory = _env.runtime_dir()
        if directory is not None:
            write(directory / "audit_net.json", out["audit_net"])


def hold_commit(cfg: Mapping[str, Any]) -> None:
    """E1c (ii): the uploader holds step k's commit (a box run only)."""
    k = cfg.get("hold_commit_at")
    if isinstance(k, int) and _env.in_box():
        from cosmiq.runtime import _box

        _box.hold_commit_at(k)


def bypass(cfg: Mapping[str, Any], step: int) -> None:
    """R7's gate item: in step 0, one emulator call past a refusal, through `unverified=` (a
    blockade chain of 10, a length the blockade mode wasn't tested at)."""
    if not cfg.get("bypass") or step != 0:
        return
    import cosmiq as cq
    from cosmiq.devices import get
    from cosmiq.emulator import _blockade_envelope as envelope
    from cosmiq.emulator import density

    omega, delta = envelope.OMEGA_MAX, envelope.DELTA_MAX
    drive = cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [0.0, omega, omega, 0.0]), cq.pwl([0.0, 4.0], [-40.0, delta])
    )
    schedule = cq.Schedule.from_drive(cq.Register.chain(10, 4.8), cq.Drive(drive))
    emulator = cq.Emulator(space="blockade", unverified="R7's gate item")
    emulator.run(schedule, spec=get("cosmiq-ref-1"), observables=[density()])


def probe(cfg: Mapping[str, Any], step: int) -> None:
    """E2-L's control: one socket made in the window, which the hook must see."""
    if cfg.get("audit_probe") and step == 0:
        socket.socket().close()
