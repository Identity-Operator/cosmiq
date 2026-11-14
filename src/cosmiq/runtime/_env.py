"""Where this process stands (contracts R2.6, R4.8, R7; 7b R2; 7a-2 H1): inside a runtime or not,
its run directory, the checkpoint it resumes from, the target it rehearses, the emulator's bypass
count, and the hook that `cq.remote.session()` asks first.

A runtime's child process carries `COSMIQ_RUNTIME` (its kind: "local" for `train.local`, "box"
for a remote run on its box), `COSMIQ_RUNTIME_DIR` (its run directory) and, when it resumes,
`COSMIQ_RESUME` (the checkpoint the parent, or on a box the entry, picked and verified). A
rehearsal's child also carries `COSMIQ_REHEARSE` (the `vqpu:*` target) and
`COSMIQ_REHEARSE_SEED` (its root seed). Every run the box's executor starts carries
`COSMIQ_ON_BOX=1`, remote runs and Code Studio's alike."""

import os
from pathlib import Path
from typing import TYPE_CHECKING

from cosmiq.runtime._errors import RefusedError

if TYPE_CHECKING:
    from cosmiq.remote import RemoteSession

RUNTIME = "COSMIQ_RUNTIME"
RUNTIME_DIR = "COSMIQ_RUNTIME_DIR"
RESUME = "COSMIQ_RESUME"
ON_BOX = "COSMIQ_ON_BOX"
REHEARSE = "COSMIQ_REHEARSE"
"""The target a rehearsal's child rehearses; every inherited `COSMIQ_REHEARSE*` name is dropped
from a child's environment (7a-2 H1)."""
REHEARSE_SEED = "COSMIQ_REHEARSE_SEED"
SNAPSHOT_FILE = "rehearsal-snapshot.json"
"""The snapshot a rehearsal runs under, in its run directory (7a-2 H2)."""
LOCAL = "local"
"""`COSMIQ_RUNTIME`'s value in `train.local`'s child."""
BOX = "box"
"""`COSMIQ_RUNTIME`'s value in a remote run's process on its box (7b)."""


def in_runtime() -> bool:
    """True inside a runtime's process (`COSMIQ_RUNTIME` is set)."""
    return bool(os.environ.get(RUNTIME))


def in_box() -> bool:
    """True in a remote run's process on its box (`COSMIQ_RUNTIME=box`)."""
    return os.environ.get(RUNTIME) == BOX


def on_a_box() -> bool:
    """True inside a runtime, or in any run the box's executor started (`COSMIQ_ON_BOX=1`):
    where `submit` and a resume are refused (ALREADY_ON_A_BOX)."""
    return in_runtime() or os.environ.get(ON_BOX) == "1"


def runtime_dir() -> Path | None:
    """The run directory when this process is a runtime's, else None: `steps()` then only
    counts."""
    value = os.environ.get(RUNTIME_DIR)
    if not in_runtime() or not value:
        return None
    return Path(value)


def resume_checkpoint() -> Path | None:
    """The checkpoint this run resumes from (`COSMIQ_RESUME`), or None when it's unset."""
    value = os.environ.get(RESUME)
    return Path(value) if value else None


def rehearsed_target() -> str | None:
    """The target this process rehearses (7a-2 H1.4), or None. A rehearsal is a local runtime
    (`COSMIQ_RUNTIME=local`) with its run directory and `COSMIQ_REHEARSE` (which `train.local`
    sets only for one), so a `COSMIQ_REHEARSE` left in a shell turns nothing into a rehearsal.
    REHEARSAL_SNAPSHOT when its snapshot file is gone: never a real session in its place."""
    target = os.environ.get(REHEARSE)
    directory = runtime_dir()
    if os.environ.get(RUNTIME) != LOCAL or directory is None or not target:
        return None
    if not (directory / SNAPSHOT_FILE).is_file():
        raise RefusedError(
            "REHEARSAL_SNAPSHOT",
            f"this rehearsal's snapshot file ({directory / SNAPSHOT_FILE}) is gone: a rehearsal "
            "never opens a real session in its place",
        )
    return target


def bypass_count() -> int:
    """How many emulator calls in this process bypassed a refusal (Stage 6c's
    `cosmiq.emulator.unverified_bypass_count()`). The runtime's only reader of it (R7)."""
    from cosmiq.emulator import unverified_bypass_count  # lazily: the emulator is heavy

    return unverified_bypass_count()


def session_hook(target: str, *, keep: bool = False) -> "RemoteSession | None":
    """Asked first by `cq.remote.session(target, keep=...)` (R4.8): a remote `emu:*` session
    inside a runtime is refused, since it would wait forever on the box's only run slot. In a
    rehearsal (7a-2), its `vqpu:*` target opens a `RehearsalSession` (`keep` as a real one's),
    and another `vqpu:*` target is REHEARSAL_TARGET. None lets `session()` go on as usual."""
    if in_runtime() and isinstance(target, str) and target.startswith("emu:"):
        raise RefusedError(
            "RUNTIME_LOCAL_ONLY",
            f"cq.remote.session({target!r}) inside a runtime: run the emulator in this "
            "process instead (cq.Emulator(device=...)); a remote emu session would wait for "
            "the box this runtime already holds",
        )
    rehearsed = rehearsed_target()
    if rehearsed is None:
        return None
    from cosmiq.runtime import _rehearse  # lazily: it imports cosmiq.remote, which imports this

    return _rehearse.hooked(target, rehearsed, keep=keep)
