"""Where this process stands (contracts R2.6, R4.8, R7; 7b R2): inside a runtime or not, its run
directory, the checkpoint it resumes from, the emulator's bypass count, and the hook that
`cq.remote.session()` asks first.

A runtime's child process carries `COSMIQ_RUNTIME` (its kind: "local" for `train.local`, "box"
for a remote run on its box), `COSMIQ_RUNTIME_DIR` (its run directory) and, when it resumes,
`COSMIQ_RESUME` (the checkpoint the parent, or on a box the entry, picked and verified). Every
run the box's executor starts carries `COSMIQ_ON_BOX=1`, remote runs and Code Studio's alike."""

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


def bypass_count() -> int:
    """How many emulator calls in this process bypassed a refusal (Stage 6c's
    `cosmiq.emulator.unverified_bypass_count()`). The runtime's only reader of it (R7)."""
    from cosmiq.emulator import unverified_bypass_count  # lazily: the emulator is heavy

    return unverified_bypass_count()


def session_hook(target: str) -> "RemoteSession | None":
    """Asked first by `cq.remote.session(target)` (R4.8): a remote `emu:*` session inside a
    runtime is refused, since it would wait forever on the box's only run slot. None lets
    `session()` go on as usual."""
    if in_runtime() and isinstance(target, str) and target.startswith("emu:"):
        raise RefusedError(
            "RUNTIME_LOCAL_ONLY",
            f"cq.remote.session({target!r}) inside a runtime: run the emulator in this "
            "process instead (cq.Emulator(device=...)); a remote emu session would wait for "
            "the box this runtime already holds",
        )
    return None
