"""The job process's first line of defence (Stage 5a audit, vQPU F6): `python -m
cosmiq.remote._worker` imports `cosmiq` (and with it torch, about two seconds) before the
worker's own code runs, so a SIGINT in that window used to end it with a traceback or not at
all. `guard()` runs as this module is imported, first in `cosmiq/__init__.py`: in that process
only, a SIGINT before the
worker takes over exits at once with 130, as one during a job does. In a runtime's child,
`python -m cosmiq.runtime._entry`, an early SIGINT is held instead, and the entry then asks the
run to stop (so it ends `stopped`, with a status). A remote run's process on the box (Stage 7b:
the executor's generated entry file, `import cosmiq.runtime._box as _b; _b.boot()`) holds it the
same way, keyed on `COSMIQ_RUNTIME_BOOT=1` in its environment, which the guard deletes at once,
so the run's own child processes never hold. The executor starts that process with SIGINT
blocked in its signal mask (7b L23): a SIGINT sent while the interpreter starts (say, during
`site`'s import, before any cosmiq code) stays pending, and the guard unblocks it only after
the hold is in place, so it is held, never lost and never a fatal error. It touches nothing in
any other process."""

import itertools
import os
import signal
import sys
import time
from collections.abc import MutableMapping, Sequence

WORKER = "cosmiq.remote._worker"
RUNTIME = "cosmiq.runtime._entry"
BOOT = "COSMIQ_RUNTIME_BOOT"
"""Set (to "1") by the box's executor for a remote run's process only (7b contracts R1, R2)."""

held: list[int] = []
"""The SIGINTs a runtime's child got before its entry took over."""
held_at: list[float] = []
"""When each came (`time.monotonic()`): a remote run's end budget counts from the first."""


def guard(
    argv: Sequence[str] | None = None, environ: MutableMapping[str, str] | None = None
) -> bool:
    """Install the early SIGINT exit when this process is `python -m cosmiq.remote._worker`, or
    the early hold when it's `python -m cosmiq.runtime._entry` (`sys.orig_argv`) or a remote
    run's (`COSMIQ_RUNTIME_BOOT=1`, deleted from the environment here, and SIGINT then unblocked:
    L23); True when it did. Each hands SIGINT over to its own handler when its `main` starts."""
    found = list(sys.orig_argv if argv is None else argv)
    boot = (os.environ if environ is None else environ).pop(BOOT, None) == "1"
    modules = {b for a, b in itertools.pairwise(found) if a == "-m"}
    if WORKER in modules:
        signal.signal(signal.SIGINT, _exit)
        return True
    if RUNTIME in modules or boot:
        signal.signal(signal.SIGINT, _hold)
        if boot:  # L23: then, and only then, a SIGINT pending since the start arrives, at the hold
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
        return True
    return False


def _exit(signum: int, frame: object) -> None:  # pragma: no cover (in the process: test_worker)
    os._exit(130)


def _hold(signum: int, frame: object) -> None:
    held.append(signum)
    held_at.append(time.monotonic())


guard()
