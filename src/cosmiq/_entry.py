"""The job process's first line of defence (Stage 5a audit, vQPU F6): `python -m
cosmiq.remote._worker` imports `cosmiq` (and with it torch, about two seconds) before the
worker's own code runs, so a SIGINT in that window used to end it with a traceback or not at
all. `guard()` runs as this module is imported, first in `cosmiq/__init__.py`: in that process
only, a SIGINT before the
worker takes over exits at once with 130, as one during a job does. In a runtime's child,
`python -m cosmiq.runtime._entry`, an early SIGINT is held instead, and the entry then asks the
run to stop (so it ends `stopped`, with a status). It touches nothing in any other process."""

import itertools
import os
import signal
import sys
from collections.abc import Sequence

WORKER = "cosmiq.remote._worker"
RUNTIME = "cosmiq.runtime._entry"

held: list[int] = []
"""The SIGINTs a runtime's child got before its entry took over."""


def guard(argv: Sequence[str] | None = None) -> bool:
    """Install the early SIGINT exit when this process is `python -m cosmiq.remote._worker`, or
    the early hold when it's `python -m cosmiq.runtime._entry` (`sys.orig_argv`); True when it
    did. Each hands SIGINT over to its own handler when its `main` starts."""
    found = list(sys.orig_argv if argv is None else argv)
    modules = {b for a, b in itertools.pairwise(found) if a == "-m"}
    if WORKER in modules:
        signal.signal(signal.SIGINT, _exit)
        return True
    if RUNTIME in modules:
        signal.signal(signal.SIGINT, _hold)
        return True
    return False


def _exit(signum: int, frame: object) -> None:  # pragma: no cover (in the process: test_worker)
    os._exit(130)


def _hold(signum: int, frame: object) -> None:
    held.append(signum)


guard()
