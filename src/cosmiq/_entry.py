"""The job process's first line of defence (Stage 5a audit, vQPU F6): `python -m
cosmiq.remote._worker` imports `cosmiq` (and with it torch, about two seconds) before the
worker's own code runs, so a SIGINT in that window used to end it with a traceback or not at
all. `guard()` runs as this module is imported, first in `cosmiq/__init__.py`: in that process
only, a SIGINT before the
worker takes over exits at once with 130, as one during a job does. It touches nothing in any
other process."""

import itertools
import os
import signal
import sys
from collections.abc import Sequence

WORKER = "cosmiq.remote._worker"


def guard(argv: Sequence[str] | None = None) -> bool:
    """Install the early SIGINT exit when this process is `python -m cosmiq.remote._worker`
    (`sys.orig_argv`); True when it did. `_worker.main` hands SIGINT back to Python's
    KeyboardInterrupt when it starts."""
    found = list(sys.orig_argv if argv is None else argv)
    if not any(a == "-m" and b == WORKER for a, b in itertools.pairwise(found)):
        return False
    signal.signal(signal.SIGINT, _exit)
    return True


def _exit(signum: int, frame: object) -> None:  # pragma: no cover (in the process: test_worker)
    os._exit(130)


guard()
