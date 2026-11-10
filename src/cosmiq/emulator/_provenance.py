"""Unverified runs' provenance (Stage 6c-1, contracts C5): where an unverified emulator was
built, the warning and the log line a bypass leaves, and the process-wide count of calls that
bypassed a refusal, which Stage 7 reads (`unverified_bypass_count`).

There is no switch here: `unverified=` lives on the `Emulator` object only. The count is read
by the runtime's status and by nothing that decides whether a call runs.
"""

import logging
import os
import sys
import threading
import warnings
from typing import TYPE_CHECKING

import torch

import cosmiq
from cosmiq._errors import Hit, UnverifiedWarning

if TYPE_CHECKING:
    from cosmiq.emulator._api import Emulator

LOGGER = logging.getLogger("cosmiq.emulator")
"""Where an unverified emulator is logged, at WARNING: once when it's built, once whenever it's
unpickled (pickle, `torch.load` of a whole model, `copy.deepcopy`)."""

_BYPASSES = 0
"""Calls in this process that bypassed at least one refusal and passed their pre-run checks."""
_LOCK = threading.Lock()


def _relock() -> None:
    """A forked child inherits the count at the fork, and a fresh lock: the parent's may have
    been held by another thread at that moment (contracts m13)."""
    global _LOCK
    _LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):  # pragma: no branch (POSIX: Linux, macOS fork)
    os.register_at_fork(after_in_child=_relock)


def unverified_bypass_count() -> int:
    """How many calls in this process bypassed at least one refusal through an
    `Emulator(..., unverified=...)` and passed their pre-run checks. Monotonic; it can't be
    set or reset. A forked child starts from its parent's count at the fork, a spawned one
    from 0."""
    with _LOCK:
        return _BYPASSES


def record_bypass() -> None:
    global _BYPASSES
    with _LOCK:
        _BYPASSES += 1


_INSIDE = tuple(
    dict.fromkeys(
        os.path.join(path, "")
        for module in (cosmiq, torch)
        for root in (os.path.dirname(str(module.__file__)),)
        for path in (root, os.path.realpath(root))
    )
)
"""Frames under these directories (cosmiq's and torch's) aren't the user's."""


def _frames() -> int:
    """How many frames up from its caller's caller the first frame outside cosmiq and torch
    is: `warnings.warn`'s stacklevel there, less one."""
    frame = sys._getframe(2)
    level = 0
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_INSIDE):
        frame = frame.f_back
        level += 1
    return level


def site() -> str:
    """ "file:line" of the first frame outside cosmiq and torch (the user's call)."""
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_INSIDE):
        frame = frame.f_back
    return f"{frame.f_code.co_filename}:{frame.f_lineno}"


def built(emulator: "Emulator", how: str = "built") -> None:
    """The log line of an unverified emulator, at construction or when unpickled."""
    if emulator._unverified is not None:
        LOGGER.warning(
            "cosmiq.Emulator %s with unverified=%r (built at %s): its calls may bypass "
            "refusals, and no accuracy claim applies to a result that did",
            how,
            emulator._unverified,
            emulator._unverified_site,
        )


def bypassed(emulator: "Emulator", hits: tuple[Hit, ...]) -> str:
    """The point of record (contracts C5.2): a call through this emulator bypassed `hits` and
    passed its pre-run checks. Counts it, then warns at the user's frame; returns the reason
    for the report. Counted first, so a warning filter that raises still leaves the count."""
    reason = str(emulator._unverified)
    record_bypass()
    warning = UnverifiedWarning(hits=hits, reason=reason, site=str(emulator._unverified_site))
    warnings.warn(warning, stacklevel=2 + _frames())
    return reason
