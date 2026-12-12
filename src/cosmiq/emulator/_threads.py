"""CPU intra-op threads chosen per call.

torch's default pool (every core) is slower than a few threads on the small GEMMs and
elementwise ops of a few atoms. Under `threads="auto"` the engine lowers torch's count for the
call by `TABLE`, keyed on S = 2^N·B, and restores it afterwards. It never raises a thread's
own count, and it acts only while nobody else has set one: not through `ENV`, not by a
`torch.set_num_threads` after `import cosmiq` in the thread that runs the call
(`cosmiq._threads_seen.AT_IMPORT`), not by `threads=k`. CUDA runs are left alone.

torch keeps its count per OS thread on its OpenMP builds (the Linux and macOS pip wheels among
them), so `applied` keeps its state per Python thread: a call sets its own thread's count,
calls nested in it on the same thread run at that count (and note nothing), and the outermost
one restores its thread's count when it returns or raises. Calls from several Python threads
at once each run at their own count, and each thread gets its own count back.

A new thread can start at the count last set in any thread (torch sets a thread's count
lazily, from that one), so a thread that starts while another holds a count of cosmiq's can
pick it up. `applied` counts such a thread as being at the count beneath the hold (what it
would have had), runs it from there and restores that count, so it isn't left at the borrowed
one. On builds where the
count is process-wide, the same bookkeeping leaves no count set once every call has left.

A gradient's backward pass runs after `evolve` returns, at torch's count, except a
checkpointed chunk's recompute (the front end's `_engine.repeat`), which goes through `evolve`
again and so runs at the count chosen for that chunk.
"""

import contextlib
import os
import threading
from collections.abc import Iterator
from typing import Literal

import torch

from cosmiq import _threads_seen

TABLE: tuple[tuple[int, int], ...] = ((10, 1), (11, 2), (12, 1))
"""(largest log2(2^N·B), threads), ascending: a call with S = 2^N·B amplitude-rows takes the
first entry whose bound is ≥ log2(S); beyond the last entry, torch's count is left as it is.
Measured on many-core CPUs: up to 2^12 amplitude-rows, fewer threads than torch's default were
as fast or faster."""
ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS")
"""A count set through any of these turns "auto" off (torch's count is left as it is)."""


def choose(
    n_atoms: int,
    batch: int,
    setting: int | Literal["auto", "torch"],
    device: torch.device,
    current: int | None = None,
) -> int | None:
    """The intra-op count for this call, or None to leave torch's alone: None on CUDA and for
    "torch"; k for an int k; for "auto", min(TABLE's entry, the current count), but None when
    any of ENV is set or the current count differs from AT_IMPORT. `current` is the calling
    thread's count to decide from (torch's own, `torch.get_num_threads()`, when None)."""
    if device.type != "cpu" or setting == "torch":
        return None
    if isinstance(setting, int):
        return setting
    if any(os.environ.get(name) for name in ENV):
        return None
    if current is None:
        current = torch.get_num_threads()
    if current != _threads_seen.AT_IMPORT:
        return None
    rows = (1 << n_atoms) * batch
    for bound, threads in TABLE:
        if rows <= 1 << bound:
            return min(threads, current)
    return None


class _Held(threading.local):
    """One Python thread's calls inside `applied`: how many, and its count before the
    outermost of them set one."""

    def __init__(self) -> None:
        self.depth = 0
        self.saved = 0


_HELD = _Held()
_LOCK = threading.Lock()
_HOLDS: dict[int, tuple[int, int]] = {}
"""Under `_LOCK`, by `threading.get_ident()`: (the count set, the count beneath it) for each
thread whose outermost call in `applied` set one."""


def _beneath(current: int) -> int | None:
    """The count beneath a hold of `current` in another thread, or None when no other thread
    holds `current`: a thread reading it then took it from that hold (torch's lazy start on
    OpenMP builds, or the one count of a process-wide build)."""
    me = threading.get_ident()
    for ident, (count, saved) in _HOLDS.items():
        if ident != me and count == current:
            return saved
    return None


@contextlib.contextmanager
def applied(
    n_atoms: int, batch: int, setting: int | Literal["auto", "torch"], device: torch.device
) -> Iterator[str | None]:
    """Sets `choose`'s count for the block on the calling thread and restores that thread's
    previous count in `finally` (after success and after an exception); yields the note, or
    None when nothing was set. Under "auto", a count equal to the thread's own sets nothing.

    Per Python thread: a CPU call that isn't "torch" and starts inside another on the same
    thread runs at that call's count and yields None; the outermost call restores the count.
    A thread whose count is one another thread's call set (it picked it up when it started)
    is treated as being at the count beneath: "auto" decides from that, the call runs at it
    when "auto" leaves the count alone, and it is what the thread gets back."""
    held = _HELD
    note: str | None = None
    if held.depth:
        joined = device.type == "cpu" and setting != "torch"
    else:
        joined = False
        if device.type == "cpu" and setting != "torch":
            with _LOCK:
                current = torch.get_num_threads()
                beneath = _beneath(current)
                previous = current if beneath is None else beneath
                threads = choose(n_atoms, batch, setting, device, previous)
                if beneath is not None and threads is None:
                    threads = previous  # "auto" leaves it: the thread's own count, not the hold's
                if threads is not None and (
                    beneath is not None or not (setting == "auto" and threads == previous)
                ):
                    joined = True
                    if setting != "auto":
                        note = f"threads: {threads} (threads={threads})"
                    elif threads != previous:
                        rows = (1 << n_atoms) * batch
                        note = (
                            f"threads: {threads} (cosmiq's choice for 2^N·B = {rows}; torch had"
                            f" {previous})"
                        )
                    held.saved = previous
                    _HOLDS[threading.get_ident()] = (threads, previous)
                    torch.set_num_threads(threads)
    if joined:
        held.depth += 1
    try:
        yield note
    finally:
        if joined:
            held.depth -= 1
            if not held.depth:
                with _LOCK:
                    _HOLDS.pop(threading.get_ident(), None)
                    torch.set_num_threads(held.saved)
