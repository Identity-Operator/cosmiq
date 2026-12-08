"""CPU intra-op threads chosen per call (0.2.0 C1-e, contracts §2.6).

torch's default pool (every core) is slower than a few threads on the small GEMMs and
elementwise ops of a few atoms (bench/v0.2.0/calib/CALIB.md). Under `threads="auto"` the
engine lowers torch's count for the call by `TABLE`, keyed on S = 2^N·B, and restores it
afterwards. It never raises the count, and it acts only while nobody else has
set one: not through `ENV`, not by a `torch.set_num_threads` after `import cosmiq`
(`cosmiq._threads_seen.AT_IMPORT`), not by `threads=k`. CUDA runs are left alone.

The count is process-wide, so `applied` holds it under a module lock with a depth count: the
first call to set a count saves torch's, a call from another Python thread that starts while
one is held runs at the held count (and notes nothing), and the last one to leave restores the
saved count. Calls from several Python threads at once therefore run at whichever count the
first of them set, for "auto" and an int `threads=k` alike (`threads="torch"` stays out of it,
but runs at the held count too). A gradient's backward pass runs after `evolve` returns, at
torch's count, except a checkpointed chunk's recompute (the front end's `_engine.repeat`),
which goes through `evolve` again and so runs at the count chosen for that chunk.
"""

import contextlib
import os
import threading
from collections.abc import Iterator
from typing import Literal

import torch

from cosmiq import _threads_seen

TABLE: tuple[tuple[int, int], ...] = ((10, 1), (11, 2), (12, 8))
"""(largest log2(2^N·B), threads), ascending: a call with S = 2^N·B amplitude-rows takes the
first entry whose bound is ≥ log2(S); beyond the last entry, torch's count is left as it is.
Provisional (the lead's decision, 8 Dec): from the thread-only box (EPYC 7552,
bench/v0.2.0/calib/CALIB.md "Thread table, second box"), worst 1.002x torch's default under it.
The 2^11 and 2^12 entries rest on one B = 64 cell each, timed once or twice; the 18 Dec
mid-build box re-times them, and if any cell is slower than torch's default by more than
1.02x, the table falls back to ((10, 1),)."""
ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS")
"""A count set through any of these turns "auto" off (torch's count is left as it is)."""


def choose(
    n_atoms: int, batch: int, setting: int | Literal["auto", "torch"], device: torch.device
) -> int | None:
    """The intra-op count for this call, or None to leave torch's alone: None on CUDA and for
    "torch"; k for an int k; for "auto", min(TABLE's entry, torch's current count), but None
    when any of ENV is set or torch's current count differs from AT_IMPORT."""
    if device.type != "cpu" or setting == "torch":
        return None
    if isinstance(setting, int):
        return setting
    if any(os.environ.get(name) for name in ENV):
        return None
    current = torch.get_num_threads()
    if current != _threads_seen.AT_IMPORT:
        return None
    rows = (1 << n_atoms) * batch
    for bound, threads in TABLE:
        if rows <= 1 << bound:
            return min(threads, current)
    return None


class _Held:
    """The count `applied` holds: how many calls are inside it, and torch's count before the
    first of them set its own."""

    lock = threading.Lock()
    depth = 0
    saved = 0


@contextlib.contextmanager
def applied(
    n_atoms: int, batch: int, setting: int | Literal["auto", "torch"], device: torch.device
) -> Iterator[str | None]:
    """Sets `choose`'s count for the block and restores torch's previous count in `finally`
    (after success and after an exception); yields the note, or None when nothing was set.
    Under "auto", a count equal to torch's own sets nothing.

    Overlapping calls (several Python threads): the first to set a count saves torch's; a CPU
    call that isn't "torch" and starts while a count is held joins it, runs at it and yields
    None; the last to leave restores the saved count. So no interleaving leaves a count set."""
    note: str | None = None
    with _Held.lock:
        if _Held.depth:
            joined = device.type == "cpu" and setting != "torch"
        else:
            threads = choose(n_atoms, batch, setting, device)
            previous = torch.get_num_threads()
            joined = False
            if threads is not None and not (setting == "auto" and threads == previous):
                joined = True
                if setting == "auto":
                    rows = (1 << n_atoms) * batch
                    note = (
                        f"threads: {threads} (cosmiq's choice for 2^N·B = {rows}; torch had"
                        f" {previous})"
                    )
                else:
                    note = f"threads: {threads} (threads={threads})"
                _Held.saved = previous
                torch.set_num_threads(threads)
        if joined:
            _Held.depth += 1
    try:
        yield note
    finally:
        if joined:
            with _Held.lock:
                _Held.depth -= 1
                if not _Held.depth:
                    torch.set_num_threads(_Held.saved)
