"""CPU intra-op threads chosen per call (0.2.0 C1-e, contracts §2.6).

torch's default pool (every core) is slower than a few threads on the small GEMMs and
elementwise ops of a few atoms (bench/v0.2.0/calib/CALIB.md). Under `threads="auto"` the
engine lowers torch's count for the call by `TABLE`, keyed on S = 2^N·B, and restores it
afterwards. It never raises the count, and it acts only while nobody else has
set one: not through `ENV`, not by a `torch.set_num_threads` after `import cosmiq`
(`cosmiq._threads_seen.AT_IMPORT`), not by `threads=k`. CUDA runs are left alone.

The count is process-wide: calls from several Python threads at once under "auto" can see each
other's count (`threads="torch"` turns the policy off). A gradient's backward pass runs after
`evolve` returns, at torch's count.
"""

import contextlib
import os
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


@contextlib.contextmanager
def applied(
    n_atoms: int, batch: int, setting: int | Literal["auto", "torch"], device: torch.device
) -> Iterator[str | None]:
    """Sets `choose`'s count for the block and restores torch's previous count in `finally`
    (after success and after an exception); yields the note, or None when nothing was set.
    Under "auto", a count equal to torch's own sets nothing."""
    threads = choose(n_atoms, batch, setting, device)
    previous = torch.get_num_threads()
    if threads is None or (setting == "auto" and threads == previous):
        yield None
        return
    if setting == "auto":
        rows = (1 << n_atoms) * batch
        note = f"threads: {threads} (cosmiq's choice for 2^N·B = {rows}; torch had {previous})"
    else:
        note = f"threads: {threads} (threads={threads})"
    torch.set_num_threads(threads)
    try:
        yield note
    finally:
        torch.set_num_threads(previous)
