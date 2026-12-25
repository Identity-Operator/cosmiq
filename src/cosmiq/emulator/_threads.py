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

Under "auto" the count is also held to the usable CPUs (`usable`: the affinity mask and the
cgroup quota on Linux, `os.cpu_count()` elsewhere): above the table, torch's count is lowered
to them when it is higher, as when a container's quota is below the CPUs it can see.

A gradient's backward pass runs after `evolve` returns, at torch's count, except a
checkpointed chunk's recompute (the front end's `_engine.repeat`), which goes through `evolve`
again and so runs at the count chosen for that chunk. The engine's calls there (`engine`) are
held to the usable CPUs while nobody has set a count, as under "auto".
"""

import contextlib
import functools
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import torch

from cosmiq import _threads_seen

TABLE: tuple[tuple[int, int], ...] = ((10, 1), (11, 2), (12, 1))
"""(largest log2(2^N·B), threads), ascending: a call with S = 2^N·B amplitude-rows takes the
first entry whose bound is ≥ log2(S); beyond the last entry, torch's count is left as it is.
Measured on many-core CPUs and again on a small cloud machine (split, blockade and device-noise
runs): up to 2^12 amplitude-rows, fewer threads than torch's default were as fast or faster.
A density_matrix run skips it (`choose`'s `table`): it was faster at torch's count at every
size."""
ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS")
"""A count set through any of these turns "auto" off (torch's count is left as it is)."""

PROC_CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except (OSError, UnicodeDecodeError):
        return None


def _words(path: Path) -> list[str] | None:
    text = _read(path)
    return None if text is None else text.split()


def _v2(directory: Path) -> float | None:
    """cgroup v2's quota in CPUs from `cpu.max` ("max" or "<quota> <period>"), or None."""
    words = _words(directory / "cpu.max")
    if not words or words[0] == "max":
        return None
    try:
        quota, period = int(words[0]), int(words[1]) if len(words) > 1 else 100000
    except ValueError:
        return None
    return quota / period if quota > 0 and period > 0 else None


def _v1(directory: Path) -> float | None:
    """cgroup v1's quota in CPUs (`cpu.cfs_quota_us` over `cpu.cfs_period_us`; -1: none)."""
    quota, period = _words(directory / "cpu.cfs_quota_us"), _words(directory / "cpu.cfs_period_us")
    try:
        q, p = int(quota[0]) if quota else -1, int(period[0]) if period else 0
    except ValueError:
        return None
    return q / p if q > 0 and p > 0 else None


def _up(mount: Path, path: str) -> list[Path]:
    """The process's cgroup directory under `mount` and each parent up to `mount` (a limit on
    any of them holds); just `mount` when the path isn't there (a container that sees its own
    cgroup at the mount, under a path named in the host's terms)."""
    here = mount.joinpath(*(part for part in path.split("/") if part and part != ".."))
    if not here.is_dir():
        return [mount]
    out = [here]
    while here != mount:
        here = here.parent
        out.append(here)
    return out


def quota(proc: Path = PROC_CGROUP, root: Path = CGROUP_ROOT) -> float | None:
    """The tightest CPU quota (in CPUs) on the process's cgroups and their parents, v2
    (`cpu.max`) and v1 (`cpu.cfs_quota_us`), or None without one (or without cgroups)."""
    text = _read(proc)
    if text is None:
        return None
    found: list[float] = []
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, path = parts
        if not controllers:
            found += [q for d in _up(root, path) if (q := _v2(d)) is not None]
        elif "cpu" in controllers.split(","):
            mounts = [m for m in (root / controllers, root / "cpu") if m.is_dir()]
            if mounts:
                found += [q for d in _up(mounts[0], path) if (q := _v1(d)) is not None]
    return min(found) if found else None


def usable(proc: Path = PROC_CGROUP, root: Path = CGROUP_ROOT) -> int:
    """The CPUs this process can use: on Linux the affinity mask's count, held to the cgroup
    quota (`quota`), rounded down and at least 1; elsewhere `os.cpu_count()`."""
    mask = getattr(os, "sched_getaffinity", None)
    if mask is None:
        return max(1, os.cpu_count() or 1)
    count = len(mask(0))
    limit = quota(proc, root)
    if limit is not None:
        count = min(count, int(limit))
    return max(1, count)


@functools.cache
def _usable() -> int:
    """`usable()`, read once per process."""
    return usable()


def choose(
    n_atoms: int,
    batch: int,
    setting: int | Literal["auto", "torch"],
    device: torch.device,
    current: int | None = None,
    rows: int | None = None,
    table: bool = True,
) -> int | None:
    """The intra-op count for this call, or None to leave torch's alone: None on CUDA and for
    "torch"; k for an int k; for "auto", min(TABLE's entry, the current count, the usable
    CPUs), and beyond the table the usable CPUs when they are fewer than the current count, but
    None when any of ENV is set or the current count differs from AT_IMPORT. `current` is the
    calling thread's count to decide from (torch's own, `torch.get_num_threads()`, when None);
    `rows` the amplitude-rows to decide from (2^N·B when None). `table=False` skips TABLE (a
    density_matrix run, whose entries each cost far more than an amplitude): the usable CPUs
    when fewer than the current count, else None."""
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
    if rows is None:
        rows = (1 << n_atoms) * batch
    cap = _usable()
    for bound, threads in TABLE if table else ():
        if rows <= 1 << bound:
            return min(threads, current, cap)
    return cap if cap < current else None


def engine(current: int) -> int:
    """The engine's count for a call at torch's `current` count: `current` inside a call of
    `applied` (which chose it), and outside one (a gradient's backward pass) `current` held to
    the usable CPUs while nobody set a count (no ENV, `current` still AT_IMPORT)."""
    if _HELD.calls or any(os.environ.get(name) for name in ENV):
        return current
    if current != _threads_seen.AT_IMPORT:
        return current
    return min(current, _usable())


class _Held(threading.local):
    """One Python thread's calls inside `applied`: how many, and its count before the
    outermost of them set one."""

    def __init__(self) -> None:
        self.depth = 0
        self.saved = 0
        self.calls = 0
        """CPU calls of `applied` in progress on this thread, joined or not (`engine`)."""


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
    n_atoms: int,
    batch: int,
    setting: int | Literal["auto", "torch"],
    device: torch.device,
    rows: int | None = None,
    table: bool = True,
) -> Iterator[str | None]:
    """Sets `choose`'s count for the block on the calling thread and restores that thread's
    previous count in `finally` (after success and after an exception); yields the note, or
    None when nothing was set. Under "auto", a count equal to the thread's own sets nothing.

    Per Python thread: a CPU call that isn't "torch" and starts inside another on the same
    thread runs at that call's count and yields None; the outermost call restores the count.
    A thread whose count is one another thread's call set (it picked it up when it started)
    is treated as being at the count beneath: "auto" decides from that, the call runs at it
    when "auto" leaves the count alone, and it is what the thread gets back. `rows`: the
    amplitude-rows `choose` decides from (2^N·B when None); `table`: `choose`'s."""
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
                threads = choose(n_atoms, batch, setting, device, previous, rows, table)
                if beneath is not None and threads is None:
                    threads = previous  # "auto" leaves it: the thread's own count, not the hold's
                if threads is not None and (
                    beneath is not None or not (setting == "auto" and threads == previous)
                ):
                    joined = True
                    if setting != "auto":
                        note = f"threads: {threads} (threads={threads})"
                    elif threads != previous:
                        size = (
                            "density_matrix"
                            if not table
                            else f"2^N·B = {(1 << n_atoms) * batch}"
                            if rows is None
                            else f"{rows} amplitude-rows"
                        )
                        note = (
                            f"threads: {threads} (cosmiq's choice for {size}; torch had {previous})"
                        )
                    held.saved = previous
                    _HOLDS[threading.get_ident()] = (threads, previous)
                    torch.set_num_threads(threads)
    if joined:
        held.depth += 1
    cpu = device.type == "cpu"
    held.calls += int(cpu)
    try:
        yield note
    finally:
        held.calls -= int(cpu)
        if joined:
            held.depth -= 1
            if not held.depth:
                with _LOCK:
                    _HOLDS.pop(threading.get_ident(), None)
                    torch.set_num_threads(held.saved)
