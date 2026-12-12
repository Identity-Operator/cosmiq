"""Timing, memory and row helpers shared by the worker (stdlib + NumPy only).

Memory units are GiB (2**30 bytes) everywhere. What each memory field measures:
  peak_rss_gib        ru_maxrss of the measuring process: its high-water resident set over
                      its whole life (imports, build, every call it made), not one call.
  rss_before_gib      VmRSS just before the measured calls (after imports and build), so
                      peak_rss_gib - rss_before_gib bounds what the calls added.
  gpu_peak_gib        the framework allocator's peak over the measured calls only:
                      torch.cuda.max_memory_allocated (cosmiq) or JAX's
                      memory_stats()["peak_bytes_in_use"] (PennyLane, which has no reset, so it
                      covers the whole process). Live tensors only: the CUDA context, cuBLAS
                      handles and the allocators' free cache come on top (nvidia-smi shows more).
Timing rule (named in every row as "timing"): one cold call (the first call with that setting
in the process: JIT, codegen, caches), then warm runs: 5 when the cold call took < 2 s, 3 when
< 30 s, else 1. The median of the warm runs is "warm_median_s"; the cold call is never in it.
"""

from __future__ import annotations

import json
import os
import resource
import statistics
import sys
import time
import traceback

GIB = float(2**30)
TIMING_RULE = "1 cold call (excluded), then 5 warm runs if cold<2s, 3 if cold<30s, else 1; median of warm"


def now() -> float:
    return time.perf_counter()


def peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB  # Linux: KiB


def rss_gib() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024 / GIB
    except OSError:
        pass
    return float("nan")


def warm_count(cold_s: float) -> int:
    return 5 if cold_s < 2 else (3 if cold_s < 30 else 1)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def warm_runs(fn, cold_s: float, budget_s: float | None = None):
    """Warm runs after a cold call; stops early (recording it) if budget_s would be exceeded."""
    reps = warm_count(cold_s)
    ts, out = [], None
    t_start = time.perf_counter()
    for _ in range(reps):
        if budget_s is not None and ts and time.perf_counter() - t_start + ts[-1] > budget_s:
            break
        t, out = timed(fn)
        ts.append(t)
    return {"warm_s": ts, "warm_runs": len(ts), "warm_runs_planned": reps,
            "warm_median_s": statistics.median(ts) if ts else None}, out


def error_info(err: BaseException) -> dict:
    tb = traceback.format_exc().strip().splitlines()
    return {"error_type": type(err).__name__, "error": str(err)[:4000],
            "code": getattr(err, "code", None), "traceback_tail": tb[-6:]}


def hw() -> dict:
    try:
        return json.loads(os.environ.get("BENCH_HW", "{}"))
    except ValueError:
        return {}


def threads() -> int:
    return int(os.environ.get("BENCH_T", os.cpu_count() or 1))


def emit(row: dict) -> None:
    sys.stdout.write("@@ROW@@" + json.dumps(row, default=_default) + "\n")
    sys.stdout.flush()


def _default(o):
    try:
        import numpy as np

        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)
