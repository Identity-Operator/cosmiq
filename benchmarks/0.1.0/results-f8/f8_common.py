"""Shared helpers for the F8 CPU re-measurement (31 Oct 2026). Imports the harness's common.py
read-only from bench/; run every script with python -B so nothing is written into bench/.

Reference: the harness's own NumPy reference densities, bench/results/numpy.json (DOP853 rtol 1e-8,
atol 1e-10, the same method as pa_accuracy.py). Error = max over sites |n_i - n_i(ref)|.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH))
import common as C  # noqa: E402

TARGET = 1e-5
_REF = {r["n"]: r["densities"] for r in json.load(open(BENCH / "results" / "numpy.json"))["pa"] if r["status"] == "ok"}


def max_err(dens, n):
    ref = _REF[n]
    assert len(dens) == n == len(ref)
    return max(abs(float(a) - float(b)) for a, b in zip(dens, ref))


def uptime():
    return subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def search_and_time(tool, n, settings, make_fn, warm_min=3, slow_s=20.0, log=print):
    """settings: loosest first. For each, one cold call -> error. The first setting meeting TARGET is
    then timed warm (warm_min runs, or 1 when the cold call took over slow_s, the harness's rule).
    Settings that miss are recorded with their cold time and error only."""
    for s in settings:
        fn = make_fn(s)
        up0 = uptime()
        cold, dens = timed(fn)
        err = max_err(dens, n)
        row = {"tool": tool, "N": n, "settings": s, "cold_s": cold, "max_err": err, "meets": err <= TARGET,
               "uptime_before": up0}
        if err <= TARGET:
            reps = 1 if cold > slow_s else warm_min
            ts = []
            for _ in range(reps):
                t, dens2 = timed(fn)
                ts.append(t)
            row.update(times_s=ts, median_s=sorted(ts)[len(ts) // 2] if len(ts) % 2 else
                       sum(sorted(ts)[len(ts) // 2 - 1:len(ts) // 2 + 1]) / 2, repeats=reps,
                       max_err_last=max_err(dens2, n))
        row["uptime_after"] = uptime()
        row["densities"] = [float(x) for x in dens]
        log(json.dumps(row))
        if err <= TARGET:
            return row
    return None
