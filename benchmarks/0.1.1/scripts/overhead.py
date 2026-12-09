"""Small-N cost on the CPU.

Problem: P-c (0.5 us, Omega 2pi*2.5 MHz with 0.1 us ramps, Delta
-2pi*10 -> +2pi*10), chain 5.5 um, dt 2 ns (250 cells), the cross-SDK benchmark's device spec, at
N = 2, 4, 6, 8, 10. Loss for gradients: the mean density, w.r.t. the 4 detuning knots.

  threads   Emulator() defaults (auto: split, complex128 on the CPU), forward (gradient="none",
            no_grad) and gradient (adjoint, backward), at T = 1 and T = 15 threads
  dense     per-cell method="dense" (today's code) against the same auto run, forward and
            gradient, T = 15 (an upper bound on a batched dense's time)

Each (T, N, method, mode) runs in one process per T: one cold call (excluded), then warm runs,
5 if the cold one took < 2 s, 3 if < 20 s, else 1; the median of the warm runs is reported. A
dense cell is skipped when the previous size's dense cold time x 64 (D^3, +2 atoms) is > 60 s.

    python overhead.py --out out/overhead.jsonl
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = (2, 4, 6, 8, 10)

CHILD = r"""
import json, os, statistics, sys, time
T = int(sys.argv[1]); modes = sys.argv[2].split(",")
import torch
torch.set_num_threads(T)
sys.path.insert(0, HERE)
import problems as P
import cosmiq as cq
from cosmiq.emulator import density
from diag_grad import spec_for_api
SPEC = spec_for_api(cq)
F64 = torch.float64
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None)

def sched(n, det):
    reg = cq.Register.from_coordinates(P.pc(n).positions())
    prob = P.pc(n)
    drive = cq.GlobalDrive(cq.pwl(prob.t_amp, prob.amp), cq.pwl(prob.t_det, det))
    return cq.Schedule.from_drive(reg, drive), prob

def call(n, method, mode):
    kw = {} if method == "auto" else {"method": method}
    prob = P.pc(n)
    if mode == "fwd":
        emu = cq.Emulator(gradient="none", **kw)
        def f():
            with torch.no_grad():
                r = emu.run(sched(n, torch.tensor(prob.det, dtype=F64))[0], observables=[density()], spec=SPEC, dt=0.002)
            return r, None
    else:
        emu = cq.Emulator(**kw)
        def f():
            det = torch.tensor(prob.det, dtype=F64, requires_grad=True)
            r = emu.run(sched(n, det)[0], observables=[density()], spec=SPEC, dt=0.002)
            r.expectations["density"][0].mean().backward()
            return r, det.grad
    return f

prev_dense = {}
for n in SIZES:
    for method in (["auto", "dense"] if "dense" in modes else ["auto"]):
        for mode in ("fwd", "grad"):
            row = {"T": T, "N": n, "method": method, "mode": mode, "torch": torch.__version__,
                   "cosmiq": cq.__version__, "cpu": cpu, "problem": "pc", "dt_ns": 2.0}
            if method == "dense" and mode in prev_dense and prev_dense[mode] * 64 > 60:
                row["skipped"] = f"predicted cold {prev_dense[mode] * 64:.0f} s > 60 s"
                print(json.dumps(row), flush=True)
                continue
            f = call(n, method, mode)
            t0 = time.perf_counter(); r, g = f(); cold = time.perf_counter() - t0
            reps = 5 if cold < 2 else 3 if cold < 20 else 1
            warm = []
            for _ in range(reps):
                t0 = time.perf_counter(); r, g = f(); warm.append(time.perf_counter() - t0)
            e = r.report.engines[0]
            row.update(cold_s=cold, warm_s=warm, median_s=statistics.median(warm), reps=reps,
                       engine={"method": e.method, "dtype": e.dtype, "n_sub": e.n_sub, "order": e.order,
                               "estimate_seconds": e.estimate_seconds, "wall_seconds": e.wall_seconds},
                       densities=r.expectations["density"][0].detach().tolist())
            if mode == "grad":
                row["grad"] = g.tolist()
            if method == "dense":
                prev_dense[mode] = cold
            print(json.dumps(row), flush=True)
""".replace("HERE", repr(HERE)).replace("SIZES", repr(SIZES))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = open(a.out, "a")
    for threads, modes in ((15, "threads,dense"), (1, "threads")):
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
        began = time.perf_counter()
        p = subprocess.run([sys.executable, "-c", CHILD, str(threads), modes], env=env, capture_output=True,
                           text=True, check=False)
        for line in p.stdout.splitlines():
            if line.startswith("{"):
                out.write(line + "\n")
        out.write(json.dumps({"kind": "process", "T": threads, "rc": p.returncode, "wall_s": time.perf_counter() - began,
                              "stderr_tail": p.stderr[-3000:]}) + "\n")
        out.flush()
        print(f"T={threads} rc={p.returncode} {time.perf_counter() - began:.0f} s", flush=True)
    # dense against auto: the largest density difference, forward and gradient
    rows = [json.loads(l) for l in open(a.out) if l.startswith("{") and '"T": 15' in l and "densities" in l]
    by = {(r["N"], r["method"], r["mode"]): r for r in rows}
    for n in SIZES:
        for mode in ("fwd", "grad"):
            d, s = by.get((n, "dense", mode)), by.get((n, "auto", mode))
            if d and s:
                diff = max(abs(x - y) for x, y in zip(d["densities"], s["densities"]))
                row = {"kind": "dense_vs_auto", "N": n, "mode": mode, "max_density_diff": diff,
                       "dense_over_auto": d["median_s"] / s["median_s"]}
                if mode == "grad":
                    import math

                    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(d["grad"], s["grad"])))
                    den = math.sqrt(sum(y * y for y in s["grad"]))
                    row["grad_rel_l2"] = num / den
                out.write(json.dumps(row) + "\n")
    out.close()


if __name__ == "__main__":
    main()
