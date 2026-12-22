"""Every native path against torch, through the public API: one fresh process per row, a warm
call first, then the median of `reps` timed calls. COSMIQ_RUST=0 is the torch path.

    python all.py            # everything
    python all.py blockade   # one group
"""

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] if (HERE.parents[2] / "benchmarks").exists() else Path("/home/claude/cq")

CHILD = r'''
import json, os, statistics, sys, time
sys.path[:0] = [os.environ["ROOT"] + "/tests/emulator", os.environ["ROOT"] + "/tests", os.environ["ROOT"] + "/benchmarks/0.1.1/scripts"]
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
import cosmiq as cq
from cosmiq.emulator import density
case, n, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

def pc(n, grad, emu, **kw):
    import problems as P
    from diag_grad import spec_for_api
    spec = spec_for_api(cq); prob = P.pc(n)
    det = torch.tensor(prob.det, dtype=torch.float64, requires_grad=grad)
    reg = cq.Register.from_coordinates(prob.positions())
    sch = cq.Schedule.from_drive(reg, cq.GlobalDrive(cq.pwl(prob.t_amp, prob.amp), cq.pwl(prob.t_det, det)))
    r = emu.run(sch, observables=[density()], spec=spec, dt=0.002, **kw)
    d = r.expectations["density"][0]
    if grad:
        d.mean().backward()
    return d

def blockade(n, grad):
    import test_blockade_api as T
    theta = torch.tensor([T.OM, 10.0, 7.0, -40.0, 36.5, 113.0], dtype=torch.float64, requires_grad=grad)
    drive = T.layout(theta) if grad else T.sweep()
    r = T.BLOCKADE.run(T.chain(n, drive), observables=[density()], spec=T.REF)
    d = r.expectations["density"][0]
    if grad:
        d.sum().backward()
    return d

cases = {
    "split-fwd": lambda: pc(n, False, cq.Emulator(gradient="none")),
    "split-grad": lambda: pc(n, True, cq.Emulator()),
    "split-grad-reuse": lambda: pc(n, True, EMU),
    "dense-grad": lambda: pc(n, True, cq.Emulator(method="dense")),
    "noise-device": lambda: pc(n, False, cq.Emulator(), noise="device", trajectories=20, seed=1),
    "noise-hardware": lambda: pc(n, False, cq.Emulator(), noise="hardware", trajectories=20, seed=1),
    "density-matrix": lambda: pc(n, False, cq.Emulator(method="density_matrix"), noise="device", trajectories=20, seed=1),
    "blockade-fwd": lambda: blockade(n, False),
    "blockade-grad": lambda: blockade(n, True),
}
EMU = cq.Emulator(reuse_control=10) if os.environ["COSMIQ_RUST"] == "1" else cq.Emulator()  # the baseline: torch, every call validated
f = cases[case]
f()
ts = []
for _ in range(reps):
    t0 = time.perf_counter(); d = f(); ts.append(time.perf_counter() - t0)
print(json.dumps({"s": statistics.median(ts), "d": d.detach().reshape(-1)[:4].tolist()}))
'''

GROUPS = {
    "split": [("split-fwd", n, 5) for n in (4, 8, 12)] + [("split-grad", n, 5) for n in (4, 8, 12)]
    + [("split-grad-reuse", n, 10) for n in (8, 12)],
    "dense": [("dense-grad", n, 5) for n in (2, 3, 4)],
    "noise": [("noise-device", 6, 3), ("noise-hardware", 6, 3), ("density-matrix", 4, 2)],
    "blockade": [("blockade-fwd", n, 2) for n in (8, 12, 16)] + [("blockade-grad", n, 2) for n in (8, 12, 16)],
}


def one(case: str, n: int, reps: int, rust: bool) -> dict:
    env = {**os.environ, "ROOT": str(ROOT), "COSMIQ_RUST": "1" if rust else "0", "OMP_NUM_THREADS": "2"}
    out = subprocess.run([sys.executable, "-c", CHILD, case, str(n), str(reps)], capture_output=True, text=True, env=env)
    lines = [x for x in out.stdout.splitlines() if x.startswith("{")]
    if not lines:
        raise RuntimeError(out.stderr[-800:])
    return json.loads(lines[-1])


if __name__ == "__main__":
    picked = sys.argv[1:] or list(GROUPS)
    for g in picked:
        for case, n, reps in GROUPS[g]:
            a, b = one(case, n, reps, False), one(case, n, reps, True)
            diff = max(abs(x - y) for x, y in zip(a["d"], b["d"]))
            row = {"case": case, "N": n, "torch_ms": round(a["s"] * 1e3, 2), "rust_ms": round(b["s"] * 1e3, 2),
                   "speedup": round(a["s"] / b["s"], 2), "max_abs_diff": diff}
            print(json.dumps(row), flush=True)
