"""What `import cosmiq.emulator` costs beyond `import torch`.

Each rep is a fresh interpreter: `import torch` timed, then `import cosmiq.emulator` timed, and
the modules the second import added (sympy, triton, scipy flagged). The code variant comes in
through PYTHONPATH (its src/ ahead of the venv's editable install; each row records
cosmiq.__file__ to show which one ran). The first rep warms the disk cache and is kept in the
raw rows but left out of the medians. One `-X importtime` run per variant is saved whole, and
its tree is searched for the chain that imported sympy.

Then, once per variant, a fresh interpreter times a first forward run (N = 2, no grad) and a
first gradient run after the import, and records whether sympy was loaded after each.

    python imports.py --label <torch-label> --variant name=/path/to/src [...] --reps 11 --out f.jsonl
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

TIMED = r"""
import json, sys, time
t0 = time.perf_counter()
import torch
t1 = time.perf_counter()
before = set(sys.modules)
import cosmiq.emulator
t2 = time.perf_counter()
added = sorted(set(sys.modules) - before)
heavy = sorted({m.split(".")[0] for m in added if m.split(".")[0] in ("sympy", "triton", "scipy")})
import cosmiq
print(json.dumps({"torch_s": t1 - t0, "emulator_s": t2 - t1, "added": len(added), "heavy": heavy,
                  "cosmiq_file": cosmiq.__file__, "torch": torch.__version__}))
"""

FIRST_CALLS = r"""
import json, sys, time
import torch
import cosmiq as cq
from cosmiq.emulator import density
reg = cq.Register.from_coordinates([(0.0, 0.0), (5.5, 0.0)])
spec = cq.devices.get("cosmiq-ref-1")
def sched(det):
    drive = cq.GlobalDrive(cq.pwl([0.0, 0.1, 0.4, 0.5], [0.0, 6.0, 6.0, 0.0]),
                           cq.pwl([0.0, 0.1, 0.4, 0.5], det))
    return cq.Schedule.from_drive(reg, drive)
out = {"sympy_after_import": "sympy" in sys.modules}
t0 = time.perf_counter()
with torch.no_grad():
    cq.Emulator(gradient="none").run(sched([-6.0, -6.0, 6.0, 6.0]), observables=[density()], spec=spec, dt=0.002)
out["first_forward_s"] = time.perf_counter() - t0
out["sympy_after_forward"] = "sympy" in sys.modules
det = torch.tensor([-6.0, -6.0, 6.0, 6.0], dtype=torch.float64, requires_grad=True)
t0 = time.perf_counter()
cq.Emulator().run(sched(det), observables=[density()], spec=spec, dt=0.002).expectations["density"].sum().backward()
out["first_gradient_s"] = time.perf_counter() - t0
out["sympy_after_gradient"] = "sympy" in sys.modules
print(json.dumps(out))
"""


def chain_to(tree: str, target: str) -> list[str]:
    """From `-X importtime` output: the import chain (outermost first) that first loaded
    `target` (a top-level package name)."""
    rows = []
    for line in tree.splitlines():
        if not line.startswith("import time:") or "|" not in line or "self [us]" in line:
            continue
        parts = line.split("|")
        name = parts[2]
        depth = (len(name) - len(name.lstrip(" "))) // 2
        rows.append((depth, name.strip(), int(parts[1].strip())))
    # importtime prints a module after its children: a module's parent is the next row with a
    # smaller depth.
    for i, (depth, name, _) in enumerate(rows):
        if name == target or name.startswith(target + "."):
            chain, d = [name], depth
            for depth2, name2, _ in rows[i + 1 :]:
                if depth2 < d:
                    chain.append(name2)
                    d = depth2
                    if d == 0:
                        break
            return chain[::-1]
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--variant", action="append", required=True, help="name=/path/to/src")
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rawdir", required=True)
    a = ap.parse_args()
    os.makedirs(a.rawdir, exist_ok=True)
    out = open(a.out, "a")
    for spec in a.variant:
        name, src = spec.split("=", 1)
        env = {**os.environ, "PYTHONPATH": src, "OMP_NUM_THREADS": "15"}
        rows = []
        for rep in range(a.reps):
            r = subprocess.run([sys.executable, "-c", TIMED], env=env, capture_output=True, text=True, check=False)
            row = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-2000:]}
            row.update(kind="import", label=a.label, variant=name, src=src, rep=rep, warm=rep > 0)
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
        warm = [r for r in rows if r["warm"] and "error" not in r]
        tree = subprocess.run([sys.executable, "-X", "importtime", "-c", "import torch\nimport cosmiq.emulator"],
                              env=env, capture_output=True, text=True, check=False).stderr
        raw = os.path.join(a.rawdir, f"importtime-{a.label}-{name}.txt")
        with open(raw, "w") as f:
            f.write(tree)
        first = subprocess.run([sys.executable, "-c", FIRST_CALLS], env=env, capture_output=True, text=True, check=False)
        calls = json.loads(first.stdout.strip().splitlines()[-1]) if first.returncode == 0 else {"error": first.stderr[-2000:]}
        summary = {
            "kind": "summary", "label": a.label, "variant": name, "src": src, "reps_warm": len(warm),
            "torch": warm[0]["torch"] if warm else None,
            "cosmiq_file": warm[0]["cosmiq_file"] if warm else None,
            "torch_s_median": statistics.median(r["torch_s"] for r in warm) if warm else None,
            "emulator_s_median": statistics.median(r["emulator_s"] for r in warm) if warm else None,
            "emulator_s_min": min(r["emulator_s"] for r in warm) if warm else None,
            "emulator_s_max": max(r["emulator_s"] for r in warm) if warm else None,
            "heavy": warm[0]["heavy"] if warm else None,
            "sympy_chain": chain_to(tree, "sympy"), "scipy_chain": chain_to(tree, "scipy"),
            "triton_chain": chain_to(tree, "triton"), "importtime_file": raw, "first_calls": calls,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        out.write(json.dumps(summary) + "\n")
        out.flush()
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
