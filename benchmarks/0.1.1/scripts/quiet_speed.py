"""The release gate's quiet re-measure: the readout's bit blocks at N = 20 on the CPU, 0.1.1
against 0.1.0, as speed_pairs.py measures them: one row, 4 threads on cores 0-3, p [1, 2^20] float64.

Rule, fixed before the run: density() with a gradient (`raw_density` and its backward) takes at
most 1.2x 0.1.0's time, the median of 5 each. Interleaved: 5 rounds, each one fresh process per
tree, the order alternating (0.1.0 first in rounds 1, 3, 5); each process times one warm-up and
then one call of each measure. Run it with nothing else running on the machine.

    python quiet_speed.py <0.1.0 src> <0.1.1 src> <out.jsonl>
"""

import json
import os
import statistics
import subprocess
import sys

ONE = r"""
import json, os, sys, time
os.sched_setaffinity(0, {0, 1, 2, 3})
import torch
import cosmiq
from cosmiq.emulator._observables import Readout
torch.set_num_threads(4)
n = 20
g = torch.Generator().manual_seed(1)
p = torch.rand(1, 2**n, generator=g, dtype=torch.float64)
p /= p.sum(1, keepdim=True)
w = torch.randn(1, n, n, generator=g, dtype=torch.float64)
wd = torch.randn(1, n, generator=g, dtype=torch.float64)


def density():
    with torch.no_grad():
        Readout(p, n).raw_density.sum().item()


def density_grad():
    leaf = p.clone().requires_grad_(True)
    (Readout(leaf, n).raw_density * wd).sum().backward()


def pairs_grad():
    leaf = p.clone().requires_grad_(True)
    (Readout(leaf, n).raw_pairs * w).sum().backward()


out = {}
for name, f in (("density", density), ("density_grad", density_grad), ("pairs_grad", pairs_grad)):
    f()  # warm-up
    t0 = time.perf_counter()
    f()
    out[name] = time.perf_counter() - t0
print(json.dumps({"s": out, "cosmiq_file": cosmiq.__file__, "torch": torch.__version__}))
"""


def main() -> None:
    base, new, path = sys.argv[1:4]
    trees = {"0.1.0": base, "0.1.1": new}
    rows = []
    for k in range(5):
        order = ["0.1.0", "0.1.1"] if k % 2 == 0 else ["0.1.1", "0.1.0"]
        for tree in order:
            env = {**os.environ, "PYTHONPATH": trees[tree], "OMP_NUM_THREADS": "4"}
            done = subprocess.run(
                [sys.executable, "-c", ONE], env=env, capture_output=True, text=True, check=True
            )
            row = {"round": k + 1, "tree": tree, **json.loads(done.stdout.strip().splitlines()[-1])}
            rows.append(row)
            print(json.dumps(row), flush=True)
    medians = {
        tree: {m: statistics.median(r["s"][m] for r in rows if r["tree"] == tree) for m in rows[0]["s"]}
        for tree in trees
    }
    ratio = {m: medians["0.1.1"][m] / medians["0.1.0"][m] for m in medians["0.1.0"]}
    summary = {
        "probe": "quiet-speed",
        "n": 20,
        "rows": 1,
        "threads": 4,
        "rule": "density_grad: 0.1.1 <= 1.2 x 0.1.0 (median of 5, interleaved)",
        "medians_s": medians,
        "ratio": ratio,
        "pass": ratio["density_grad"] <= 1.2,
        "cpu": open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t"),
    }
    with open(path, "a") as f:
        for row in rows:
            f.write(json.dumps({"probe": "quiet-speed-run", **row}) + "\n")
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
