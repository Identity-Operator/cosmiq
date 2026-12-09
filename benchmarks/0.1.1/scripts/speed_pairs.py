"""The correlations' bit blocks at N = 20 on the CPU, this tree against another
(PYTHONPATH picks the tree). Rule: 0.1.1 within 1.5x of 0.1.0, forward and forward + backward.
One JSON line: the median of 5 runs after one warm-up, at T threads.

    python speed_pairs.py '{"n": 20, "rows": 1, "threads": 4}'
"""

import json
import statistics
import sys
import time

import torch

import cosmiq
from cosmiq.emulator._observables import Readout

cfg = json.loads(sys.argv[1])
torch.set_num_threads(cfg["threads"])
n, rows = cfg["n"], cfg["rows"]
g = torch.Generator().manual_seed(1)
p = torch.rand(rows, 2**n, generator=g, dtype=torch.float64)
p /= p.sum(1, keepdim=True)
w = torch.randn(rows, n, n, generator=g, dtype=torch.float64)
wd = torch.randn(rows, n, generator=g, dtype=torch.float64)
times: dict[str, list[float]] = {"pairs": [], "pairs_grad": [], "density": [], "density_grad": []}
for i in range(6):
    t0 = time.perf_counter()
    with torch.no_grad():
        Readout(p, n).raw_pairs.sum().item()
    a = time.perf_counter() - t0
    leaf = p.clone().requires_grad_(True)
    t0 = time.perf_counter()
    (Readout(leaf, n).raw_pairs * w).sum().backward()
    b = time.perf_counter() - t0
    t0 = time.perf_counter()
    with torch.no_grad():
        Readout(p, n).raw_density.sum().item()
    c = time.perf_counter() - t0
    leaf = p.clone().requires_grad_(True)
    t0 = time.perf_counter()
    (Readout(leaf, n).raw_density * wd).sum().backward()
    d = time.perf_counter() - t0
    if i:
        for k, v in zip(times, (a, b, c, d), strict=True):
            times[k].append(v)
print(
    json.dumps(
        {
            "probe": "speed",
            "cfg": cfg,
            "cosmiq_file": cosmiq.__file__,
            "torch": torch.__version__,
            "median_s": {k: statistics.median(v) for k, v in times.items()},
            "runs_s": times,
        }
    )
)
