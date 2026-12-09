"""T1 (CPU) / T2 (GPU): time to accuracy on P-a.

For each SDK and each N (ascending): one fresh process walks the SDK's fast-path settings
loosest first until max density error <= target vs the reference, then times that setting warm
(see harness/worker.py job_tta). The next N starts each variant at the setting that passed (errors
grow with N). An SDK stops at its first N that times out (per-size cap), crashes or misses.

  python3 t1_tta.py --device cpu  --sizes 6,8,10,12,14,16,18,20 --cap 300      # T1
  python3 t1_tta.py --device cuda --sizes 12,14,16,18,20,22,24,26 --cap 300    # T2
Rows: $BENCH_OUT/t1.jsonl (cpu) or t2.jsonl (cuda); references in $BENCH_OUT/refs/.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness"))
import driver as D  # noqa: E402

p = D.args_common(argparse.ArgumentParser())
p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
p.add_argument("--sizes", default="6,8,10,12,14,16,18,20")
p.add_argument("--cap", type=float, default=300.0, help="per (SDK, N) process cap, seconds")
p.add_argument("--seed-from", default=None,
               help="an earlier t1.jsonl: start each variant at the setting that passed at its largest N there, "
                    "and take the variants' warm times from its largest-N result row (estimate-skip rule)")
p.add_argument("--crosscheck-n", type=int, default=None,
               help="N at which to compare the cosmiq-tight reference with SciPy (default: when any size uses it)")
p.add_argument("--start", default=None,
               help="variant=index,... : skip settings looser than index in each variant at the first size "
                    "(settings that already missed at a smaller N; looser settings are not retried)")
a = p.parse_args()
test = "T1" if a.device == "cpu" else "T2"
sizes = D.ints(a.sizes)
if any(n > D.REF_SCIPY_MAX for n in sizes) or a.crosscheck_n:
    D.crosscheck({"kind": "pa", "n": a.crosscheck_n or min(D.REF_SCIPY_MAX, 12)}, a.device)


def seed(path, sdk, below):
    """(start indices, prev warm times) from an earlier file, sizes < below only."""
    import json

    start, prev, best_n, res_n = {}, {}, {}, -1
    if not path or not os.path.exists(path):
        return start, prev
    for line in open(path):
        r = json.loads(line)
        if r.get("sdk") != sdk or r.get("device") != a.device or not isinstance(r.get("N"), int) or r["N"] >= below:
            continue
        if r.get("phase") == "search" and r.get("status") == "ok" and r.get("meets"):
            if r["N"] >= best_n.get(r["variant"], -1):
                best_n[r["variant"]] = r["N"]
                start[r["variant"]] = r["index"]
        if r.get("phase") == "result" and r.get("status") == "ok" and r["N"] >= res_n:
            res_n = r["N"]
            prev = {v: x["warm_median_s"] for v, x in r.get("passing", {}).items()}
    return start, prev


for sdk in D.sdk_list(a.sdks, a.device):
    start, prev = seed(a.seed_from, sdk, sizes[0])
    if a.start:
        for kv in a.start.split(","):
            v, i = kv.split("=")
            start[v] = max(int(i), start.get(v, 0))
    if a.seed_from or a.start:
        D.log(f"{test} {sdk}: seeded from {a.seed_from} (--start {a.start}): start {start}, prev warm {prev}")
    for n in sizes:
        res = D.calibrate(test, sdk, a.device, {"kind": "pa", "n": n}, a.cap, a.target, start=start, prev=prev)
        if res is None or res.get("status") != "ok":
            D.log(f"{test} {sdk}: stops at N={n} ({None if res is None else res.get('status')})")
            break
        start = {v: r["index"] for v, r in res.get("passing", {}).items()}
        prev = {v: r["warm_median_s"] for v, r in res.get("passing", {}).items()}
D.log(f"{test} done")
