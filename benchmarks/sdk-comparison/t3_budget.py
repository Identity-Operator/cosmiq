"""T3 (largest N within a fixed per-run budget) + T4 (its peak memory), CPU or GPU, forward run.

Settings per SDK: the selected settings at the largest N that met the target in the T1/T2 file
(--settings-from), else a calibration run (time to accuracy) at --cal-n. From --start upward in
steps of --step, one fresh process per N runs one cold forward call; the N fits when that call
takes <= the budget. The SDK stops at its first N that doesn't fit (time, timeout, OOM, refusal).
Each larger budget starts from the largest N that fit the previous one.

  python3 t3_budget.py --device cpu  --budgets 60,600 --start 10 --step 2
  python3 t3_budget.py --device cuda --budgets 60,600 --start 16 --step 2
Rows: $BENCH_OUT/t3.jsonl (both devices; field "device"). Memory fields: see harness/measure.py.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness"))
import driver as D  # noqa: E402

p = D.args_common(argparse.ArgumentParser())
p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
p.add_argument("--budgets", default="60,600")
p.add_argument("--start", type=int, default=10)
p.add_argument("--step", type=int, default=2)
p.add_argument("--max-n", type=int, default=34)
p.add_argument("--settings-from", default=None)
p.add_argument("--cal-n", type=int, default=10)
p.add_argument("--cal-cap", type=float, default=300.0)
a = p.parse_args()
src = a.settings_from or os.path.join(D.OUT, "t1.jsonl" if a.device == "cpu" else "t2.jsonl")
for sdk in D.sdk_list(a.sdks, a.device):
    sel = D.selected_from(src, sdk, a.device)
    if sel is None:
        sel = D.calibrate("T3", sdk, a.device, {"kind": "pa", "n": a.cal_n}, a.cal_cap, a.target)
        if sel is None or sel.get("status") != "ok":
            D.log(f"T3 {sdk}: no setting met the target at the calibration size; skipped")
            continue
    settings, variant, cal_n = sel["settings"], sel.get("variant"), sel.get("N")
    n0, largest = a.start, None
    for budget in D.ints(a.budgets):
        # a size that fit a smaller budget fits this one: carry it, start one step above it
        n = n0
        while n <= a.max_n:
            spec = {"kind": "pa", "n": n}
            ref = D.ensure_ref(spec, a.device) if n <= D.REF_SCIPY_MAX else None
            job = {"job": "budget", "sdk": sdk, "device": a.device, "problem": spec, "settings": settings,
                   "variant": variant, "budget_s": budget, "settings_calibrated_at_N": cal_n}
            if ref:
                job["ref"] = ref
            rows = D.run_worker("T3", job, timeout=budget * 1.5 + 120)
            r = rows[-1]
            if r.get("status") != "ok" or not r.get("fits"):
                break
            largest = n
            n += a.step
        D.log(f"T3 {sdk} {a.device} budget {budget} s: largest N = {largest}")
        D.append("T3", {"test": "T3", "sdk": sdk, "device": a.device, "phase": "budget-summary", "budget_s": budget,
                        "largest_n": largest, "settings": settings, "variant": variant,
                        "settings_calibrated_at_N": cal_n, "run_id": D.RUN_ID})
        n0 = n  # the first size that didn't fit this budget (or start, if none did)
D.log("T3 done")
