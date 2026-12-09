"""T5: batched sweeps. B parameter sets of the same P-a program (row 0 = the P-a parameters,
the others +-10 % around them, problems.batch_thetas), at N = 12 (CPU) or 20 (GPU): cosmiq's
batch axis, jax.vmap for PennyLane, a Python loop for the others. Time per parameter set.
Settings: a calibration run (time to accuracy on the row-0 problem) per SDK first; accuracy is
checked on row 0 (the only row with a reference).

  python3 t5_batch.py --device cpu  --n 12 --B 1,8,64
  python3 t5_batch.py --device cuda --n 20 --B 1,8,64
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness"))
import driver as D  # noqa: E402

p = D.args_common(argparse.ArgumentParser())
p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
p.add_argument("--n", type=int, default=12)
p.add_argument("--B", default="1,8,64")
p.add_argument("--cap", type=float, default=600.0)
p.add_argument("--settings-from", default=None,
               help="a t1.jsonl: take the selected settings at this same N from its result row instead of "
                    "calibrating again (same problem, so the same settings); an SDK with no passing row there "
                    "is skipped and recorded")
a = p.parse_args()
spec = {"kind": "pa", "n": a.n}
for sdk in D.sdk_list(a.sdks, a.device):
    if a.settings_from:
        import json

        sel = None
        for line in open(a.settings_from):
            r = json.loads(line)
            if (r.get("sdk"), r.get("device"), r.get("N"), r.get("phase"), r.get("status")) == (sdk, a.device, a.n, "result", "ok"):
                sel = r
        if sel is None:
            D.append("T5", {"test": "T5", "sdk": sdk, "device": a.device, "phase": "batch", "status": "not-calibrated",
                            "N": a.n, "note": f"no setting met {a.target} at N={a.n} in {a.settings_from}",
                            "run_id": D.RUN_ID})
        else:
            D.log(f"T5 {sdk}: settings from {a.settings_from} N={a.n}: {sel['variant']} {sel['settings']}")
    else:
        sel = D.calibrate("T5", sdk, a.device, spec, a.cap, a.target)
    if sel is None or sel.get("status") != "ok":
        D.log(f"T5 {sdk}: not calibrated; skipped")
        continue
    for b in D.ints(a.B):
        rows = D.run_worker("T5", {"job": "batch", "sdk": sdk, "device": a.device, "problem": spec, "B": b,
                                   "settings": sel["settings"], "variant": sel.get("variant"),
                                   "ref": D.ensure_ref(spec, a.device), "target": a.target}, a.cap)
        if rows[-1].get("status") != "ok":
            break
D.log("T5 done")
