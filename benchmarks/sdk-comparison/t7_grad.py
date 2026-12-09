"""T7 + T8: gradient cost and accuracy vs the number of parameters P (piecewise-linear detuning
knots, problems.knots) at N = 8 (CPU) or 16 (GPU).
Per SDK and P: a calibration run (forward time to accuracy, so every SDK is at the setting that
meets the shared density target), then the gradient of the mean density w.r.t. the P knot
values in a fresh process: cosmiq adjoint, PennyLane jax.value_and_grad, central finite
differences for the others (step --fd-h rad/us, 2P + 1 forward runs).
T8 accuracy: vs central FD on SciPy DOP853 rtol 1e-12 / atol 1e-13 (step 1e-3 rad/us), computed
when N <= --ref-max-n (default 8).

  python3 t7_grad.py --device cpu  --n 8  --P 3,10,30,100
  python3 t7_grad.py --device cuda --n 16 --P 3,10,30,100
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness"))
import driver as D  # noqa: E402

AUTODIFF = {"cosmiq", "pennylane"}
p = D.args_common(argparse.ArgumentParser())
p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
p.add_argument("--n", type=int, default=8)
p.add_argument("--P", default="3,10,30,100")
p.add_argument("--fd-h", type=float, default=1e-2)
p.add_argument("--ref-max-n", type=int, default=8)
p.add_argument("--cap", type=float, default=900.0)
a = p.parse_args()
prev, fwd = {}, {}  # per SDK: variants' warm times and the selected forward time at the previous P
for P in D.ints(a.P):
    spec = {"kind": "knots", "n": a.n, "P": P}
    gref = D.ensure_fdgrad(spec) if a.n <= a.ref_max_n else None
    for sdk in D.sdk_list(a.sdks, a.device):
        # Estimate rule, every finite-difference SDK: a gradient is a cold call plus at least
        # one warm call of 2P + 1 forward runs each; if that estimate from the previous P's forward
        # time already exceeds the cap, the point is recorded as skipped instead of run into the cap.
        if sdk not in AUTODIFF and sdk in fwd and 2 * (2 * P + 1) * fwd[sdk] > a.cap:
            est = 2 * (2 * P + 1) * fwd[sdk]
            D.append("T7", {"test": "T7", "sdk": sdk, "device": a.device, "phase": "grad", "status": "skipped-estimate",
                            "N": a.n, "problem": spec, "estimate_s": est, "cap_s": a.cap, "run_id": D.RUN_ID,
                            "note": f"FD gradient estimated {est:.0f} s (cold + 1 warm, 2P+1 = {2 * P + 1} forward runs "
                                    f"x {fwd[sdk]:.3g} s) > cap {a.cap:.0f} s"})
            D.log(f"T7 {sdk} P={P}: skipped, estimated {est:.0f} s > cap")
            continue
        sel = D.calibrate("T7", sdk, a.device, spec, a.cap, a.target, prev=prev.get(sdk), grad_only=True)
        if sel is None or sel.get("status") != "ok":
            D.log(f"T7 {sdk} P={P}: forward not calibrated; skipped")
            continue
        prev[sdk] = {v: r["warm_median_s"] for v, r in sel.get("passing", {}).items()}
        fwd[sdk] = sel["warm_median_s"]
        v, s = D.grad_choice(sel)
        if v is None:
            D.log(f"T7 {sdk} P={P}: no gradient-capable variant met the target")
            continue
        job = {"job": "grad", "sdk": sdk, "device": a.device, "problem": spec, "settings": s,
               "variant": v, "fd_h": a.fd_h, "warm_budget_s": a.cap / 3}
        if gref:
            job["ref_grad"] = gref
        D.run_worker("T7", job, a.cap)
D.log("T7 done")
