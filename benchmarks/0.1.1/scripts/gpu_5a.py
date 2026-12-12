"""Single precision's warning on the GPU (0.1.1's §5a check).

P-a (the 3 us sweep of ../../sdk-comparison, chain 5.5 um, its device spec) at N = 14, dt 2 ns,
tol 1e-5, on CUDA, against the SciPy reference (DOP853 rtol 1e-8, data/ref_pa_scipy.json).
Rules, fixed before the run:
  auto    ends in complex128 (moved, "; using double" in the notes), raises no warning, and its
          largest density difference from the reference is <= 1e-5
  single  (precision="single", tol=1e-5) warns with CosmiqDeprecationWarning naming 0.2.0, and
          its note is today's ("complex64's rounding over ...")

    python gpu_5a.py --out gpu_5a.jsonl     # cosmiq 0.1.1 with a CUDA torch
"""

import argparse
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import cosmiq as cq  # noqa: E402
import problems as P  # noqa: E402
from cosmiq.emulator import density  # noqa: E402
from diag_grad import spec_for_api  # noqa: E402

N = 14


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = json.load(open(os.path.join(HERE, "data", "ref_pa_scipy.json")))["densities"][str(N)]
    prob = P.pa(N)
    reg = cq.Register.from_coordinates(prob.positions())
    f64 = torch.float64
    drive = cq.GlobalDrive(cq.pwl(prob.t_amp, torch.tensor(prob.amp, dtype=f64)),
                           cq.pwl(prob.t_det, torch.tensor(prob.det, dtype=f64)))
    sched = cq.Schedule.from_drive(reg, drive)
    spec = spec_for_api(cq)
    rows = []
    for precision in ("auto", "single"):
        emu = cq.Emulator(device="cuda", precision=precision, tol=1e-5, gradient="none")
        began = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught, torch.no_grad():
            warnings.simplefilter("always")
            r = emu.run(sched, observables=[density()], spec=spec, dt=0.002)
        torch.cuda.synchronize()
        e = r.report.engines[0]
        dens = r.expectations["density"][0].double().cpu().tolist()
        err = max(abs(x - y) for x, y in zip(dens, ref))
        row = {
            "N": N, "precision": precision, "tol": 1e-5, "dt_ns": 2.0, "wall_s": time.perf_counter() - began,
            "dtype": e.dtype, "method": e.method, "n_sub": e.n_sub, "error_estimate": e.error_estimate,
            "max_err_vs_ref": err, "notes": list(e.notes),
            "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
            "torch": torch.__version__, "cosmiq_file": cq.__file__, "gpu": torch.cuda.get_device_name(0),
        }
        if precision == "auto":
            row["pass"] = (e.dtype == "complex128" and not caught and err <= 1e-5
                           and any(n.endswith("; using double") for n in e.notes))
        else:
            row["pass"] = (any(w.category is cq.CosmiqDeprecationWarning and "0.2.0" in str(w.message) for w in caught)
                           and any(n.startswith("complex64's rounding over") for n in e.notes))
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
