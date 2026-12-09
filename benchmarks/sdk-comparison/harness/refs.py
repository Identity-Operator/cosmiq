"""References (run with the scipy venv, or the cosmiq venv for solver=cosmiq):

    python -B refs.py '<job json>'  -> writes job["out"] (JSON) and prints its path

  {"ref": "dens", "solver": "scipy", "problem": {...}}       SciPy DOP853 rtol 1e-8, atol 1e-10
  {"ref": "dens", "solver": "cosmiq", "device": "cuda", ...}  cosmiq double, dt 0.5 ns, tol 1e-9
                                                               (sizes beyond SciPy's reach;
                                                               cross-checked against SciPy at
                                                               small N by the driver)
  {"ref": "fdgrad", "problem": {...}, "fd_h": 1e-3, "procs": T}
        gradient of mean density w.r.t. problem.theta() by central differences on SciPy DOP853
        rtol 1e-12, atol 1e-13, the 2P + 1 solves spread over `procs` processes (not timed).
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import problems as P  # noqa: E402

TIGHT = {"method": "DOP853", "rtol": 1e-12, "atol": 1e-13}
DENS = {"method": "DOP853", "rtol": 1e-8, "atol": 1e-10}


def _fd_point(args):
    spec, th = args
    os.environ["OMP_NUM_THREADS"] = "1"
    from adapters import scipy_a

    prob = P.make(spec).from_theta(np.asarray(th))
    return P.loss_from_densities(scipy_a.densities(prob, **TIGHT))


def main():
    job = json.loads(sys.argv[1])
    prob = P.make(job["problem"])
    t0 = time.perf_counter()
    out = {"problem": prob.describe(), "key": prob.key()}
    if job["ref"] == "dens" and job.get("solver", "scipy") == "scipy":
        from adapters import scipy_a

        out.update(densities=scipy_a.densities(prob, **DENS).tolist(), method="scipy solve_ivp DOP853", settings=DENS)
    elif job["ref"] == "dens":
        import torch

        from adapters import cosmiq_a

        s = cosmiq_a.reference_settings()
        r = cosmiq_a.Runner(prob, s, job.get("device", "cpu"))
        out.update(densities=r.forward(prob).tolist(), method="cosmiq 0.1.0 (double, tight)", settings=s,
                   info=r.info(), torch=torch.__version__)
    elif job["ref"] == "fdgrad":
        from multiprocessing import get_context

        h = float(job.get("fd_h", 1e-3))
        th = prob.theta()
        pts = [th]
        for k in range(len(th)):
            e = np.zeros_like(th)
            e[k] = h
            pts += [th + e, th - e]
        with get_context("spawn").Pool(int(job.get("procs", os.cpu_count() or 1))) as pool:
            vals = pool.map(_fd_point, [(job["problem"], p.tolist()) for p in pts])
        g = [(vals[1 + 2 * k] - vals[2 + 2 * k]) / (2 * h) for k in range(len(th))]
        out.update(loss=vals[0], grad=g, method="central FD on scipy solve_ivp", settings=TIGHT, fd_h=h,
                   solves=len(pts))
    else:
        raise SystemExit(job)
    out["wall_s"] = time.perf_counter() - t0
    out["path"] = job["out"]
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    with open(job["out"] + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(job["out"] + ".tmp", job["out"])
    print(job["out"])


if __name__ == "__main__":
    main()
