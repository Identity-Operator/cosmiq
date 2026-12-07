"""cosmiq (local main 020c583) on the harness's P-a sweep and P-d loop. Same device spec and emulator
options as the audit's pa_cosmiq.py / pd_cosmiq.py (origin/audit/ngoan), reused here.
Usage: cosmiq/.venv/bin/python -B results-f8/f8_cosmiq.py pa N [N ...]
       cosmiq/.venv/bin/python -B results-f8/f8_cosmiq.py pd
P-a: per setting, cold first call, then >= 3 warm runs (5 when the run is under 5 s); error vs
bench/results/numpy.json. P-d: run_variational (20 Adam steps, N = 6) with the adjoint gradient;
gradient error at step 0 vs bench/results/truth.json grad0 (rtol 1e-12), ||g - g_ref|| / ||g_ref||."""

import json
import os
import sys
import time

import numpy as np
import torch

import cosmiq as cq
from f8_common import BENCH, C, HERE, max_err, timed, uptime

data = cq.devices.get("cosmiq-ref-1").model_dump()
data["device"]["id"] = "bench"
data["species"]["c6"] = C.C6
data["geometry"]["half_width"] = 500.0
data["geometry"]["max_atoms"] = 64
SPEC = cq.devices.DeviceSpec.model_validate(data)
PA_SETTINGS = [(0.002, 1e-6), (0.002, 1e-5), (0.001, 1e-6)]  # 2 ns tol 1e-6 = reference setting
ENV = {"torch": torch.__version__, "torch_threads": torch.get_num_threads(),
       "torch_interop_threads": torch.get_num_interop_threads(), "cosmiq": getattr(cq, "__version__", "?"),
       "torch_config": torch.__config__.parallel_info().splitlines()[:6]}


def main_pa(ns):
    out = open(HERE / "pa_cosmiq.jsonl", "a")
    out.write(json.dumps({"env": ENV}) + "\n")
    t_om, v_om, t_de, v_de = C.problem("sweep")
    for n in ns:
        register = cq.Register.from_coordinates(C.positions(n))
        schedule = cq.Schedule.from_drive(register, cq.GlobalDrive(cq.pwl(t_om, v_om), cq.pwl(t_de, v_de)))
        for dt, tol in PA_SETTINGS:
            if os.environ.get("F8_ONLY_REF") == "1" and (dt, tol) != PA_SETTINGS[0]:
                continue
            emu = cq.Emulator(precision="double", method="split", tol=tol)
            fn = lambda: emu.run(schedule, observables=[cq.emulator.density()], spec=SPEC, dt=dt)
            up0 = uptime()
            cold, o = timed(fn)
            reps = 5 if cold < 5 else 3
            ts = []
            for _ in range(reps):
                t, o = timed(fn)
                ts.append(t)
            dens = o.expectations["density"][0].tolist()
            row = {"tool": "cosmiq", "N": n, "settings": {"dt_ns": dt * 1000, "tol": tol, "method": "split",
                   "precision": "double", "n_sub": o.report.engines[0].n_sub}, "cold_s": cold, "times_s": ts,
                   "median_s": float(np.median(ts)), "repeats": reps, "max_err": max_err(dens, n),
                   "meets": max_err(dens, n) <= 1e-5, "uptime_before": up0, "uptime_after": uptime(), "densities": dens}
            print(json.dumps({k: v for k, v in row.items() if k != "densities"}), flush=True)
            out.write(json.dumps(row) + "\n")
            out.flush()


def main_pd():
    out = open(HERE / "pd_cosmiq.jsonl", "a")
    truth = json.load(open(BENCH / "results" / "truth.json"))
    rel = lambda g, ref=truth["grad0"]: float(np.linalg.norm(np.subtract(g, ref)) / np.linalg.norm(ref))
    knots = C.problem("sweep")[0]
    register = cq.Register.from_coordinates(C.positions(C.PD_N))
    theta0 = torch.tensor(C.THETA0, dtype=torch.float64)
    for dt, tol in ((0.002, 1e-6), (0.001, 1e-6), (0.002, 1e-5)):
        emu = cq.Emulator(precision="double", method="split", tol=tol)

        def loss(u):
            om, d0, d1 = theta0 * (1 + u)
            drive = cq.GlobalDrive(cq.pwl(knots, [0.0, om, om, 0.0]), cq.pwl(knots, [d0, d0, d1, d1]))
            r = emu.run(cq.Schedule.from_drive(register, drive), observables=[cq.emulator.density()], spec=SPEC, dt=dt)
            return -r.expectations["density"][0].mean()

        def value_and_grad(u):
            u = torch.tensor(u, dtype=torch.float64, requires_grad=True)
            f = loss(u)
            f.backward()
            return f.item(), u.grad.tolist()

        up0 = uptime()
        res = C.run_variational(value_and_grad, n_forward_per_grad=1)
        res.update(tool="cosmiq", settings={"dt_ns": dt * 1000, "tol": tol}, grad_method="adjoint (cq.Emulator)",
                   grad0_error=rel(res["grad0"]), loss0_minus_truth=res["losses"][0] - truth["loss0"],
                   uptime_before=up0, uptime_after=uptime(), env=ENV)
        print(json.dumps({k: res[k] for k in ("settings", "time_per_grad_s_median", "time_first_grad_s",
                                              "time_total_s", "grad0_error")}), flush=True)
        out.write(json.dumps(res) + "\n")
        out.flush()


if __name__ == "__main__":
    print(json.dumps(ENV), flush=True)
    if sys.argv[1] == "pa":
        main_pa([int(x) for x in sys.argv[2:]])
    else:
        main_pd()
