"""Where cosmiq's gradient error on the knots problem comes from.

The cross-SDK benchmark (../../sdk-comparison, T7) measured cosmiq's adjoint gradient of the mean density w.r.t. the P
detuning knots at 9.1e-4 relative L2 (N = 8, P = 3; split, double, dt 2 ns, tol 1e-5). Three
contributors are possible: (a) the midpoint cell model against the continuous pulse,
O(dt^2); (b) the split error in the gradient (error control watches states, not gradients);
(c) the adjoint itself.

Runs (engine level, `_engine.evolve` on the Problem the front end builds from `cq.sample`; the
first row checks that this matches the public API's own gradient):
  G1   the benchmark's setting: precision double, dt 2 ns, tol 1e-5, gradient auto (error control)
  G1a  adjoint at G1's n_sub and order, fixed (no error control)
  G2   gradient="checkpoint" at G1's n_sub and order: plain autograd through the same forward
  G3   dt 2 ns, n_sub 64, order 4, adjoint;  G3x the same at n_sub 128 (G3's own split part)
  G4   dt 2 ns, tol 1e-9, order 4 forced, for the record
  S    the cell-model sweep: dt 2, 1, 0.5, 0.25 ns at n_sub 64, 32, 16, 8 (one substep
       length, 31.25 ps, so the split part stays at G3's), order 4, adjoint

Reference: central finite differences of the loss on SciPy DOP853 (the benchmark's `knots` problem
and solver): D(h) at h = 5e-3, 1e-2, 2e-2 with rtol 1e-13, atol 1e-15, and Richardson
R(h) = (4 D(h) - D(2h)) / 3 at h = 5e-3 (the reference) and 1e-2 (its check); the reference
floor is rel(R(5e-3), R(1e-2)). The benchmark's own reference (h = 1e-3, rtol 1e-12) is
recomputed beside it.

Outcomes, fixed before the run, each on the relative L2 norm:
  (c) rel(G1a, G2) > 1e-7                 -> an adjoint bug
  (b) rel(G1, G3) > 1e-6                  -> the gradient needs its own error control
  (a) err(S(dt)) = rel(S(dt), ref) falls by a factor in [3, 5] per halving of dt, for every
      halving whose finer error is at least 10x the reference floor -> the cell model. The same factor is also read off the reference-free differences
      |S(dt) - S(dt/2)|, which fall by the same factor if the error is c*dt^2.

    python diag_grad.py --out out/diag/diag.jsonl [--sizes 4,8] [--P 3,10] [--threads 8]
"""

import argparse
import json
import math
import os
import platform
import sys
import time
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import problems as P  # noqa: E402

FD_SOLVER = {"method": "DOP853", "rtol": 1e-13, "atol": 1e-15}
BENCH_SOLVER = {"method": "DOP853", "rtol": 1e-12, "atol": 1e-13}
STEPS = (5e-3, 1e-2, 2e-2)
SWEEP = ((0.002, 64), (0.001, 32), (0.0005, 16), (0.00025, 8))


# --- the reference (SciPy, no torch) ---------------------------------------------------------


def densities(problem, method, rtol, atol):
    from scipy.integrate import solve_ivp
    import scipy.sparse as sp

    n = problem.n
    dim = 1 << n
    idx = np.arange(dim)
    occ = np.stack([(idx >> i) & 1 for i in range(n)], axis=1).astype(float)
    pos = np.array(problem.positions())
    vdiag = np.zeros(dim)
    for i in range(n):
        for j in range(i + 1, n):
            vdiag += P.C6 / np.linalg.norm(pos[i] - pos[j]) ** 6 * occ[:, i] * occ[:, j]
    rows = np.concatenate([idx ^ (1 << i) for i in range(n)])
    xsum = sp.csr_matrix((np.ones(n * dim), (rows, np.tile(idx, n))), shape=(dim, dim))
    nsum = occ.sum(1)
    psi = np.zeros(dim, complex)
    psi[0] = 1.0
    t_amp, amp = np.array(problem.t_amp), np.array(problem.amp)
    t_det, det = np.array(problem.t_det), np.array(problem.det)

    def rhs(t, y):
        om = np.interp(t, t_amp, amp)
        de = np.interp(t, t_det, det)
        return -1j * (0.5 * om * (xsum @ y) + (vdiag - de * nsum) * y)

    tk = problem.union_times()
    for a, b in zip(tk[:-1], tk[1:]):
        psi = solve_ivp(rhs, (a, b), psi, method=method, rtol=rtol, atol=atol).y[:, -1]
    p = np.abs(psi) ** 2
    return (p / p.sum()) @ occ


def _loss_at(args):
    spec, theta, solver = args
    os.environ["OMP_NUM_THREADS"] = "1"
    prob = P.make(spec).from_theta(np.asarray(theta))
    return float(np.mean(densities(prob, **solver)))


def reference(spec, procs):
    prob = P.make(spec)
    th = prob.theta()
    jobs, keys = [], []
    for name, solver, steps in (("fd", FD_SOLVER, STEPS), ("bench", BENCH_SOLVER, (1e-3,))):
        for h in steps:
            for k in range(len(th)):
                for sign in (1, -1):
                    e = np.zeros_like(th)
                    e[k] = sign * h
                    jobs.append((spec, (th + e).tolist(), solver))
                    keys.append((name, h, k, sign))
    began = time.perf_counter()
    with get_context("spawn").Pool(procs) as pool:
        vals = pool.map(_loss_at, jobs)
    got = dict(zip(keys, vals))

    def central(name, h):
        return np.array([(got[(name, h, k, 1)] - got[(name, h, k, -1)]) / (2 * h) for k in range(len(th))])

    d = {h: central("fd", h) for h in STEPS}
    rich = {h: (4 * d[h] - d[2 * h]) / 3 for h in (5e-3, 1e-2)}
    return {
        "ref": rich[5e-3],
        "check": rich[1e-2],
        "bench": central("bench", 1e-3),
        "d": d,
        "solves": len(jobs),
        "wall_s": time.perf_counter() - began,
    }


# --- cosmiq ------------------------------------------------------------------------------------


def cosmiq_parts():
    import torch

    import cosmiq as cq
    from cosmiq.emulator import _engine
    from cosmiq.emulator._contracts import EngineOptions, Problem

    return torch, cq, _engine, EngineOptions, Problem


def spec_for_api(cq):
    """The benchmark's device (../../sdk-comparison/harness/adapters/cosmiq_a.py): C6 shared, limits lifted."""
    changes = {
        "device.id": "bench", "species.c6": P.C6, "geometry.half_width": 2000.0,
        "geometry.half_height": 2000.0, "geometry.max_atoms": 64, "geometry.min_spacing": 1.0,
        "geometry.position_resolution": 1e-6, "timing.clock_period": 0.0005,
        "timing.min_segment": 0.0005, "timing.max_duration": 50.0,
        "analog.rydberg_global.amplitude.max": 1000.0,
        "analog.rydberg_global.amplitude.resolution": 1e-9,
        "analog.rydberg_global.amplitude.slew_max": 1e12,
        "analog.rydberg_global.detuning.min": -1000.0,
        "analog.rydberg_global.detuning.max": 1000.0,
        "analog.rydberg_global.detuning.resolution": 1e-9,
        "analog.rydberg_global.detuning.slew_max": 1e12,
    }
    data = cq.devices.get("cosmiq-ref-1").model_dump()
    for path, value in changes.items():
        node = data
        *head, last = path.split(".")
        for k in head:
            node = node[k]
        node[last] = value
    return cq.devices.DeviceSpec.model_validate(data)


def schedule(cq, torch, prob, theta):
    reg = cq.Register.from_coordinates(prob.positions())
    drive = cq.GlobalDrive(cq.pwl(prob.t_amp, prob.amp), cq.pwl(prob.t_det, theta))
    return reg, cq.Schedule.from_drive(reg, drive)


def engine_grad(prob, dt, options):
    torch, cq, _engine, EngineOptions, Problem = cosmiq_parts()
    f64 = torch.float64
    theta = torch.tensor(prob.theta(), dtype=f64, requires_grad=True)
    reg, sched = schedule(cq, torch, prob, theta)
    s = cq.sample(sched, dt)
    n = prob.n
    amp, det, ph = (x.reshape(1, -1) for x in (s.amplitude, s.detuning, s.phase))
    pos = torch.tensor(np.asarray(reg.positions, dtype=float), dtype=f64)[None]
    problem = Problem(
        dt=float(dt),
        omega=amp[:, :, None].expand(-1, -1, n),
        phase=ph,
        detuning=det[:, :, None].expand(-1, -1, n),
        positions=pos,
        c6=float(P.C6),
    )
    began = time.perf_counter()
    ev = _engine.evolve(problem, EngineOptions(**options))
    idx = torch.arange(1 << n)
    count = sum(((idx >> i) & 1) for i in range(n)).to(f64)
    loss = ((ev.state.abs() ** 2).to(f64) @ count)[0] / n
    loss.backward()
    wall = time.perf_counter() - began
    info = ev.info
    return {
        "loss": float(loss.detach()),
        "grad": theta.grad.tolist(),
        "wall_s": wall,
        "n_sub": info.n_sub,
        "order": info.order,
        "method": info.method,
        "dtype": info.dtype,
        "gradient_mode": info.gradient_mode,
        "error_estimate": info.error_estimate,
        "certificate": info.certificate,
        "notes": list(info.notes),
    }


def api_grad(prob, dt, tol):
    """The benchmark's own path (public API, adjoint, loss.backward()), to check engine_grad."""
    torch, cq, *_ = cosmiq_parts()
    from cosmiq.emulator import density

    f64 = torch.float64
    theta = torch.tensor(prob.theta(), dtype=f64, requires_grad=True)
    _, sched = schedule(cq, torch, prob, theta)
    emu = cq.Emulator(precision="double", tol=tol)
    r = emu.run(sched, observables=[density()], spec=spec_for_api(cq), dt=dt)
    loss = r.expectations["density"][0].mean()
    loss.backward()
    return {"loss": float(loss.detach()), "grad": theta.grad.tolist()}


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="4,8")
    ap.add_argument("--P", default="3,10")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    import torch

    torch.set_num_threads(a.threads)
    import cosmiq

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    env = {
        "torch": torch.__version__, "cosmiq": cosmiq.__version__, "cosmiq_file": cosmiq.__file__,
        "python": platform.python_version(), "threads": a.threads, "host": platform.node(),
        "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None)
        if os.path.exists("/proc/cpuinfo") else platform.processor(),
    }
    out = open(a.out, "a")

    def emit(row):
        row = {**row, "env": env, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(json.dumps({k: v for k, v in row.items() if k not in ("env", "grad", "notes", "d")})[:400], flush=True)

    for n in (int(x) for x in a.sizes.split(",")):
        for p in (int(x) for x in a.P.split(",")):
            spec = {"kind": "knots", "n": n, "P": p}
            prob = P.make(spec)
            ref = reference(spec, a.procs)
            emit({"N": n, "P": p, "run": "reference", "ref": ref["ref"].tolist(), "check": ref["check"].tolist(),
                  "bench_ref": ref["bench"].tolist(), "d": {str(h): v.tolist() for h, v in ref["d"].items()},
                  "floor": rel(ref["check"], ref["ref"]), "bench_ref_vs_ref": rel(ref["bench"], ref["ref"]),
                  "solves": ref["solves"], "wall_s": ref["wall_s"], "solver": FD_SOLVER})
            g = {}
            g["G1"] = engine_grad(prob, 0.002, {"precision": "double", "tol": 1e-5})
            n1, o1 = g["G1"]["n_sub"], g["G1"]["order"]
            g["API"] = api_grad(prob, 0.002, 1e-5)
            fixed = {"precision": "double", "n_sub": n1, "order": o1}
            g["G1a"] = engine_grad(prob, 0.002, {**fixed, "gradient": "adjoint"})
            g["G2"] = engine_grad(prob, 0.002, {**fixed, "gradient": "checkpoint"})
            g["G3"] = engine_grad(prob, 0.002, {"precision": "double", "n_sub": 64, "order": 4, "gradient": "adjoint"})
            g["G3x"] = engine_grad(prob, 0.002, {"precision": "double", "n_sub": 128, "order": 4, "gradient": "adjoint"})
            from cosmiq.emulator import _engine

            keep = _engine.ORDERS
            _engine.ORDERS = (4,)
            try:
                g["G4"] = engine_grad(prob, 0.002, {"precision": "double", "tol": 1e-9})
            finally:
                _engine.ORDERS = keep
            for dt, n_sub in SWEEP:
                g[f"S{dt}"] = engine_grad(prob, dt, {"precision": "double", "n_sub": n_sub, "order": 4, "gradient": "adjoint"})
            for name, r in g.items():
                emit({"N": n, "P": p, "run": name, **r, "err_vs_ref": rel(r["grad"], ref["ref"])})
            sweep = [g[f"S{dt}"]["grad"] for dt, _ in SWEEP]
            errs = [rel(s, ref["ref"]) for s in sweep]
            floor = rel(ref["check"], ref["ref"])
            ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
            judged = [ratios[i] for i in range(len(ratios)) if errs[i + 1] >= 10 * floor]
            diffs = [rel(sweep[i], sweep[i + 1]) * np.linalg.norm(sweep[i + 1]) for i in range(len(sweep) - 1)]
            diff_ratios = [diffs[i] / diffs[i + 1] for i in range(len(diffs) - 1)]
            c_value = rel(g["G1a"]["grad"], g["G2"]["grad"])
            b_value = rel(g["G1"]["grad"], g["G3"]["grad"])
            emit({
                "N": n, "P": p, "run": "summary",
                "G1": {"n_sub": n1, "order": o1, "mode": g["G1"]["gradient_mode"], "err_vs_ref": rel(g["G1"]["grad"], ref["ref"])},
                "api_vs_engine_G1": rel(g["API"]["grad"], g["G1"]["grad"]),
                "G1_vs_G1a": rel(g["G1"]["grad"], g["G1a"]["grad"]),
                "c_adjoint_vs_checkpoint": c_value, "c_rule": 1e-7, "c_adjoint_bug": c_value > 1e-7,
                "b_G1_vs_G3": b_value, "b_rule": 1e-6, "b_gradient_error_control": b_value > 1e-6,
                "G3_vs_G3x": rel(g["G3"]["grad"], g["G3x"]["grad"]),
                "G4": {"n_sub": g["G4"]["n_sub"], "vs_G3": rel(g["G4"]["grad"], g["G3"]["grad"]),
                       "err_vs_ref": rel(g["G4"]["grad"], ref["ref"])},
                "a_dt_ns": [dt * 1e3 for dt, _ in SWEEP], "a_err_vs_ref": errs, "a_ratios": ratios,
                "a_judged_ratios": judged, "a_rule": [3, 5],
                "a_cell_model": bool(judged) and all(3 <= r <= 5 for r in judged),
                "a_diffs": diffs, "a_diff_ratios": diff_ratios,
                "ref_floor": floor, "bench_ref_vs_ref": rel(ref["bench"], ref["ref"]),
                "G1_err_split": {"total": rel(g["G1"]["grad"], ref["ref"]), "cell_model_at_2ns": errs[0], "split_part": b_value},
            })
    out.close()


if __name__ == "__main__":
    main()
