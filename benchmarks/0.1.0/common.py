"""Shared problem definitions, units and timing helpers for the neutral-atom benchmark.

Imported by sdk_numpy.py and the results-f8 scripts; it needs only the standard library and NumPy.

Canonical units (used everywhere in this file):
    time      : microseconds (us)
    distance  : micrometres (um)
    frequency : angular, rad/us   (2*pi * f[MHz])

Physical model (identical for every tool):
    H(t) = sum_i Omega(t)/2 (cos(phi) X_i - sin(phi) Y_i) - sum_i Delta(t) n_i
           + sum_{i<j} C6 / r_ij^6 n_i n_j,           n_i = |r><r|_i,  phi = 0
    C6 = 2*pi * 862690 rad/us * um^6   (87Rb 70S_1/2)
    initial state |g...g>, observable: per-site Rydberg density <n_i> at t = T.

"""

from __future__ import annotations

import json
import math
import os
import platform
import resource
import statistics
import sys
import time
from typing import Callable, Sequence

import numpy as np

TWO_PI = 2.0 * math.pi
C6_MHZ = 862690.0  # MHz * um^6 (h-bar = 1, ordinary frequency)
C6 = TWO_PI * C6_MHZ  # rad/us * um^6  = 5.420441e6
SPACING = 5.5  # um, 1D chain

# ---------------------------------------------------------------------------
# Schedules. Omega and Delta are piecewise linear in time, phi = 0.
#   P-a/P-b/P-d (T = 3 us): Omega 0 -> Om over 0.25 us, hold, Om -> 0 over the last 0.25 us.
#                           Delta = D0 for the first 0.25 us, linear D0 -> D1, then D1.
#   P-c (T = 0.5 us): same shape, ramps of 0.1 us.
# ---------------------------------------------------------------------------
OMEGA_MAX = TWO_PI * 2.5  # rad/us
DELTA_START = -TWO_PI * 10.0
DELTA_END = TWO_PI * 10.0
THETA0 = (OMEGA_MAX, DELTA_START, DELTA_END)  # P-d starting parameters
R_BLOCKADE = (C6 / OMEGA_MAX) ** (1 / 6)  # 8.37 um: removes nearest-neighbour pairs only


def schedule(T: float = 3.0, ramp: float = 0.25, theta: Sequence[float] = THETA0):
    """Return (t_omega, v_omega, t_delta, v_delta) knots in canonical units."""
    om, d0, d1 = (float(x) for x in theta)
    t_om = [0.0, ramp, T - ramp, T]
    v_om = [0.0, om, om, 0.0]
    t_de = [0.0, ramp, T - ramp, T]
    v_de = [d0, d0, d1, d1]
    return t_om, v_om, t_de, v_de


def problem(name: str, theta: Sequence[float] = THETA0):
    """Knots for a named problem: 'sweep' (3 us) or 'short' (0.5 us, P-c)."""
    if name == "sweep":
        return schedule(3.0, 0.25, theta)
    if name == "short":
        return schedule(0.5, 0.1, theta)
    raise ValueError(name)


def duration(name: str) -> float:
    return {"sweep": 3.0, "short": 0.5}[name]


def positions(n: int, spacing: float = SPACING):
    """1D chain along x, in um, as a list of (x, y)."""
    return [(i * spacing, 0.0) for i in range(n)]


def interaction_matrix(n: int, spacing: float = SPACING) -> np.ndarray:
    pos = np.array(positions(n, spacing))
    v = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            r = np.linalg.norm(pos[i] - pos[j])
            v[i, j] = v[j, i] = C6 / r**6
    return v


def omega_delta(t, knots):
    """Evaluate Omega(t), Delta(t) (numpy, vectorised) from schedule knots."""
    t_om, v_om, t_de, v_de = knots
    return np.interp(t, t_om, v_om), np.interp(t, t_de, v_de)


# ---------------------------------------------------------------------------
# P-d loss and optimiser (shared so every tool follows the same trajectory)
# Parameters u are dimensionless: theta = THETA0 * (1 + u). Loss = -mean_i <n_i>.
# ---------------------------------------------------------------------------
PD_N = 6
PD_STEPS = int(os.environ.get("BENCH_PD_STEPS", "20"))
PD_LR = 0.05
FD_REL_STEP = 1e-3  # central differences on u


def theta_from_u(u) -> list[float]:
    return [THETA0[k] * (1.0 + float(u[k])) for k in range(3)]


def loss_from_densities(dens) -> float:
    return -float(np.mean(dens))


class Adam:
    def __init__(self, lr=PD_LR, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = np.zeros(3)
        self.v = np.zeros(3)
        self.t = 0

    def step(self, u, g):
        g = np.asarray(g, dtype=float)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1**self.t)
        vh = self.v / (1 - self.b2**self.t)
        return np.asarray(u, dtype=float) - self.lr * mh / (np.sqrt(vh) + self.eps)


def fd_value_and_grad(loss_fn: Callable[[np.ndarray], float], u, h=FD_REL_STEP):
    """Central finite differences in u: 1 + 2*3 = 7 forward runs per gradient."""
    u = np.asarray(u, dtype=float)
    f0 = loss_fn(u)
    g = np.zeros(3)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        g[k] = (loss_fn(u + e) - loss_fn(u - e)) / (2 * h)
    return f0, g


def run_variational(value_and_grad: Callable, steps=PD_STEPS, n_forward_per_grad=None):
    """Run the shared Adam loop. value_and_grad(u) -> (loss, grad)."""
    opt = Adam()
    u = np.zeros(3)
    times, losses, grads = [], [], []
    t_all = time.perf_counter()
    for _ in range(steps):
        t0 = time.perf_counter()
        f, g = value_and_grad(u)
        times.append(time.perf_counter() - t0)
        losses.append(float(f))
        grads.append([float(x) for x in g])
        u = opt.step(u, g)
    total = time.perf_counter() - t_all
    return {
        "steps": steps,
        "time_per_grad_s_median": statistics.median(times),
        "time_first_grad_s": times[0],
        "time_total_s": total,
        "times_s": times,
        "losses": losses,
        "grad0": grads[0],
        "grads": grads,
        "u_final": [float(x) for x in u],
        "theta_final": theta_from_u(u),
        "forward_runs_per_grad": n_forward_per_grad,
    }


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------
def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def time_call(fn: Callable, repeats: int = 3, slow_s: float = 20.0):
    """Warm up once, then repeat. If the warm-up exceeds slow_s, take 1 more run only.

    Returns dict with first-call time, all repeat times, median, and the last output.
    """
    t0 = time.perf_counter()
    out = fn()
    first = time.perf_counter() - t0
    reps = 1 if first > slow_s else repeats
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return {
        "first_call_s": first,
        "times_s": ts,
        "median_s": statistics.median(ts),
        "repeats": reps,
        "output": out,
    }


def env_info(extra_pkgs: Sequence[str] = ()) -> dict:
    from importlib import metadata

    vers = {}
    for p in ("numpy", "scipy", *extra_pkgs):
        try:
            vers[p] = metadata.version(p)
        except Exception:
            vers[p] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "versions": vers,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def emit(obj: dict):
    """Print one JSON line, tagged so the runner can find it among library noise."""
    sys.stdout.write("@@RESULT@@" + json.dumps(obj, default=_json_default) + "\n")
    sys.stdout.flush()


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def standard_cli(impl: dict, sdk: str, pkgs: Sequence[str] = ()):
    """Common entry point for sdk_*.py scripts.

    impl maps:
      'densities': f(n, problem_name, theta) -> list of per-site <n_i>   (required)
      'value_and_grad': f(u) -> (loss, grad)  (optional; else finite differences)
      'grad_method': str describing the gradient method
      'notes': dict of free-form notes
      'extra': f() -> dict merged into the P-a output (optional)
      'pd_extra': f() -> dict merged into the P-d output (optional)
    CLI: python sdk_x.py <task> [n]   with task in info|pa|pc|pd
    """
    task = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    out = {"sdk": sdk, "task": task, "n": n}
    t_import0 = time.perf_counter()
    dens = impl["densities"]
    if task == "info":
        out["env"] = env_info(pkgs)
        out["notes"] = impl.get("notes", {})
    elif task == "pa":
        r = time_call(lambda: dens(n, "sweep", THETA0))
        out.update(
            first_call_s=r["first_call_s"],
            times_s=r["times_s"],
            median_s=r["median_s"],
            repeats=r["repeats"],
            densities=[float(x) for x in r["output"]],
        )
        out.update(impl.get("extra", dict)())
    elif task == "pc":
        n = n or 2
        out["n"] = n
        t0 = time.perf_counter()
        dens(n, "short", THETA0)
        first = time.perf_counter() - t0
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            d = dens(n, "short", THETA0)
            ts.append(time.perf_counter() - t0)
        ts_sorted = sorted(ts)
        out.update(
            first_call_s=first,
            calls=100,
            median_s=statistics.median(ts),
            p10_s=ts_sorted[9],
            p90_s=ts_sorted[89],
            densities=[float(x) for x in d],
        )
    elif task == "pd":
        if "value_and_grad" in impl:
            vg = impl["value_and_grad"]
            nf = impl.get("forward_runs_per_grad", 1)
        else:

            def lf(u):
                return loss_from_densities(dens(PD_N, "sweep", theta_from_u(u)))

            def vg(u):
                return fd_value_and_grad(lf, u)

            nf = 7
        res = run_variational(vg, n_forward_per_grad=nf)
        res["grad_method"] = impl.get("grad_method", "central finite differences (7 runs)")
        out.update(res)
        if "pd_extra" in impl:
            out.update(impl["pd_extra"]())
    else:
        raise SystemExit(f"unknown task {task}")
    out["peak_rss_mb"] = peak_rss_mb()
    out["wall_in_process_s"] = time.perf_counter() - t_import0
    emit(out)
