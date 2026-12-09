"""Driver (stdlib + NumPy; run it with venvs/scipy/bin/python): runs workers one at a time, each in a
fresh process of its SDK's venv, pinned to the same T cores, with a hard per-process time cap.

Environment (all optional):
  BENCH_T        threads per tool (default: usable cores, min(affinity, cgroup quota))
  BENCH_VENVS    folder of venvs: <sdk>/bin/python (pennylane on CUDA: pennylane-gpu); default venvs/
  BENCH_OUT      output folder: <test>.jsonl, refs/, logs/; default out/
  BENCH_REF_SCIPY_MAX  largest N whose reference is SciPy (default 16); above it cosmiq double tight
  BENCH_REF_RECOMPUTE=1  recompute the 3 us sweep's SciPy reference instead of reading data/ref_pa_scipy.json
Rows: every worker row plus run_id, process_wall_s, rc, and the worker's stderr tail when
it produced no row or failed. A process killed at its cap leaves a "timeout" row.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
OUT = os.path.abspath(os.path.expanduser(os.environ.get("BENCH_OUT", os.path.join(ROOT, "out"))))
VENVS = os.path.abspath(os.path.expanduser(os.environ.get("BENCH_VENVS", os.path.join(ROOT, "venvs"))))
REF_SCIPY_MAX = int(os.environ.get("BENCH_REF_SCIPY_MAX", "16"))
RUN_ID = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
BUNDLED_PA = os.path.join(ROOT, "data", "ref_pa_scipy.json")


def usable_cores() -> list:
    cores = sorted(os.sched_getaffinity(0))
    quota = None
    try:  # cgroup v2
        q = open("/sys/fs/cgroup/cpu.max").read().split()
        if q[0] != "max":
            quota = int(q[0]) / int(q[1])
    except OSError:
        try:  # cgroup v1
            q, per = (int(open(f"/sys/fs/cgroup/cpu/cpu.cfs_{k}_us").read()) for k in ("quota", "period"))
            if q > 0:
                quota = q / per
        except OSError:
            pass
    if quota is not None:
        cores = cores[: max(1, int(quota))]
    return cores


CORES = usable_cores()
T = int(os.environ.get("BENCH_T", len(CORES)))
PIN = CORES[:T]


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as err:  # noqa: BLE001
        return f"unavailable: {err}"


def hw_info() -> dict:
    gpu = sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader") if shutil.which("nvidia-smi") else None
    return {"cpu": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip(), "nproc_all": os.cpu_count(),
            "affinity": len(os.sched_getaffinity(0)),
            "cgroup_cpu": sh("cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo v1 $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"),
            "threads_T": T, "pinned_cores": f"{PIN[0]}-{PIN[-1]}" if PIN == list(range(PIN[0], PIN[-1] + 1)) else PIN,
            "mem_total_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
            "gpu": gpu, "kernel": os.uname().release}


HW = hw_info()


def env_for(sdk: str, device: str) -> dict:
    env = dict(os.environ)
    t = str(T)
    env.update(BENCH_T=t, OMP_NUM_THREADS=t, MKL_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, NUMBA_NUM_THREADS=t,
               BENCH_HW=json.dumps(HW), PYTHONHASHSEED="0", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               TF_CPP_MIN_LOG_LEVEL="2")
    env.pop("PYTHONPATH", None)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["JAX_PLATFORMS"] = "cpu"  # JAX's CPU thread pool is bounded by the core pinning
    else:
        env["JAX_PLATFORMS"] = "cuda"
    return env


def venv_python(sdk: str, device: str) -> str:
    name = "pennylane-gpu" if sdk == "pennylane" and device == "cuda" else sdk
    return os.path.join(VENVS, name, "bin", "python")


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S', time.gmtime())} {msg}"
    print(line, flush=True)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    with open(os.path.join(OUT, "logs", "driver.log"), "a") as f:
        f.write(line + "\n")


def run_proc(cmd: list, env: dict, timeout: float, tag: str):
    """Run cmd pinned to PIN; returns (rows, rc, timed_out, wall, stderr_tail)."""
    if shutil.which("taskset"):
        cmd = ["taskset", "-c", ",".join(map(str, PIN))] + cmd
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    errpath = os.path.join(OUT, "logs", f"{tag}.err")
    rows, lines = [], []
    t0 = time.perf_counter()
    with open(errpath, "a") as ferr:
        ferr.write(f"=== {time.strftime('%FT%TZ', time.gmtime())} {' '.join(cmd)[:600]}\n")
        ferr.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=ferr, env=env, text=True, start_new_session=True)

        def reader():
            for line in p.stdout:
                if line.startswith("@@ROW@@"):
                    rows.append(json.loads(line[7:]))
                else:
                    lines.append(line.rstrip())

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        timed_out = False
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        th.join(timeout=10)
    wall = time.perf_counter() - t0
    tail = []
    try:
        tail = open(errpath, errors="replace").read().splitlines()[-15:]
    except OSError:
        pass
    if lines:
        with open(errpath, "a") as ferr:
            ferr.write("--- stdout (non-row) ---\n" + "\n".join(lines[-40:]) + "\n")
    return rows, p.returncode, timed_out, wall, tail


def append(test: str, row: dict) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{test.lower()}.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def run_worker(test: str, job: dict, timeout: float) -> list:
    job = dict(job, test=test)
    sdk, device = job["sdk"], job.get("device", "cpu")
    py = venv_python(sdk, device)
    tag = f"{test.lower()}-{sdk}-{device}"
    desc = f"{test} {sdk} {device} {job['job']} {json.dumps(job.get('problem'))} B={job.get('B', '')}"
    if not os.path.exists(py):
        row = {"test": test, "sdk": sdk, "device": device, "job": job["job"], "status": "error",
               "error": f"no venv python at {py}", "problem": job.get("problem")}
        append(test, row)
        log(f"{desc}: no venv")
        return [row]
    log(f"{desc} (cap {timeout:.0f} s) ...")
    rows, rc, timed_out, wall, tail = run_proc([py, "-B", os.path.join(HERE, "worker.py"), json.dumps(job)],
                                               env_for(sdk, device), timeout, tag)
    extra = {"run_id": RUN_ID, "process_wall_s": wall, "rc": rc}
    for r in rows:
        r.update(extra)
        append(test, r)
    if timed_out:
        r = {"test": test, "sdk": sdk, "device": device, "job": job["job"], "status": "timeout", "cap_s": timeout,
             "problem": job.get("problem"), "settings": job.get("settings"), "rows_before_kill": len(rows), **extra}
        append(test, r)
        rows.append(r)
    elif not rows or rc not in (0, None):
        r = {"test": test, "sdk": sdk, "device": device, "job": job["job"], "status": "crash",
             "problem": job.get("problem"), "stderr_tail": tail, **extra}
        append(test, r)
        rows.append(r)
    last = rows[-1]
    log(f"  -> {last.get('status')} wall {wall:.1f} s"
        + (f" err {last.get('max_err'):.2e}" if isinstance(last.get("max_err"), float) else "")
        + (f" warm {last.get('warm_median_s'):.3g} s" if isinstance(last.get("warm_median_s"), float) else "")
        + (f" | {last.get('error_type')}: {str(last.get('error'))[:200]}" if last.get("error") else ""))
    return rows


# ---------------------------------------------------------------- references
def _ref_path(name: str) -> str:
    return os.path.join(OUT, "refs", name + ".json")


def ensure_ref(spec: dict, device: str = "cpu", timeout: float = 3600) -> str | None:
    import problems as P

    prob = P.make(spec)
    if spec["kind"] == "pa" and "theta" not in spec and os.environ.get("BENCH_REF_RECOMPUTE") != "1":
        bundled = json.load(open(BUNDLED_PA))
        if str(prob.n) in bundled["densities"]:
            path = _ref_path(prob.key() + "-bundled")
            if not os.path.exists(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                json.dump({"densities": bundled["densities"][str(prob.n)], "method": bundled["method"],
                           "source": bundled["source"], "settings": {"rtol": 1e-8, "atol": 1e-10},
                           "path": path}, open(path, "w"))
            return path
    solver = "scipy" if prob.n <= REF_SCIPY_MAX else "cosmiq"
    path = _ref_path(f"{prob.key()}-{solver}")
    if os.path.exists(path):
        return path
    ref_dev = device if solver == "cosmiq" else "cpu"
    job = {"ref": "dens", "solver": solver, "problem": spec, "device": ref_dev, "out": path}
    log(f"reference {solver} {prob.key()} on {ref_dev} ...")
    rows, rc, timed_out, wall, tail = run_proc([venv_python(solver, ref_dev), "-B", os.path.join(HERE, "refs.py"),
                                                json.dumps(job)], env_for(solver, ref_dev), timeout, "refs")
    log(f"  -> ref rc={rc} timed_out={timed_out} wall {wall:.1f} s")
    return path if os.path.exists(path) else None


def ensure_fdgrad(spec: dict, h: float = 1e-3, timeout: float = 3600) -> str | None:
    import problems as P

    prob = P.make(spec)
    path = _ref_path(f"{prob.key()}-fdgrad-h{h:g}")
    if os.path.exists(path):
        return path
    job = {"ref": "fdgrad", "problem": spec, "fd_h": h, "procs": T, "out": path}
    log(f"reference FD gradient {prob.key()} ({2 * len(prob.theta()) + 1} tight solves on {T} processes) ...")
    rows, rc, timed_out, wall, tail = run_proc([venv_python("scipy", "cpu"), "-B", os.path.join(HERE, "refs.py"),
                                                json.dumps(job)], env_for("scipy", "cpu"), timeout, "refs")
    log(f"  -> fdgrad rc={rc} timed_out={timed_out} wall {wall:.1f} s")
    return path if os.path.exists(path) else None


def crosscheck(spec: dict, device: str) -> None:
    """cosmiq-tight reference vs SciPy at a size both reach: written to refs/crosscheck.jsonl."""
    import problems as P

    prob = P.make(spec)
    paths = {}
    for solver in ("scipy", "cosmiq"):
        path = _ref_path(f"{prob.key()}-{solver}-xcheck")
        if not os.path.exists(path):
            job = {"ref": "dens", "solver": solver, "problem": spec, "device": device if solver == "cosmiq" else "cpu",
                   "out": path}
            run_proc([venv_python(solver, job["device"]), "-B", os.path.join(HERE, "refs.py"), json.dumps(job)],
                     env_for(solver, job["device"]), 3600, "refs")
        paths[solver] = path
    try:
        a, b = (json.load(open(paths[s]))["densities"] for s in ("scipy", "cosmiq"))
        d = max(abs(x - y) for x, y in zip(a, b))
        row = {"problem": prob.describe(), "device": device, "max_abs_diff_cosmiq_ref_vs_scipy_ref": d,
               "run_id": RUN_ID}
    except Exception as err:  # noqa: BLE001
        row = {"problem": prob.describe(), "device": device, "error": repr(err), "run_id": RUN_ID}
    os.makedirs(os.path.join(OUT, "refs"), exist_ok=True)
    with open(os.path.join(OUT, "refs", "crosscheck.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    log(f"crosscheck {prob.key()} {device}: {row}")


# ---------------------------------------------------------------- shared steps
def calibrate(test: str, sdk: str, device: str, spec: dict, cap: float, target: float, purpose="forward",
              start=None, prev=None, grad_only=False) -> dict | None:
    """tta job; returns its result row (selected settings) or None.

    prev: {variant: warm median s} at the previous size, for the worker's estimate-skip rule.
    Keep-the-pass rule (every SDK): if the process times out or crashes after some variant has already
    met the target, that pass is kept. A "result" row is built from the passing search rows (which
    carry their warm runs) and the timeout/crash is recorded in it as a note; the raw timeout or
    crash row stays in the file as well.
    """
    ref = ensure_ref(spec, device)
    if ref is None:
        log(f"no reference for {spec}; skipping {sdk}")
        return None
    rows = run_worker(test, {"job": "tta", "sdk": sdk, "device": device, "problem": spec, "ref": ref,
                             "target": target, "purpose": purpose, "start": start or {},
                             "prev_warm": prev or {}, "grad_only": grad_only}, cap)
    res = [r for r in rows if r.get("phase") == "result"]
    if res:
        return res[-1]
    by_v = {r["variant"]: r for r in rows if r.get("phase") == "search" and r.get("status") == "ok"
            and r.get("meets") and isinstance(r.get("warm_median_s"), float)}
    if not by_v:
        return rows[-1]
    last = rows[-1]
    best = min(by_v.values(), key=lambda r: r["warm_median_s"])
    after = [r.get("variant") for r in rows if r.get("phase") == "search"][-1]
    res = dict(best, phase="result", status="ok", synthesized_by="driver",
               passing={v: {"index": r["index"], "settings": r["settings"], "warm_median_s": r["warm_median_s"],
                            "cold_s": r["cold_s"], "max_err": r["max_err"]} for v, r in by_v.items()},
               note=(f"the process ended with status {last.get('status')} (cap {last.get('cap_s')} s, wall "
                     f"{last.get('process_wall_s', 0):.1f} s) ; its last row before that was "
                     f"variant '{after}'; {sorted(by_v)} had already met the target; the pass is kept"),
               ended_with={k: last.get(k) for k in ("status", "cap_s", "process_wall_s", "rc", "stderr_tail")})
    append(test, res)
    log(f"  -> kept the pass of {best['variant']} (warm {best['warm_median_s']:.3g} s) despite {last.get('status')}")
    return res


def grad_choice(sel: dict):
    """The fastest passing variant that can take gradients (cosmiq's krylov can't)."""
    cands = {v: r for v, r in (sel.get("passing") or {}).items() if not v.startswith("krylov")}
    if not cands:
        return None, None
    v = min(cands, key=lambda k: cands[k]["warm_median_s"])
    return v, cands[v]["settings"]


def selected_from(path: str, sdk: str, device: str) -> dict | None:
    """The selected settings at the largest N that met the target in a T1/T2 file."""
    best = None
    if not os.path.exists(path):
        return None
    for line in open(path):
        r = json.loads(line)
        if r.get("sdk") == sdk and r.get("device") == device and r.get("phase") == "result" and r.get("status") == "ok":
            if best is None or r["N"] >= best["N"]:
                best = r
    return best


def args_common(p):
    p.add_argument("--sdks", default=None, help="comma list (default: every SDK that supports the device)")
    p.add_argument("--target", type=float, default=1e-5)
    return p


def sdk_list(arg: str | None, device: str) -> list:
    cpu = ["cosmiq", "scipy", "bloqade", "braket", "pulser", "pennylane"]
    gpu = ["cosmiq", "pennylane"]
    return arg.split(",") if arg else (gpu if device == "cuda" else cpu)


def ints(s: str) -> list:
    return [int(x) for x in s.split(",") if x]
