"""One measurement process. Run with an SDK's venv python:

    <venv>/bin/python -B worker.py '<job json>'

Prints one "@@ROW@@{json}" line per result as soon as it has it (so a run the driver kills at
its time cap still leaves the rows it finished). Jobs:

  tta     time to accuracy: for each fast-path variant of the SDK, walk its settings loosest
          first; per setting one cold call -> max density error vs the reference; the first
          setting that meets the target gets warm runs. Then a "result" row with the fastest
          passing variant (by warm median). start={variant: index} skips looser settings that
          already failed at a smaller N.
  budget  one cold forward call with fixed settings (T3) and its memory (T4).
  batch   forward_batch of B parameter sets with fixed settings (T5).
  grad    value and gradient with fixed settings: the SDK's autodiff, else central finite
          differences (2P + 1 forward runs, step fd_h); accuracy vs a reference gradient.
  cold    T10: import time of the SDK module, first call, then 30 warm calls.
"""

import json
import os
import statistics
import sys
import time

T_START = time.perf_counter()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import measure as M  # noqa: E402
import problems as P  # noqa: E402

T_BASE = time.perf_counter()
SKIP_RATIO = 2.0  # see job_tta: a later variant is skipped when estimated > 2x the best passing time


def versions(mod):
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for p in mod.PACKAGES:
        try:
            out[p] = metadata.version(p)
        except Exception:  # noqa: BLE001
            out[p] = None
    return out


def make_runner(mod, problem, settings, device, grad=False):
    import inspect

    kw = {"grad": True} if grad and "grad" in inspect.signature(mod.Runner.__init__).parameters else {}
    return mod.Runner(problem, settings, device, **kw)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def status_of(err):
    code = getattr(err, "code", None)
    if code == "HARNESS_MEMORY_GUARD":
        return "skipped"
    name = type(err).__name__
    if code or name in ("RefusedError", "CapabilityError", "ConstraintError", "FormatError"):
        return "refused"
    if "OutOfMemory" in name or "RESOURCE_EXHAUSTED" in str(err) or isinstance(err, MemoryError):
        return "oom"
    return "error"


def main():
    # Opt-in: BENCH_PROGRESS=<s> dumps every thread's Python stack to stderr (the .err log) every <s>
    # seconds, so a call cut by its cap still shows where it was (measured progress). Off by default.
    if os.environ.get("BENCH_PROGRESS"):
        import faulthandler

        faulthandler.dump_traceback_later(float(os.environ["BENCH_PROGRESS"]), repeat=True, file=sys.stderr)
    job = json.loads(sys.argv[1])
    sdk, device = job["sdk"], job.get("device", "cpu")
    t0 = time.perf_counter()
    from adapters import load

    mod = load(sdk)
    import_s = time.perf_counter() - t0
    base = {"test": job.get("test"), "job": job["job"], "sdk": sdk, "device": device,
            "versions": versions(mod), "threads": M.threads(), "hw": M.hw(), "timing": M.TIMING_RULE,
            "import_s": import_s, "loadavg_at_start": os.getloadavg()}
    problem = P.make(job["problem"]) if "problem" in job else None
    if problem is not None:
        base.update(N=problem.n, problem=problem.describe())
    ref = load_json(job["ref"]) if job.get("ref") else None
    if ref is not None:
        base["ref"] = {k: ref.get(k) for k in ("method", "settings", "source", "path")}
    target = float(job.get("target", 1e-5))
    jobs = {"tta": job_tta, "budget": job_budget, "batch": job_batch, "grad": job_grad, "cold": job_cold}
    jobs[job["job"]](job, mod, base, problem, ref, target, device)


def job_tta(job, mod, base, problem, ref, target, device):
    purpose = job.get("purpose", "forward")
    start = job.get("start", {})
    only = job.get("variants")
    passing = {}
    tried = []  # (max_err, variant, settings, cold_s) of every setting that ran
    calls_in_process = 0
    prev = job.get("prev_warm") or {}  # {variant: warm median s} at the previous size (same SDK)
    for variant, ladder in mod.ladders(device, purpose):
        if only and variant not in only:
            continue
        if job.get("grad_only") and variant.startswith("krylov"):
            continue  # T7: only gradient-capable variants can be selected, so the others aren't walked
        if passing and variant in prev:
            # Skip a later variant whose estimated time is already worse than the best passing time
            # (every SDK): estimate = best passing time here x (this variant's time /
            # the best variant's time) at the previous size; skipped when that ratio > SKIP_RATIO.
            bv = min(passing, key=lambda k: passing[k]["warm_median_s"])
            if bv in prev and prev[bv] > 0 and prev[variant] > SKIP_RATIO * prev[bv]:
                est = passing[bv]["warm_median_s"] * prev[variant] / prev[bv]
                M.emit(dict(base, phase="search", variant=variant, status="skipped-estimate",
                            estimate_s=est, best_passing_variant=bv,
                            best_passing_s=passing[bv]["warm_median_s"], prev_warm=prev,
                            note=f"not walked: estimated {est:.3g} s, more than {SKIP_RATIO}x the best "
                                 f"passing {passing[bv]['warm_median_s']:.3g} s ({bv})"))
                continue
        i0 = int(start.get(variant, 0))
        for i in range(i0, len(ladder)):
            s = ladder[i]
            row = dict(base, phase="search", variant=variant, index=i, settings=s,
                       prior_calls_in_process=calls_in_process)
            try:
                tb, runner = M.timed(lambda: make_runner(mod, problem, s, device, grad=purpose == "grad"))
                runner.reset_peak()
                row["build_s"] = tb
                row["rss_before_gib"] = M.rss_gib()
                cold, dens = M.timed(lambda: runner.forward(problem))
                calls_in_process += 1
            except Exception as err:  # noqa: BLE001
                st = status_of(err)
                row.update(status=st, **M.error_info(err), peak_rss_gib=M.peak_rss_gib())
                M.emit(row)
                if st == "skipped":
                    break
                continue
            err = P.max_err(dens, ref["densities"])
            tried.append((err, variant, s, cold))
            row.update(cold_s=cold, max_err=err, target=target, meets=err <= target,
                       densities=[float(x) for x in dens], info=runner.info())
            if os.environ.get("BENCH_PROGRESS") and err <= target:
                # With BENCH_PROGRESS: a passing cold result before its warm runs, so a cap during them keeps it.
                M.emit(dict(row, phase="cold-done", status="ok",
                            peak_rss_gib=M.peak_rss_gib(), gpu_peak_gib=runner.gpu_peak_gib()))
            if err <= target:
                w, dens2 = M.warm_runs(lambda: runner.forward(problem), cold)
                calls_in_process += w["warm_runs"]
                row.update(w, max_err_last=P.max_err(dens2, ref["densities"]), gpu_peak_gib=runner.gpu_peak_gib())
                passing[variant] = dict(row)
            row.update(status="ok" if err <= target else "miss", peak_rss_gib=M.peak_rss_gib())
            M.emit(row)
            if err <= target:
                break
            del runner
            import gc

            gc.collect()
    if passing:
        best = min(passing.values(), key=lambda r: r["warm_median_s"])
        res = dict(best, phase="result", status="ok",
                   passing={v: {"index": r["index"], "settings": r["settings"], "warm_median_s": r["warm_median_s"],
                                "cold_s": r["cold_s"], "max_err": r["max_err"]} for v, r in passing.items()},
                   peak_rss_gib=M.peak_rss_gib())
    else:
        res = dict(base, phase="result", status="miss", note="no setting met the target", peak_rss_gib=M.peak_rss_gib())
        if tried:
            e, v, st, c = min(tried, key=lambda x: x[0])
            res["closest"] = {"max_err": e, "variant": v, "settings": st, "cold_s": c}
    res["process_s"] = time.perf_counter() - T_START
    M.emit(res)


def job_budget(job, mod, base, problem, ref, target, device):
    s = job["settings"]
    row = dict(base, phase="budget", variant=job.get("variant"), settings=s, budget_s=job.get("budget_s"))
    try:
        tb, runner = M.timed(lambda: make_runner(mod, problem, s, device))
        runner.reset_peak()
        row.update(build_s=tb, rss_before_gib=M.rss_gib())
        cold, dens = M.timed(lambda: runner.forward(problem))
        row.update(cold_s=cold, fits=cold <= float(job.get("budget_s", 1e99)), status="ok",
                   gpu_peak_gib=runner.gpu_peak_gib(), info=runner.info(), densities=[float(x) for x in dens])
        if ref is not None:
            row["max_err"] = P.max_err(dens, ref["densities"])
            row["meets"] = row["max_err"] <= target
    except Exception as err:  # noqa: BLE001
        row.update(status=status_of(err), fits=False, **M.error_info(err))
    row.update(peak_rss_gib=M.peak_rss_gib(), process_s=time.perf_counter() - T_START)
    M.emit(row)


def job_batch(job, mod, base, problem, ref, target, device):
    s, B = job["settings"], int(job["B"])
    probs = [P.pa(problem.n, th) for th in P.batch_thetas(B)]
    row = dict(base, phase="batch", variant=job.get("variant"), settings=s, B=B)
    try:
        tb, runner = M.timed(lambda: make_runner(mod, problem, s, device))
        runner.reset_peak()
        row.update(build_s=tb, rss_before_gib=M.rss_gib(), batch_method=runner.BATCH_METHOD)
        cold, out = M.timed(lambda: runner.forward_batch(probs))
        w, out2 = M.warm_runs(lambda: runner.forward_batch(probs), cold)
        row.update(cold_s=cold, **w, warm_per_set_s=w["warm_median_s"] / B, cold_per_set_s=cold / B,
                   status="ok", gpu_peak_gib=runner.gpu_peak_gib(), info=runner.info())
        out2 = np.asarray(out2)
        if ref is not None:
            row["max_err_row0"] = P.max_err(out2[0], ref["densities"])
            row["meets_row0"] = row["max_err_row0"] <= target
        row["densities_row0"] = out2[0].tolist()
    except Exception as err:  # noqa: BLE001
        row.update(status=status_of(err), **M.error_info(err))
    row.update(peak_rss_gib=M.peak_rss_gib(), process_s=time.perf_counter() - T_START)
    M.emit(row)


def fd_value_and_grad(runner, problem, h):
    th = problem.theta()
    f0 = P.loss_from_densities(runner.forward(problem))
    g = np.zeros_like(th)
    for k in range(len(th)):
        e = np.zeros_like(th)
        e[k] = h
        fp = P.loss_from_densities(runner.forward(problem.from_theta(th + e)))
        fm = P.loss_from_densities(runner.forward(problem.from_theta(th - e)))
        g[k] = (fp - fm) / (2 * h)
    return f0, g


def job_grad(job, mod, base, problem, ref, target, device):
    s = job["settings"]
    h = float(job.get("fd_h", 1e-2))
    row = dict(base, phase="grad", variant=job.get("variant"), settings=s, n_params=len(problem.theta()))
    try:
        tb, runner = M.timed(lambda: make_runner(mod, problem, s, device, grad=True))
        runner.reset_peak()
        row.update(build_s=tb, rss_before_gib=M.rss_gib())
        # cold_s: the first gradient call in the process (autodiff: includes tracing/JIT)
        cold, native = M.timed(lambda: None if job.get("force_fd") else runner.value_and_grad(problem))
        if native is None:
            method = f"central finite differences, step {h} rad/us absolute, {2 * len(problem.theta()) + 1} forward runs"
            fn = lambda: fd_value_and_grad(runner, problem, h)  # noqa: E731
            cold, (f, g) = M.timed(fn)
        else:
            method = runner.GRAD_METHOD
            fn = lambda: runner.value_and_grad(problem)  # noqa: E731
        w, (f2, g2) = M.warm_runs(fn, cold, budget_s=job.get("warm_budget_s"))
        row.update(grad_method=method, cold_s=cold, **w, loss=f2, grad=np.asarray(g2).tolist(), status="ok",
                   gpu_peak_gib=runner.gpu_peak_gib(), info=runner.info())
        if job.get("ref_grad"):
            rg = load_json(job["ref_grad"])
            gr = np.asarray(rg["grad"])
            g2 = np.asarray(g2)
            row.update(grad_rel_l2_err=float(np.linalg.norm(g2 - gr) / np.linalg.norm(gr)),
                       grad_max_abs_err=float(np.max(np.abs(g2 - gr))), loss_minus_ref=f2 - rg["loss"],
                       ref_grad={k: rg.get(k) for k in ("method", "settings", "fd_h")})
    except Exception as err:  # noqa: BLE001
        row.update(status=status_of(err), **M.error_info(err))
    row.update(peak_rss_gib=M.peak_rss_gib(), process_s=time.perf_counter() - T_START)
    M.emit(row)


def job_cold(job, mod, base, problem, ref, target, device):
    s = job["settings"]
    row = dict(base, phase="cold", variant=job.get("variant"), settings=s,
               numpy_import_s=T_BASE - T_START, process_to_ready_s=time.perf_counter() - T_START)
    try:
        tb, runner = M.timed(lambda: make_runner(mod, problem, s, device))
        first, dens = M.timed(lambda: runner.forward(problem))
        ts = []
        for _ in range(int(job.get("calls", 30))):
            t, dens = M.timed(lambda: runner.forward(problem))
            ts.append(t)
        ts_sorted = sorted(ts)
        row.update(build_s=tb, first_call_s=first, warm_calls=len(ts), warm_median_s=statistics.median(ts),
                   warm_p10_s=ts_sorted[len(ts) // 10], warm_p90_s=ts_sorted[(9 * len(ts)) // 10],
                   status="ok", info=runner.info())
        if ref is not None:
            row["max_err"] = P.max_err(dens, ref["densities"])
    except Exception as err:  # noqa: BLE001
        row.update(status=status_of(err), **M.error_info(err))
    row.update(peak_rss_gib=M.peak_rss_gib(), process_s=time.perf_counter() - T_START)
    M.emit(row)


if __name__ == "__main__":
    main()
