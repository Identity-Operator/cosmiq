"""The exits E1b-L, E1c-L, E2-L and E1e (contracts R8, as amended by A1), as one driver.

The 2,000-step runs (the exit model) take minutes, so they run only when asked
(`COSMIQ_RUNTIME_EXITS=1`, on the rented box), with independent runs in parallel processes
(A1). The same driver runs the fast toy in seconds in `check_all`, so its code is tested
everywhere. The signals come from the fixture's markers, never from log events (M4).

All in parallel: the reference run (with E2-L's audit hook), E1e's plain run, E1b-L's three
stops and its process-group stop, E1c-L's three kills and the kill after a failed commit, each
stopped or killed run resumed as soon as it ended, and the resume after a byte flip.

**The rules.** Every resume is checked against the written fallback (R6, M1): the decoded
checkpoint's state digest equals the one the save event recorded, the resumed process's state
right after `steps()` equals it too (state and generators), and the resumed run completes. With
the CPU claim, each continued run's final state and result also equal the reference's."""

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cosmiq.runtime import _checkpoint, _steps, _store
from cosmiq.runtime._local import LocalRun, Runtime

from ._helpers import committed, decoded_digests, marker_pid, restored, saved, wait_for

TESTS = Path(__file__).resolve().parent.parent
"""The directory the fixtures import from (`runtime.fixtures...`)."""


@dataclass(frozen=True)
class Plan:
    name: str
    runtime: Runtime[..., Any]
    module: str
    build: Callable[[], dict[str, object]]
    total: int
    save_every: int
    span: tuple[int, int]
    claim: bool
    cfg: dict[str, Any] = field(default_factory=dict)

    def save_steps(self) -> list[int]:
        low, high = self.span
        return [k for k in range(low, high + 1) if (k + 1) % self.save_every == 0]


def draws(plan: Plan) -> dict[str, Any]:
    """The seeded steps: E1b-L's from Random(7) in the span, E1c-L's from Random(8) among the
    save steps in it (a kill after boundary k's commit needs a save at k), and the failed
    commit's from Random(9) among them."""
    low, high = plan.span
    return {
        "e1b": _seeded(7).sample(range(low, high + 1), 3),
        "e1c": _seeded(8).sample(plan.save_steps(), 3),
        "e1c_ii": _seeded(9).choice(plan.save_steps()),
    }


def _seeded(seed: int) -> random.Random:
    return random.Random(seed)  # noqa: S311 (seeded test draws, R8)


def _cfg(plan: Plan, **more: Any) -> dict[str, Any]:
    return {**plan.cfg, "steps": plan.total, **more}


def _started(plan: Plan, run_dir: Path, cfg: dict[str, Any]) -> "Future[LocalRun]":
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(plan.runtime.local, cfg, run_dir=run_dir)
    pool.shutdown(wait=False)
    return future


def run(plan: Plan, run_dir: Path, **more: Any) -> LocalRun:
    return plan.runtime.local(_cfg(plan, **more), run_dir=run_dir)


def resume(plan: Plan, run_dir: Path, source: Path) -> LocalRun:
    return plan.runtime.local(_cfg(plan), run_dir=run_dir, resume_from=source)


def interrupted(
    plan: Plan, run_dir: Path, k: int, when: str, sig: int, *, fail_commit: bool = False
) -> LocalRun:
    """A run signalled at its marker k: SIGINT at once; SIGKILL once the commit it must leave
    behind is observed (k's; or, after a failed commit at k, the one before)."""
    cfg = _cfg(plan, marker_at=k, marker_when=when)
    if fail_commit:
        cfg["fail_commits_at"] = k
    future = _started(plan, run_dir, cfg)
    pid = marker_pid(run_dir, k, ended=future.done)
    if sig == signal.SIGKILL:
        last = k - plan.save_every if fail_commit else k
        wait_for(run_dir / ".ckpt" / _store.marker_name(last), ended=future.done)
    os.kill(pid, sig)
    return future.result()


def resumed_after(plan: Plan, base: Path, name: str, signalled: "Future[LocalRun]") -> LocalRun:
    """The resume of a signalled run, started as soon as that run ended."""
    return resume(plan, base / f"{name}-resume", signalled.result().run_dir)


def flipped(plan: Plan, base: Path, killed: "Future[LocalRun]", k: int) -> LocalRun:
    """E1c-L (iii): a copy of a killed run, one byte flipped in its newest committed checkpoint
    (k), resumed."""
    source = killed.result().run_dir
    copy = base / "e1c-iii-source"
    shutil.copytree(source, copy)
    damaged = copy / ".ckpt" / _store.checkpoint_name(k)
    data = bytearray(damaged.read_bytes())
    data[len(data) // 2] ^= 0x01
    damaged.write_bytes(bytes(data))
    return resume(plan, base / "e1c-iii-resume", copy)


def group_stop(plan: Plan, run_dir: Path, k: int) -> dict[str, Any]:
    """R4.6: `train.local` in a helper process of its own session; SIGINT to its whole group."""
    cfg = _cfg(plan, marker_at=k, marker_when="body")
    code = (
        "import json, sys\n"
        f"from {plan.module} import train\n"
        "run = train.local(json.loads(sys.argv[1]), run_dir=sys.argv[2])\n"
        "print(json.dumps({'status': run.status, 'exit_code': run.exit_code}))\n"
    )
    helper = subprocess.Popen(  # noqa: S603 (our own interpreter and code)
        [sys.executable, "-c", code, json.dumps(cfg), str(run_dir)],
        cwd=TESTS,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        marker_pid(run_dir, k, ended=lambda: helper.poll() is not None)
        os.killpg(helper.pid, signal.SIGINT)
        out, _ = helper.communicate(timeout=600)
    finally:
        if helper.poll() is None:  # the run hung
            helper.kill()
            helper.wait()
    outcome: dict[str, Any] = json.loads(out)
    outcome["committed"] = committed(run_dir)
    outcome["helper_exit"] = helper.returncode
    return outcome


def plain(plan: Plan, out: Path) -> dict[str, Any]:
    """E1e's plain run: `train(cfg)` in a fresh process, `steps()` as `range`."""
    code = (
        "import json, sys\n"
        f"from {plan.module} import train\n"
        "print(json.dumps(train(json.loads(sys.argv[1]))))\n"
    )
    began = time.monotonic()
    done = subprocess.run(  # noqa: S603 (our own interpreter and code)
        [sys.executable, "-c", code, json.dumps(_cfg(plan, digest_out=str(out)))],
        cwd=TESTS,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "returncode": done.returncode,
        "result": json.loads(done.stdout) if done.returncode == 0 else done.stderr[-2000:],
        "digests": json.loads(out.read_text()) if out.exists() else None,
        "seconds": time.monotonic() - began,
    }


def final_digests(run: LocalRun) -> dict[str, str]:
    event = saved(run, run.events[-1]["last_save"])
    return {"state_sha256": event["state_sha256"], "rng_sha256": event["rng_sha256"]}


def check_resume(
    plan: Plan, source: LocalRun, resumed: LocalRun, reference: LocalRun, step: int
) -> dict[str, Any]:
    """One resume against the fallback rule (always) and the claim (when there's one)."""
    event = saved(source, step)
    recorded = {"state_sha256": event["state_sha256"], "rng_sha256": event["rng_sha256"]}
    start = resumed.events[0]
    after = restored(resumed.run_dir)
    checks = {
        "resumed_from_step": start.get("resume_step") == step,
        "decoded_equals_saved": decoded_digests(source.run_dir, step) == recorded,
        "restored_equals_saved": {k: after[k] for k in recorded} == recorded,
        "completed": resumed.status == "completed",
        "reached_the_end": resumed.events[-1]["last_save"] == plan.total - 1,
    }
    ours, theirs = final_digests(resumed), final_digests(reference)
    continued = {
        "final_state_sha256_equal": ours["state_sha256"] == theirs["state_sha256"],
        "final_rng_sha256_equal": ours["rng_sha256"] == theirs["rng_sha256"],
        "result_equal": resumed.result == reference.result,
    }
    if plan.claim:
        checks.update(continued)
    else:
        checks.update({f"{k} (recorded, not claimed)": v for k, v in continued.items()})
    graded = {k: v for k, v in checks.items() if "not claimed" not in k}
    return {"step": step, "checks": checks, "pass": all(graded.values())}


def _fallbacks(run: LocalRun) -> list[tuple[Any, Any]]:
    return [(e["step"], e["code"]) for e in run.events if e["type"] == "checkpoint_fallback"]


def run_exits(plan: Plan, base: Path) -> dict[str, Any]:
    """Every exit of the plan; the record (each exit's checks and verdict, the timings)."""
    picked = draws(plan)
    began = time.monotonic()
    with ThreadPoolExecutor(max_workers=32) as pool:
        reference_f = pool.submit(run, plan, base / "reference", audit=True)
        probe_f = pool.submit(
            lambda: plan.runtime.local(
                {**plan.cfg, "steps": 3, "audit": True, "audit_probe": True},
                run_dir=base / "probe",
            )
        )
        plain_f = pool.submit(plain, plan, base / "plain-digests.json")
        stops_f = [
            pool.submit(interrupted, plan, base / f"e1b-{k}", k, "body", signal.SIGINT)
            for k in picked["e1b"]
        ]
        group_f = pool.submit(group_stop, plan, base / "e1b-group", picked["e1b"][0])
        kills_f = [
            pool.submit(interrupted, plan, base / f"e1c-{k}", k, "after_save", signal.SIGKILL)
            for k in picked["e1c"]
        ]
        k_ii = picked["e1c_ii"]
        failed_f = pool.submit(
            interrupted, plan, base / "e1c-ii", k_ii, "after_save", signal.SIGKILL, fail_commit=True
        )
        stop_resumes_f = [
            pool.submit(resumed_after, plan, base, f"e1b-{k}", f)
            for k, f in zip(picked["e1b"], stops_f, strict=True)
        ]
        kill_resumes_f = [
            pool.submit(resumed_after, plan, base, f"e1c-{k}", f)
            for k, f in zip(picked["e1c"], kills_f, strict=True)
        ]
        failed_resume_f = pool.submit(resumed_after, plan, base, "e1c-ii", failed_f)
        flipped_f = pool.submit(flipped, plan, base, kills_f[0], picked["e1c"][0])
        reference = reference_f.result()
        phase1 = time.monotonic() - began
        stops = [f.result() for f in stops_f]
        stop_resumes = [f.result() for f in stop_resumes_f]
        kills = [f.result() for f in kills_f]
        kill_resumes = [f.result() for f in kill_resumes_f]
        failed, failed_resume = failed_f.result(), failed_resume_f.result()
        flipped_resume = flipped_f.result()
        group = group_f.result()
        plain_run = plain_f.result()
        probe = probe_f.result()
    record: dict[str, Any] = {
        "plan": {
            "name": plan.name,
            "total": plan.total,
            "save_every": plan.save_every,
            "span": plan.span,
            "claim": plan.claim,
        },
        "draws": picked,
        "seconds": {"reference": phase1, "all": time.monotonic() - began},
    }
    record["E1b-L"] = _e1b(plan, picked, stops, stop_resumes, reference, group)
    record["E1c-L"] = _e1c(
        plan,
        picked,
        list(kills),
        list(kill_resumes),
        failed,
        failed_resume,
        flipped_resume,
        reference,
    )
    record["E2-L"] = _e2(reference, probe)
    record["E1e"] = _e1e(plan, reference, plain_run)
    record["timing"] = _timing(reference)
    record["pass"] = all(record[k]["pass"] for k in ("E1b-L", "E1c-L", "E2-L", "E1e"))
    return record


def _e1b(
    plan: Plan,
    picked: dict[str, Any],
    stops: list[LocalRun],
    resumes: list[LocalRun],
    reference: LocalRun,
    group: dict[str, Any],
) -> dict[str, Any]:
    runs = []
    for k, stop, resumed in zip(picked["e1b"], stops, resumes, strict=True):
        end = stop.events[-1]
        stopped: dict[str, Any] = {
            "status": stop.status,
            "exit_code": stop.exit_code,
            "committed": committed(stop.run_dir),
            "final_commit": end.get("final_commit"),
        }
        newest = max(stopped["committed"], default=-1)
        ok = stop.status == "stopped" and newest == k and end["final_commit"] is True
        check = check_resume(plan, stop, resumed, reference, k)
        runs.append({"k": k, "stop": stopped, "stop_pass": ok, "resume": check})
    group_pass = (
        group["status"] == "stopped" and max(group["committed"], default=-1) >= picked["e1b"][0]
    )
    return {
        "runs": runs,
        "group": group,
        "group_pass": group_pass,
        "pass": all(r["stop_pass"] and r["resume"]["pass"] for r in runs) and group_pass,
    }


def _e1c(
    plan: Plan,
    picked: dict[str, Any],
    kills: list[LocalRun],
    resumes: list[LocalRun],
    failed: LocalRun,
    failed_resume: LocalRun,
    flipped_resume: LocalRun,
    reference: LocalRun,
) -> dict[str, Any]:
    runs = []
    for k, kill, resumed in zip(picked["e1c"], kills, resumes, strict=True):
        check = check_resume(plan, kill, resumed, reference, k)
        ok = kill.status == "lost" and not _fallbacks(resumed)
        runs.append(
            {
                "k": k,
                "status": kill.status,
                "exit_code": kill.exit_code,
                "kill_pass": ok,
                "resume": check,
            }
        )
    k_ii = picked["e1c_ii"]
    previous = k_ii - plan.save_every
    ii_check = check_resume(plan, failed, failed_resume, reference, previous)
    ii = {
        "k": k_ii,
        "status": failed.status,
        "committed": committed(failed.run_dir),
        "saved_but_uncommitted": (failed.run_dir / ".ckpt" / _store.checkpoint_name(k_ii)).exists(),
        "fallbacks": _fallbacks(failed_resume),
        "resume": ii_check,
    }
    ii["pass"] = (
        failed.status == "lost"
        and k_ii not in ii["committed"]
        and not ii["fallbacks"]
        and ii_check["pass"]
    )
    k_iii = picked["e1c"][0]
    iii_check = check_resume(plan, kills[0], flipped_resume, reference, k_iii - plan.save_every)
    iii = {
        "k": k_iii,
        "fallbacks": _fallbacks(flipped_resume),
        "resume": iii_check,
    }
    iii["pass"] = iii["fallbacks"] == [(k_iii, "CHECKPOINT_SHA256")] and iii_check["pass"]
    return {
        "runs": runs,
        "failed_commit": ii,
        "byte_flip": iii,
        "pass": all(r["kill_pass"] and r["resume"]["pass"] for r in runs)
        and ii["pass"]
        and iii["pass"],
    }


def _e2(reference: LocalRun, probe: LocalRun) -> dict[str, Any]:
    seen = json.loads((reference.run_dir / "audit.json").read_text())
    control = json.loads((probe.run_dir / "audit.json").read_text())
    return {
        "events": seen["events"],
        "names": seen["names"],
        "control_events": control["events"],
        "completed": reference.status == "completed",
        "pass": seen["events"] == 0 and control["events"] >= 1 and reference.status == "completed",
    }


def _e1e(plan: Plan, reference: LocalRun, plain_run: dict[str, Any]) -> dict[str, Any]:
    last = plan.total - 1
    checkpoint = _checkpoint.load_checkpoint(
        reference.run_dir / ".ckpt" / _store.checkpoint_name(last)
    )
    state = plan.build()
    _steps.load(state, checkpoint)
    restored_digests = {
        "state_sha256": _checkpoint.digest(_checkpoint.trees(state)),
        "rng_sha256": _checkpoint.digest(_checkpoint.capture_rng(), "rng"),
    }
    recorded = final_digests(reference)
    checks = {
        "plain_completed": plain_run["returncode"] == 0,
        "local_completed": reference.status == "completed",
        "decoded_equals_saved": decoded_digests(reference.run_dir, last) == recorded,
        "restored_equals_saved": restored_digests == recorded,
    }
    digests = plain_run["digests"] or {}
    equal = {
        "final_state_sha256_equal": digests.get("state_sha256") == recorded["state_sha256"],
        "final_rng_sha256_equal": digests.get("rng_sha256") == recorded["rng_sha256"],
        "result_equal": plain_run["result"] == reference.result,
    }
    if plan.claim:
        checks.update(equal)
    return {
        "checks": checks,
        "recorded_not_claimed": {} if plan.claim else equal,
        "plain_seconds": plain_run["seconds"],
        "pass": all(checks.values()),
    }


def _timing(reference: LocalRun) -> dict[str, Any]:
    saves = [e for e in reference.events if e["type"] == "checkpoint_saved"]
    out: dict[str, Any] = {"saves": len(saves)}
    if len(saves) >= 2:
        steps = saves[-1]["step"] - saves[0]["step"]
        out["seconds_per_step"] = (saves[-1]["t"] - saves[0]["t"]) / steps
    return out
