"""a-* (bench agent "a"), box side: markdown tables from a-plan.sh's rows (stdlib only).
    python3 -I ~/sb/box/a-tables.py ~/sb/out/a [label]
Reads <root>/main (cosmiq 0.3.0 + the other SDKs), <root>/v020 (cosmiq 0.2.0), <root>/f8-030,
<root>/f8-020. Every value is a warm median in seconds unless named otherwise."""

import json
import os
import sys

root = os.path.expanduser(sys.argv[1])
label = sys.argv[2] if len(sys.argv) > 2 else ""
SDKS = ["cosmiq", "scipy", "bloqade", "braket", "pulser", "pennylane"]


def rows(sub, test):
    p = os.path.join(root, sub, f"{test}.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def g(x, d=4):
    return "–" if x is None else (f"{x:.{d}g}" if isinstance(x, float) else str(x))


def e(x):
    return "–" if x is None else f"{x:.2e}"


def sset(s):
    if not s:
        return "–"
    return ", ".join(f"{k} {v}" for k, v in s.items() if k not in ("shots",))


def vers(r):
    v = r.get("versions") or {}
    return ", ".join(f"{k} {x}" for k, x in v.items() if x)


print(f"# a-tables {label}\n")
hw = None
for sub in ("main", "v020"):
    for t in ("t1", "t5", "t7"):
        for r in rows(sub, t):
            if r.get("hw"):
                hw = r["hw"]
                break
print(f"hw: {json.dumps(hw)}\n")

# ---- T7
print("## T7: gradient, knots(N = 8, P), 2 µs\n")
print("| SDK (tree) | P | grad warm median s | cold s | warm runs | warm s | method | forward variant, settings | forward warm s | forward err | grad rel L2 | grad max abs | peak RSS GiB | status |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for sub, tag in (("main", "0.3.0/others"), ("v020", "0.2.0")):
    t7 = rows(sub, "t7")
    fwd = {}
    for r in t7:
        if r.get("phase") == "result" and r.get("status") == "ok":
            fwd[(r["sdk"], r["problem"]["P"] if isinstance(r.get("problem"), dict) and "P" in r["problem"] else None)] = r
    for r in t7:
        if r.get("phase") != "grad" and r.get("status") not in ("timeout", "crash", "skipped-estimate"):
            continue
        if r.get("phase") not in ("grad", None) and r.get("status") == "ok":
            continue
        P = (r.get("problem") or {}).get("P")
        f = fwd.get((r["sdk"], P), {})
        print(f"| {r['sdk']} ({tag}) | {P} | {g(r.get('warm_median_s'))} | {g(r.get('cold_s'))} | {r.get('warm_runs', '–')} | "
              f"{', '.join(g(x) for x in r.get('warm_s', []))} | {r.get('grad_method', '–')} | {f.get('variant', '–')}: {sset(f.get('settings'))} | "
              f"{g(f.get('warm_median_s'))} | {e(f.get('max_err'))} | {e(r.get('grad_rel_l2_err'))} | {e(r.get('grad_max_abs_err'))} | "
              f"{g(r.get('peak_rss_gib'), 3)} | {r.get('status')} {r.get('error_type', '')} {str(r.get('error', ''))[:120]} |")
print()

# ---- T5
print("## T5: P-a N = 12, time per parameter set\n")
print("| SDK (tree) | B | per set s (warm median / B) | batch warm median s | cold s | warm runs | method | variant, settings | err row 0 | peak RSS GiB | status |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for sub, tag in (("main", "0.3.0/others"), ("v020", "0.2.0")):
    for r in rows(sub, "t5"):
        if r.get("phase") == "batch" or r.get("status") in ("timeout", "crash", "not-calibrated"):
            print(f"| {r['sdk']} ({tag}) | {r.get('B', '–')} | {g(r.get('warm_per_set_s'))} | {g(r.get('warm_median_s'))} | {g(r.get('cold_s'))} | "
                  f"{r.get('warm_runs', '–')} | {r.get('batch_method', '–')} | {r.get('variant', '–')}: {sset(r.get('settings'))} | "
                  f"{e(r.get('max_err_row0'))} | {g(r.get('peak_rss_gib'), 3)} | {r.get('status')} {str(r.get('error', r.get('note', '')))[:120]} |")
print()

# ---- T1
print("## T1: P-a, time to max density error ≤ 1e-5 (result rows; every search row below)\n")
print("| SDK (tree) | N | warm median s | cold s | warm runs | variant, settings | max err | engine | peak RSS GiB | status |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for sub, tag in (("main", "0.3.0/others"), ("v020", "0.2.0")):
    for r in rows(sub, "t1"):
        if r.get("phase") == "result" or r.get("status") in ("timeout", "crash"):
            eng = ((r.get("info") or {}).get("engine") or {}) if isinstance(r.get("info"), dict) else {}
            print(f"| {r['sdk']} ({tag}) | {r.get('N')} | {g(r.get('warm_median_s'))} | {g(r.get('cold_s'))} | {r.get('warm_runs', '–')} | "
                  f"{r.get('variant', '–')}: {sset(r.get('settings'))} | {e(r.get('max_err'))} | {eng.get('backend', '')} {eng.get('method', '')} n_sub {eng.get('n_sub', '')} | "
                  f"{g(r.get('peak_rss_gib'), 3)} | {r.get('status')} |")
print()
print("### T1 search rows\n")
print("| SDK (tree) | N | variant | index | settings | status | max err | cold s | warm median s |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for sub, tag in (("main", "0.3.0/others"), ("v020", "0.2.0")):
    for r in rows(sub, "t1"):
        if r.get("phase") == "search":
            print(f"| {r['sdk']} ({tag}) | {r.get('N')} | {r.get('variant')} | {r.get('index')} | {sset(r.get('settings'))} | {r.get('status')} | "
                  f"{e(r.get('max_err'))} | {g(r.get('cold_s'))} | {g(r.get('warm_median_s'))} |")
print()

# ---- F8
print("## F8 sweep (stats-0.1 §A): P-a, max density error vs SciPy DOP853 rtol 1e-8, every step setting\n")
print("| tree | N | dt ns | tol | n_sub | max err | meets 1e-5 | median s | runs | cold s |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for tag in ("030", "020", "030-t8", "020-t8"):
    p = os.path.join(root, f"f8-{tag}", "bench", "results-f8", "pa_cosmiq.jsonl")
    if not os.path.exists(p):
        continue
    for x in open(p):
        r = json.loads(x)
        if "env" in r:
            print(f"| {tag} env | {json.dumps(r['env'])[:300]} |||||||||")
            continue
        s = r["settings"]
        print(f"| {tag} | {r['N']} | {g(s['dt_ns'])} | {s['tol']:g} | {s.get('n_sub')} | {e(r['max_err'])} | {r['meets']} | {g(r['median_s'])} | {r['repeats']} | {g(r['cold_s'])} |")
print()

# ---- versions
print("## Versions read from the rows\n")
seen = set()
for sub in ("main", "v020"):
    for t in ("t1", "t5", "t7"):
        for r in rows(sub, t):
            k = (sub, r.get("sdk"), vers(r))
            if r.get("versions") and k not in seen:
                seen.add(k)
                print(f"- {sub} {r['sdk']}: {vers(r)}")
