import os, sys, json, torch
sys.argv=["x"]
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import bench
res = {}
for bk in ("torch-kron", "rust"):
    bench.BACKEND = bk
    for n in (2, 3, 5, 6, 8, 10, 12, 13, 15):
        for mode in ("fwd", "grad"):
            t, d, g, r = bench.run(n, mode, 1)
            res[bk, n, mode] = (t, d, g)
print(f"{'N':>3} {'mode':5} {'kron ms':>9} {'rust ms':>9} {'x':>6} {'max|Δdensity|':>14} {'max|Δgrad|/max|grad|':>20}")
for n in (2, 3, 5, 6, 8, 10, 12, 13, 15):
    for mode in ("fwd", "grad"):
        tk, dk, gk = res["torch-kron", n, mode]; tr, dr, gr = res["rust", n, mode]
        dd = (dk - dr).abs().max().item()
        dg = "" if gk is None else f"{((gk-gr).abs().max()/gk.abs().max()).item():.2e}"
        print(f"{n:>3} {mode:5} {tk*1e3:9.2f} {tr*1e3:9.2f} {tk/tr:6.1f} {dd:14.2e} {dg:>20}")
