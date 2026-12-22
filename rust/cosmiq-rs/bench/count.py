import sys, time, torch
sys.argv=["x"]
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import bench
from cosmiq.emulator import _rust
stat = {"fwd_layers":0, "fwd_s":0.0, "bwd_layers":0, "bwd_s":0.0}
of, ob = _rust.forward, _rust.backward
def f(steps, x, a, b):
    t=time.perf_counter(); r=of(steps,x,a,b); stat["fwd_s"]+=time.perf_counter()-t; stat["fwd_layers"]+= (b-a)*x.shape[0]; return r
def g(steps, pair, need):
    t=time.perf_counter(); r=ob(steps,pair,need); stat["bwd_s"]+=time.perf_counter()-t; stat["bwd_layers"]+=steps.count*pair.shape[1]; return r
_rust.forward, _rust.backward = f, g
bench.BACKEND="rust"
for n in (8, 12, 15):
    for mode in ("fwd","grad"):
        bench.run(n, mode, 1)  # warm (2 calls)
        for k in stat: stat[k]=0
        t,d,gr,r = bench.run(n, mode, 1)
        # stat now covers warm-up call inside run (f() once) + 1 rep: halve
        L=stat["fwd_layers"]/2; Lb=stat["bwd_layers"]/2; fs=stat["fwd_s"]/2; bs=stat["bwd_s"]/2
        D=2**n
        print(f"N={n} {mode}: total {t*1e3:.1f} ms | fwd {L:.0f} layers {fs*1e3:.1f} ms -> {fs/L/D/n*1e9:.3f} ns/(amp·gate) | bwd {Lb:.0f} layers {bs*1e3:.1f} ms" + (f" -> {bs/max(Lb,1)/D/n*1e9:.3f} ns" if Lb else "") + f" | non-kernel {(t-fs-bs)*1e3:.1f} ms")
