"""Bench: the P-c problem (overhead.py's), forward and gradient, per N. Env COSMIQ_BACKEND picks the backend."""
import json, os, statistics, sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "benchmarks" / "0.1.1" / "scripts"))
import torch
import problems as P
import cosmiq as cq
from cosmiq.emulator import density
from diag_grad import spec_for_api
SPEC = spec_for_api(cq)
F64 = torch.float64
BACKEND = os.environ.get("BK", "auto")
PROB = os.environ.get("PROB", "pc")

def make(n):
    return getattr(P, PROB)(n)

def run(n, mode, reps):
    prob = make(n)
    kw = {} if BACKEND == "auto" else {"backend": BACKEND}
    def f():
        det = torch.tensor(prob.det, dtype=F64, requires_grad=(mode == "grad"))
        reg = cq.Register.from_coordinates(prob.positions())
        sch = cq.Schedule.from_drive(reg, cq.GlobalDrive(cq.pwl(prob.t_amp, prob.amp), cq.pwl(prob.t_det, det)))
        if mode == "fwd":
            emu = cq.Emulator(gradient="none", **kw)
            with torch.no_grad():
                r = emu.run(sch, observables=[density()], spec=SPEC, dt=0.002)
            return r, None
        emu = cq.Emulator(**kw)
        r = emu.run(sch, observables=[density()], spec=SPEC, dt=0.002)
        r.expectations["density"][0].mean().backward()
        return r, det.grad
    f()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); r, g = f(); ts.append(time.perf_counter() - t0)
    d = r.expectations["density"][0].detach()
    return statistics.median(ts), d, g, r

if __name__ == "__main__":
    sizes = [int(x) for x in sys.argv[1].split(",")]
    modes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["fwd", "grad"]
    for n in sizes:
        for mode in modes:
            reps = 5 if n <= 10 else 2
            t, d, g, r = run(n, mode, reps)
            info = getattr(r, "info", None)
            print(json.dumps({"N": n, "mode": mode, "backend": BACKEND, "ms": round(t * 1e3, 2),
                              "density": d.tolist(), "grad": None if g is None else g.tolist()}), flush=True)
