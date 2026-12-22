"""Peak RSS of one run (fresh process): pulse(N, n_t) from problems.py, forward or gradient."""
import json, os, resource, subprocess, sys, time
CHILD = r'''
import os, resource, sys, time, json
sys.path.insert(0, os.environ["COSMIQ_BENCH_SCRIPTS"])
import torch
torch.set_num_threads(2)
import problems as P, cosmiq as cq
from cosmiq.emulator import density
from diag_grad import spec_for_api
n, mode, bk, cells = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
SPEC = spec_for_api(cq)
prob = P.pulse(n, cells)
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
amp = torch.tensor(prob.amp, dtype=torch.float64, requires_grad=(mode=="grad"))
reg = cq.Register.from_coordinates(prob.positions())
sch = cq.Schedule.from_drive(reg, cq.GlobalDrive(cq.pwl(prob.t_amp, amp), cq.pwl(prob.t_det, prob.det)))
emu = cq.Emulator(backend=bk, **({"gradient": "none"} if mode == "fwd" else {}))
base = rss()
t0 = time.perf_counter()
if mode == "fwd":
    with torch.no_grad():
        r = emu.run(sch, observables=[density()], spec=SPEC, dt=0.01)
else:
    r = emu.run(sch, observables=[density()], spec=SPEC, dt=0.01)
    r.expectations["density"][0].sum().backward()
t = time.perf_counter() - t0
d = r.expectations["density"][0].detach()
print(json.dumps({"N": n, "mode": mode, "backend": bk, "s": t, "peak_bytes": rss(), "base_bytes": base,
                  "state_bytes": 16 << n, "density0": float(d[0]), "grad0": None if mode == "fwd" else float(amp.grad[1])}))
'''
SCRIPTS = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "benchmarks" / "0.1.1" / "scripts")

if __name__ == "__main__":
    sizes = [int(x) for x in sys.argv[1].split(",")]
    cells = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    for n in sizes:
        for mode in ("fwd", "grad"):
            for bk in ("torch-kron", "rust"):
                out = subprocess.run([sys.executable, "-c", CHILD, str(n), mode, bk, str(cells)], capture_output=True, text=True,
                                     env={**os.environ, "OMP_NUM_THREADS": "2", "COSMIQ_BENCH_SCRIPTS": SCRIPTS})
                line = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr[-400:]
                print(line, flush=True)
