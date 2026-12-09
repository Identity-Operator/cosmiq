"""cosmiq 0.1.0 (PyPI wheel, sha256 checked by setup.sh) through its public API.

Units: canonical (us, um, rad/us), cosmiq's own; no conversion.
Device: a benchmark spec derived from cosmiq-ref-1: C6 set to the shared 2*pi*862690, the window,
atom count and spacing limits widened, value resolutions set to 1e-9 and slew limits lifted so
no value is rounded or refused (the shared problem uses values outside cosmiq-ref-1's limits,
e.g. Omega = 2*pi*2.5 MHz > its 2*pi*2.4 MHz cap). Every field changed is in SPEC_CHANGES and
in every row.
Fast path: Emulator(device=..., precision, method, tol) with everything else "auto";
gradient="none" plus torch.no_grad() for values-only calls (the documented values-only path);
gradient="auto" (the adjoint) with loss.backward() for gradients. dt = the cell length (every
knot is on a 10 ns grid, so 10/5/2/1/0.5 ns all work).
Batch: one run with [B, K] value tensors (cosmiq's batch axis).
Threads: torch.set_num_threads(BENCH_T).
"""

import os

import numpy as np
import torch

import cosmiq as cq
from cosmiq.emulator import density

from adapters import BaseRunner
from problems import C6

NAME = "cosmiq"
DEVICES = ("cpu", "cuda")
PACKAGES = ("cosmiq", "torch", "numpy", "pydantic")
torch.set_num_threads(int(os.environ.get("BENCH_T", torch.get_num_threads())))
F64 = torch.float64

SPEC_CHANGES = {
    "device.id": "bench", "species.c6": C6, "geometry.half_width": 2000.0,
    "geometry.half_height": 2000.0, "geometry.max_atoms": 64, "geometry.min_spacing": 1.0,
    "geometry.position_resolution": 1e-6, "timing.clock_period": 0.0005, "timing.min_segment": 0.0005, "timing.max_duration": 50.0,
    "analog.rydberg_global.amplitude.max": 1000.0, "analog.rydberg_global.amplitude.resolution": 1e-9,
    "analog.rydberg_global.amplitude.slew_max": 1e12,
    "analog.rydberg_global.detuning.min": -1000.0, "analog.rydberg_global.detuning.max": 1000.0,
    "analog.rydberg_global.detuning.resolution": 1e-9, "analog.rydberg_global.detuning.slew_max": 1e12,
}


def _spec():
    data = cq.devices.get("cosmiq-ref-1").model_dump()
    for path, value in SPEC_CHANGES.items():
        node = data
        *head, last = path.split(".")
        for k in head:
            node = node[k]
        if last not in node:
            raise KeyError(f"cosmiq-ref-1 has no field {path}")
        node[last] = value
    return cq.devices.DeviceSpec.model_validate(data)


SPEC = _spec()

_FWD_SPLIT = [(0.01, 1e-5), (0.005, 1e-5), (0.002, 1e-5), (0.002, 1e-6), (0.001, 1e-6), (0.0005, 1e-7)]
_FWD_SINGLE = [(0.01, 1e-5), (0.005, 1e-5), (0.002, 1e-5), (0.001, 1e-5), (0.002, 2e-6), (0.001, 2e-6)]


def ladders(device, purpose):
    if device == "cuda":
        out = [("split-single", [{"precision": "single", "method": "auto", "dt": d, "tol": t} for d, t in _FWD_SINGLE]),
               ("split-double", [{"precision": "double", "method": "auto", "dt": d, "tol": t} for d, t in _FWD_SPLIT])]
    else:
        out = [("split-double", [{"precision": "double", "method": "auto", "dt": d, "tol": t} for d, t in _FWD_SPLIT])]
    # krylov on CUDA took 10-20x as long as split at N = 4, 6 in a first test (cold 4-15 s against
    # 0.5-2 s), so it is tried on CUDA only with BENCH_COSMIQ_KRYLOV_CUDA=1.
    if purpose == "forward" and (device != "cuda" or os.environ.get("BENCH_COSMIQ_KRYLOV_CUDA") == "1"):
        out.append(("krylov-double", [{"precision": "double", "method": "krylov", "dt": d, "tol": t}
                                      for d, t in _FWD_SPLIT]))
    return out


def default_settings(device):
    return {"precision": "auto", "method": "auto", "dt": None, "tol": None,
            "note": "Emulator() defaults; dt=None is the device clock (cosmiq-ref-1: 4 ns)"}


def reference_settings():
    """Tight settings when cosmiq is the reference (N above the SciPy reference's reach)."""
    return {"precision": "double", "method": "auto", "dt": 0.0005, "tol": 1e-9}


class Runner(BaseRunner):
    BATCH_METHOD = "one run with [B, K] value tensors (cosmiq's batch axis)"
    GRAD_METHOD = "adjoint (gradient='auto'), loss.backward()"

    def __init__(self, problem, settings, device, grad=False):
        self.dev = torch.device(device)
        self.s = dict(settings)
        self.grad = grad
        kw = {k: self.s[k] for k in ("precision", "method", "tol") if self.s.get(k) is not None}
        if not grad:
            kw["gradient"] = "none"
        self.emu = cq.Emulator(device=self.dev, **kw)
        self.reg = cq.Register.from_coordinates(problem.positions())
        self.t_amp, self.t_det = list(problem.t_amp), list(problem.t_det)
        self.last = None

    def _sched(self, amp, det):
        drive = cq.GlobalDrive(cq.pwl(self.t_amp, amp), cq.pwl(self.t_det, det))
        return cq.Schedule.from_drive(self.reg, drive)

    def _run(self, sched):
        kw = {"observables": [density()], "spec": SPEC}
        if self.s.get("dt") is not None:
            kw["dt"] = self.s["dt"]
        r = self.emu.run(sched, **kw)
        self.last = r
        return r.expectations["density"]

    def _sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def forward(self, problem):
        with torch.no_grad():
            d = self._run(self._sched(torch.tensor(problem.amp, dtype=F64), torch.tensor(problem.det, dtype=F64)))
            out = d[0].double().cpu().numpy()
        self._sync()
        return out

    def forward_batch(self, problems):
        amp = torch.tensor([p.amp for p in problems], dtype=F64)
        det = torch.tensor([p.det for p in problems], dtype=F64)
        with torch.no_grad():
            out = self._run(self._sched(amp, det)).double().cpu().numpy()
        self._sync()
        return out

    def value_and_grad(self, problem):
        th = torch.tensor(problem.theta(), dtype=F64, requires_grad=True)
        if problem.wrt == "det":
            amp, det = torch.tensor(problem.amp, dtype=F64), th
        else:
            k = len(problem.amp) - 2
            z = torch.zeros(1, dtype=F64)
            amp, det = torch.cat([z, th[:k], z]), th[k:]
        loss = self._run(self._sched(amp, det))[0].mean()
        loss.backward()
        self._sync()
        return float(loss.detach().cpu()), th.grad.double().cpu().numpy()

    def reset_peak(self):
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.dev)

    def gpu_peak_gib(self):
        if self.dev.type == "cuda":
            return torch.cuda.max_memory_allocated(self.dev) / 2**30
        return None

    def info(self):
        if self.last is None:
            return {}
        rep = self.last.report
        try:
            e = rep.engines[0]
            return {"engine": {k: getattr(e, k, None) for k in (
                "method", "backend", "dtype", "n_sub", "order", "error_estimate", "certificate",
                "gradient_mode", "estimate_seconds", "wall_seconds", "peak_memory")},
                "verified": getattr(rep, "verified", None), "notes": [str(x) for x in getattr(e, "notes", ())][:6]}
        except Exception as err:  # noqa: BLE001
            return {"report_error": repr(err)}
