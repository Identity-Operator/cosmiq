"""Pulser + pulser-simulation, QutipBackendV2 (the non-deprecated QuTiP backend). CPU only.

Units: Pulser takes rad/us and um, but integer-ns durations, and fixes C6 by the device's
Rydberg level: MockDevice (rydberg_level 70) has C6_p = 5420158.53 rad/us um^6, 5.2e-5 below
the shared C6, and QutipBackendV2 refuses custom interaction matrices. So positions are scaled
by (C6_p / C6)^(1/6): C6_p / r'^6 = C6 / r^6 exactly (the interaction is what the problem
defines; the scale is recorded in every row).
Waveforms: CustomWaveform of the shared piecewise-linear functions sampled at every integer ns
t = 0, 1, ..., T (T+1 samples, so the sequence is 1 ns longer; the amplitude is 0 from T on, so
the extra ns only adds phases and leaves every density unchanged). Pulser's RampWaveform reaches
its end value 1 ns early (4e-5 at N = 6 in an earlier test), so ramps are not used.
Hamiltonian: Pulser's 0.5*Omega*e^{-i phi}|g><r| - 0.5*delta*n (+h.c.) + interactions equals
the shared H at phi = 0. Densities: the Occupation observable at the final time.
Solver: qutip.sesolve. Settings: sampling_rate (QutipConfig, 1.0 = every ns), and QuTiP's
atol / rtol / max_step. QutipConfig has no public field for the QuTiP solver options, so they
are set on the backend's _qutip_options dict (private attribute; Pulser fills max_step and
nsteps there by default). Ladder loosest first: QuTiP defaults with max_step 10 ns; Pulser's
default max_step; then tighter atol/rtol.
"""

import numpy as np

from adapters import BaseRunner
from problems import C6

from pulser import Pulse, Register, Sequence  # noqa: E402
from pulser.backend import Occupation  # noqa: E402
from pulser.devices import MockDevice  # noqa: E402
from pulser.waveforms import CustomWaveform  # noqa: E402
from pulser_simulation import QutipBackendV2, QutipConfig  # noqa: E402

NAME = "pulser"
DEVICES = ("cpu",)
PACKAGES = ("pulser-core", "pulser-simulation", "qutip", "numpy", "scipy")
C6_PULSER = float(MockDevice.interaction_coeff)
SCALE = (C6_PULSER / C6) ** (1 / 6)


def ladders(device, purpose):
    q = [{"sampling_rate": 1.0, "max_step": 0.01},
         {"sampling_rate": 1.0, "max_step": "pulser-default"},
         {"sampling_rate": 1.0, "max_step": "pulser-default", "atol": 1e-10, "rtol": 1e-8},
         {"sampling_rate": 1.0, "max_step": "pulser-default", "atol": 1e-12, "rtol": 1e-10},
         {"sampling_rate": 1.0, "max_step": "pulser-default", "atol": 1e-13, "rtol": 1e-12}]
    return [("qutip-sesolve", q)]


def default_settings(device):
    return {"sampling_rate": 1.0, "max_step": "pulser-default", "note": "Pulser and QuTiP defaults"}


def samples(times, values):
    T = int(round(times[-1] * 1000))
    t = np.arange(T + 1) / 1000.0
    return np.interp(t, times, values)


class Runner(BaseRunner):
    def __init__(self, problem, settings, device):
        self.s = dict(settings)
        self.reg = Register({f"q{i}": (x * SCALE, y * SCALE) for i, (x, y) in enumerate(problem.positions())})

    def backend(self, problem):
        T = problem.T
        seq = Sequence(self.reg, MockDevice)
        seq.declare_channel("ryd", "rydberg_global")
        amp = samples(problem.t_amp + [T] if problem.t_amp[-1] < T else problem.t_amp,
                      problem.amp + [0.0] if problem.t_amp[-1] < T else problem.amp)
        det = samples(problem.t_det + [T] if problem.t_det[-1] < T else problem.t_det,
                      problem.det + [problem.det[-1]] if problem.t_det[-1] < T else problem.det)
        seq.add(Pulse(CustomWaveform(amp), CustomWaveform(det), 0.0), "ryd")
        cfg = QutipConfig(observables=[Occupation(evaluation_times=[1.0])], sampling_rate=self.s["sampling_rate"])
        be = QutipBackendV2(seq, config=cfg)
        opts = be._qutip_options
        if self.s.get("max_step") not in (None, "pulser-default"):
            opts["max_step"] = self.s["max_step"]
            opts["nsteps"] = 10**8  # QuTiP's per-interval step cap; Pulser's own default is T_ns / max_step
        for k in ("atol", "rtol"):
            if k in self.s:
                opts[k] = self.s[k]
        self.opts = {k: v for k, v in opts.items() if k not in ("progress_bar", "print_progress")}
        return be

    def forward(self, problem):
        res = self.backend(problem).run()
        occ = res.occupation[-1] if hasattr(res, "occupation") else res.get_result("occupation", 1.0)
        return np.asarray(occ, float)

    def info(self):
        return {"solver": "qutip.sesolve via QutipBackendV2", "qutip_options": getattr(self, "opts", None),
                "c6_pulser": C6_PULSER, "position_scale": SCALE}
