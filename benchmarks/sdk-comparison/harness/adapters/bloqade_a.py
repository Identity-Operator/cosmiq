"""bloqade-analog, its Python emulator (bloqade.python()), the only emulator backend it ships
(.julia() raises NotImplementedError). CPU only.

Units: bloqade uses us, um and rad/us, the canonical units; its RB_C6 = 2 pi * 862690 equals
the shared C6, so no conversion.
Program: start.add_position(positions).rydberg.rabi.amplitude.uniform.piecewise_linear(...)
.detuning.uniform.piecewise_linear(...).bloqade.python(), rebuilt from literal values on every
call (bloqade's args path re-runs flatten/assign/codegen on every call too, so there is no
build-once path that skips work).
Exact densities: run_callback() hands over the final state; <n_i> = local_trace(diag(0, 1), i).
Fast path: waveform_runtime="python" (codegen; the default "interpret" uses exact Decimal
arithmetic and took 2.2x as long in an earlier test). Solver dop853 with bloqade's rtol = 1e-14; atol
ladder 1e-7 (bloqade default) .. 1e-9.
Threads: its ODE is scipy's single-threaded dop853; NUMBA_NUM_THREADS = BENCH_T.
"""

import numpy as np

from adapters import BaseRunner

from bloqade.analog import start  # noqa: E402

NAME = "bloqade"
DEVICES = ("cpu",)
PACKAGES = ("bloqade-analog", "numpy", "scipy", "numba")
_NOP = np.diag([0.0, 1.0])


def ladders(device, purpose):
    return [("python-dop853", [{"waveform_runtime": "python", "solver_name": "dop853", "rtol": 1e-14, "atol": a}
                               for a in (1e-7, 3e-8, 1e-8, 3e-9, 1e-9, 3e-10)])]


def default_settings(device):
    return {"waveform_runtime": "interpret", "solver_name": "dop853", "rtol": 1e-14, "atol": 1e-7,
            "note": "bloqade defaults (interpret runtime)"}


def _pwl_args(times, values):
    return [round(float(b - a), 9) for a, b in zip(times[:-1], times[1:])], [float(v) for v in values]


class Runner(BaseRunner):
    def __init__(self, problem, settings, device):
        self.s = dict(settings)
        self.n = problem.n

    def routine(self, problem):
        da, va = _pwl_args(problem.t_amp, problem.amp)
        dd, vd = _pwl_args(problem.t_det, problem.det)
        prog = (start.add_position(problem.positions())
                .rydberg.rabi.amplitude.uniform.piecewise_linear(da, va)
                .detuning.uniform.piecewise_linear(dd, vd))
        return prog.bloqade.python()

    def forward(self, problem):
        n = self.n
        cb = lambda state, meta, ham: [state.local_trace(_NOP, i).real for i in range(n)]  # noqa: E731
        out = self.routine(problem).run_callback(cb, **self.s)
        return np.asarray(out[0], float)

    def info(self):
        return {"solver": f"{self.s['solver_name']} (scipy ode), waveform_runtime={self.s['waveform_runtime']}"}
