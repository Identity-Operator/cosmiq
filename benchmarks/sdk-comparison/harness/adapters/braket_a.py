"""Amazon Braket local AHS simulator (LocalSimulator("braket_ahs")). CPU only.

Units: SI. Positions um -> m (x1e-6), times us -> s (x1e-6), Omega and Delta rad/us -> rad/s
(x1e6); C6 passed as rydberg_interaction_coef = 5.420441e-24 rad/s m^6 (the shared value;
Braket's default 5.42e-24 is 8e-5 lower).
Program: AnalogHamiltonianSimulation built on every call (AHS has no parameters). Amplitude
and detuning share one time list (the union of both knot lists; both are piecewise linear on
it, so nothing is approximated).
Accuracy knob: steps (default 1000): the simulator holds H constant at the left point of each
of `steps` equal steps, so its error is first order in the step. Ladder: 250 .. 32000.
Exact densities: the public result is shots only, so the final state is read by wrapping the
simulator's internal sample_state() (not public API); shots=1 keeps the sampling cost minimal.
Threads: Braket's solver is SciPy/NumPy (RK6 with dense solves for <= 1000 configurations,
else zvode); BENCH_T threads allowed.
"""

import os

import numpy as np

from adapters import BaseRunner
from problems import C6

import braket.analog_hamiltonian_simulator.rydberg.rydberg_simulator as _rs  # noqa: E402
from braket.ahs.analog_hamiltonian_simulation import AnalogHamiltonianSimulation  # noqa: E402
from braket.ahs.atom_arrangement import AtomArrangement  # noqa: E402
from braket.ahs.driving_field import DrivingField  # noqa: E402
from braket.devices import LocalSimulator  # noqa: E402

NAME = "braket"
DEVICES = ("cpu",)
PACKAGES = ("amazon-braket-sdk", "amazon-braket-default-simulator", "amazon-braket-schemas", "numpy", "scipy")
C6_SI = C6 * 1e6 * 1e-36
_CAPTURE = {}
_orig_sample = _rs.sample_state


def _capturing_sample(state, shots):
    _CAPTURE["state"] = np.asarray(state).ravel().copy()
    return _orig_sample(state, shots)


_rs.sample_state = _capturing_sample


def ladders(device, purpose):
    lad = [("default-solver", [{"steps": s, "shots": 1} for s in (250, 500, 1000, 2000, 4000, 8000, 16000, 32000)])]
    # Above 1000 configurations (N >= 10) Braket integrates each of its `steps` intervals with
    # scipy zvode (Adams), restarted at every step with its default rtol 1e-6 / atol 1e-8, so the error
    # grows with the step count at N = 12. atol/rtol are public keyword arguments of its run().
    # BENCH_BRAKET_TOL=1 adds a variant at tight zvode tolerances (rtol 1e-10, atol 1e-12) over the steps.
    if os.environ.get("BENCH_BRAKET_TOL") == "1":
        lad.append(("zvode-tight", [{"steps": s, "shots": 1, "rtol": 1e-10, "atol": 1e-12}
                                    for s in (1000, 2000, 4000, 8000, 16000, 32000)]))
    return lad


def default_settings(device):
    return {"steps": 1000, "shots": 1, "note": "Braket default steps; shots=1 (state read directly)"}


def program(problem):
    reg = AtomArrangement()
    for x, y in problem.positions():
        reg.add((x * 1e-6, y * 1e-6))
    t = problem.union_times()
    om, de = problem.omega_delta(np.array(t))
    drive = DrivingField.from_lists(times=[x * 1e-6 for x in t], amplitudes=[v * 1e6 for v in om],
                                    detunings=[v * 1e6 for v in de], phases=[0.0] * len(t))
    return AnalogHamiltonianSimulation(register=reg, hamiltonian=drive)


class Runner(BaseRunner):
    def __init__(self, problem, settings, device):
        self.s = dict(settings)
        self.dev = LocalSimulator("braket_ahs")

    def forward(self, problem):
        _CAPTURE.clear()
        tol = {k: self.s[k] for k in ("atol", "rtol") if k in self.s}  # zvode tolerances, if set (BENCH_BRAKET_TOL=1)
        self.dev.run(program(problem), shots=self.s["shots"], steps=self.s["steps"],
                     rydberg_interaction_coef=C6_SI, blockade_radius=0.0, **tol).result()
        configs = self.dev._delegate.configurations
        p = np.abs(_CAPTURE["state"]) ** 2
        p = p / p.sum()
        occ = np.array([[c == "r" for c in cfg] for cfg in configs], float)
        return p @ occ

    def info(self):
        return {"solver": "Braket local AHS: RK6 (<=1000 configurations) else zvode, H piecewise-constant per step",
                "exact_state": "internal sample_state hook (not public API)"}
