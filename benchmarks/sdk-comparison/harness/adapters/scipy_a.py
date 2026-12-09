"""SciPy baseline (and the reference solver): the full 2^N state, scipy.integrate.solve_ivp.

d psi/dt = -i H(t) psi, integrated knot to knot over the union of the amplitude and detuning
knots (each segment is smooth), H psi = Omega/2 * Xsum @ psi + (V - Delta * nsum) * psi with
Xsum a CSR matrix (N * 2^N entries). Basis: bit i of the index is atom i, 1 = Rydberg.
Units: canonical (us, um, rad/us); no conversion.
Settings: method (DOP853), rtol, atol. Ladder loosest first: rtol 1e-5 .. 1e-9 with
atol = rtol / 100 (the F8 search's ratio). The reference uses rtol 1e-8 / atol 1e-10 (densities)
or rtol 1e-12 / atol 1e-13 (finite-difference gradients).
Threads: SciPy's CSR mat-vec and NumPy's element-wise ops are single-threaded code; the process
is allowed BENCH_T threads like every other tool (affinity + OMP/MKL/OPENBLAS variables).
"""

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

from adapters import BaseRunner
from problems import C6

NAME = "scipy"
DEVICES = ("cpu",)
PACKAGES = ("numpy", "scipy")
_OPS = {}


def ladders(device, purpose):
    return [("dop853", [{"method": "DOP853", "rtol": r, "atol": r / 100}
                        for r in (1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 1e-8, 1e-9)])]


def default_settings(device):
    return {"method": "RK45", "rtol": 1e-3, "atol": 1e-6, "note": "solve_ivp defaults"}


def operators(n, spacing):
    key = (n, spacing)
    if key in _OPS:
        return _OPS[key]
    dim = 1 << n
    idx = np.arange(dim)
    occ = np.stack([(idx >> i) & 1 for i in range(n)], axis=1).astype(float)
    pos = np.array([(i * spacing, 0.0) for i in range(n)])
    vdiag = np.zeros(dim)
    for i in range(n):
        for j in range(i + 1, n):
            vdiag += C6 / np.linalg.norm(pos[i] - pos[j]) ** 6 * occ[:, i] * occ[:, j]
    rows = np.concatenate([idx ^ (1 << i) for i in range(n)])
    cols = np.tile(idx, n)
    xsum = sp.csr_matrix((np.ones(n * dim), (rows, cols)), shape=(dim, dim))
    _OPS[key] = (occ, occ.sum(1), vdiag, xsum)
    return _OPS[key]


def densities(problem, method="DOP853", rtol=1e-8, atol=1e-10):
    occ, nsum, vdiag, xsum = operators(problem.n, problem.spacing)
    psi = np.zeros(1 << problem.n, complex)
    psi[0] = 1.0
    t_amp, amp = np.array(problem.t_amp), np.array(problem.amp)
    t_det, det = np.array(problem.t_det), np.array(problem.det)

    def rhs(t, y):
        om = np.interp(t, t_amp, amp)
        de = np.interp(t, t_det, det)
        return -1j * (0.5 * om * (xsum @ y) + (vdiag - de * nsum) * y)

    tk = problem.union_times()
    for a, b in zip(tk[:-1], tk[1:]):
        psi = solve_ivp(rhs, (a, b), psi, method=method, rtol=rtol, atol=atol).y[:, -1]
    p = np.abs(psi) ** 2
    return (p / p.sum()) @ occ


class Runner(BaseRunner):
    def __init__(self, problem, settings, device):
        self.s = {k: settings[k] for k in ("method", "rtol", "atol")}
        operators(problem.n, problem.spacing)  # build (timed as build_s)

    def forward(self, problem):
        return densities(problem, **self.s)

    def info(self):
        return {"solver": f"scipy solve_ivp {self.s['method']}, knot to knot, full 2^N"}
