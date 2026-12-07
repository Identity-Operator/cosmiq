"""Baseline 1: plain NumPy/SciPy reference on the full 2^N space.

State-vector ODE  d psi/dt = -i H(t) psi  with scipy's DOP853, integrated knot to knot
(the schedules are piecewise linear, so each segment is smooth). H is applied as
Omega/2 * Xsum @ psi + diag(-Delta * nsum + V) * psi with Xsum a CSR matrix.

Two tolerance settings:
  default (timed):   rtol=1e-8,  atol=1e-10
  truth (P-b):       rtol=1e-12, atol=1e-13   -> `python sdk_numpy.py truth 6`
Basis: bit i of the index is atom i, 1 = Rydberg.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

import common as C

# --- P-a program begin ---
_CACHE = {}


def operators(n):
    if n in _CACHE:
        return _CACHE[n]
    dim = 1 << n
    idx = np.arange(dim)
    occ = np.stack([(idx >> i) & 1 for i in range(n)], axis=1).astype(float)  # dim x n
    nsum = occ.sum(1)
    V = C.interaction_matrix(n)
    vdiag = np.einsum("ki,ij,kj->k", occ, np.triu(V, 1), occ)
    rows = np.concatenate([idx ^ (1 << i) for i in range(n)])
    cols = np.tile(idx, n)
    xsum = sp.csr_matrix((np.ones(n * dim), (rows, cols)), shape=(dim, dim))
    _CACHE[n] = (occ, nsum, vdiag, xsum)
    return _CACHE[n]


def densities(n, name, theta, rtol=1e-8, atol=1e-10):
    occ, nsum, vdiag, xsum = operators(n)
    knots = C.problem(name, theta)
    psi = np.zeros(1 << n, complex)
    psi[0] = 1.0

    def rhs(t, y):
        om, de = C.omega_delta(t, knots)
        return -1j * (0.5 * om * (xsum @ y) + (vdiag - de * nsum) * y)

    tk = sorted(set(knots[0]) | set(knots[2]))
    for a, b in zip(tk[:-1], tk[1:]):
        psi = solve_ivp(rhs, (a, b), psi, method="DOP853", rtol=rtol, atol=atol).y[:, -1]
    p = np.abs(psi) ** 2
    return (p / p.sum()) @ occ
# --- P-a program end ---


if __name__ == "__main__":
    if sys.argv[1] == "truth":
        n = int(sys.argv[2])
        d = densities(n, "sweep", C.THETA0, rtol=1e-12, atol=1e-13)
        # reference gradient for P-d at u = 0 (central differences on the tight solver)
        lf = lambda u: C.loss_from_densities(
            densities(n, "sweep", C.theta_from_u(u), rtol=1e-12, atol=1e-13)
        )
        f0, g = C.fd_value_and_grad(lf, np.zeros(3), h=1e-4)
        C.emit({"sdk": "numpy-truth", "task": "truth", "n": n, "densities": d.tolist(),
                "loss0": f0, "grad0": g.tolist(), "rtol": 1e-12, "atol": 1e-13})
    else:
        C.standard_cli(
            {"densities": densities,
             "notes": {"solver": "scipy DOP853 rtol=1e-8 atol=1e-10, knot to knot, full 2^N",
                       "units": "canonical (us, um, rad/us); no conversion"}},
            "numpy", ("numpy", "scipy"),
        )
