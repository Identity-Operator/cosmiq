"""Shared problem definitions (NumPy + stdlib only), the same as ../../sdk-comparison/harness/problems.py.

Canonical units everywhere in this file: time in us, distance in um, frequencies in rad/us
(2*pi * f[MHz]). Every SDK adapter converts from these (see each adapter's docstring).

Model (identical for every SDK):
    H(t) = sum_i Omega(t)/2 X_i - sum_i Delta(t) n_i + sum_{i<j} C6/r_ij^6 n_i n_j
    phi = 0, C6 = 2*pi * 862690 rad/us um^6, initial state |g...g>, observable: per-site
    Rydberg density <n_i> at t = T. Omega(t) and Delta(t) are piecewise linear through knots.
Every knot time sits on a 10 ns grid, so a 10, 5, 2 or 1 ns cell grid (cosmiq's dt) and
Pulser's integer-ns sampling both contain every knot.

Problems:
  pa(N)          P-a: 3 us adiabatic sweep, chain 5.5 um.
                 Omega 0 -> 2pi*2.5 MHz over 0.25 us, hold, -> 0 over the last 0.25 us;
                 Delta -2pi*10 for 0.25 us, linear to +2pi*10 at 2.75 us, hold.
  pc(N=2)        P-c: the same shape, 0.5 us, ramps 0.1 us (per-call overhead, T10).
  pulse(N, n_t)  T6: n_t cells of 10 ns (pulse length n_t*10 ns). Amplitude knots: 0, then
                 n_t-1 random values in [4, 12] rad/us, then 0. Detuning: n_t+1 random values
                 in [-10, 10] rad/us. numpy default_rng(seed=5). Trainable: the amplitude's
                 inner values and every detuning value (2*n_t parameters).
  knots(N, P)    T7/T8: T = 2 us, amplitude 0 -> 2pi*2.5 over 0.25 us, hold, -> 0 at 2 us;
                 detuning through P knots at k*T/(P-1) rounded to the 10 ns grid, values on the
                 straight line -2pi*10 -> +2pi*10. Trainable: the P detuning values.
Loss (gradient tests): mean over sites of <n_i>.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

TWO_PI = 2.0 * math.pi
C6_MHZ = 862690.0  # MHz um^6 (bloqade's RB_C6 / 2pi, PennyLane's default interaction_coeff)
C6 = TWO_PI * C6_MHZ  # rad/us um^6 = 5.420441e6
SPACING = 5.5  # um
GRID = 0.01  # us: every knot time is a multiple of 10 ns
OMEGA_MAX = TWO_PI * 2.5
DELTA_START = -TWO_PI * 10.0
DELTA_END = TWO_PI * 10.0
THETA0 = (OMEGA_MAX, DELTA_START, DELTA_END)


def on_grid(t: float) -> float:
    return round(round(t / GRID) * GRID, 9)


@dataclass
class Problem:
    kind: str
    n: int
    t_amp: list
    amp: list
    t_det: list
    det: list
    spacing: float = SPACING
    wrt: str = "none"  # "none" | "det" | "amp_inner+det"
    params: dict = field(default_factory=dict)

    @property
    def T(self) -> float:
        return float(max(self.t_amp[-1], self.t_det[-1]))

    def positions(self):
        return [(i * self.spacing, 0.0) for i in range(self.n)]

    def key(self) -> str:
        d = asdict(self)
        h = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]
        tag = "-".join(f"{k}{v}" for k, v in sorted(self.params.items()) if k != "theta")
        return f"{self.kind}-N{self.n}-{tag}-{h}" if tag else f"{self.kind}-N{self.n}-{h}"

    def describe(self) -> dict:
        return {"kind": self.kind, "N": self.n, "T_us": self.T, "spacing_um": self.spacing,
                "n_amp_knots": len(self.t_amp), "n_det_knots": len(self.t_det), "wrt": self.wrt,
                **self.params}

    def with_values(self, amp=None, det=None) -> "Problem":
        return Problem(self.kind, self.n, list(self.t_amp), list(self.amp if amp is None else amp),
                       list(self.t_det), list(self.det if det is None else det), self.spacing, self.wrt,
                       dict(self.params))

    # trainable vector <-> values
    def theta(self) -> np.ndarray:
        if self.wrt == "det":
            return np.array(self.det, float)
        if self.wrt == "amp_inner+det":
            return np.concatenate([np.array(self.amp[1:-1], float), np.array(self.det, float)])
        raise ValueError("problem has no trainable parameters")

    def from_theta(self, th) -> "Problem":
        th = np.asarray(th, float)
        if self.wrt == "det":
            return self.with_values(det=th.tolist())
        k = len(self.amp) - 2
        return self.with_values(amp=[self.amp[0], *th[:k].tolist(), self.amp[-1]], det=th[k:].tolist())

    def union_times(self) -> list:
        return sorted(set(self.t_amp) | set(self.t_det))

    def omega_delta(self, t):
        return np.interp(t, self.t_amp, self.amp), np.interp(t, self.t_det, self.det)


def pa(n: int, theta=THETA0) -> Problem:
    om, d0, d1 = (float(x) for x in theta)
    t = [0.0, 0.25, 2.75, 3.0]
    return Problem("pa", n, t, [0.0, om, om, 0.0], list(t), [d0, d0, d1, d1],
                   params={"theta": [om, d0, d1]})


def pc(n: int = 2) -> Problem:
    om, d0, d1 = THETA0
    t = [0.0, 0.1, 0.4, 0.5]
    return Problem("pc", n, t, [0.0, om, om, 0.0], list(t), [d0, d0, d1, d1])


def pulse(n: int, n_t: int, seed: int = 5) -> Problem:
    rng = np.random.default_rng(seed)
    t = [on_grid(k * GRID) for k in range(n_t + 1)]
    amp = [0.0, *(4.0 + 8.0 * rng.random(n_t - 1)).tolist(), 0.0]
    det = (20.0 * rng.random(n_t + 1) - 10.0).tolist()
    return Problem("pulse", n, t, amp, list(t), det, wrt="amp_inner+det", params={"n_t": n_t, "seed": seed})


def knots(n: int, p: int, T: float = 2.0) -> Problem:
    t_det = [on_grid(k * T / (p - 1)) for k in range(p)]
    if len(set(t_det)) != p:
        raise ValueError(f"P={p} knots collide on the 10 ns grid")
    det = [DELTA_START + (DELTA_END - DELTA_START) * tk / T for tk in t_det]
    t_amp = [0.0, 0.25, T - 0.25, T]
    return Problem("knots", n, t_amp, [0.0, OMEGA_MAX, OMEGA_MAX, 0.0], t_det, det, wrt="det",
                   params={"P": p})


def batch_thetas(b: int, seed: int = 11) -> list:
    """B parameter sets of P-a: row 0 is THETA0, the rest THETA0 * (1 + u), u ~ U(-0.1, 0.1)."""
    rng = np.random.default_rng(seed)
    rows = [list(THETA0)]
    for _ in range(b - 1):
        rows.append([THETA0[k] * (1.0 + float(rng.uniform(-0.1, 0.1))) for k in range(3)])
    return rows


def make(spec: dict) -> Problem:
    kind = spec["kind"]
    if kind == "pa":
        return pa(spec["n"], spec.get("theta", THETA0))
    if kind == "pc":
        return pc(spec.get("n", 2))
    if kind == "pulse":
        return pulse(spec["n"], spec["n_t"], spec.get("seed", 5))
    if kind == "knots":
        return knots(spec["n"], spec["P"])
    raise ValueError(kind)


def max_err(dens, ref) -> float:
    a, b = np.asarray(dens, float).ravel(), np.asarray(ref, float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"density shape {a.shape} vs reference {b.shape}")
    return float(np.max(np.abs(a - b)))


def loss_from_densities(dens) -> float:
    return float(np.mean(dens))
