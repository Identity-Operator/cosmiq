"""0.2.0 B1-a, exit G1 (contracts §5, plan B1): with `cells="cf4"` the gradient meets the
continuous pulse's.

The setting was fixed before any run (v0.1.1 plan §3b, M7): cf4, dt 2 ns, order 4, double,
tol 1e-9, on the sdk-0.1 bench's knots problem at N = 4, P = 3, against A2's reference rows
(`tests/data/cf4-knots-n4-p3-reference.json`: central finite differences on SciPy DOP853,
Richardson-extrapolated, floor 3.77e-10). The rules, each on the relative L2 norm:
- the gradient against the reference: at most 1e-5 (midpoint cells measured 1.587e-3 there);
- its split part, against n_sub 64, order 4, cf4: at most 1e-6;
- the adjoint against checkpointing at the same n_sub and order: at most 1e-7.

The bench's own path: the public API, `density()`, `loss.backward()`, the bench's C6; with
`method="split"` named, so the setting's split (and its order 4) is what runs."""

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pytest
import torch

import cosmiq as cq
from cosmiq.emulator import Emulator, _engine, density
from cosmiq.emulator._contracts import Gradient
from reference._schedules import spec_with

F64 = torch.float64
DATA = Path(__file__).resolve().parents[1] / "data" / "cf4-knots-n4-p3-reference.json"
TWO_PI = 2.0 * math.pi
BENCH = spec_with({"species.c6": TWO_PI * 862690.0}, device_id="bench")
"""The sdk-0.1 bench's C6 (2π·862690 rad/µs·µm⁶, `bench/sdk-0.1/harness/problems.py`)."""
DT = 0.002
TOL = 1e-9


def reference() -> dict[str, Any]:
    with DATA.open() as f:
        row: dict[str, Any] = json.load(f)
    assert (row["N"], row["P"]) == (4, 3)
    return row


def knots(theta: torch.Tensor, n: int = 4) -> cq.Schedule:
    """The bench's knots(N, P): T = 2 µs, Ω 0 → 2π·2.5 MHz over 0.25 µs, held, → 0 at 2 µs;
    Δ through P knots at k·T/(P - 1) (on the 10 ns grid); a chain at 5.5 µm; φ = 0."""
    p = int(theta.shape[0])
    t_det = [round(round(k * 2.0 / (p - 1) / 0.01) * 0.01, 9) for k in range(p)]
    omega = TWO_PI * 2.5
    drive = cq.GlobalDrive(
        cq.pwl([0.0, 0.25, 1.75, 2.0], [0.0, omega, omega, 0.0]),
        cq.pwl(t_det, theta),
    )
    return cq.Schedule.from_drive(cq.Register.chain(n, 5.5), cq.Drive(drive, None))


def theta0(p: int = 3) -> torch.Tensor:
    """The knots' values, on the straight line -2π·10 → +2π·10 rad/µs."""
    return torch.tensor(
        [-TWO_PI * 10 + TWO_PI * 20 * k / (p - 1) for k in range(p)], dtype=F64, requires_grad=True
    )


def gradient(emulator: Emulator) -> tuple[npt.NDArray[np.float64], Any]:
    """The bench's loss (mean density) and its gradient in the knots, through the API."""
    theta = theta0()
    result = emulator.run(knots(theta), observables=[density()], spec=BENCH, dt=DT)
    torch.autograd.backward(result.expectations["density"][0].mean())
    assert theta.grad is not None
    (info,) = result.report.engines
    return theta.grad.numpy().copy(), info


def rel(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def fixed(n_sub: int, order: Literal[2, 4], mode: Gradient) -> Emulator:
    emulator = Emulator(precision="double", method="split", cells="cf4", gradient=mode)
    emulator.options = dataclasses.replace(emulator.options, n_sub=n_sub, order=order)
    return emulator


def test_exit_g1_the_cf4_gradient_meets_the_continuous_pulses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref = np.asarray(reference()["ref"], dtype=np.float64)
    monkeypatch.setattr(_engine, "ORDERS", (4,))  # the setting's order 4 (A2's G4 did the same)
    g1, info = gradient(Emulator(precision="double", method="split", tol=TOL, cells="cf4"))
    assert (info.method, info.order, info.dtype) == ("split", 4, "complex128")
    assert info.error_estimate is not None
    assert info.error_estimate <= TOL
    error = rel(g1, ref)
    print(f"G1: n_sub {info.n_sub}, gradient mode {info.gradient_mode}, rel L2 error {error!r}")
    assert error <= 1e-5

    g64, _ = gradient(fixed(64, 4, "auto"))
    split_part = rel(g1, g64)
    print(f"G1 split part (against n_sub 64, order 4, cf4): {split_part!r}")
    assert split_part <= 1e-6

    assert info.n_sub is not None
    adjoint, a = gradient(fixed(info.n_sub, 4, "adjoint"))
    checkpoint, c = gradient(fixed(info.n_sub, 4, "checkpoint"))
    assert (a.gradient_mode, c.gradient_mode) == ("adjoint", "checkpoint")
    adjoint_part = rel(adjoint, checkpoint)
    print(f"G1 adjoint against checkpoint (n_sub {info.n_sub}, order 4): {adjoint_part!r}")
    assert adjoint_part <= 1e-7


def test_the_fixture_is_a2s_row() -> None:
    """The reference is A2's raw row, copied with its provenance, and its floor is far under
    the rule."""
    row = reference()
    assert row["floor"] == 3.7694305269960416e-10
    assert row["ref"] == [5.5642287223138055e-05, 6.588051208455958e-05, -2.0661788580992695e-05]
    assert row["solver"] == {"method": "DOP853", "rtol": 1e-13, "atol": 1e-15}
    assert "diag.jsonl" in row["source"]
