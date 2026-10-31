"""Shared pieces of the PennyLane plugin's tests: a drive, its parameter names and values, and
a typed `qnode` decorator.

The directory is tests/plugin/, not tests/pennylane/: pytest puts tests/ on sys.path, so a
tests/pennylane/ would be found as `pennylane`, shadowing PennyLane (or, where it isn't
installed, defeating `pytest.importorskip("pennylane")`).
"""

from collections.abc import Callable, Mapping
from typing import Any

import pennylane as qml
import torch

import cosmiq as cq

T = (0.0, 0.052, 0.248, 0.3)
"""µs, on cosmiq-ref-1's 4 ns clock: a 52 ns ramp up, a plateau, a 52 ns ramp down."""
NAMES = ("omega", "d0", "d1")
THETA = (9.0, -4.0, 4.0)
"""rad/µs: inside cosmiq-ref-1's limits (Ω ≤ 15.079, its slew 9 / 0.052 < 200)."""


def drive(p: Mapping[str, torch.Tensor]) -> cq.GlobalDrive:
    """Ω up to `omega` and back, Δ swept from `d0` to `d1`."""
    return cq.GlobalDrive(
        cq.pwl(T, [0.0, p["omega"], p["omega"], 0.0]),
        cq.pwl([0.0, T[-1]], [p["d0"], p["d1"]]),
    )


def phased(p: Mapping[str, torch.Tensor]) -> cq.GlobalDrive:
    """`drive` at a laser phase `phi`."""
    return cq.GlobalDrive(
        cq.pwl(T, [0.0, p["omega"], p["omega"], 0.0]),
        cq.pwl([0.0, T[-1]], [p["d0"], p["d1"]]),
        phase=p["phi"],
    )


def qnode(device: Any, **kwargs: Any) -> Callable[[Callable[..., Any]], Any]:
    """`@qml.qnode(...)`, typed for mypy (PennyLane is untyped, so its decorator is Any)."""

    def wrap(fn: Callable[..., Any]) -> Any:
        return qml.QNode(fn, device, **kwargs)

    return wrap
