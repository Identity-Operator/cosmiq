"""The digital path's schedule (Stage 8.1a): a program's layers and their durations, which drive
idle dephasing only.

- **Layers,** as soon as possible: each gate goes in the first layer after the last one that
  holds any of its qubits. A barrier holds its qubits back to the latest of them. Measurements
  are terminal, so they take no layer.
- **A global r:** a layer whose gates are all `r` with the same angles (θ and φ as the same
  affine functions), on every qubit of the program, is one global pulse; any other `r` is
  local. Put a barrier before a pulse meant as global, so its gates share a layer.
- **Durations:** a gate's angle reduced to [-π, π] (IEEE remainder by 2π), in absolute value,
  over its rate: `rabi_global` or `rabi_local` for r, `rz_rate` for rz; `t_cz` for a CZ. A layer
  lasts as long as its longest gate; each qubit idles for the rest of it (all of it when it has
  no gate there). The readout adds `t_readout` at the end, when nothing that changes a
  measured bit happens."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from cosmiq.digital._ir import Op, Program
from cosmiq.digital._profile import DigitalProfile

TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class Layer:
    """The gates that run together, one per qubit at most; `is_global` for one global r."""

    ops: tuple[Op, ...]
    is_global: bool


def layers(program: Program) -> tuple[Layer, ...]:
    """The program's layers, as soon as possible (the module's rules)."""
    front = [0] * program.num_qubits
    slots: list[list[Op]] = []
    for op in program.ops:
        if op.name == "barrier":
            latest = max((front[q] for q in op.qubits), default=0)
            for q in op.qubits:
                front[q] = latest
            continue
        at = max(front[q] for q in op.qubits)
        if at == len(slots):
            slots.append([])
        slots[at].append(op)
        for q in op.qubits:
            front[q] = at + 1
    return tuple(Layer(tuple(ops), _is_global(ops, program.num_qubits)) for ops in slots)


def _is_global(ops: list[Op], n: int) -> bool:
    return (
        len(ops) == n
        and all(op.name == "r" and op.angles == ops[0].angles for op in ops)
        and {op.qubits[0] for op in ops} == set(range(n))
    )


def reduced(angle: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """|angle| reduced to [0, π]: the IEEE remainder by 2π, in absolute value."""
    return np.array([abs(math.remainder(float(a), TWO_PI)) for a in angle], dtype=np.float64)


def durations(
    layers: tuple[Layer, ...],
    profile: DigitalProfile,
    points: npt.NDArray[np.float64],
    num_qubits: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Each layer's duration per row of `points` ([rows, layers], µs), and each qubit's idle
    time in it ([rows, layers, qubits])."""
    rows = points.shape[0]
    length = np.zeros((rows, len(layers)), dtype=np.float64)
    busy = np.zeros((rows, len(layers), num_qubits), dtype=np.float64)
    for index, layer in enumerate(layers):
        for op in layer.ops:
            if op.name == "cz":
                own = np.full(rows, profile.t_cz, dtype=np.float64)
            elif op.name == "rz":
                own = reduced(op.angles[0].values(points)) / profile.rz_rate
            else:
                rate = profile.rabi_global if layer.is_global else profile.rabi_local
                own = reduced(op.angles[0].values(points)) / rate
            for q in op.qubits:
                busy[:, index, q] = own
            length[:, index] = np.maximum(length[:, index], own)
    return length, length[:, :, None] - busy

