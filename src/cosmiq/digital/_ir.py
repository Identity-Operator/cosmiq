"""The digital path's private IR (Stage 8.1a): a circuit as native ops in order, with every angle
an affine function of the parameters, and the terminal measurement map. `cosmiq.qiskit` builds it
from a Qiskit circuit; `_check` checks it; `_timing` layers it; `_simulate` runs it.

Qubit q of a program is atom q of the register, and bit q of a basis-state index (little-endian,
as Qiskit's)."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

NATIVE = ("r", "rz", "cz", "barrier")
"""The op names a program may hold; measurements live in `Program.measures`."""


@dataclass(frozen=True)
class Angle:
    """Σₖ coeffs[k]·θₖ + const, over the program's parameters in order."""

    coeffs: tuple[float, ...]
    const: float

    def values(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The angle at each row of `points` ([rows, parameters]): [rows]. A plain loop of
        elementwise products, so a row's value doesn't depend on the rows around it."""
        out = np.full(points.shape[0], self.const, dtype=np.float64)
        for k, coeff in enumerate(self.coeffs):
            if coeff != 0.0:
                out = out + coeff * points[:, k]
        return out


@dataclass(frozen=True)
class Op:
    """One native op: "r" (angles θ, φ), "rz" (λ), "cz" (none) or "barrier" (none)."""

    name: str
    qubits: tuple[int, ...]
    angles: tuple[Angle, ...] = ()


@dataclass(frozen=True)
class Program:
    """A circuit on `num_qubits` qubits: `ops` in order, then a terminal readout. `measures`
    maps a clbit to the qubit read into it (the last write wins, as in Qiskit); `registers`
    names each classical register and its clbits, in order."""

    num_qubits: int
    parameters: tuple[str, ...]
    ops: tuple[Op, ...]
    measures: dict[int, int]
    registers: tuple[tuple[str, tuple[int, ...]], ...] = ()
