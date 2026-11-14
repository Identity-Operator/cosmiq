"""The digital path's legality check (Stage 8.1a, exit A6): a program against its device's
profile and the register.

- `DIGITAL_SIZE`: 17 or more qubits (every N from 1 to 16 is tested, exit A1).
- `DIGITAL_GATE`: an op outside the native set.
- `DIGITAL_RANGE`: a qubit outside the register, an op that names one atom twice, or a CZ
  between atoms farther apart than the profile's `cz_range_um`."""

import math

import numpy as np
import numpy.typing as npt

from cosmiq._errors import refuse
from cosmiq.digital._ir import NATIVE, Program
from cosmiq.digital._profile import DigitalProfile

MAX_QUBITS = 16
"""The largest tested size (exit A1)."""
ARITY = {"r": 1, "rz": 1, "cz": 2}
"""The qubits each gate takes; a barrier takes any."""


def check_size(n: int) -> None:
    """Refuses `n` qubits or atoms above 16 (`DIGITAL_SIZE`)."""
    if n > MAX_QUBITS:
        refuse("DIGITAL_SIZE", n=n, limit=MAX_QUBITS)


def check(program: Program, profile: DigitalProfile, positions: npt.NDArray[np.float64]) -> None:
    """Refuses an illegal program, naming the first problem; returns None when it's legal.
    `positions` are the register's atoms ([atoms, 2], µm)."""
    check_size(program.num_qubits)
    atoms = positions.shape[0]
    if program.num_qubits > atoms:
        refuse(
            "DIGITAL_RANGE",
            why=f"the circuit has {program.num_qubits} qubits, but the register has {atoms} atoms",
        )
    outside = f"isn't one of the circuit's {program.num_qubits} qubits (atoms of the register)"
    for index, op in enumerate(program.ops):
        where = f"op {index} ({op.name} on {list(op.qubits)})"
        if op.name not in NATIVE:
            what = f"{op.name!r} isn't a native op ({', '.join(NATIVE)})"
            refuse("DIGITAL_GATE", where=where, what=what)
        bad = [q for q in op.qubits if not 0 <= q < program.num_qubits]
        if bad:
            refuse("DIGITAL_RANGE", why=f"{where}: qubit {bad[0]} {outside}")
        if len(set(op.qubits)) != len(op.qubits):
            refuse("DIGITAL_RANGE", why=f"{where}: a duplicate operand")
        if op.name in ARITY and len(op.qubits) != ARITY[op.name]:
            what = f"{op.name!r} takes {ARITY[op.name]} qubit(s)"
            refuse("DIGITAL_GATE", where=where, what=what)
        if op.name == "cz":
            a, b = op.qubits
            distance = apart(positions, a, b)
            if distance > profile.cz_range_um:
                refuse(
                    "DIGITAL_RANGE",
                    why=f"{where}: the atoms are {distance!r} µm apart, beyond cz_range_um = "
                    f"{profile.cz_range_um!r}",
                )
    for clbit, qubit in program.measures.items():
        if not 0 <= qubit < program.num_qubits:
            refuse("DIGITAL_RANGE", why=f"clbit {clbit} reads qubit {qubit}, which {outside}")


def pairs(positions: npt.NDArray[np.float64], reach: float) -> list[tuple[int, int]]:
    """Every ordered pair of distinct atoms within `reach` µm of each other."""
    n = positions.shape[0]
    return [
        (a, b)
        for a in range(n)
        for b in range(n)
        if a != b and apart(positions, a, b) <= reach
    ]


def apart(positions: npt.NDArray[np.float64], a: int, b: int) -> float:
    """The distance between atoms a and b, µm."""
    return math.hypot(
        float(positions[a, 0] - positions[b, 0]), float(positions[a, 1] - positions[b, 1])
    )
