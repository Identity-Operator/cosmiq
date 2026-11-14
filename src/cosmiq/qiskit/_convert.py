"""A Qiskit circuit into the digital path's private IR (Stage 8.1a).

- **Native instructions:** `cz`, `r`, `rz`, `measure` and `barrier`, as Qiskit's own classes;
  anything else is refused (`DIGITAL_GATE`): transpile with `cosmiq.qiskit.target` first.
- **Terminal measurement only:** a gate on a measured qubit, a second measurement of a qubit
  (readout is destructive), a reset or control flow is refused (`DIGITAL_MIDCIRCUIT`). A clbit
  written twice keeps its last write, as Qiskit's `StatevectorSampler` does; its first qubit
  still counts as read.
- **Parameters stay unbound** until the simulator, each angle as Σₖ aₖθₖ + b over
  `circuit.parameters`. Anything else is refused (`DIGITAL_PARAM_EXPR`): an angle is affine when
  its derivative by every parameter is a real constant.
- Qubit q of the circuit is atom q of the register. The circuit's global phase is dropped: it
  changes no probability and no expectation value."""

from typing import Any

import numpy as np
import numpy.typing as npt
from qiskit.circuit import (
    Barrier,
    ControlFlowOp,
    Measure,
    ParameterExpression,
    QuantumCircuit,
)
from qiskit.circuit.library import CZGate, RGate, RZGate

from cosmiq._errors import refuse
from cosmiq.digital._ir import Angle, Op, Program
from cosmiq.digital._profile import DigitalProfile
from cosmiq.digital._simulate import Compiled, compile_program

GATES: dict[str, type] = {"cz": CZGate, "r": RGate, "rz": RZGate}


def convert(circuit: QuantumCircuit) -> Program:
    """The circuit as a program, or a refusal naming the first instruction it can't take."""
    qubits = {bit: index for index, bit in enumerate(circuit.qubits)}
    clbits = {bit: index for index, bit in enumerate(circuit.clbits)}
    parameters = list(circuit.parameters)
    index = {parameter: k for k, parameter in enumerate(parameters)}
    ops: list[Op] = []
    measures: dict[int, int] = {}
    measured: set[int] = set()  # every qubit read so far: a clbit's overwrite doesn't unread it
    for k, instruction in enumerate(circuit.data):
        operation: Any = instruction.operation
        name = operation.name
        on = tuple(qubits[bit] for bit in instruction.qubits)
        where = f"instruction {k} ({name} on qubits {list(on)})"
        if isinstance(operation, ControlFlowOp) or name == "reset":
            what = "a reset" if name == "reset" else "control flow"
            refuse("DIGITAL_MIDCIRCUIT", why=f"{where}: {what}")
        if isinstance(operation, Barrier):
            ops.append(Op("barrier", on))
            continue
        read = measured.intersection(on)
        if read:
            what = "a second measurement" if isinstance(operation, Measure) else "a gate"
            refuse("DIGITAL_MIDCIRCUIT", why=f"{where}: {what} after qubit {min(read)}'s readout")
        if isinstance(operation, Measure):
            measures[clbits[instruction.clbits[0]]] = on[0]
            measured.add(on[0])
            continue
        kind = GATES.get(name)
        if kind is None or not isinstance(operation, kind):
            what = f"{name!r} isn't a native instruction (cz, r, rz, measure, barrier)"
            refuse("DIGITAL_GATE", where=where, what=what)
        angles = tuple(_angle(value, index, where) for value in instruction.operation.params)
        ops.append(Op(name, on, angles))
    registers = tuple(
        (register.name, tuple(clbits[bit] for bit in register)) for register in circuit.cregs
    )
    names = tuple(parameter.name for parameter in parameters)
    return Program(circuit.num_qubits, names, tuple(ops), measures, registers)


def _angle(value: Any, index: dict[Any, int], where: str) -> Angle:
    coeffs = [0.0] * len(index)
    if not isinstance(value, ParameterExpression):
        return Angle(tuple(coeffs), float(value))
    mine = list(value.parameters)
    slopes: list[complex] | None = None
    const = 0j
    try:
        slopes = [complex(value.gradient(parameter)) for parameter in mine]
        const = complex(value.bind(dict.fromkeys(mine, 0.0)) if mine else value)
    except Exception:  # a symbolic derivative, or no value at 0
        slopes = None
    if slopes is None or any(slope.imag for slope in slopes) or const.imag:
        refuse("DIGITAL_PARAM_EXPR", where=where, expression=str(value))
    for parameter, slope in zip(mine, slopes, strict=True):
        coeffs[index[parameter]] = slope.real
    return Angle(tuple(coeffs), const.real)


def prepare(
    circuit: QuantumCircuit,
    profile: DigitalProfile,
    positions: npt.NDArray[np.float64],
    noise: bool,
) -> Compiled:
    """The circuit converted, checked against the profile on the register's atoms, and layered."""
    return compile_program(convert(circuit), profile, positions, noise)
