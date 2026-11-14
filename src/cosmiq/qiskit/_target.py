"""`cosmiq.qiskit.target` (Stage 8.1a): a Qiskit `Target` for a device's digital profile on a
register. Transpile to it, then run on `SamplerV2` or `EstimatorV2`."""

from qiskit.circuit import Measure, Parameter
from qiskit.circuit.library import CZGate, RGate, RZGate
from qiskit.transpiler import Target

from cosmiq._register import Register
from cosmiq.digital._check import check_size, pairs
from cosmiq.digital._profile import load


def target(device: str, register: Register) -> Target:
    """The `Target` of `device`'s digital profile on `register`: `cz` on every pair of atoms
    within its `cz_range_um` (both orders), `r` and `rz` on every atom, and `measure`. Qubit q
    is atom q. With no `Move`, the coupling is fixed by the register.

    Refuses a device with no profile (`DIGITAL_DEVICE`) and a register of 17 or more atoms
    (`DIGITAL_SIZE`)."""
    profile = load(device)
    if not isinstance(register, Register):
        raise TypeError(f"register must be a cosmiq Register, not {type(register).__name__}")
    n = len(register)
    check_size(n)
    every = [(q,) for q in range(n)]
    result = Target(
        description=f"{device}, digital profile {profile.profile_version}", num_qubits=n
    )
    result.add_instruction(RGate(Parameter("θ"), Parameter("φ")), dict.fromkeys(every))
    result.add_instruction(RZGate(Parameter("λ")), dict.fromkeys(every))
    couples = pairs(register.positions, profile.cz_range_um)
    if couples:
        result.add_instruction(CZGate(), dict.fromkeys(couples))
    result.add_instruction(Measure(), dict.fromkeys(every))
    return result
