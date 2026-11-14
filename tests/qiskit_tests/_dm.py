"""The independent noise reference of exits A5 and A9 (contracts 8.1a, M3): written here from the
channel definitions in docs/digital.md, sharing no code with `cosmiq.digital`.

- It reads the profile's numbers from the JSON file itself (`numbers`), and computes every layer
  and duration itself from them (`schedule`): test_noise.py checks that this module imports
  nothing from `cosmiq.digital`, `_timing` included.
- `density` is the exact mixture over loss patterns of density matrices (N ≤ 5), and
  `distribution` its readout distribution over the clbits; `stim_circuit` writes the same
  channels for Stim (A5(b)), one loss pattern at a time.

Circuits are bound Qiskit circuits of r, rz, cz, barrier and terminal measure."""

import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

import cosmiq

DATA = Path(cosmiq.__file__).resolve().parent / "digital" / "data"
Matrix = npt.NDArray[np.complex128]
I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
PAULI = (I2, X, Y, Z)


def numbers(device: str = "cosmiq-ref-1", scale: float = 1.0) -> dict[str, float]:
    """The profile's numbers from its JSON file, every rate times `scale`."""
    data = json.loads((DATA / f"{device}.json").read_text(encoding="utf-8"))
    out = {**data["gates"], **data["timing"]}
    out.update({key: value * scale for key, value in data["rates"].items()})
    return {key: float(value) for key, value in out.items()}


@dataclass
class Gate:
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...]


@dataclass
class Step:
    """One layer: its gates, whether it's one global r, and each qubit's idle time (µs)."""

    gates: list[Gate]
    is_global: bool
    idle: list[float]


def schedule(circuit: Any, values: dict[str, float]) -> tuple[list[Step], dict[int, int]]:
    """The circuit's layers, as soon as possible (a barrier aligns its qubits), with durations
    from `values`, and its measure map (clbit -> qubit, the last write wins)."""
    n = circuit.num_qubits
    qubit = {bit: i for i, bit in enumerate(circuit.qubits)}
    clbit = {bit: i for i, bit in enumerate(circuit.clbits)}
    front = [0] * n
    layers: list[list[Gate]] = []
    measures: dict[int, int] = {}
    for instruction in circuit.data:
        name = instruction.operation.name
        on = tuple(qubit[b] for b in instruction.qubits)
        if name == "measure":
            measures[clbit[instruction.clbits[0]]] = on[0]
            continue
        if name == "barrier":
            top = max(front[q] for q in on)
            for q in on:
                front[q] = top
            continue
        at = max(front[q] for q in on)
        while len(layers) <= at:
            layers.append([])
        layers[at].append(Gate(name, on, tuple(float(p) for p in instruction.operation.params)))
        for q in on:
            front[q] = at + 1
    steps = []
    for gates in layers:
        is_global = (
            len(gates) == n
            and all(g.name == "r" and g.params == gates[0].params for g in gates)
            and sorted(g.qubits[0] for g in gates) == list(range(n))
        )
        own = [0.0] * n
        for g in gates:
            if g.name == "cz":
                t = values["t_cz"]
            elif g.name == "rz":
                t = abs(math.remainder(g.params[0], 2 * math.pi)) / values["rz_rate"]
            else:
                rate = values["rabi_global"] if is_global else values["rabi_local"]
                t = abs(math.remainder(g.params[0], 2 * math.pi)) / rate
            for q in g.qubits:
                own[q] = t
        longest = max(own)
        steps.append(Step(gates, is_global, [longest - t for t in own]))
    return steps, measures


def unitary(gate: Gate) -> Matrix:
    """The gate's own matrix, written out (Qiskit's conventions)."""
    if gate.name == "cz":
        return np.diag([1, 1, 1, -1]).astype(np.complex128)
    if gate.name == "rz":
        (lam,) = gate.params
        return np.diag([np.exp(-0.5j * lam), np.exp(0.5j * lam)])
    theta, phi = gate.params
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array(
        [[c, -1j * np.exp(-1j * phi) * s], [-1j * np.exp(1j * phi) * s, c]], dtype=np.complex128
    )


def embed(ops: dict[int, Matrix], n: int) -> Matrix:
    """One-qubit matrices on their qubits, the identity elsewhere (qubit 0 the lowest bit)."""
    out: Matrix = np.ones((1, 1), dtype=np.complex128)
    for q in reversed(range(n)):
        out = np.asarray(np.kron(out, ops.get(q, I2)), dtype=np.complex128)
    return out


def embed_two(m: Matrix, a: int, b: int, n: int) -> Matrix:
    """A two-qubit matrix on qubits a and b; its index is bit_a + 2·bit_b."""
    dim = 1 << n
    out = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        ia, ib = (col >> a) & 1, (col >> b) & 1
        for oa, ob in itertools.product((0, 1), repeat=2):
            amp = m[oa + 2 * ob, ia + 2 * ib]
            if amp != 0:
                row = (col & ~((1 << a) | (1 << b))) | (oa << a) | (ob << b)
                out[row, col] += amp
    return out


def pauli_channel(rho: Matrix, terms: list[tuple[float, Matrix]]) -> Matrix:
    """rho -> (1 - Σw)·rho + Σ w·P·rho·P†."""
    keep = 1.0 - sum(w for w, _ in terms)
    out = keep * rho
    for w, p in terms:
        if w:
            out = out + w * (p @ rho @ p.conj().T)
    return out


def _near(positions: npt.NDArray[np.float64], a: int, b: int) -> float:
    return math.dist(positions[a], positions[b])


def density_for(
    steps: list[Step],
    n: int,
    positions: npt.NDArray[np.float64],
    v: dict[str, float],
    lost: tuple[int, ...],
) -> Matrix:
    """The density matrix for one loss pattern: lost qubits held in 1, untouched."""
    kept = [q for q in range(n) if q not in lost]
    one = {q: np.diag([0.0, 1.0]).astype(np.complex128) for q in lost}
    prep = {
        q: np.diag([1 - v["spam_preparation"], v["spam_preparation"]]).astype(np.complex128)
        for q in kept
    }
    rho = embed({**one, **prep}, n)
    for step in steps:
        for g in step.gates:
            if any(q in lost for q in g.qubits):
                continue
            if g.name == "cz":
                u = embed_two(unitary(g), g.qubits[0], g.qubits[1], n)
            else:
                u = embed({g.qubits[0]: unitary(g)}, n)
            rho = u @ rho @ u.conj().T
        for g in step.gates:
            if g.name == "cz":
                a, b = g.qubits
                p = v["depol_cz"]
                terms = []
                for k in range(1, 16):
                    pa, pb = k // 4, k % 4
                    ops = {}
                    if a in kept:
                        ops[a] = PAULI[pa]
                    if b in kept:
                        ops[b] = PAULI[pb]
                    terms.append((p / 15, embed(ops, n)))
                rho = pauli_channel(rho, terms)
                for s in kept:
                    if (
                        s not in g.qubits
                        and min(_near(positions, a, s), _near(positions, b, s))
                        <= v["spectator_range_um"]
                    ):
                        rho = pauli_channel(rho, [(v["spectator_z"], embed({s: Z}, n))])
            elif g.qubits[0] in kept:
                p = v["depol_1q_global"] if step.is_global else v["depol_1q_local"]
                q = g.qubits[0]
                rho = pauli_channel(
                    rho, [(p / 3, embed({q: pauli_op}, n)) for pauli_op in (X, Y, Z)]
                )
        for q in kept:
            p = -math.expm1(-v["idle_dephasing"] * step.idle[q]) / 2
            rho = pauli_channel(rho, [(p, embed({q: Z}, n))])
    return rho


def patterns(n: int, p: float) -> list[tuple[tuple[int, ...], float]]:
    """Every loss pattern and its probability."""
    out = []
    for size in range(n + 1):
        for lost in itertools.combinations(range(n), size):
            out.append((lost, p**size * (1 - p) ** (n - size)))
    return out


def density(
    circuit: Any, positions: npt.NDArray[np.float64], v: dict[str, float]
) -> list[tuple[tuple[int, ...], float, Matrix]]:
    """(loss pattern, its probability, its density matrix) for every pattern."""
    steps, _ = schedule(circuit, v)
    n = circuit.num_qubits
    return [
        (lost, w, density_for(steps, n, positions, v, lost))
        for lost, w in patterns(n, v["loss_sequence"])
    ]


def expectation(mixture: list[tuple[tuple[int, ...], float, Matrix]], label: str, n: int) -> float:
    """Tr(rho P) of the loss mixture, for a Pauli string (qubit 0 last)."""
    ops = {q: PAULI["IXYZ".index(c)] for q, c in enumerate(reversed(label))}
    p = embed(ops, n)
    return float(sum(w * np.trace(rho @ p).real for _, w, rho in mixture))


def distribution(
    circuit: Any, positions: npt.NDArray[np.float64], v: dict[str, float]
) -> dict[int, float]:
    """The readout distribution over the clbits (key Σ bit_c·2^c), loss and readout errors
    included."""
    _, measures = schedule(circuit, v)
    n = circuit.num_qubits
    out: dict[int, float] = {}
    for lost, w, rho in density(circuit, positions, v):
        probs = np.clip(np.real(np.diag(rho)), 0.0, None)
        # readout, qubit by qubit, on the 2^n outcome vector
        vec = probs.reshape([2] * n)  # axis k is qubit n - 1 - k
        for q in range(n):
            axis = n - 1 - q
            if q in lost:
                m = np.array([[0.0, 0.0], [1.0, 1.0]])
            else:
                f01, f10 = v["spam_false_01"], v["spam_false_10"]
                m = np.array([[1 - f01, f10], [f01, 1 - f10]])
            vec = np.moveaxis(np.tensordot(m, vec, axes=([1], [axis])), 0, axis)
        flat = vec.reshape(-1)
        for index, prob in enumerate(flat):
            if prob <= 0:
                continue
            key = 0
            for c, q in measures.items():
                key |= ((index >> q) & 1) << c
            out[key] = out.get(key, 0.0) + w * float(prob)
    return out


STIM_1Q = {
    (1, 0): "SQRT_X",
    (-1, 0): "SQRT_X_DAG",
    (2, 0): "X",
    (1, 1): "SQRT_Y",
    (-1, 1): "SQRT_Y_DAG",
    (2, 1): "Y",
}
STIM_Z = {1: "S", -1: "S_DAG", 2: "Z"}


def stim_name(gate: Gate) -> str:
    """The Stim gate equal to a Clifford r or rz up to a global phase."""
    if gate.name == "rz":
        k = round(gate.params[0] / (math.pi / 2))
        return STIM_Z[2 if abs(k) == 2 else k]
    theta, phi = gate.params
    k = round(theta / (math.pi / 2))
    axis = round(phi / (math.pi / 2)) % 4
    if axis >= 2:  # about -X or -Y: the opposite angle about +X or +Y
        k, axis = -k, axis - 2
    return STIM_1Q[(2 if abs(k) == 2 else k, axis)]


def stim_circuit(
    steps: list[Step],
    n: int,
    positions: npt.NDArray[np.float64],
    v: dict[str, float],
    lost: tuple[int, ...],
) -> str:
    """The Stim program for one loss pattern (measurements of every qubit at the end; the
    readout errors are applied to its samples)."""
    kept = [q for q in range(n) if q not in lost]
    lines = [f"R {' '.join(map(str, range(n)))}"]
    if kept:
        lines.append(f"X_ERROR({v['spam_preparation']!r}) {' '.join(map(str, kept))}")
    if lost:
        lines.append(f"X {' '.join(map(str, lost))}")
    for step in steps:
        for g in step.gates:
            if any(q in lost for q in g.qubits):
                continue
            name = "CZ" if g.name == "cz" else stim_name(g)
            lines.append(f"{name} {' '.join(map(str, g.qubits))}")
        for g in step.gates:
            if g.name == "cz":
                a, b = g.qubits
                p = v["depol_cz"]
                alive = [q for q in g.qubits if q in kept]
                if len(alive) == 2:
                    lines.append(f"DEPOLARIZE2({p!r}) {a} {b}")
                elif alive:
                    w = 4 * p / 15
                    lines.append(f"PAULI_CHANNEL_1({w!r}, {w!r}, {w!r}) {alive[0]}")
                for s in kept:
                    if (
                        s not in g.qubits
                        and min(_near(positions, a, s), _near(positions, b, s))
                        <= v["spectator_range_um"]
                    ):
                        lines.append(f"Z_ERROR({v['spectator_z']!r}) {s}")
            elif g.qubits[0] in kept:
                p = v["depol_1q_global"] if step.is_global else v["depol_1q_local"]
                lines.append(f"DEPOLARIZE1({p!r}) {g.qubits[0]}")
        for q in kept:
            p = -math.expm1(-v["idle_dephasing"] * step.idle[q]) / 2
            if p > 0:
                lines.append(f"Z_ERROR({p!r}) {q}")
    lines.append(f"M {' '.join(map(str, range(n)))}")
    return "\n".join(lines)
