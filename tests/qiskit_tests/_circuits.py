"""Circuits for the digital exits: seeded random native circuits (A1), and the fixed noise
circuits of A5 and A9. Every CZ is between neighbours of a 5 µm chain or lattice, in range."""

import math
from typing import Any

import numpy as np
import numpy.typing as npt
from qiskit.circuit import ClassicalRegister, QuantumCircuit

import cosmiq as cq

PI = math.pi


def chain(n: int) -> cq.Register:
    return cq.Register.chain(n, 5.0)


def neighbours(register: cq.Register, reach: float = 6.0) -> list[tuple[int, int]]:
    """The pairs (a < b) within `reach` µm."""
    d = register.distances()
    n = len(register)
    return [(a, b) for a in range(n) for b in range(a + 1, n) if d[a, b] <= reach]


def random_native(n: int, depth: int, rng: np.random.Generator, register: cq.Register) -> Any:
    """`depth` layers: on each qubit r, rz or nothing, at random angles; then CZs on a random
    matching of in-range pairs; now and then a global r (barriers around equal r's)."""
    qc = QuantumCircuit(n)
    pairs = [(a, b) for a, b in neighbours(register) if b < n]
    for _ in range(depth):
        if n > 1 and rng.random() < 0.15:
            theta, phi = rng.uniform(-PI, PI, size=2)
            qc.barrier()
            for q in range(n):
                qc.r(float(theta), float(phi), q)
            qc.barrier()
            continue
        for q in range(n):
            pick = int(rng.integers(3))
            if pick == 0:
                qc.r(float(rng.uniform(-2 * PI, 2 * PI)), float(rng.uniform(-PI, PI)), q)
            elif pick == 1:
                qc.rz(float(rng.uniform(-2 * PI, 2 * PI)), q)
        used: set[int] = set()
        for a, b in [pairs[i] for i in rng.permutation(len(pairs))]:
            if a not in used and b not in used and rng.random() < 0.7:
                qc.cz(a, b)
                used |= {a, b}
    return qc


def measured(qc: Any, order: list[int] | None = None) -> Any:
    """A copy with every qubit measured, qubit order[c] into clbit c (default: q into q)."""
    n = qc.num_qubits
    out = qc.copy()
    out.add_register(ClassicalRegister(n, "c"))
    for c, q in enumerate(order if order is not None else range(n)):
        out.measure(q, c)
    return out


def h(qc: Any, q: int) -> None:
    """A Hadamard up to a global phase: rz(π), then r(π/2, π/2) (H = RY(π/2)·Z)."""
    qc.rz(PI, q)
    qc.r(PI / 2, PI / 2, q)


def noise_circuits() -> list[tuple[str, Any, cq.Register]]:
    """A5(a)'s 12 circuits at N <= 5, with their registers: 6 general (two with global pulses,
    one CZ-heavy), 3 idle-heavy (one busy qubit, the rest idling in superposition) and 3
    readout-heavy (mostly 1s). Fixed: changing them changes the exit."""
    out: list[tuple[str, Any, cq.Register]] = []
    rng = np.random.default_rng(5050)
    tri = cq.Register.triangular(2, 3, 5.0)
    for i, (n, register) in enumerate([(3, chain(3)), (4, chain(4)), (5, chain(5)), (5, tri)]):
        qc = random_native(n, 12, rng, register)
        out.append((f"general {i}", measured(qc, list(reversed(range(n)))), register))
    ghz = QuantumCircuit(5)
    for q in range(5):
        h(ghz, q)
    for _ in range(3):
        for a in range(4):
            ghz.cz(a, a + 1)
        ghz.barrier()
        ghz.r(PI / 2, 0.0, range(5))  # a global pulse
        ghz.barrier()
    out.append(("cz-heavy", measured(ghz), chain(5)))
    glob = QuantumCircuit(4)
    glob.r(PI / 2, PI / 4, range(4))
    glob.cz(0, 1)
    glob.cz(2, 3)
    glob.barrier()
    glob.r(PI / 3, 0.2, range(4))
    glob.cz(1, 2)
    out.append(("global pulses", measured(glob, [2, 0, 3, 1]), chain(4)))
    for i, (n, pulses) in enumerate([(3, 30), (4, 40), (5, 24)]):
        idle = QuantumCircuit(n)
        for q in range(1, n):
            h(idle, q)
        for k in range(pulses):
            idle.r(PI, (k % 4) * PI / 2, 0)  # the busy qubit: π pulses, about 1 µs each
        idle.barrier()
        for q in range(1, n):
            h(idle, q)
        out.append((f"idle-heavy {i}", measured(idle), chain(n)))
    for i, n in enumerate((3, 4, 5)):
        ones = QuantumCircuit(n)
        ones.r(PI, 0.0, range(n))
        for q in range(0, n - 1, 2):
            ones.cz(q, q + 1)
        for k in range(i * 4):
            ones.r(PI, PI, k % n)
            ones.r(PI, 0.0, k % n)
        out.append((f"readout-heavy {i}", measured(ones), chain(n)))
    return out


def cluster(n: int) -> Any:
    """A linear cluster state: Hadamards, then CZ on each neighbouring pair."""
    qc = QuantumCircuit(n)
    for q in range(n):
        h(qc, q)
    for a in range(n - 1):
        qc.cz(a, a + 1)
    return qc


def label(n: int, paulis: dict[int, str]) -> str:
    """A Pauli string in Qiskit's order (qubit 0 last)."""
    return "".join(paulis.get(q, "I") for q in reversed(range(n)))


def estimator_pubs() -> list[tuple[str, Any, cq.Register, list[tuple[str, float]]]]:
    """A9's 10 pubs at N <= 5: a circuit (no measurements), its register and one observable with
    Σ|c| <= 0.9, so a trajectory's value spreads less than 1 and the standard error at 4e4
    trajectories stays under 0.005. The cluster-state stabilizers are what the CZ x1.5 control
    moves most."""
    out: list[tuple[str, Any, cq.Register, list[tuple[str, float]]]] = []
    circuits = noise_circuits()
    for name, qc, register in circuits[:4]:
        n = qc.num_qubits
        terms = [("Z" * n, 0.4), (label(n, {0: "X"}), 0.3), (label(n, {n - 1: "Y"}), 0.2)]
        out.append((name, qc.remove_final_measurements(inplace=False), register, terms))
    out.append(("cluster 5, K1", cluster(5), chain(5), [(label(5, {0: "Z", 1: "X", 2: "Z"}), 0.9)]))
    out.append(("cluster 5, K3", cluster(5), chain(5), [(label(5, {2: "Z", 3: "X", 4: "Z"}), 0.9)]))
    out.append(("cluster 4, K0", cluster(4), chain(4), [(label(4, {0: "X", 1: "Z"}), 0.9)]))
    bell = QuantumCircuit(2)
    h(bell, 0)
    h(bell, 1)
    bell.cz(0, 1)
    h(bell, 1)
    out.append(("bell", bell, chain(2), [("XX", 0.45), ("ZZ", 0.45)]))
    for name, qc, register in (circuits[6], circuits[10]):  # idle-heavy 0, readout-heavy 1
        n = qc.num_qubits
        terms = [(label(n, {1: "Z"}), 0.45), (label(n, {n - 1: "Z"}), 0.45)]
        out.append((name, qc.remove_final_measurements(inplace=False), register, terms))
    return out


def clbit_ints(data: Any, qc: Any) -> npt.NDArray[np.int64]:
    """Each shot's clbits as one integer, Σ bit_c·2^c, over every classical register."""
    out: npt.NDArray[np.int64] | None = None
    for register in qc.cregs:
        bits = getattr(data, register.name).to_bool_array(order="little")
        if out is None:
            out = np.zeros(bits.shape[0], dtype=np.int64)
        for i, bit in enumerate(register):
            out |= bits[:, i].astype(np.int64) << qc.find_bit(bit).index
    assert out is not None
    return out


def tvd(samples: npt.NDArray[np.int64], probs: dict[int, float]) -> float:
    keys, counts = np.unique(samples, return_counts=True)
    seen = dict(zip(keys.tolist(), (counts / samples.size).tolist(), strict=True))
    return float(
        0.5 * sum(abs(seen.get(k, 0.0) - probs.get(k, 0.0)) for k in set(seen) | set(probs))
    )
