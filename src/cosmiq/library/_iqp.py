r"""`cosmiq.library.iqp` (Stage 8.3, docs/library.md): IQP circuits and the ZZ feature map, built
with Qiskit's own `iqp` and `zz_feature_map` and restricted to the register's CZ graph, so they
transpile with no SWAPs. Needs the extra: `pip install "cosmiq[qiskit]"`.

- `zz_map`, `iqp_map`, `random_map`: a `FeatureMap`, the circuit with its register and device;
- `probabilities`: the output distribution, from the digital path's simulator (Stage 8.1a);
- `kernel`: the fidelity kernel :math:`|\langle \varphi(x) | \varphi(x') \rangle|^2`, exact, or
  sampled through `cosmiq.qiskit.SamplerV2`.

Qiskit's `random_iqp` draws couplings between every pair. On a register, `random_map` draws the
same integers (0-7) on the CZ pairs only and builds with Qiskit's `iqp`."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import iqp, zz_feature_map

from cosmiq._errors import refuse
from cosmiq._register import Register
from cosmiq.digital._check import check_size, pairs
from cosmiq.digital._profile import load
from cosmiq.digital._simulate import evolve
from cosmiq.digital._simulate import probabilities as _probabilities
from cosmiq.qiskit import SamplerV2, target
from cosmiq.qiskit._convert import prepare

__all__ = ["FeatureMap", "cz_pairs", "iqp_map", "kernel", "probabilities", "random_map", "zz_map"]


@dataclass(frozen=True)
class FeatureMap:
    """A circuit on `register`'s atoms (qubit q is atom q), for `device`'s digital profile. Its
    parameters, if any, are the data: `num_features` of them, in `circuit.parameters`' order."""

    circuit: QuantumCircuit
    register: Register
    device: str

    @property
    def num_features(self) -> int:
        return int(self.circuit.num_parameters)

    @cached_property
    def transpiled(self) -> QuantumCircuit:
        """The circuit on `cosmiq.qiskit.target(device, register)`: the trivial layout, and no
        routing at all (`routing_method="none"` raises if a SWAP were needed)."""
        n = self.circuit.num_qubits
        return transpile(
            self.circuit,
            target=target(self.device, self.register),
            initial_layout=list(range(n)),
            routing_method="none",
            optimization_level=1,
            seed_transpiler=0,
        )


def cz_pairs(register: Register, device: str = "cosmiq-ref-1") -> list[tuple[int, int]]:
    """The register's CZ graph on `device`'s digital profile: each pair (i, j), i < j, within
    its `cz_range_um`."""
    profile = load(device)
    if not isinstance(register, Register):
        raise TypeError(f"register must be a cosmiq Register, not {type(register).__name__}")
    check_size(len(register))
    return [(i, j) for i, j in pairs(register.positions, profile.cz_range_um) if i < j]


def zz_map(register: Register, reps: int = 2, *, device: str = "cosmiq-ref-1") -> FeatureMap:
    """Qiskit's `zz_feature_map` with one feature per atom, `reps` repetitions, and its ZZ terms
    on the register's CZ pairs only."""
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        raise ValueError(f"reps must be an int >= 1, got {reps!r}")
    n = len(register)
    pairs = cz_pairs(register, device)
    # Per Pauli-string length, as pauli_feature_map takes it: zz_feature_map forwards its
    # entanglement there unchanged, and a plain list of pairs fails in Qiskit 2.6.
    entanglement = {1: [(q,) for q in range(n)], 2: pairs}
    circuit = zz_feature_map(n, reps=reps, entanglement=entanglement)
    return FeatureMap(circuit, register, device)


def iqp_map(
    register: Register, interactions: object, *, device: str = "cosmiq-ref-1"
) -> FeatureMap:
    """Qiskit's `iqp(interactions)`: an n x n symmetric integer matrix, the T powers on its
    diagonal and the CS powers above it. Off the diagonal, only the register's CZ pairs may be
    non-zero (`LIB_CZ_GRAPH`)."""
    n = len(register)
    matrix = np.asarray(interactions)
    if matrix.shape != (n, n) or not np.array_equal(matrix, np.round(matrix)):
        raise ValueError(f"interactions must be a {n} x {n} matrix of integers")
    matrix = matrix.astype(np.int64)
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("interactions must be symmetric")
    pairs = cz_pairs(register, device)
    allowed = set(pairs)
    for i, j in zip(*np.nonzero(np.triu(matrix, 1)), strict=True):
        if (int(i), int(j)) not in allowed:
            refuse("LIB_CZ_GRAPH", what="iqp_map", i=int(i), j=int(j), pairs=pairs)
    return FeatureMap(iqp(matrix), register, device)


def random_map(register: Register, *, seed: int, device: str = "cosmiq-ref-1") -> FeatureMap:
    """A random IQP circuit on the register's CZ graph: integers 0-7 (numpy's
    default_rng(seed)) on the diagonal and the CZ pairs, built with Qiskit's `iqp`."""
    n = len(register)
    pairs = cz_pairs(register, device)
    draws = np.random.default_rng(seed).integers(0, 8, size=n + len(pairs))
    matrix = np.diag(draws[:n])
    for (i, j), value in zip(pairs, draws[n:], strict=True):
        matrix[i, j] = matrix[j, i] = value
    return iqp_map(register, matrix, device=device)


def probabilities(feature_map: FeatureMap, values: object = None) -> torch.Tensor:
    r"""The output distribution of `feature_map` with its parameters bound to `values` (none for a
    map without), :math:`[2^n]` float64 in Qiskit's order (qubit 0 the lowest bit), from the digital
    path's own simulator, noise off."""
    return _probabilities(_states(feature_map, _points(feature_map, values)))[0]


def kernel(
    x1: object,
    x2: object = None,
    *,
    feature_map: FeatureMap,
    shots: int | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    r""":math:`K[i, j] = |\langle \varphi(x1_i) | \varphi(x2_j) \rangle|^2`, [len(x1), len(x2)]
    float64 (x2 = x1 by default).

    Exact from the simulator's states, or with `shots=` the fraction of all-zero outcomes of
    :math:`\varphi(x2_j)^\dagger \varphi(x1_i)` through `cosmiq.qiskit.SamplerV2` (noise off, seeded
    by `seed`)."""
    p1 = _points(feature_map, x1)
    p2 = p1 if x2 is None else _points(feature_map, x2)
    if shots is None:
        s1, s2 = _states(feature_map, p1), _states(feature_map, p2)
        overlap = s1.conj() @ s2.T
        return overlap.real**2 + overlap.imag**2
    circuits = []
    for a in p1:
        for b in p2:
            circuit = _bound(feature_map, a).compose(_bound(feature_map, b).inverse())
            circuit.measure_all()
            circuits.append(circuit)
    sampler = SamplerV2(
        device=feature_map.device, register=feature_map.register, noise=False, seed=seed
    )
    results = sampler.run(circuits, shots=shots).result()
    zeros = [result.data.meas.get_int_counts().get(0, 0) / shots for result in results]
    return torch.tensor(zeros, dtype=torch.float64).reshape(len(p1), len(p2))


def _points(feature_map: FeatureMap, values: object) -> npt.NDArray[np.float64]:
    """`values` as [rows, num_features]: one row for a map without parameters."""
    k = feature_map.num_features
    if values is None:
        if k:
            raise ValueError(f"this map has {k} parameters: pass their values")
        return np.zeros((1, 0))
    points = np.asarray(values, dtype=np.float64)
    if points.ndim == 1:
        points = points[None, :]
    if points.ndim != 2 or points.shape[1] != k:
        raise ValueError(f"values must be [rows, {k}], got shape {np.asarray(values).shape}")
    return points


def _states(feature_map: FeatureMap, points: npt.NDArray[np.float64]) -> torch.Tensor:
    """The final state of each row, [rows, 2^n] complex128, from the digital path's simulator."""
    profile = load(feature_map.device)
    positions = feature_map.register.positions
    states = []
    for row in points:
        compiled = prepare(_bound(feature_map, row), profile, positions, noise=False)
        (chunk,) = evolve(compiled, np.zeros((1, 0)), trajectories=1, seed=0, chunks=((0, 1),))
        states.append(chunk.psi[0])
    return torch.stack(states)


def _bound(feature_map: FeatureMap, row: npt.NDArray[np.float64]) -> QuantumCircuit:
    """The transpiled circuit with the map's parameters, by name, set to `row`."""
    values = dict(zip(feature_map.circuit.parameters, row.tolist(), strict=True))
    return feature_map.transpiled.assign_parameters(values, strict=False)
