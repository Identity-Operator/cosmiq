"""`cosmiq.library.iqp`, and exit L7 (IQP), every item:

- (a) 10 maps transpile with no SWAPs;
- (b) the exact kernel is symmetric, PSD and has a unit diagonal to 1e-10;
- (c) `probabilities`, on cosmiq's simulator, equals Qiskit's Statevector to 1e-12;
- (d) the sampled kernel through `SamplerV2` (noise off, 10⁴ shots) is within 4 sigma per entry,
  sigma = √(K(1-K)/shots) from the exact K (plus 1e-12 of float rounding where sigma = 0)."""

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

qiskit = pytest.importorskip("qiskit")
pytestmark = pytest.mark.qiskit

from qiskit.quantum_info import Statevector  # noqa: E402

import cosmiq as cq  # noqa: E402
import cosmiq.library  # noqa: E402
from cosmiq._errors import CapabilityRefusal  # noqa: E402
from cosmiq.library import iqp  # noqa: E402

from ._stats import write  # noqa: E402

CHAIN = cq.Register.chain(4, 5.0)
RECT = cq.Register.rectangular(2, 3, 5.0)
TRI = cq.Register.triangular(2, 3, 5.0)


def interactions(register: cq.Register, seed: int) -> npt.NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    n = len(register)
    matrix = np.diag(rng.integers(0, 8, size=n))
    for i, j in iqp.cz_pairs(register):
        matrix[i, j] = matrix[j, i] = rng.integers(1, 8)
    return matrix


def ten_maps() -> list[tuple[str, iqp.FeatureMap]]:
    return [
        ("zz chain 4, reps 1", iqp.zz_map(CHAIN, reps=1)),
        ("zz chain 4, reps 2", iqp.zz_map(CHAIN, reps=2)),
        ("zz rect 2x3, reps 2", iqp.zz_map(RECT, reps=2)),
        ("zz tri 2x3, reps 3", iqp.zz_map(TRI, reps=3)),
        ("iqp chain 4", iqp.iqp_map(CHAIN, interactions(CHAIN, 1))),
        ("iqp rect 2x3", iqp.iqp_map(RECT, interactions(RECT, 2))),
        ("iqp tri 2x3", iqp.iqp_map(TRI, interactions(TRI, 3))),
        ("random chain 4", iqp.random_map(CHAIN, seed=4)),
        ("random rect 2x3", iqp.random_map(RECT, seed=5)),
        ("random tri 2x3", iqp.random_map(TRI, seed=6)),
    ]


def test_the_cz_graph_is_the_profiles() -> None:
    assert iqp.cz_pairs(CHAIN) == [(0, 1), (1, 2), (2, 3)]
    assert iqp.cz_pairs(RECT) == [(0, 1), (0, 3), (1, 2), (1, 4), (2, 5), (3, 4), (4, 5)]
    assert len(iqp.cz_pairs(TRI)) == 9  # 2 + 2 within rows, 5 between, at 5 µm; none at 8.66
    with pytest.raises(TypeError, match="register must be"):
        iqp.cz_pairs("q0 q1")  # type: ignore[arg-type]
    with pytest.raises(CapabilityRefusal) as caught:
        iqp.cz_pairs(CHAIN, "cosmiq-ref-1-future")
    assert caught.value.codes == ("DIGITAL_DEVICE",)
    with pytest.raises(CapabilityRefusal) as caught:
        iqp.zz_map(cq.Register.chain(17, 5.0))
    assert caught.value.codes == ("DIGITAL_SIZE",)


def test_l7a_ten_maps_transpile_with_no_swaps() -> None:
    rows: list[dict[str, Any]] = []
    for name, fm in ten_maps():
        native = fm.transpiled
        n = len(fm.register)
        ops = dict(native.count_ops())
        on = {
            tuple(sorted(native.find_bit(q).index for q in instruction.qubits))
            for instruction in native.data
            if instruction.operation.name == "cz"
        }
        layout = native.layout
        rows.append(
            {
                "map": name,
                "ops": ops,
                "native": set(ops) <= {"r", "rz", "cz"},
                "cz_on_pairs": on <= set(iqp.cz_pairs(fm.register)),
                "trivial_layout": layout.initial_index_layout() == list(range(n)),
                "no_routing": layout.routing_permutation() == list(range(n)),
            }
        )
    write("L7a", rows)
    passed = [
        "swap" not in row["ops"]
        and row["native"]
        and row["cz_on_pairs"]
        and row["trivial_layout"]
        and row["no_routing"]
        for row in rows
    ]
    assert sum(passed) == 10, rows


def test_l7b_the_exact_kernel_is_a_kernel() -> None:
    rng = np.random.default_rng(83072)
    rows: list[dict[str, Any]] = []
    for name, fm in ten_maps()[:4]:
        x = rng.uniform(0.0, 2 * math.pi, size=(8, fm.num_features))
        k = iqp.kernel(x, feature_map=fm).numpy()
        rows.append(
            {
                "map": name,
                "asymmetry": float(np.abs(k - k.T).max()),
                "min_eigenvalue": float(np.linalg.eigvalsh((k + k.T) / 2).min()),
                "diagonal_error": float(np.abs(np.diag(k) - 1.0).max()),
            }
        )
    write("L7b", rows)
    for row in rows:
        assert row["asymmetry"] <= 1e-10, row
        assert row["min_eigenvalue"] >= -1e-10, row
        assert row["diagonal_error"] <= 1e-10, row


def test_l7c_probabilities_equal_qiskits_statevector() -> None:
    rng = np.random.default_rng(83073)
    rows: list[dict[str, Any]] = []
    for name, fm in ten_maps():
        values: Any = None
        circuit = fm.circuit
        if fm.num_features:
            values = rng.uniform(0.0, 2 * math.pi, size=fm.num_features)
            circuit = circuit.assign_parameters(values)
        ours = iqp.probabilities(fm, values).numpy()
        theirs = Statevector(circuit).probabilities()
        rows.append({"map": name, "max_abs_error": float(np.abs(ours - theirs).max())})
    write("L7c", rows)
    assert sum(row["max_abs_error"] <= 1e-12 for row in rows) == 10, rows


def test_l7d_the_sampled_kernel_is_within_4_sigma() -> None:
    shots = 10_000
    fm = iqp.zz_map(CHAIN, reps=2)
    x = np.random.default_rng(83074).uniform(0.0, 1.0, size=(5, 4))
    exact = iqp.kernel(x, feature_map=fm).numpy()
    sampled = iqp.kernel(x, feature_map=fm, shots=shots, seed=83075).numpy()
    p = np.clip(exact, 0.0, 1.0)
    sigma = np.sqrt(p * (1 - p) / shots)
    off = ~np.eye(5, dtype=bool)
    z = np.abs(sampled - exact) / np.where(sigma > 0, sigma, np.inf)
    write(
        "L7d",
        {
            "shots": shots,
            "exact": exact.tolist(),
            "sampled": sampled.tolist(),
            "max_z_off_diagonal": float(z[off].max()),
            "diagonal": np.diag(sampled).tolist(),
            "min_expected_counts": float(shots * np.minimum(p, 1 - p)[off].min()),
        },
    )
    # the 4-sigma rule is a normal approximation: the data must put >= 10 counts on each side
    assert (shots * np.minimum(p, 1 - p)[off]).min() >= 10
    assert (np.abs(sampled - exact) <= 4 * sigma + 1e-12).all(), (exact, sampled)


def test_a_rectangular_kernel_and_a_fixed_map() -> None:
    fm = iqp.zz_map(CHAIN, reps=1)
    assert fm.num_features == 4
    a = np.full((2, 4), 0.3)
    b = np.array([[0.3, 0.3, 0.3, 0.3], [0.1, 0.2, 0.3, 0.4], [1.0, 0.0, 1.0, 0.0]])
    k = iqp.kernel(a, b, feature_map=fm)
    assert k.shape == (2, 3)
    assert k[:, 0].tolist() == pytest.approx([1.0, 1.0], abs=1e-12)
    single = iqp.kernel([0.1, 0.2, 0.3, 0.4], b, feature_map=fm)
    assert single.shape == (1, 3)
    assert float(single[0, 1]) == pytest.approx(1.0, abs=1e-12)  # b[1] is the same point
    fixed = iqp.random_map(CHAIN, seed=9)
    assert fixed.num_features == 0
    assert float(iqp.probabilities(fixed).sum()) == pytest.approx(1.0, abs=1e-12)
    alone = iqp.kernel(None, feature_map=fixed)
    assert alone.shape == (1, 1)
    assert float(alone[0, 0]) == pytest.approx(1.0, abs=1e-12)


def test_bad_maps_and_values_are_refused() -> None:
    with pytest.raises(CapabilityRefusal) as caught:
        iqp.iqp_map(CHAIN, [[0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    assert caught.value.codes == ("LIB_CZ_GRAPH",)
    assert "couples qubits 0 and 2" in str(caught.value)
    with pytest.raises(ValueError, match="4 x 4 matrix of integers"):
        iqp.iqp_map(CHAIN, np.eye(3))
    with pytest.raises(ValueError, match="4 x 4 matrix of integers"):
        iqp.iqp_map(CHAIN, np.eye(4) * 0.5)
    with pytest.raises(ValueError, match="symmetric"):
        iqp.iqp_map(CHAIN, np.triu(np.ones((4, 4)), 1))
    with pytest.raises(ValueError, match="reps must be"):
        iqp.zz_map(CHAIN, reps=0)
    fm = iqp.zz_map(CHAIN, reps=1)
    with pytest.raises(ValueError, match="4 parameters: pass their values"):
        iqp.probabilities(fm)
    with pytest.raises(ValueError, match=r"values must be \[rows, 4\]"):
        iqp.probabilities(fm, [0.1, 0.2])
    with pytest.raises(ValueError, match=r"values must be \[rows, 4\]"):
        iqp.kernel(np.zeros((2, 2, 4)), feature_map=fm)


def test_iqp_is_loaded_on_first_use() -> None:
    assert cosmiq.library.__getattr__("iqp") is iqp
    assert "library" in cq._LAZY
    assert cq.__getattr__("library") is cosmiq.library
    with pytest.raises(AttributeError, match="no attribute 'mys'"):
        cosmiq.library.__getattr__("mys")
