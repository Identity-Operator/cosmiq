"""The noisy exits (contracts 8.1a): A5 (noise against independent references, M3), A7
(reproducibility) and A9 (the noisy EstimatorV2, M4).

- **Always** (`check_all`): A7; the reference's independence (it imports nothing from
  `cosmiq.digital`); the Stim gate map; and small runs of the A5(a) and A9 machinery, which aren't
  the exits.
- **On the box** (`COSMIQ_DIGITAL_EXITS=1`, outside coverage, D80): A5(a) with its four negative
  controls, A5(b) and A9 at their full sizes and rules, each record written to
  `$COSMIQ_DIGITAL_EXITS_OUT/<exit>.json`.

Stim's samples are compared statistically only, never stored: Stim documents a seed's samples as
reproducible only on the same Stim version, machine architecture and SIMD width (N9)."""

import ast
import dataclasses
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

qiskit = pytest.importorskip("qiskit")
pytestmark = pytest.mark.qiskit

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402
from qiskit.circuit.library import RGate, RZGate  # noqa: E402
from qiskit.quantum_info import DensityMatrix, Operator, SparsePauliOp, Statevector  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq.digital import DigitalProfile, profile  # noqa: E402
from cosmiq.digital._profile import RATES  # noqa: E402
from cosmiq.digital._simulate import plan, state_bytes  # noqa: E402
from cosmiq.qiskit import EstimatorV2, SamplerV2, _sampler  # noqa: E402
from cosmiq.qiskit._convert import prepare  # noqa: E402
from qiskit_tests import _dm  # noqa: E402
from qiskit_tests._circuits import (  # noqa: E402
    PI,
    chain,
    clbit_ints,
    estimator_pubs,
    measured,
    neighbours,
    noise_circuits,
    tvd,
)

EXITS = os.environ.get("COSMIQ_DIGITAL_EXITS") == "1"
on_the_box = pytest.mark.skipif(not EXITS, reason="full exits: on the box (COSMIQ_DIGITAL_EXITS=1)")
FACTOR = 10.0
"""A5 and A9 run at 10x the profile's rates (M3)."""
CONTROLS = {
    "cz": {"depol_cz": 1.5},
    "1q": {"depol_1q_local": 1.5, "depol_1q_global": 1.5},
    "idle T2 (as T2/1.5)": {"idle_dephasing": 1.5},
    "readout": {"spam_false_01": 1.5, "spam_false_10": 1.5},
}
"""The negative controls, fixed before the run: one channel x1.5 on the simulator side."""


def scaled(**times: float) -> DigitalProfile:
    """cosmiq-ref-1's profile with every rate x10, and the named ones x`times` more."""
    base = profile("cosmiq-ref-1")
    values = {name: getattr(base, name) * FACTOR * times.get(name, 1.0) for name in RATES}
    return dataclasses.replace(base, **values)


def write(name: str, record: dict[str, Any]) -> None:
    out = os.environ.get("COSMIQ_DIGITAL_EXITS_OUT")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{name}.json").write_text(json.dumps(record, indent=1, default=str))


def sample(
    qc: Any, register: cq.Register, prof: DigitalProfile, shots: int, seed: int
) -> npt.NDArray[np.int64]:
    """Our noisy counts, trajectories = shots, as clbit integers."""
    sampler = SamplerV2(device="cosmiq-ref-1", register=register, noise=True, seed=seed)
    sampler._profile = prof
    result = sampler.run([qc], shots=shots).result()[0]
    assert result.metadata["trajectories"] == shots
    return clbit_ints(result.data, qc)


def test_the_reference_imports_nothing_from_the_digital_path() -> None:
    """A5's condition (M3): the reference computes its durations itself, so it doesn't import
    `cosmiq.digital._timing`, nor anything else of `cosmiq.digital`."""
    tree = ast.parse(Path(_dm.__file__).read_text(encoding="utf-8"))
    names = [a.name for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names]
    names += [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert "cosmiq" in names
    assert not [name for name in names if name.startswith("cosmiq.")], names
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    used |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not used & {"digital", "_timing"}


def test_the_reference_reads_the_profile_file() -> None:
    v = _dm.numbers(scale=FACTOR)
    ref = profile("cosmiq-ref-1")
    assert v["depol_cz"] == ref.depol_cz * FACTOR
    assert v["t_cz"] == ref.t_cz
    assert v["rabi_local"] == ref.rabi_local


def test_the_stim_gate_map() -> None:
    stim = pytest.importorskip("stim")
    angles = (PI / 2, -PI / 2, PI, -PI)
    for theta in angles:
        for phi in (0.0, PI / 2, PI, -PI / 2):
            name = _dm.stim_name(_dm.Gate("r", (0,), (theta, phi)))
            u = stim.Tableau.from_named_gate(name).to_unitary_matrix(endian="little")
            assert Operator(RGate(theta, phi)).equiv(Operator(u)), (theta, phi, name)
    for lam in angles:
        name = _dm.stim_name(_dm.Gate("rz", (0,), (lam,)))
        u = stim.Tableau.from_named_gate(name).to_unitary_matrix(endian="little")
        assert Operator(RZGate(lam)).equiv(Operator(u)), (lam, name)


def test_the_reference_against_qiskit_without_noise() -> None:
    v = _dm.numbers("cosmiq-ref-1-ideal")
    for _, qc, register in noise_circuits()[:6]:
        bare = qc.remove_final_measurements(inplace=False)
        mixture = _dm.density(bare, register.positions, v)
        ((lost, weight, rho),) = [m for m in mixture if m[1] > 0]
        assert lost == ()
        assert weight == 1.0
        assert np.allclose(DensityMatrix(Statevector(bare)).data, rho, atol=1e-10)


# --- A5(a): against a density matrix written from the channels -------------------------------


def a5a(shots: int, circuits: list[tuple[str, Any, cq.Register]], controls: bool) -> dict[str, Any]:
    v = _dm.numbers(scale=FACTOR)
    rows = []
    for i, (label, qc, register) in enumerate(circuits):
        ref = _dm.distribution(qc, register.positions, v)
        row: dict[str, Any] = {"circuit": label, "qubits": qc.num_qubits}
        row["tvd"] = tvd(sample(qc, register, scaled(), shots, 5000 + i), ref)
        if controls:
            for k, (name, times) in enumerate(CONTROLS.items()):
                row[name] = tvd(
                    sample(qc, register, scaled(**times), shots, 6000 + 10 * i + k), ref
                )
        rows.append(row)
    record: dict[str, Any] = {"shots": shots, "rule": "TVD <= 0.01", "rows": rows}
    record["pass_main"] = all(row["tvd"] <= 0.01 for row in rows)
    if controls:
        record["controls_fail"] = {name: any(row[name] > 0.01 for row in rows) for name in CONTROLS}
        record["pass"] = record["pass_main"] and all(record["controls_fail"].values())
    return record


def test_a5a_machinery_on_two_small_circuits() -> None:
    """Not exit A5: two 3-qubit circuits at 2e4 shots, against a bound their sampling meets."""
    circuits = [c for c in noise_circuits() if c[0] in ("idle-heavy 0", "readout-heavy 0")]
    record = a5a(20_000, circuits, controls=False)
    assert all(row["tvd"] <= 0.03 for row in record["rows"]), record


@on_the_box
def test_a5a_exit() -> None:
    circuits = noise_circuits()
    assert len(circuits) == 12
    assert sum(label.startswith("idle-heavy") for label, _, _ in circuits) == 3
    assert sum(label.startswith("readout-heavy") for label, _, _ in circuits) == 3
    record = a5a(200_000, circuits, controls=True)
    write("a5a", record)
    assert record["pass"], json.dumps(record, indent=1)


# --- A5(b): against Stim, on Clifford circuits up to 12 qubits -------------------------------


def clifford(n: int, depth: int, rng: np.random.Generator, register: cq.Register) -> Any:
    qc = QuantumCircuit(n)
    pairs = [(a, b) for a, b in neighbours(register) if b < n]
    for _ in range(depth):
        if n > 1 and rng.random() < 0.2:
            theta, phi = PI / 2 * rng.choice([1, -1, 2]), PI / 2 * rng.integers(4)
            qc.barrier()
            qc.r(float(theta), float(phi), range(n))
            qc.barrier()
            continue
        for q in range(n):
            pick = int(rng.integers(3))
            if pick == 0:
                qc.r(float(PI / 2 * rng.choice([1, -1, 2])), float(PI / 2 * rng.integers(-1, 3)), q)
            elif pick == 1:
                qc.rz(float(PI / 2 * rng.choice([1, -1, 2])), q)
        used: set[int] = set()
        for a, b in [pairs[i] for i in rng.permutation(len(pairs))]:
            if a not in used and b not in used and rng.random() < 0.7:
                qc.cz(a, b)
                used |= {a, b}
    return qc


def stim_circuits() -> list[tuple[str, Any, cq.Register]]:
    rng = np.random.default_rng(5151)
    out = []
    for i, n in enumerate((2, 3, 4, 5, 6, 6, 7, 8, 8, 9, 10, 12)):
        register = cq.Register.triangular(2, (n + 1) // 2, 5.0) if i % 2 else chain(n)
        qc = clifford(n, 6, rng, register)
        out.append(
            (
                f"clifford {i} ({n} qubits)",
                measured(qc, [int(q) for q in rng.permutation(n)]),
                register,
            )
        )
    return out


def stim_samples(qc: Any, register: cq.Register, shots: int, seed: int) -> npt.NDArray[np.bool_]:
    """Stim's readout per qubit ([shots, n]), loss sampled per shot and run one pattern at a
    time; readout errors applied to its samples."""
    import stim

    v = _dm.numbers(scale=FACTOR)
    steps, _ = _dm.schedule(qc, v)
    n = qc.num_qubits
    rng = np.random.default_rng(seed)
    lost = rng.random((shots, n)) < v["loss_sequence"]
    patterns, inverse = np.unique(lost, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    out = np.zeros((shots, n), dtype=bool)
    for k, pattern in enumerate(patterns):
        where = np.nonzero(inverse == k)[0]
        gone = tuple(int(q) for q in np.nonzero(pattern)[0])
        text = _dm.stim_circuit(steps, n, register.positions[:n], v, gone)
        sampler = stim.Circuit(text).compile_sampler(seed=seed + 1 + k)
        out[where] = sampler.sample(len(where))
    u = rng.random((shots, n))
    flip = np.where(out, u < v["spam_false_10"], u < v["spam_false_01"]) & ~lost
    return np.asarray(out ^ flip)


def z_score(a: npt.NDArray[np.bool_], b: npt.NDArray[np.bool_]) -> float:
    p1, p2 = float(a.mean()), float(b.mean())
    pooled = (p1 + p2) / 2
    sigma = math.sqrt(pooled * (1 - pooled) * (1 / a.size + 1 / b.size))
    if sigma == 0.0:
        return 0.0 if p1 == p2 else math.inf
    return abs(p1 - p2) / sigma


@on_the_box
def test_a5b_exit() -> None:
    pytest.importorskip("stim")
    shots = 100_000
    rows: list[dict[str, Any]] = []
    misses: list[str] = []
    for i, (label, qc, register) in enumerate(stim_circuits()):
        n = qc.num_qubits
        ours_int = sample(qc, register, scaled(), shots, 7000 + i)
        _, measures = _dm.schedule(qc, _dm.numbers(scale=FACTOR))
        ours = np.zeros((shots, n), dtype=bool)
        for c, q in measures.items():
            ours[:, q] = (ours_int >> c) & 1
        theirs = stim_samples(qc, register, shots, 8000 + 1000 * i)
        checks = {f"bit {q}": z_score(ours[:, q], theirs[:, q]) for q in range(n)}
        pairs = sorted(
            {
                tuple(sorted(qc.find_bit(b).index for b in ins.qubits))
                for ins in qc.data
                if ins.operation.name == "cz"
            }
        )
        for a, b in pairs:
            checks[f"parity {a}-{b}"] = z_score(
                ours[:, a] ^ ours[:, b], theirs[:, a] ^ theirs[:, b]
            )
        worst = max(checks.values())
        misses += [f"{label}: {k} at {z!r} sigma" for k, z in checks.items() if z > 4.0]
        rows.append(
            {"circuit": label, "comparisons": len(checks), "worst_sigma": worst, "checks": checks}
        )
    record = {
        "shots": shots,
        "rule": "every bit marginal and CZ-pair parity within 4 sigma",
        "comparisons": sum(r["comparisons"] for r in rows),
        "misses": misses,
        "rows": rows,
        "pass": not misses,
    }
    write("a5b", record)
    assert record["pass"], json.dumps(misses, indent=1)


# --- A7: reproducibility ---------------------------------------------------------------------


def a7_cases() -> list[tuple[str, Any, cq.Register, Any, int | None]]:
    a = Parameter("a")
    qc = QuantumCircuit(3)
    qc.r(a, 0.2, 0)
    qc.cz(0, 1)
    qc.r(2 * a + 0.1, PI / 2, 1)
    qc.cz(1, 2)
    qc.rz(a - 0.3, 2)
    swept = measured(qc, [1, 2, 0])
    values = np.array([[0.1], [1.3], [-2.0], [0.7]])
    cases: list[tuple[str, Any, cq.Register, Any, int | None]] = []
    for i, (label, circuit, register) in enumerate(noise_circuits()[:4]):
        cases.append((label, circuit, register, None, None if i % 2 else 7))
    cases += [(f"swept {t}", swept, chain(3), values, t) for t in (None, 1, 5, 40, 4, 64)]
    return cases


def run_counts(
    case: tuple[str, Any, cq.Register, Any, int | None], seed: int, budget: int | None
) -> tuple[Any, int]:
    _, qc, register, values, trajectories = case
    kwargs: dict[str, Any] = {} if budget is None else {"max_memory": budget}
    sampler = SamplerV2(
        device="cosmiq-ref-1",
        register=register,
        noise=True,
        seed=seed,
        trajectories=trajectories,
        **kwargs,
    )
    pub = (qc,) if values is None else (qc, values)
    result = sampler.run([pub], shots=40).result()[0]
    return result.data, result.metadata["chunks"]


def test_a7_reproducible_across_chunks_and_row_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = a7_cases()
    assert len(cases) == 10
    for case in cases:
        label, qc, register, values, trajectories = case
        rows = 1 if values is None else len(values)
        count = 40 if trajectories is None else min(trajectories, 40)
        width = prepare(qc, profile("cosmiq-ref-1"), register.positions, noise=True).width
        per = state_bytes(qc.num_qubits, width)
        base, chunks = run_counts(case, 21, None)
        assert chunks == 1
        names = [r.name for r in qc.cregs]
        for k in (2, 4):
            budget = per * math.ceil(rows * count / k)
            data, used = run_counts(case, 21, budget)
            assert used == k, label
            for name in names:
                assert getattr(data, name) == getattr(base, name), (label, k)
        with monkeypatch.context() as patch:
            patch.setattr(_sampler, "plan", lambda *a: tuple(reversed(plan(*a))))
            budget = per * math.ceil(rows * count / 4)
            data, _ = run_counts(case, 21, budget)
        for name in names:
            assert getattr(data, name) == getattr(base, name), (label, "reversed")
        other, _ = run_counts(case, 22, None)
        assert any(getattr(other, name) != getattr(base, name) for name in names), label


# --- A9: the noisy EstimatorV2 ---------------------------------------------------------------


def a9(
    trajectories: int,
    pubs: list[tuple[str, Any, cq.Register, list[tuple[str, float]]]],
    times: dict[str, float],
) -> list[dict[str, Any]]:
    v = _dm.numbers(scale=FACTOR)  # the reference stays at x10: controls scale our side only
    rows = []
    for i, (label, qc, register, terms) in enumerate(pubs):
        est = EstimatorV2(
            device="cosmiq-ref-1",
            register=register,
            noise=True,
            seed=9000 + i,
            trajectories=trajectories,
        )
        est._profile = scaled(**times)
        obs = SparsePauliOp([t for t, _ in terms], [c for _, c in terms])
        res = est.run([(qc, obs)]).result()[0]
        evs, stds = float(res.data.evs), float(res.data.stds)
        mixture = _dm.density(qc, register.positions, v)
        ref = sum(c * _dm.expectation(mixture, t, qc.num_qubits) for t, c in terms)
        rows.append(
            {
                "pub": label,
                "evs": evs,
                "stds": stds,
                "reference": ref,
                "within_4_stds": abs(evs - ref) <= 4 * stds,
                "stds_ok": stds <= 0.005,
            }
        )
    return rows


def test_a9_machinery_on_two_pubs() -> None:
    """Not exit A9: two pubs at 2,000 trajectories, against 4 of their own stds."""
    pubs = [p for p in estimator_pubs() if p[0] in ("bell", "cluster 4, K0")]
    for row in a9(2000, pubs, {}):
        assert row["within_4_stds"], row


@on_the_box
def test_a9_exit() -> None:
    pubs = estimator_pubs()
    assert len(pubs) == 10
    rows = a9(40_000, pubs, {})
    control = a9(40_000, pubs, {"depol_cz": 1.5})
    record = {
        "trajectories": 40_000,
        "rule": "|evs - reference| <= 4 stds and stds <= 0.005, on 10/10",
        "rows": rows,
        "control_cz_x1.5": control,
        "control_fails": any(not row["within_4_stds"] for row in control),
    }
    record["pass"] = (
        all(r["within_4_stds"] and r["stds_ok"] for r in rows) and record["control_fails"]
    )
    write("a9", record)
    assert record["pass"], json.dumps(record, indent=1)
