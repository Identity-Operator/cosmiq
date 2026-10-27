"""The tape executor (Stage 3 WP4): the gates against PennyLane's matrices, the state's order,
exact measurements against default.qubit, and the sampling groups."""

from typing import Any

import pytest

qml = pytest.importorskip("pennylane")
pytestmark = pytest.mark.pennylane

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cosmiq.pennylane import _executor  # noqa: E402

C128 = torch.complex128
F64 = torch.float64


def random_state(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    z = torch.complex(*torch.randn(2, 1, 2**n, generator=g, dtype=F64))
    state: torch.Tensor = z / z.norm()
    return state


@pytest.mark.parametrize(
    ("name", "angles"),
    [
        ("RX", (0.3,)),
        ("RY", (-1.1,)),
        ("RZ", (2.5,)),
        ("PhaseShift", (0.7,)),
        ("Rot", (0.4, -1.2, 2.2)),
        ("Hadamard", ()),
    ],
)
def test_the_gates_are_pennylanes(name: str, angles: tuple[float, ...]) -> None:
    rows = [torch.tensor([a, 2 * a + 0.1], dtype=F64) for a in angles]
    matrix = _executor.gate_matrix(name, rows)
    for row in range(1 if not angles else 2):
        params = [float(r[row]) for r in rows]
        expected = qml.matrix(getattr(qml, name)(*params, wires=0))
        torch.testing.assert_close(
            matrix[min(row, len(matrix) - 1)], torch.tensor(expected, dtype=C128)
        )


def test_a_k_atom_matrix_acts_on_its_wires_in_order() -> None:
    order = qml.wires.Wires(["a", "b", "c"])
    state = random_state(3, seed=1)
    for op in (qml.CNOT(wires=["c", "a"]), qml.Toffoli(wires=["b", "c", "a"]), qml.Hadamard("b")):
        full = torch.tensor(qml.matrix(op, wire_order=order), dtype=C128)
        torch.testing.assert_close(
            _executor.apply_operator(state, op, order), (full @ state[0])[None]
        )


def test_a_diagonal_scales_each_basis_state() -> None:
    state = random_state(3, seed=2)
    diagonal = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=C128)  # over (atom 2, atom 0)
    scale = torch.stack([diagonal[2 * (b & 1) + (b >> 2)] for b in range(8)])
    torch.testing.assert_close(_executor.apply_diagonal(state, diagonal, [2, 0]), state * scale)


def no_blocks(op: Any, state: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    raise AssertionError("no block in these tapes")


def test_a_gate_tape_ends_in_pennylanes_state() -> None:
    ops = [
        qml.Hadamard(0),
        qml.RX(0.3, 1),
        qml.Rot(0.1, 0.2, 0.3, 2),
        qml.RY(-0.4, 0),
        qml.PhaseShift(0.9, 2),
        qml.Identity(1),
        qml.RZ(1.3, 1),
        qml.GlobalPhase(0.25),
    ]
    tape = qml.tape.QuantumScript(ops, [qml.state()])
    order = qml.wires.Wires([0, 1, 2])
    values = [torch.tensor([float(p)], dtype=F64) for p in tape.get_parameters()]
    state = _executor.evolve(tape, values, order, no_blocks)
    expected = qml.device("default.qubit", wires=order).execute(tape)
    torch.testing.assert_close(state[0], torch.tensor(expected))


OBSERVABLES = [
    qml.PauliZ(0),
    qml.PauliX(1),
    qml.PauliY(2),
    qml.Identity(0),
    qml.Projector([1], wires=1),
    qml.Projector([1, 0], wires=[2, 0]),
    qml.Projector(np.array([0.6, 0.8]), wires=1),
    qml.PauliX(0) @ qml.PauliZ(2),
    qml.PauliZ(0) @ qml.Projector([1], wires=1),
    2.5 * qml.PauliY(1),
    qml.PauliX(0) + 0.5 * qml.PauliZ(1) @ qml.PauliY(2) - qml.Identity(1),
    qml.Hamiltonian([0.3, -1.0], [qml.PauliZ(0), qml.Projector([1], wires=2)]),
]


def prepared(order: Any) -> tuple[Any, torch.Tensor]:
    ops = [
        qml.RX(0.7, 0),
        qml.RY(-0.4, 1),
        qml.Hadamard(2),
        qml.RZ(0.3, 2),
        qml.Rot(0.2, 1.1, -0.5, 1),
    ]
    tape = qml.tape.QuantumScript(ops)
    values = [torch.tensor([float(p)], dtype=F64) for p in tape.get_parameters()]
    return ops, _executor.evolve(tape, values, order, no_blocks)


@pytest.mark.parametrize("obs", OBSERVABLES, ids=repr)
def test_expvals_and_variances_are_default_qubits(obs: Any) -> None:
    order = qml.wires.Wires([0, 1, 2])
    ops, state = prepared(order)
    device = qml.device("default.qubit", wires=order)
    for mp in (qml.expval(obs), qml.var(obs)):
        expected = device.execute(qml.tape.QuantumScript(ops, [mp]))
        got = _executor.exact(mp, state, order)
        assert got.dtype == F64
        torch.testing.assert_close(got[0], torch.tensor(expected, dtype=F64))


@pytest.mark.parametrize(
    "mp",
    [
        qml.probs(wires=[2, 0]),
        qml.probs(wires=[1]),
        qml.probs(wires=[0, 1, 2]),
        qml.probs(op=qml.PauliX(1)),
        qml.probs(op=qml.PauliY(0) @ qml.PauliX(2)),
    ],
    ids=repr,
)
def test_probabilities_are_default_qubits(mp: Any) -> None:
    order = qml.wires.Wires([0, 1, 2])
    ops, state = prepared(order)
    expected = qml.device("default.qubit", wires=order).execute(qml.tape.QuantumScript(ops, [mp]))
    torch.testing.assert_close(_executor.exact(mp, state, order)[0], torch.tensor(expected))


def test_probabilities_without_wires_cover_every_atom_in_order() -> None:
    order = qml.wires.Wires(["b", "a"])
    state = random_state(2, seed=3)
    probs = _executor.exact(qml.probs(), state, order)
    torch.testing.assert_close(probs, _executor.squared(state))


def test_a_single_precision_state_is_measured_in_double() -> None:
    order = qml.wires.Wires([0, 1])
    state = random_state(2, seed=4)
    single = _executor.exact(qml.expval(qml.PauliX(0)), state.to(torch.complex64), order)
    assert single.dtype == F64
    torch.testing.assert_close(
        single, _executor.exact(qml.expval(qml.PauliX(0)), state, order), atol=1e-6, rtol=0
    )


def test_measurements_that_read_alike_share_their_shots() -> None:
    order = qml.wires.Wires([0, 1, 2])
    mps = [
        qml.expval(qml.PauliX(0)),
        qml.sample(wires=[1, 2]),
        qml.expval(qml.PauliX(0) @ qml.PauliZ(1)),
        qml.expval(qml.PauliZ(0)),
        qml.counts(qml.PauliY(2)),
        qml.probs(wires=[0]),
        qml.var(qml.PauliY(2) @ qml.PauliZ(0)),
        qml.sample(),
    ]
    assert _executor.groups(mps, order) == [[0, 1, 2], [3, 4, 5, 6], [7]]


def test_draws_follow_the_state_atom_0_first() -> None:
    state = torch.zeros(1, 8, dtype=C128)
    state[0, 0b011] = 0.6
    state[0, 0b100] = 0.8
    bits = _executor.draw(state, 4000, np.random.default_rng(1))
    assert bits.shape == (4000, 3)
    assert bits.dtype == np.int64
    seen = {tuple(row) for row in bits.tolist()}
    assert seen == {(0, 1, 1), (1, 0, 0)}
    assert abs(bits[:, 0].mean() - 0.64) < 0.03


def test_sampled_measurements_come_per_shot_bin() -> None:
    order = qml.wires.Wires([0, 1])
    ops = [qml.Hadamard(0), qml.RX(np.pi, 1)]
    tape = qml.tape.QuantumScript(
        ops,
        [qml.sample(qml.PauliX(0)), qml.counts(wires=[1]), qml.expval(qml.PauliZ(1))],
        shots=[10, 30],
    )
    values = [torch.tensor([float(p)], dtype=F64) for p in tape.get_parameters()]
    state = _executor.evolve(tape, values, order, no_blocks)
    bins = _executor.sampled(tape, state, order, np.random.default_rng(2))
    assert len(bins) == 2
    assert [len(b[0]) for b in bins] == [10, 30]
    assert all(bool((b[0] == 1).all()) for b in bins)  # |+> read in the X basis
    assert bins[1][1] == {"1": 30}
    assert float(bins[0][2]) == pytest.approx(-1.0)
