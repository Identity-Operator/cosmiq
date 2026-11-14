"""The digital simulator on hand-built programs, against dense NumPy matrices written here; its
noise mechanics; and exit A10 (memory, m1)."""

import dataclasses
import itertools
import math

import numpy as np
import numpy.typing as npt
import pytest
import torch

from cosmiq.digital import profile
from cosmiq.digital._ir import Angle, Op, Program
from cosmiq.digital._noise import Slot, draws, frame, layout, readout, row_stream
from cosmiq.digital._simulate import (
    DEFAULT_MEMORY,
    compile_program,
    cz,
    evolve,
    expectation,
    one,
    pauli,
    plan,
    probabilities,
    sample_outcomes,
    seed_or_random,
    state_bytes,
)
from cosmiq.digital._timing import layers

REF = profile("cosmiq-ref-1")
IDEAL = profile("cosmiq-ref-1-ideal")
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)


def chain(n: int, spacing: float = 5.0) -> npt.NDArray[np.float64]:
    return np.array([[spacing * q, 0.0] for q in range(n)])


def kron(ops: dict[int, npt.NDArray[np.complex128]], n: int) -> npt.NDArray[np.complex128]:
    out = np.ones((1, 1), dtype=complex)
    for q in reversed(range(n)):
        out = np.kron(out, ops.get(q, I2))
    return out


def dense(op: Op, values: list[float], n: int) -> npt.NDArray[np.complex128]:
    if op.name == "cz":
        a, b = op.qubits
        return np.diag(
            [-1.0 if (i >> a) & 1 and (i >> b) & 1 else 1.0 for i in range(1 << n)]
        ).astype(complex)
    if op.name == "rz":
        (lam,) = values
        return kron({op.qubits[0]: np.diag([np.exp(-0.5j * lam), np.exp(0.5j * lam)])}, n)
    theta, phi = values
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    m = np.array([[c, -1j * np.exp(-1j * phi) * s], [-1j * np.exp(1j * phi) * s, c]])
    return kron({op.qubits[0]: m}, n)


def random_program(n: int, rng: np.random.Generator, depth: int = 8) -> Program:
    ops: list[Op] = []
    for _ in range(depth):
        if rng.random() < 0.2:  # a global pulse
            theta, phi = Angle((rng.normal(), 0.0), rng.normal()), Angle((0.0, 0.0), rng.normal())
            ops += [Op("barrier", tuple(range(n)))]
            ops += [Op("r", (q,), (theta, phi)) for q in range(n)]
            continue
        for q in range(n):
            pick = rng.integers(3)
            if pick == 0:
                ops.append(
                    Op(
                        "r",
                        (q,),
                        (
                            Angle(tuple(rng.normal(size=2)), rng.normal()),
                            Angle((0.0, 0.0), rng.normal()),
                        ),
                    )
                )
            elif pick == 1:
                ops.append(Op("rz", (q,), (Angle((0.0, rng.normal()), rng.normal()),)))
        for q in range(int(rng.integers(2)), n - 1, 2):
            ops.append(Op("cz", (q, q + 1)))
    return Program(n, ("a", "b"), tuple(ops), {q: q for q in range(n)})


def ideal_states(program: Program, points: npt.NDArray[np.float64]) -> torch.Tensor:
    compiled = compile_program(program, REF, chain(program.num_qubits), noise=False)
    rows = points.shape[0]
    (chunk,) = evolve(compiled, points, trajectories=1, seed=1, chunks=[(0, rows)])
    assert chunk.lost is None
    return chunk.psi


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_ideal_states_match_dense_matrices(n: int) -> None:
    rng = np.random.default_rng(100 + n)
    program = random_program(n, rng)
    points = rng.normal(size=(3, 2))
    psi = ideal_states(program, points).numpy()
    for row in range(3):
        state = np.zeros(1 << n, dtype=complex)
        state[0] = 1.0
        for op in program.ops:
            if op.name != "barrier":
                values = [float(a.values(points[row : row + 1])[0]) for a in op.angles]
                state = dense(op, values, n) @ state
        assert np.abs(psi[row] - state).max() < 1e-12


def test_a_global_pulse_is_found_in_random_programs() -> None:
    program = random_program(3, np.random.default_rng(103))
    assert any(layer.is_global for layer in layers(program))


def test_gates_where_they_apply() -> None:
    rng = np.random.default_rng(7)
    psi = torch.from_numpy(rng.normal(size=(3, 8)) + 1j * rng.normal(size=(3, 8)))
    apply = torch.tensor([True, False, True])
    flipped = pauli(
        psi, 3, torch.zeros((3, 3), dtype=torch.bool), torch.zeros((3, 3), dtype=torch.bool)
    )
    assert torch.equal(flipped, psi)
    m = (torch.full((3,), 2.0 + 0j), torch.full((3,), 3.0 + 0j))
    out = one(psi, 3, 1, m, None, apply)
    want = psi.numpy().copy()
    for row in (0, 2):
        want[row] = kron({1: np.diag([2.0, 3.0])}, 3) @ want[row]
    assert np.allclose(out.numpy(), want)
    out = cz(psi, 3, 0, 2, apply)
    want = psi.numpy().copy()
    for row in (0, 2):
        want[row] = dense(Op("cz", (0, 2)), [], 3) @ want[row]
    assert np.allclose(out.numpy(), want)
    assert torch.equal(
        one(psi, 3, 0, m, None, torch.ones(3, dtype=torch.bool)), one(psi, 3, 0, m, None, None)
    )


def test_a_pauli_frame_per_state() -> None:
    rng = np.random.default_rng(8)
    psi = torch.from_numpy(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    x = torch.tensor([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=torch.bool)
    z = torch.tensor([[0, 1], [1, 0], [1, 0], [0, 0]], dtype=torch.bool)
    out = pauli(psi, 2, x, z).numpy()
    for row in range(4):
        m = np.eye(4, dtype=complex)
        for q in range(2):
            if z[row, q]:
                m = kron({q: Z}, 2) @ m
            if x[row, q]:
                m = kron({q: X}, 2) @ m
        assert np.allclose(out[row], m @ psi.numpy()[row])


def test_one_uniform_draws_an_event_and_its_pauli() -> None:
    p = 0.3
    u = torch.tensor([[0.05, 0.15, 0.25, 0.35]]).T  # X, Y, Z, none
    slots = (Slot("1q", 0, (0,), p),)
    x, z = frame(slots, u, torch.zeros((4, 1)), 1)
    assert x[:, 0].tolist() == [True, True, False, False]
    assert z[:, 0].tolist() == [False, True, True, False]
    # a CZ: k = floor(15u/p) + 1, the pair (k // 4, k % 4)
    for k in range(1, 16):
        u2 = torch.tensor([[(k - 0.5) * p / 15]])
        x2, z2 = frame((Slot("cz", 0, (0, 1), p),), u2, torch.zeros((1, 2)), 2)
        for q, pauli_index in zip((0, 1), (k // 4, k % 4), strict=True):
            assert bool(x2[0, q]) == (pauli_index in (1, 2))
            assert bool(z2[0, q]) == (pauli_index in (2, 3))
    u3 = torch.tensor([[0.2, 0.1], [0.4, 0.9]])
    x3, z3 = frame(
        (Slot("spectator", 0, (1,), p), Slot("idle", 1, (0,))),
        u3,
        torch.tensor([[0.5, 0.0]] * 2),
        2,
    )
    assert not x3.any()
    assert z3.tolist() == [[True, True], [False, False]]
    assert not frame((Slot("1q", 0, (0,), 0.0),), torch.zeros((1, 1)), torch.zeros((1, 1)), 1)[
        0
    ].any()


def test_the_layout_and_its_spectators() -> None:
    ops = (Op("cz", (1, 2)), Op("r", (0,), (Angle((), 0.1), Angle((), 0.0))))
    program = Program(5, (), ops, {})
    out = layout(layers(program), chain(5), REF)
    (slots,) = out.layers
    kinds = [(s.kind, s.qubits) for s in slots]
    assert kinds[:4] == [("cz", (1, 2)), ("spectator", (0,)), ("spectator", (3,)), ("1q", (0,))]
    assert kinds[4:] == [("idle", (q,)) for q in range(5)]
    assert [s.column for s in slots] == list(range(10, 19))
    assert out.width == 19


def test_readout_errors_and_lost_atoms() -> None:
    bits = torch.tensor([[False, True, False, True]])
    u = torch.tensor([[0.001, 0.001, 0.9, 0.9]])
    lost = torch.tensor([[False, False, False, False]])
    assert readout(bits, u, lost, REF).tolist() == [[True, False, False, True]]
    assert readout(bits, u, torch.ones_like(lost), REF).all()


def test_noise_draws_are_seeded_per_row_and_trajectory() -> None:
    a = draws(5, [0, 1, 0], [0, 0, 1], 7)
    b = draws(5, [0], [1], 7)
    assert torch.equal(a[2], b[0])
    assert not torch.equal(a[0], a[1])
    again = row_stream(5, 2, "digital-outcomes", 4)
    assert torch.equal(row_stream(5, 2, "digital-outcomes", 4), again)
    assert not torch.equal(row_stream(5, 3, "digital-outcomes", 4), again)


def test_preparation_and_loss() -> None:
    ops = (Op("r", (0,), (Angle((), math.pi), Angle((), 0.0))), Op("cz", (0, 1)))
    program = Program(2, (), ops, {0: 0, 1: 1})
    points = np.zeros((1, 0))
    gone = dataclasses.replace(IDEAL, loss_sequence=1.0)
    (chunk,) = evolve(
        compile_program(program, gone, chain(2), noise=True),
        points,
        trajectories=2,
        seed=3,
        chunks=[(0, 2)],
    )
    assert chunk.lost is not None
    assert chunk.lost.all()
    assert torch.equal(probabilities(chunk.psi)[:, 3], torch.ones(2, dtype=torch.float64))
    flipped = dataclasses.replace(IDEAL, spam_preparation=1.0)
    (chunk,) = evolve(
        compile_program(program, flipped, chain(2), noise=True),
        points,
        trajectories=1,
        seed=3,
        chunks=[(0, 1)],
    )
    assert abs(probabilities(chunk.psi)[0, 2].item() - 1.0) < 1e-12  # 11 -> r(π) on 0 -> 10


def test_expectation_of_pauli_strings() -> None:
    rng = np.random.default_rng(9)
    psi = rng.normal(size=(2, 8)) + 1j * rng.normal(size=(2, 8))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    mats = {"I": I2, "X": X, "Y": np.array([[0, -1j], [1j, 0]]), "Z": Z}
    for label in ("III", "XYZ", "ZZI", "YIX", "IIY"):
        op = kron({q: mats[c] for q, c in enumerate(reversed(label))}, 3)
        got = expectation(torch.from_numpy(psi), 3, label).numpy()
        want = [np.vdot(s, op @ s).real for s in psi]
        assert np.allclose(got, want, atol=1e-13)


def test_outcomes_by_the_inverse_cdf() -> None:
    cdf = torch.cumsum(torch.tensor([[0.25, 0.0, 0.5, 0.25]], dtype=torch.float64), dim=1)
    u = torch.tensor([[0.0, 0.2499, 0.25, 0.74, 0.76, 0.999999999]], dtype=torch.float64)
    assert sample_outcomes(cdf, u).tolist() == [[0, 0, 2, 2, 3, 3]]


def test_seeds() -> None:
    assert seed_or_random(7) == 7
    first, second = seed_or_random(None), seed_or_random(None)
    assert 0 <= first < 2**63
    assert first != second


def test_chunks_must_tile_the_states() -> None:
    program = Program(1, (), (), {0: 0})
    compiled = compile_program(program, REF, chain(1), noise=False)
    assert compiled.width == 0
    points = np.zeros((4, 0))
    for chunks in ([], [(0, 2)], [(0, 2), (3, 4)], [(0, 2), (2, 2), (2, 4)], [(1, 4)]):
        with pytest.raises(ValueError, match="don't tile"):
            list(evolve(compiled, points, trajectories=1, seed=0, chunks=chunks))
    with pytest.raises(ValueError, match="too small"):
        plan(16, 1, 0, 1000)


# --- exit A10, memory (m1) -------------------------------------------------------------------


def configurations() -> list[tuple[int, int, int, int, int]]:
    """100 fixed (N, rows, trajectories, width, budget), the largest claimed batch among them."""
    rng = np.random.default_rng(1010)
    budgets = (DEFAULT_MEMORY, 2**28, 2**26, 2**24)
    out = [(16, 256, 200, 4000, DEFAULT_MEMORY), (16, 256, 200, 0, 2**24), (1, 1, 1, 0, 2**24)]
    while len(out) < 100:
        n, rows, count = (
            int(rng.integers(1, 17)),
            int(rng.integers(1, 257)),
            int(rng.integers(1, 201)),
        )
        width, budget = int(rng.integers(0, 6000)), budgets[int(rng.integers(4))]
        if state_bytes(n, width) <= budget:
            out.append((n, rows, count, width, budget))
    return out


def test_a10_the_chunk_plan_never_exceeds_the_budget() -> None:
    configs = configurations()
    assert len(configs) == 100
    for n, rows, count, width, budget in configs:
        chunks = plan(n, rows * count, width, budget)
        per = state_bytes(n, width)
        assert chunks[0][0] == 0
        assert chunks[-1][1] == rows * count
        assert all(a[1] == b[0] for a, b in itertools.pairwise(chunks))
        assert all((stop - start) * per <= budget for start, stop in chunks)
        assert len(chunks) == math.ceil(rows * count / (budget // per))  # no smaller plan fits
    # the sketch's batch, 256 rows x 200 trajectories at N = 16, is about 50 GiB unchunked
    assert 256 * 200 * state_bytes(16, 4000) > 50 * 2**30
    assert len(plan(16, 256 * 200, 4000, DEFAULT_MEMORY)) > 1


def test_a10_a_run_uses_exactly_the_planned_chunks() -> None:
    n, rows, count = 12, 64, 64
    ops = [Op("r", (q,), (Angle((1.0,), 0.1 * q), Angle((0.0,), 0.3))) for q in range(n)]
    ops += [Op("cz", (q, q + 1)) for q in range(0, n - 1, 2)]
    program = Program(n, ("t",), tuple(ops), {q: q for q in range(n)})
    compiled = compile_program(program, REF, chain(n), noise=True)
    budget = 512 * state_bytes(n, compiled.width)
    chunks = plan(n, rows * count, compiled.width, budget)
    assert len(chunks) == 8
    points = np.linspace(0.0, 1.0, rows)[:, None]
    seen = []
    for chunk in evolve(compiled, points, trajectories=count, seed=11, chunks=chunks):
        seen.append((chunk.start, chunk.start + chunk.psi.shape[0]))
        assert chunk.psi.shape == (512, 1 << n)
        assert torch.equal(chunk.rows, torch.arange(chunk.start, chunk.start + 512) // count)
    assert tuple(seen) == chunks
