"""The device's gradients, exit criterion 1 of Stage 3 (plan §6): on mixed tapes (single-qubit
gates and RydbergEvolution blocks) at N ≤ 6, `compute_vjp` and `compute_derivatives` agree with
cosmiq autograd and with finite differences to 1e-6 (double), through torch and autograd.

- **cosmiq autograd**, the reference, shares no code with the device's executor: PennyLane's
  own gate and observable matrices, multiplied out in full; each block discretised and run by
  the dense emulator (exact for the cell model), from the state so far; then autograd.
- **Finite differences** run the device's own forward, on the dense emulator: the
  fourth-order central stencil, with steps of 1e-3 and 2e-3, multiples of every value grid of
  cosmiq-ref-1, so rounding moves no value (its truncation error, O(h⁴), is about 1e-10).
- The device under test runs its default emulator: the split method, and its adjoint.
"""

from collections.abc import Callable, Sequence
from typing import Any

import pytest

qml = pytest.importorskip("pennylane")
pytestmark = pytest.mark.pennylane

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
import torch  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq.devices import discretize, get  # noqa: E402
from cosmiq.pennylane import EmulatorDevice, RydbergEvolution  # noqa: E402
from plugin.shared import NAMES, drive, phased, qnode  # noqa: E402

F64 = torch.float64
C128 = torch.complex128
REF = get("cosmiq-ref-1")
DENSE = cq.Emulator(method="dense")
TOL = 1e-6
STEP = 1e-3
PHASED = (*NAMES, "phi")


def n(wire: int) -> Any:
    return qml.Projector([1], wires=wire)


# --- the circuits -----------------------------------------------------------------------------

R3 = cq.Register.chain(3, 6.5)
ANGLES_3 = (0.4, -0.7, 1.1, 0.3, -0.2, 0.8, 0.5, -1.3)
FIRST_3 = (8.0, -3.0, 5.0, 0.5)
SECOND_3 = (6.0, 2.0, -6.0)


def ops_3(a: Any, first: Any, second: Any) -> list[Any]:
    """Gates on every wire, a phased block, more gates, a second block, more gates."""
    wires = [0, 1, 2]
    return [
        qml.RX(a[0], 0),
        qml.Hadamard(1),
        qml.RY(a[1], 2),
        RydbergEvolution(first, register=R3, drive_fn=phased, names=PHASED, wires=wires),
        qml.Rot(a[2], a[3], a[4], 1),
        qml.PhaseShift(a[5], 0),
        RydbergEvolution(second, register=R3, drive_fn=drive, names=NAMES, wires=wires),
        qml.RZ(a[6], 2),
        qml.RX(a[7], 0),
    ]


def measurements_3() -> list[Any]:
    return [
        qml.expval(n(0)),
        qml.expval(n(0) @ n(2)),
        qml.var(qml.PauliX(1)),
        qml.probs(wires=[1, 2]),
        qml.expval(qml.PauliY(0) @ qml.PauliZ(1) + 0.5 * qml.PauliX(2)),
    ]


R6 = cq.Register.chain(6, 6.1)
ANGLES_6 = (0.9, -0.6)
BLOCK_6 = (9.0, -4.0, 6.0)
T6 = (0.0, 0.052, 0.104, 0.156)
"""A shorter pulse (39 cells): the dense reference differentiates every cell's 64 x 64
matrix exponential, once per output."""


def short(p: Any) -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl(T6, [0.0, p["omega"], p["omega"], 0.0]),
        cq.pwl([0.0, T6[-1]], [p["d0"], p["d1"]]),
    )


def ops_6(a: Any, theta: Any) -> list[Any]:
    return [
        qml.Hadamard(0),
        qml.RY(a[0], 3),
        RydbergEvolution(theta, register=R6, drive_fn=short, names=NAMES, wires=range(6)),
        qml.RX(a[1], 5),
    ]


def measurements_6() -> list[Any]:
    # Four outputs: the reference's Jacobian costs a backward pass per output.
    return [qml.expval(n(0)), qml.expval(n(0) @ n(5)), qml.probs(wires=[5])]


Case = tuple[int, Callable[..., list[Any]], Callable[[], list[Any]], tuple[Sequence[float], ...]]
CASES: dict[str, Case] = {
    "3 atoms, 2 blocks": (3, ops_3, measurements_3, (ANGLES_3, FIRST_3, SECOND_3)),
    "6 atoms": (6, ops_6, measurements_6, (ANGLES_6, BLOCK_6)),
}


# --- cosmiq autograd, the reference -----------------------------------------------------------


def evolve(ops: list[Any], atoms: int) -> torch.Tensor:
    psi = torch.zeros(2**atoms, dtype=C128)
    psi[0] = 1.0
    order = list(range(atoms))
    for op in ops:
        if isinstance(op, RydbergEvolution):
            h = op.hyperparameters
            values = dict(zip(h["names"], op.data[0].unbind(), strict=True))
            schedule = cq.Schedule.from_drive(h["register"], h["drive_fn"](values))
            targeted, _ = discretize(schedule, REF)
            result = DENSE.run(targeted, spec=REF, initial=psi, keep_state=True)
            assert result.state is not None
            psi = result.state[0]
        else:
            matrix = torch.as_tensor(qml.matrix(op, wire_order=order), dtype=C128)
            psi = matrix @ psi
    return psi


def measure(mp: Any, psi: torch.Tensor, atoms: int) -> torch.Tensor:
    order = list(range(atoms))
    if isinstance(mp, qml.measurements.ProbabilityMP):
        outcomes = []
        for b in range(2 ** len(mp.wires)):
            bits = [(b >> (len(mp.wires) - 1 - i)) & 1 for i in range(len(mp.wires))]
            projector = qml.matrix(qml.Projector(bits, wires=mp.wires), wire_order=order)
            outcomes.append((psi.conj() @ torch.as_tensor(projector, dtype=C128) @ psi).real)
        return torch.stack(outcomes)
    matrix = torch.as_tensor(qml.matrix(mp.obs, wire_order=order), dtype=C128)
    mean = (psi.conj() @ matrix @ psi).real
    if isinstance(mp, qml.measurements.VarianceMP):
        mean = (psi.conj() @ matrix @ matrix @ psi).real - mean * mean
    out: torch.Tensor = mean[None]
    return out


def reference(case: Case) -> tuple[torch.Tensor, torch.Tensor]:
    """cosmiq autograd: the outputs [K] and their Jacobian [K, P], P the flattened inputs."""
    atoms, ops, measurements, inputs = case
    leaves = [torch.tensor(x, dtype=F64, requires_grad=True) for x in inputs]
    psi = evolve(ops(*leaves), atoms)
    outputs = torch.cat([measure(mp, psi, atoms) for mp in measurements()])
    rows = []
    for k in range(len(outputs)):
        grads = torch.autograd.grad(outputs[k], leaves, retain_graph=True)
        rows.append(torch.cat([g.reshape(-1) for g in grads]))
    return outputs.detach(), torch.stack(rows)


def flat_inputs(case: Case) -> npt.NDArray[np.float64]:
    flat: npt.NDArray[np.float64] = np.concatenate([np.ravel(x) for x in case[3]])
    return flat.astype(np.float64)


def unflatten(case: Case, flat: npt.NDArray[np.float64]) -> list[npt.NDArray[np.float64]]:
    sizes = [len(x) for x in case[3]]
    return list(np.split(flat, np.cumsum(sizes)[:-1]))


def flatten(result: Any) -> npt.NDArray[np.float64]:
    if isinstance(result, tuple | list):
        return np.concatenate([flatten(r) for r in result])
    return np.ravel(np.asarray(result, dtype=np.float64))


def finite_differences(case: Case) -> npt.NDArray[np.float64]:
    """Fourth-order central differences of the device's forward (dense emulator), [K, P]."""
    atoms, ops, measurements, _ = case
    dev = EmulatorDevice(atoms, emulator=DENSE)

    def f(flat: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        tape = qml.tape.QuantumScript(ops(*unflatten(case, flat)), measurements())
        return flatten(qml.execute([tape], dev, diff_method=None)[0])

    x = flat_inputs(case)
    columns = []
    for p in range(len(x)):
        h = np.zeros_like(x)
        h[p] = STEP
        columns.append((f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12 * STEP))
    return np.stack(columns, 1)


@pytest.fixture(scope="module", params=list(CASES))
def case(request: pytest.FixtureRequest) -> Case:
    return CASES[request.param]


@pytest.fixture(scope="module")
def expected(case: Case) -> tuple[torch.Tensor, torch.Tensor, npt.NDArray[np.float64]]:
    outputs, jacobian = reference(case)
    return outputs, jacobian, finite_differences(case)


def assert_agrees(
    got: npt.NDArray[np.float64],
    expected: tuple[torch.Tensor, torch.Tensor, npt.NDArray[np.float64]],
) -> None:
    _, jacobian, fd = expected
    np.testing.assert_allclose(got, jacobian.numpy(), atol=TOL, rtol=0)
    np.testing.assert_allclose(got, fd, atol=TOL, rtol=0)


def test_the_reference_agrees_with_finite_differences(expected: Any) -> None:
    _, jacobian, fd = expected
    np.testing.assert_allclose(jacobian.numpy(), fd, atol=TOL, rtol=0)
    assert np.abs(fd).max() > 1e-2  # the gradients are there to compare


# --- the device, called directly --------------------------------------------------------------


def device_tape(case: Case) -> Any:
    """The circuit as a tape for the device's methods: every operation parameter trainable
    (not the projectors' data). Sums of observables stay whole: the executor measures them."""
    _, ops, measurements, inputs = case
    tape = qml.tape.QuantumScript(ops(*[np.array(x) for x in inputs]), measurements())
    tape.trainable_params = list(range(len(tape.get_parameters(operations_only=True))))
    return tape


def columns(case: Case) -> npt.NDArray[np.int64]:
    """For each flattened trainable entry of the tape, its column in the reference: the tape
    built from inputs that are their own indices."""
    _, ops, measurements, inputs = case
    sizes = [len(x) for x in inputs]
    tagged = np.split(np.arange(sum(sizes), dtype=np.float64), np.cumsum(sizes)[:-1])
    tape = qml.tape.QuantumScript(ops(*tagged), measurements())
    entries = [np.ravel(p) for p in tape.get_parameters(trainable_only=False, operations_only=True)]
    found: npt.NDArray[np.int64] = np.concatenate(entries).astype(np.int64)
    return found


def as_matrix(jacobian: Any, tape: Any, case: Case) -> npt.NDArray[np.float64]:
    """PennyLane's layout ([measurement][parameter], output shape + parameter shape) as [K, P]
    in the reference's column order."""
    entries = jacobian if len(tape.measurements) > 1 else (jacobian,)
    blocks = []
    for mp, entry in zip(tape.measurements, entries, strict=True):
        outputs = 2 ** len(mp.wires) if isinstance(mp, qml.measurements.ProbabilityMP) else 1
        values = entry if len(tape.trainable_params) > 1 else (entry,)
        blocks.append(np.concatenate([np.reshape(v, (outputs, -1)) for v in values], 1))
    by_tape = np.concatenate(blocks, 0)
    out: npt.NDArray[np.float64] = np.empty_like(by_tape)
    out[:, columns(case)] = by_tape
    return out


def test_compute_derivatives_agrees(case: Case, expected: Any) -> None:
    tape = device_tape(case)
    (jacobian,) = EmulatorDevice(case[0]).compute_derivatives([tape])
    assert_agrees(as_matrix(jacobian, tape, case), expected)


def test_compute_vjp_agrees(case: Case, expected: Any) -> None:
    tape = device_tape(case)
    outputs, jacobian, fd = expected
    dy_flat = np.random.default_rng(1).normal(size=len(outputs))
    parts, start = [], 0
    for mp in tape.measurements:
        size = 2 ** len(mp.wires) if isinstance(mp, qml.measurements.ProbabilityMP) else 1
        parts.append(dy_flat[start : start + size] if size > 1 else dy_flat[start])
        start += size
    (vjp,) = EmulatorDevice(case[0]).compute_vjp([tape], [tuple(parts)])
    got = np.empty(jacobian.shape[1])
    got[columns(case)] = np.concatenate([np.ravel(v) for v in vjp])
    np.testing.assert_allclose(got, dy_flat @ jacobian.numpy(), atol=TOL, rtol=0)
    np.testing.assert_allclose(got, dy_flat @ fd, atol=TOL, rtol=0)


# --- through the interfaces -------------------------------------------------------------------


def torch_jacobian(
    case: Case, device_vjp: bool, trainable: Sequence[bool]
) -> npt.NDArray[np.float64]:
    atoms, ops, measurements, inputs = case

    @qnode(EmulatorDevice(atoms), interface="torch", diff_method="device", device_vjp=device_vjp)
    def circuit(*args: Any) -> Any:
        ops(*args)  # queued as they're made
        return measurements()

    fixed = [torch.tensor(x, dtype=F64) for x in inputs]

    def outputs(*chosen: torch.Tensor) -> torch.Tensor:
        it = iter(chosen)
        args = [next(it) if keep else x for x, keep in zip(fixed, trainable, strict=True)]
        return torch.cat([r.reshape(-1) for r in circuit(*args)])

    chosen = tuple(x for x, keep in zip(fixed, trainable, strict=True) if keep)
    parts = torch.autograd.functional.jacobian(outputs, chosen)  # type: ignore[no-untyped-call,unused-ignore]
    jacobian: npt.NDArray[np.float64] = torch.cat(
        [p.reshape(p.shape[0], -1) for p in parts], 1
    ).numpy()
    return jacobian


def autograd_jacobian(
    case: Case, device_vjp: bool, trainable: Sequence[bool]
) -> npt.NDArray[np.float64]:
    atoms, ops, measurements, inputs = case

    @qnode(EmulatorDevice(atoms), interface="autograd", diff_method="device", device_vjp=device_vjp)
    def circuit(*args: Any) -> Any:
        ops(*args)
        return measurements()

    sizes = [len(x) for x, keep in zip(inputs, trainable, strict=True) if keep]

    def outputs(packed: Any) -> Any:
        # One argument for every trainable input: autograd's jacobian takes one pass per
        # output for each argument it differentiates.
        pieces = iter(qml.math.split(packed, np.cumsum(sizes)[:-1]))
        args = [
            next(pieces) if keep else np.array(x) for x, keep in zip(inputs, trainable, strict=True)
        ]
        return qml.math.hstack([qml.math.reshape(r, (-1,)) for r in circuit(*args)])

    packed = qml.numpy.array(
        np.concatenate([x for x, keep in zip(inputs, trainable, strict=True) if keep]),
        requires_grad=True,
    )
    jacobian: npt.NDArray[np.float64] = np.asarray(qml.jacobian(outputs)(packed))
    return jacobian


JACOBIANS = {"torch": torch_jacobian, "autograd": autograd_jacobian}


@pytest.mark.parametrize("interface", list(JACOBIANS))
def test_the_vjp_agrees_through_both_interfaces(case: Case, expected: Any, interface: str) -> None:
    jacobian = JACOBIANS[interface](case, True, [True] * len(case[3]))
    assert_agrees(jacobian, expected)


@pytest.mark.parametrize("interface", list(JACOBIANS))
def test_the_jacobian_agrees_through_both_interfaces(
    case: Case, expected: Any, interface: str
) -> None:
    # Without device_vjp, PennyLane contracts compute_derivatives' Jacobian itself, which it
    # can do for scalar parameters only: so the gate angles train, and the blocks are fixed.
    trainable = [True] + [False] * (len(case[3]) - 1)
    jacobian = JACOBIANS[interface](case, False, trainable)
    keep = slice(0, len(case[3][0]))
    _, reference_jacobian, fd = expected
    np.testing.assert_allclose(jacobian, reference_jacobian.numpy()[:, keep], atol=TOL, rtol=0)
    np.testing.assert_allclose(jacobian, fd[:, keep], atol=TOL, rtol=0)
