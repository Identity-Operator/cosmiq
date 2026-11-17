"""EmulatorDevice, "cosmiq.emulator" (Stage 3 WP5): construction, the frozen configuration
table, the refusals, measurements, blocks on the emulator, the pinned RX/RY convention (m2),
the gradient layouts and the shot-mode SPSA path."""

import math
from typing import Any

import pytest

qml = pytest.importorskip("pennylane")
pytestmark = pytest.mark.pennylane

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pennylane.exceptions import DeviceError, PennyLaneDeprecationWarning  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq import CapabilityError, ConstraintError, FormatError  # noqa: E402
from cosmiq.devices import get  # noqa: E402
from cosmiq.pennylane import EmulatorDevice, RydbergEvolution  # noqa: E402
from cosmiq.pennylane import _device as device_module  # noqa: E402
from plugin.shared import NAMES, THETA, drive, qnode  # noqa: E402

F64 = torch.float64
C128 = torch.complex128
REG = cq.Register.chain(2, 7.0)
REF = get("cosmiq-ref-1")


def block(theta: Any = THETA, wires: Any = (0, 1), **changes: Any) -> RydbergEvolution:
    kwargs: dict[str, Any] = {"register": REG, "drive_fn": drive, "names": NAMES, **changes}
    return RydbergEvolution(theta, wires=list(wires), **kwargs)


def run(dev: EmulatorDevice, ops: list[Any], measurements: list[Any], shots: Any = None) -> Any:
    """A tape through the device's whole pipeline, without gradients."""
    tape = qml.tape.QuantumScript(ops, measurements, shots=shots)
    return qml.execute([tape], dev, diff_method=None)[0]


# --- construction -----------------------------------------------------------------------------


def test_pennylane_finds_the_device_by_name() -> None:
    dev = qml.device("cosmiq.emulator", wires=2)
    assert isinstance(dev, EmulatorDevice)
    assert dev.name == "cosmiq.emulator"
    assert dev.wires == qml.wires.Wires([0, 1])
    assert dev.target.device.id == "cosmiq-ref-1"
    assert isinstance(dev.emulator, cq.Emulator)
    assert not dev.shots
    assert "<cosmiq.emulator device (wires=2)" in repr(dev)
    # The capabilities come from the TOML shipped beside the module.
    assert dev.capabilities.supports_operation("RydbergEvolution")
    assert not dev.capabilities.supports_operation("CNOT")
    assert dev.capabilities.supports_observable("Projector")


def test_a_target_is_an_id_or_a_spec() -> None:
    assert EmulatorDevice(1, target="cosmiq-ref-1-ideal").target.device.id == "cosmiq-ref-1-ideal"
    ideal = get("cosmiq-ref-1-ideal")
    assert EmulatorDevice(1, target=ideal).target is ideal
    emulator = cq.Emulator(precision="single")
    assert EmulatorDevice(1, emulator=emulator).emulator is emulator


def test_bad_constructor_arguments_are_refused() -> None:
    with pytest.raises(FormatError, match=r"no bundled device 'nope'.*; or pass a DeviceSpec"):
        EmulatorDevice(1, target="nope")
    with pytest.raises(TypeError, match="target is a device id or a DeviceSpec, not int"):
        EmulatorDevice(1, target=1)  # type: ignore[arg-type]
    layout = REF.model_copy(
        update={"geometry": REF.geometry.model_copy(update={"requires_layout": True})}
    )
    with pytest.raises(CapabilityError, match=r"\[R5\] cosmiq-ref-1@2.0.0 needs the atoms placed"):
        EmulatorDevice(1, target=layout)
    for seed in (-1, 1.5, True):
        with pytest.raises(FormatError, match="seed must be a whole number >= 0"):
            EmulatorDevice(1, seed=seed)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"emulator must be a cq\.Emulator, not str"):
        EmulatorDevice(1, emulator="cpu")  # type: ignore[arg-type]
    with pytest.raises(FormatError, match="a samples-only Emulator starts every atom in g"):
        EmulatorDevice(1, emulator=cq.Emulator(samples_only=True))


def test_shots_on_the_constructor_are_deprecated_but_set_the_default() -> None:
    with pytest.warns(PennyLaneDeprecationWarning, match="Setting shots on device is deprecated"):
        dev = qml.device("cosmiq.emulator", wires=1, shots=50, seed=1)

    @qnode(dev)
    def circuit() -> Any:
        qml.Hadamard(0)
        return qml.sample(wires=0)

    assert circuit().shape == (50, 1)


# --- the configuration table (setup_execution_config, frozen) ------------------------------------


def configured(diff_method: Any, device_vjp: bool = False, shots: Any = None) -> Any:
    dev = EmulatorDevice(2)

    @qnode(dev, interface="torch", diff_method=diff_method, device_vjp=device_vjp)
    def circuit(a: torch.Tensor) -> Any:
        qml.RX(a, 0)
        return qml.expval(qml.PauliZ(0))

    if shots is not None:
        circuit = qml.set_shots(circuit, shots=shots)
    a = torch.tensor(0.3, dtype=F64, requires_grad=True)
    return qml.workflow.construct_execution_config(circuit)(a)


def row(config: Any) -> tuple[Any, ...]:
    return (
        config.gradient_method,
        config.use_device_gradient,
        config.use_device_jacobian_product,
        config.grad_on_execution,
    )


@pytest.mark.parametrize("method", ["device", "best"])
@pytest.mark.parametrize("vjp", [True, False])
def test_device_gradients_in_analytic_mode(method: str, vjp: bool) -> None:
    assert row(configured(method, vjp)) == ("device", True, vjp, False)


@pytest.mark.parametrize("method", ["device", "best"])
@pytest.mark.parametrize("vjp", [True, False])
def test_device_gradients_with_shots_are_spsa(method: str, vjp: bool) -> None:
    # The frozen table says False for use_device_jacobian_product here; the device keeps what
    # the QNode asks, as in analytic mode, because PennyLane can't contract a Jacobian with a
    # block's vector parameter (docs/pennylane.md, and the report to the lead).
    assert row(configured(method, vjp, shots=100)) == ("device", True, vjp, False)


@pytest.mark.parametrize("shots", [None, 100])
def test_finite_differences_are_pennylanes(shots: Any) -> None:
    config = configured("finite-diff", shots=shots)
    assert config.gradient_method is qml.gradients.finite_diff
    assert (config.use_device_gradient, config.use_device_jacobian_product) == (False, False)


def test_parameter_shift_is_pennylanes_for_gates() -> None:
    config = configured("parameter-shift")
    assert config.gradient_method is qml.gradients.param_shift
    assert (config.use_device_gradient, config.use_device_jacobian_product) == (False, False)


def test_no_gradient_leaves_the_config_alone() -> None:
    config = EmulatorDevice(1).setup_execution_config()
    assert config.gradient_method is None
    assert config.use_device_gradient is None


def test_what_the_device_differentiates() -> None:
    dev = EmulatorDevice(1)
    config = qml.devices.ExecutionConfig
    assert dev.supports_derivatives()
    assert dev.supports_derivatives(config(gradient_method="device"))
    assert dev.supports_vjp(config(gradient_method="best"))
    assert not dev.supports_derivatives(config(gradient_method="device", derivative_order=2))
    assert not dev.supports_derivatives(config(gradient_method="backprop"))
    assert not dev.supports_vjp(config(gradient_method="adjoint"))


@pytest.mark.parametrize("interface", ["jax", "jax-jit", "tf", "tf-autograph"])
def test_interfaces_other_than_torch_and_autograd_are_not_supported(interface: str) -> None:
    config = qml.devices.ExecutionConfig(interface=interface)
    with pytest.raises(DeviceError, match=f"the '{interface}' interface is not supported"):
        EmulatorDevice(1).setup_execution_config(config)


def test_unknown_options_are_refused() -> None:
    dev = EmulatorDevice(1)
    with pytest.raises(DeviceError, match=r"device options \['rng'\] are not supported"):
        dev.setup_execution_config(qml.devices.ExecutionConfig(device_options={"rng": 1}))
    config = qml.devices.ExecutionConfig(
        gradient_method="device", gradient_keyword_arguments={"h": 0.1, "samples": 3}
    )
    with pytest.raises(DeviceError, match=r"gradient_kwargs \['h'\] are not supported"):
        dev.setup_execution_config(config)


# --- refusals: DeviceError("... not supported ...") ---------------------------------------------


@pytest.mark.parametrize(
    ("ops", "measurements", "shots", "message"),
    [
        ([qml.BitFlip(0.1, 0)], [qml.expval(qml.PauliZ(0))], None, "BitFlip is a noise channel"),
        ([qml.CNOT([0, 1])], [qml.expval(qml.PauliZ(0))], None, "CNOT on wires"),
        ([qml.IsingZZ(0.3, [0, 1])], [qml.expval(qml.PauliZ(0))], None, "IsingZZ on wires"),
        ([qml.adjoint(block())], [qml.expval(qml.PauliZ(0))], None, "RydbergEvolution"),
        ([], [qml.expval(qml.Hermitian(np.eye(2), 0))], None, "observable Hermitian"),
        ([], [qml.expval(qml.Hadamard(0))], None, "observable H"),
        ([], [qml.state()], None, "measurement state"),
        ([], [qml.density_matrix(0)], None, "measurement state"),
        ([], [qml.sample(wires=0)], None, "without shots"),
        ([], [qml.counts(wires=0)], None, "without shots"),
        ([], [qml.var(qml.PauliZ(0) + qml.PauliX(1))], None, "var of a sum"),
        ([], [qml.sample(qml.PauliZ(0) - qml.PauliZ(1))], 10, "sample of a sum"),
        ([], [qml.probs(op=2 * (qml.PauliZ(0) @ qml.PauliZ(1) + qml.PauliZ(0)))], None, "probs of"),
    ],
)
def test_what_the_device_cant_run_is_not_supported(
    ops: list[Any], measurements: list[Any], shots: Any, message: str
) -> None:
    with pytest.raises(
        DeviceError, match=rf"(?s){message}.*not supported|not supported.*{message}"
    ):
        run(EmulatorDevice(2), ops, measurements, shots=shots)


def test_mid_circuit_measurements_are_not_supported() -> None:
    @qnode(EmulatorDevice(2))
    def circuit() -> Any:
        qml.Hadamard(0)
        m = qml.measure(0)
        qml.cond(m, qml.RX)(0.3, wires=1)
        return qml.expval(qml.PauliZ(1))

    with pytest.raises(DeviceError, match="mid-circuit measurements are not supported"):
        circuit()


def test_a_block_runs_on_the_devices_wires_in_order() -> None:
    with pytest.raises(
        DeviceError, match=r"wires \[1, 0\] is not supported here.*fix: wires=\[0, 1\]"
    ):
        run(EmulatorDevice(2), [block(wires=(1, 0))], [qml.expval(qml.PauliZ(0))])
    with pytest.raises(qml.wires.WireError, match="contain wires not found on the device"):
        run(EmulatorDevice(2), [block(wires=(0, 5))], [qml.expval(qml.PauliZ(0))])
    # Without device wires, the blocks set the order, and they must agree.
    loose = EmulatorDevice()
    with pytest.raises(DeviceError, match=r"wires \['b', 'a'\] is not supported here"):
        run(loose, [block(wires="ab"), block(wires="ba")], [qml.expval(qml.PauliZ("a"))])
    with pytest.raises(DeviceError, match=r"wires \['c'\] are not atoms of this tape's blocks"):
        run(loose, [block(wires="ab"), qml.RX(0.1, "c")], [qml.expval(qml.PauliZ("a"))])


def test_a_drive_must_not_add_a_batch() -> None:
    def batched(p: Any) -> cq.GlobalDrive:
        return drive({**p, "d0": p["d0"] * torch.ones(2, dtype=F64)})

    with pytest.raises(FormatError, match="drive_fn returned a schedule of 2 batch rows"):
        run(EmulatorDevice(2), [block(drive_fn=batched)], [qml.expval(qml.PauliZ(0))])


def torch_circuit(diff_method: str, device_vjp: bool = False) -> Any:
    @qnode(EmulatorDevice(2), interface="torch", diff_method=diff_method, device_vjp=device_vjp)
    def circuit(theta: torch.Tensor) -> Any:
        block(theta)
        return qml.expval(qml.PauliZ(0))

    return circuit


@pytest.mark.parametrize(
    ("diff_method", "message"),
    [
        ("parameter-shift", "parameter-shift on RydbergEvolution is not supported: an analog"),
        ("finite-diff", "diff_method='finite_diff' on RydbergEvolution is not supported"),
        ("spsa", "diff_method='spsa_grad' on RydbergEvolution is not supported"),
        ("device", "diff_method='device' without device_vjp=True is not supported"),
    ],
)
def test_a_trainable_block_needs_the_devices_vjp(diff_method: str, message: str) -> None:
    theta = torch.tensor(THETA, dtype=F64, requires_grad=True)
    with pytest.raises(DeviceError, match=message):
        torch_circuit(diff_method)(theta)


def test_a_block_only_needs_the_vjp_when_its_gradient_is_taken() -> None:
    theta = torch.tensor(THETA, dtype=F64, requires_grad=True)
    with torch.no_grad():
        value = torch_circuit("device")(theta)
    assert value.shape == ()

    @qnode(EmulatorDevice(2), interface="autograd", diff_method="device")
    def circuit(theta: Any) -> Any:
        block(theta)
        return qml.expval(qml.PauliZ(0))

    plain = qml.numpy.array(THETA, requires_grad=True)  # requires grad, but isn't traced
    assert float(circuit(plain)) == pytest.approx(float(value))
    with pytest.raises(DeviceError, match="without device_vjp=True is not supported"):
        qml.grad(circuit)(plain)


def test_autograd_differentiates_every_array_that_requires_grad() -> None:
    # While qml.grad traces any argument, PennyLane differentiates every PennyLane numpy array
    # that requires grad (the default), so a block given as one needs the device's VJP too.
    @qnode(EmulatorDevice(2), interface="autograd", diff_method="device")
    def circuit(a: Any, theta: Any) -> Any:
        qml.RX(a, 0)
        block(theta)
        return qml.expval(qml.PauliZ(0))

    a = qml.numpy.array(0.3)
    with pytest.raises(DeviceError, match="without device_vjp=True is not supported"):
        qml.grad(circuit, argnums=0)(a, qml.numpy.array(THETA))
    fixed = qml.numpy.array(THETA, requires_grad=False)
    assert math.isfinite(float(qml.grad(circuit, argnums=0)(a, fixed)))


def test_exact_gradients_through_a_block_need_an_emulator_that_keeps_them() -> None:
    dev = EmulatorDevice(2, seed=1, emulator=cq.Emulator(gradient="none"))

    @qnode(dev, interface="torch", diff_method="device", device_vjp=True)
    def circuit(a: torch.Tensor, b: torch.Tensor) -> Any:
        qml.RX(a, 0)
        block(np.array(THETA))
        qml.RY(b, 1)
        return qml.expval(qml.PauliZ(0))

    a = torch.tensor(0.3, dtype=F64, requires_grad=True)
    b = torch.tensor(0.2, dtype=F64, requires_grad=True)
    with pytest.raises(DeviceError, match=r"not supported with an Emulator\(gradient='none'\)"):
        circuit(a, b)
    with torch.no_grad():  # no gradient taken: it runs
        assert math.isfinite(float(circuit(a, b)))
    # SPSA needs no gradient from the emulator, so shots are fine.
    qml.set_shots(circuit, shots=100)(a, b).backward()
    assert a.grad is not None
    # Called directly, the device notices a block's state came back without its gradient,
    # rather than calling the gradient 0.
    tape = qml.tape.QuantumScript(
        [qml.RX(0.3, 0), block(np.array(THETA))], [qml.expval(qml.PauliZ(0))], trainable_params=[0]
    )
    with pytest.raises(DeviceError, match=r"without its gradient.*not supported"):
        dev.compute_vjp([tape], [1.0])


def test_a_constant_block_lets_pennylane_differentiate_the_gates() -> None:
    @qnode(EmulatorDevice(2), interface="torch", diff_method="parameter-shift")
    def circuit(a: torch.Tensor) -> Any:
        qml.RX(a, 0)
        block(np.array(THETA))
        qml.RX(a, 1)
        return qml.expval(qml.PauliZ(0))

    a = torch.tensor(0.4, dtype=F64, requires_grad=True)
    circuit(a).backward()  # type: ignore[no-untyped-call,unused-ignore]
    assert a.grad is not None
    assert math.isfinite(float(a.grad))


def test_autograd_refuses_a_wrong_gradient_too() -> None:
    @qnode(EmulatorDevice(2), interface="autograd", diff_method="finite-diff")
    def circuit(theta: Any) -> Any:
        block(theta)
        return qml.expval(qml.PauliZ(0))

    # PennyLane's finite differences would return the directional derivative along (1, 1, 1)
    # here, silently: the device refuses instead.
    with pytest.raises(DeviceError, match="not supported"):
        qml.grad(circuit)(qml.numpy.array(THETA, requires_grad=True))


def test_gradients_of_samples_and_observable_data_are_not_supported() -> None:
    dev = EmulatorDevice(1)
    sampled = qml.tape.QuantumScript([qml.RX(0.3, 0)], [qml.sample(wires=0)], shots=10)
    with pytest.raises(DeviceError, match=r"gradients of qml\.sample and qml\.counts"):
        dev.compute_derivatives([sampled])
    projector = qml.tape.QuantumScript(
        [qml.RX(0.3, 0)], [qml.expval(qml.Projector([1], wires=0))], trainable_params=[0, 1]
    )
    with pytest.raises(DeviceError, match="trainable observable parameters are not supported"):
        dev.compute_vjp([projector], [1.0])


# --- measurements -----------------------------------------------------------------------------


GATES = [
    qml.Hadamard(0),
    qml.RX(0.4, 1),
    qml.PauliX(2),  # decomposed into the gate set
    qml.S(0),
    qml.T(1),
    qml.SX(2),
    qml.Rot(0.3, -0.7, 1.1, 0),
    qml.QubitUnitary(qml.matrix(qml.RY(0.9, 0)), wires=1),
    qml.adjoint(qml.RZ(0.25, 2)),
    qml.PhaseShift(0.6, 2),
    qml.Identity(0),
    qml.GlobalPhase(0.2),
]
EXACT = [
    qml.expval(qml.PauliZ(0)),
    qml.expval(qml.PauliX(1) @ qml.PauliY(2)),
    qml.expval(qml.PauliX(0) + 0.5 * qml.Projector([1], wires=2) - 2 * qml.Identity(1)),
    qml.var(qml.PauliY(1)),
    qml.var(3 * qml.PauliZ(0) @ qml.PauliX(2)),
    qml.probs(wires=[2, 0]),
    qml.probs(op=qml.PauliX(1)),
    qml.probs(),
]


def test_gate_circuits_measure_as_default_qubit() -> None:
    got = run(EmulatorDevice(3), GATES, EXACT)
    expected = qml.device("default.qubit", wires=3).execute(qml.tape.QuantumScript(GATES, EXACT))
    assert len(got) == len(expected)
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_basis_states_decompose_into_gates() -> None:
    ops = [qml.BasisState(np.array([1, 0, 1]), wires=[0, 1, 2])]
    probs = run(EmulatorDevice(3), ops, [qml.probs()])
    assert probs[0b101] == pytest.approx(1.0)


def test_shots_estimate_the_exact_values() -> None:
    dev = EmulatorDevice(3, seed=1)
    exact = run(dev, GATES, EXACT)
    sampled = run(dev, GATES, EXACT, shots=20000)
    for a, b in zip(sampled, exact, strict=True):
        np.testing.assert_allclose(a, b, atol=0.05, rtol=0.05)


def test_shots_come_from_the_seed() -> None:
    measurements = [qml.sample(wires=[0, 1]), qml.counts(qml.PauliX(1)), qml.expval(qml.PauliY(2))]
    first = run(EmulatorDevice(3, seed=5), GATES, measurements, shots=200)
    again = run(EmulatorDevice(3, seed=5), GATES, measurements, shots=200)
    other = run(EmulatorDevice(3, seed=6), GATES, measurements, shots=200)
    np.testing.assert_array_equal(first[0], again[0])
    assert first[1] == again[1]
    assert first[2] == again[2]
    assert not np.array_equal(first[0], other[0])


def test_shot_vectors_give_one_result_per_bin() -> None:
    result = run(
        EmulatorDevice(2, seed=2),
        [qml.Hadamard(0)],
        [qml.sample(qml.PauliX(0)), qml.expval(qml.PauliZ(1))],
        shots=[5, (10, 2)],
    )
    assert [len(r[0]) for r in result] == [5, 10, 10]
    assert all(float(r[1]) == 1.0 for r in result)
    single = run(EmulatorDevice(1), [], [qml.expval(qml.PauliZ(0))], shots=[3, 4])
    assert single == (1.0, 1.0)


def test_non_commuting_measurements_get_their_own_shots() -> None:
    result = run(
        EmulatorDevice(1, seed=3),
        [qml.Hadamard(0)],
        [qml.expval(qml.PauliX(0)), qml.expval(qml.PauliZ(0) + qml.PauliX(0))],
        shots=10000,
    )
    assert float(result[0]) == 1.0
    assert float(result[1]) == pytest.approx(1.0, abs=0.05)


def test_the_tracker_counts_executions() -> None:
    dev = EmulatorDevice(1)
    with qml.Tracker(dev) as tracker:
        run(dev, [qml.RX(0.1, 0)], [qml.expval(qml.PauliZ(0))])
    assert tracker.totals["executions"] == 1


# --- blocks on the emulator -------------------------------------------------------------------


def direct(theta: Any, initial: torch.Tensor, spec: Any = REF, dt: float | None = None) -> Any:
    """The same block, run by cosmiq alone."""
    program = cq.program(REG, drive, dict(zip(NAMES, theta, strict=True))).to_target(spec)
    with torch.no_grad():
        result = cq.Emulator().run(program(), spec=spec, dt=dt, initial=initial, keep_state=True)
    assert result.state is not None
    return result.state[0]


def rx_on_0(a: float) -> torch.Tensor:
    return torch.tensor(np.kron(qml.matrix(qml.RX(a, 0)), np.eye(2))[:, 0], dtype=C128)


def test_a_block_runs_on_the_state_the_gates_made() -> None:
    probs = run(EmulatorDevice(2), [qml.RX(0.7, 0), block(), qml.Hadamard(1)], [qml.probs()])
    psi = direct(THETA, rx_on_0(0.7))
    hadamard = torch.tensor(np.kron(np.eye(2), qml.matrix(qml.Hadamard(0))), dtype=C128)
    expected = (hadamard @ psi).abs() ** 2
    np.testing.assert_allclose(probs, expected.numpy(), atol=1e-12)


def test_a_block_keeps_its_own_cell_length() -> None:
    probs = run(EmulatorDevice(2), [block(dt=0.002)], [qml.probs()])
    ground = torch.zeros(4, dtype=C128)
    ground[0] = 1.0
    expected = direct(THETA, ground, dt=0.002).abs() ** 2
    np.testing.assert_allclose(probs, expected.numpy(), atol=1e-12)
    coarse = run(EmulatorDevice(2), [block()], [qml.probs()])
    assert np.abs(coarse - probs).max() > 1e-6  # 2 ns cells aren't 4 ns cells


def test_without_device_wires_the_block_sets_the_order() -> None:
    probs = run(EmulatorDevice(), [qml.RX(0.7, "a"), block(wires="ab")], [qml.probs(["a", "b"])])
    np.testing.assert_allclose(probs, (direct(THETA, rx_on_0(0.7)).abs() ** 2).numpy(), atol=1e-12)
    # Gates alone use the tape's wires.
    assert run(EmulatorDevice(), [qml.RX(np.pi, "z")], [qml.expval(qml.PauliZ("z"))]) == (
        pytest.approx(-1.0)
    )


def test_single_precision_runs_close_to_double() -> None:
    measurements = [qml.probs(), qml.expval(qml.PauliX(1))]
    ops = [qml.RX(0.7, 0), block(), qml.RY(0.2, 1)]
    single = run(EmulatorDevice(2, emulator=cq.Emulator(precision="single")), ops, measurements)
    double = run(EmulatorDevice(2), ops, measurements)
    for a, b in zip(single, double, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4)  # complex64: about 2e-5 here


def test_a_broadcast_block_runs_one_tape_per_row() -> None:
    rows = np.array([THETA, [8.0, -3.0, 3.0]])
    batched = run(EmulatorDevice(2), [block(rows)], [qml.expval(qml.PauliZ(0))])
    each = [run(EmulatorDevice(2), [block(r)], [qml.expval(qml.PauliZ(0))]) for r in rows]
    np.testing.assert_allclose(batched, each, atol=1e-12)


def test_a_broken_device_rule_names_the_parameter() -> None:
    too_strong = [20.0, -4.0, 4.0]  # Ω above cosmiq-ref-1's 15.079 rad/µs
    with pytest.raises(ConstraintError) as raised:
        run(EmulatorDevice(2), [block(too_strong)], [qml.expval(qml.PauliZ(0))])
    assert {v.parameters for v in raised.value.violations} == {("omega",)}
    tape = qml.tape.QuantumScript([block(too_strong)], [qml.expval(qml.PauliZ(0))])
    with pytest.raises(ConstraintError) as raised:
        EmulatorDevice(2).compute_vjp([tape], [1.0])
    assert {v.parameters for v in raised.value.violations} == {("omega",)}


def test_the_register_is_checked_as_to_target_checks_it() -> None:
    close = cq.Register.chain(2, 2.0)  # below cosmiq-ref-1's 4.8 µm
    with pytest.raises(ConstraintError, match=r"\[R3\]"):
        run(EmulatorDevice(2), [block(register=close)], [qml.expval(qml.PauliZ(0))])


def test_blocks_are_targeted_once_and_the_cache_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = EmulatorDevice(2)
    for theta in (THETA, [8.0, -3.0, 3.0]):
        run(dev, [block(theta), block(theta)], [qml.expval(qml.PauliZ(0))])
    assert len(dev._blocks) == 1
    monkeypatch.setattr(device_module, "CACHED_BLOCKS", 2)
    for k in range(4):

        def fn(p: Any, k: int = k) -> cq.GlobalDrive:
            return drive(p)

        run(dev, [block(drive_fn=fn)], [qml.expval(qml.PauliZ(0))])
    assert len(dev._blocks) == 2


# --- the pinned convention test (plan m2) -----------------------------------------------------


FAR = cq.Register([[-37.5, -37.5], [37.5, 37.5]])  # the field of view's opposite corners
OMEGA = 10.0  # rad/µs, on the 0.001 grid
RAMP = 0.052


def resonant(flat: float, phase: float) -> Any:
    times = [0.0, RAMP, RAMP + flat, 2 * RAMP + flat]

    def pulse(p: Any) -> cq.GlobalDrive:
        return cq.GlobalDrive(
            cq.pwl(times, [0.0, p["omega"], p["omega"], 0.0]),
            cq.constant(times[-1], 0.0),
            phase=phase,
        )

    return pulse, OMEGA * (RAMP + flat), times[-1]


@pytest.mark.parametrize("flat", [0.1, 0.2, 0.3])
@pytest.mark.parametrize(("phase", "gate"), [(0.0, qml.RX), (math.pi / 2, qml.RY)])
def test_a_resonant_pulse_of_area_theta_is_rx_at_phase_0_and_ry_at_phase_pi_over_2(
    flat: float, phase: float, gate: Any
) -> None:
    pulse, theta, duration = resonant(flat, phase)
    op = RydbergEvolution([OMEGA], register=FAR, drive_fn=pulse, names=("omega",), wires=[0, 1])
    # The atoms still interact a little: |U - RX(θ)⊗RX(θ)| ≤ duration·V, V = C6/r⁶.
    distance = float(FAR.distances()[0, 1])
    bound = duration * REF.species.c6 / distance**6 + 2e-6  # + the phase grid (1e-6 rad)
    assert bound < 1e-5
    dev = EmulatorDevice(2)
    paulis = [qml.expval(p(w)) for w in (0, 1) for p in (qml.PauliX, qml.PauliY, qml.PauliZ)]
    got = run(dev, [op], paulis)
    expected = qml.device("default.qubit", wires=2).execute(
        qml.tape.QuantumScript([gate(theta, 0), gate(theta, 1)], paulis)
    )
    np.testing.assert_allclose(got, expected, atol=2 * bound)
    # And with phases: undoing the gate brings every atom back to g, the opposite one doesn't.
    undone = run(dev, [op, gate(-theta, 0), gate(-theta, 1)], [qml.probs()])
    assert undone[0] == pytest.approx(1.0, abs=2 * bound)
    doubled = run(dev, [op, gate(theta, 0), gate(theta, 1)], [qml.probs()])
    assert doubled[0] == pytest.approx(math.cos(theta) ** 4, abs=2 * bound)


# --- gradient layouts and the shot-mode SPSA path -------------------------------------------------


def mixed_tape(shots: Any = None) -> Any:
    ops = [qml.RX(0.4, 0), block(np.array(THETA)), qml.RY(0.3, 1)]
    measurements = [qml.expval(qml.Projector([1], wires=0)), qml.probs(wires=[1])]
    return qml.tape.QuantumScript(ops, measurements, shots=shots, trainable_params=[0, 1])


def test_the_jacobians_layout_is_pennylanes() -> None:
    dev = EmulatorDevice(2)
    (jacobian,) = dev.compute_derivatives([mixed_tape()])
    (expval_rows, probs_rows) = jacobian
    assert [np.shape(j) for j in expval_rows] == [(), (3,)]
    assert [np.shape(j) for j in probs_rows] == [(2,), (2, 3)]
    # One measurement and one parameter: no nesting at all.
    single = qml.tape.QuantumScript(
        [qml.RX(0.4, 0)], [qml.expval(qml.PauliZ(0))], trainable_params=[0]
    )
    (value,) = dev.compute_derivatives([single])
    assert float(value) == pytest.approx(-math.sin(0.4))
    (vjp,) = dev.compute_vjp([single], [2.0])
    assert [float(v) for v in vjp] == [pytest.approx(-2 * math.sin(0.4))]


def test_cotangents_may_be_torch_or_numpy() -> None:
    dev = EmulatorDevice(2)
    tape = mixed_tape()
    dy = (np.float64(0.7), np.array([0.2, -1.1]))
    as_torch = (torch.tensor(0.7, dtype=F64), torch.tensor([0.2, -1.1], dtype=F64))
    (numpy_vjp,) = dev.compute_vjp([tape], [dy])
    (torch_vjp,) = dev.compute_vjp([tape], [as_torch])
    for a, b in zip(numpy_vjp, torch_vjp, strict=True):
        np.testing.assert_array_equal(a, b)
    assert [np.shape(v) for v in numpy_vjp] == [(), (3,)]


def test_a_tape_without_trainable_parameters_has_an_empty_gradient() -> None:
    dev = EmulatorDevice(2)
    tape = qml.tape.QuantumScript(
        [qml.RX(0.4, 0)], [qml.expval(qml.PauliZ(0))], trainable_params=[]
    )
    assert dev.compute_vjp([tape], [1.0]) == ((),)
    assert dev.compute_derivatives([tape]) == ((),)
    assert np.squeeze(dev.compute_vjp([tape], [1.0])[0]).shape == (0,)


def test_a_parameter_the_drive_ignores_has_a_zero_gradient() -> None:
    def unused(p: Any) -> cq.GlobalDrive:
        return drive({"omega": torch.tensor(9.0, dtype=F64), "d0": p["d0"], "d1": p["d1"]})

    tape = qml.tape.QuantumScript(
        [block(np.array(THETA), drive_fn=unused)],
        [qml.expval(qml.PauliZ(0))],
        trainable_params=[0],
    )
    (vjp,) = EmulatorDevice(2).compute_vjp([tape], [1.0])
    assert float(vjp[0][0]) == 0.0
    const = qml.tape.QuantumScript(
        [
            block(
                np.array(THETA),
                drive_fn=lambda p: drive(dict(zip(NAMES, map(torch.tensor, THETA), strict=True))),
            )
        ],
        [qml.expval(qml.PauliZ(0))],
        trainable_params=[0],
    )
    (vjp,) = EmulatorDevice(2).compute_vjp([const], [1.0])
    np.testing.assert_array_equal(vjp[0], np.zeros(3))


def test_spsa_estimates_a_gates_gradient_with_shots() -> None:
    # One parameter: every SPSA direction is ±1, so the estimate is the central difference
    # (cos(a + c) - cos(a - c)) / 2c = -sin(a)·sin(c)/c, plus shot noise.
    a, c, samples, shots = 0.7, 0.2, 20, 10000
    dev = EmulatorDevice(1, seed=4)
    config = dev.setup_execution_config(
        qml.devices.ExecutionConfig(
            gradient_method="device", gradient_keyword_arguments={"samples": samples, "step": c}
        )
    )
    tape = qml.tape.QuantumScript(
        [qml.RX(a, 0)], [qml.expval(qml.PauliZ(0))], shots=shots, trainable_params=[0]
    )
    expected = -math.sin(a) * math.sin(c) / c
    noise = math.sqrt(2 / shots) / (2 * c) / math.sqrt(samples)
    (jacobian,) = dev.compute_derivatives([tape], config)
    assert float(jacobian) == pytest.approx(expected, abs=4 * noise)
    (vjp,) = dev.compute_vjp([tape], [np.float64(-1.0)], config)
    assert float(vjp[0]) == pytest.approx(-expected, abs=4 * noise)


def test_spsa_reaches_gates_and_blocks_and_repeats_with_the_seed() -> None:
    def estimate(seed: int) -> Any:
        dev = EmulatorDevice(2, seed=seed)
        config = dev.setup_execution_config(
            qml.devices.ExecutionConfig(
                gradient_method="device", gradient_keyword_arguments={"samples": 4}
            )
        )
        return dev.compute_derivatives([mixed_tape(shots=[300, 300])], config)[0]

    first, again = estimate(1), estimate(1)
    assert len(first) == 2  # one Jacobian per shot bin
    expval_rows, probs_rows = first[0]
    assert [np.shape(j) for j in expval_rows] == [(), (3,)]
    assert [np.shape(j) for j in probs_rows] == [(2,), (2, 3)]
    for a, b in zip(leaves(first), leaves(again), strict=True):
        np.testing.assert_array_equal(a, b)
    assert all(np.isfinite(x).all() for x in leaves(first))


def leaves(nested: Any) -> list[Any]:
    if isinstance(nested, tuple):
        return [leaf for item in nested for leaf in leaves(item)]
    return [np.asarray(nested)]


class Clamped(cq.AnalogProgram):
    """Ω a clamp-mode bounded value, sitting on its upper limit."""

    def __init__(self) -> None:
        super().__init__(REG)
        self.omega = cq.bounded(10.0, low=0.0, high=10.0, mode="clamp")

    def drive(self) -> cq.GlobalDrive:
        omega = self.omega()
        return cq.GlobalDrive(
            cq.pwl([0.0, 0.052, 0.248, 0.3], [0.0, omega, omega, 0.0]), cq.constant(0.3, 0.0)
        )


def test_a_clamp_mode_value_stays_inside_its_limits() -> None:
    op = RydbergEvolution.from_program(Clamped(), wires=[0, 1])
    dev = EmulatorDevice(2)
    on_limit = run(dev, [op], [qml.expval(qml.PauliZ(0))])
    assert math.isfinite(float(on_limit))
    outside = qml.ops.functions.bind_new_parameters(op, [torch.tensor([10.5], dtype=F64)])
    with pytest.raises(
        FormatError,
        match=r"omega\.raw is 10\.5, outside its clamp-mode limits.*"
        r"theta\.clamp_\(\*op\.limits\(\)\)",
    ):
        run(dev, [outside], [qml.expval(qml.PauliZ(0))])


def test_spsa_keeps_a_clamp_mode_value_inside_its_limits() -> None:
    # On its limit, a two-sided step would leave the range: SPSA steps from just inside it.
    op = RydbergEvolution.from_program(Clamped(), wires=[0, 1])
    dev = EmulatorDevice(2, seed=2)
    config = dev.setup_execution_config(
        qml.devices.ExecutionConfig(
            gradient_method="device", gradient_keyword_arguments={"samples": 3, "step": 0.1}
        )
    )
    tape = qml.tape.QuantumScript(
        [qml.RX(0.4, 0), op], [qml.expval(qml.PauliZ(0))], shots=200, trainable_params=[0, 1]
    )
    (vjp,) = dev.compute_vjp([tape], [1.0], config)
    assert [np.shape(v) for v in vjp] == [(), (1,)]
    assert all(np.isfinite(v).all() for v in vjp)


def test_spsa_trains_through_a_torch_qnode() -> None:
    dev = EmulatorDevice(2, seed=3)

    @qnode(dev, interface="torch", diff_method="device", device_vjp=True)
    def analytic(a: torch.Tensor, theta: torch.Tensor) -> Any:
        qml.RX(a, 0)
        block(theta)
        return qml.expval(qml.Projector([1], wires=0)), qml.probs(wires=[1])

    circuit = qml.set_shots(analytic, shots=2000)

    a = torch.tensor(0.4, dtype=F64, requires_grad=True)
    theta = torch.tensor(THETA, dtype=F64, requires_grad=True)
    density, probs = circuit(a, theta)
    (density + probs[1]).backward()  # type: ignore[no-untyped-call,unused-ignore]
    assert a.grad is not None
    assert theta.grad is not None
    assert theta.grad.shape == (3,)
    assert bool(torch.isfinite(theta.grad).all())
