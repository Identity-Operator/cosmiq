"""RydbergEvolution (Stage 3 WP4; plan M2, M3): the frozen signature, PennyLane's own operator
checks, from_program, and refusal on other devices."""

import copy
import math
from typing import Any

import pytest

qml = pytest.importorskip("pennylane")
pytestmark = pytest.mark.pennylane

import numpy as np  # noqa: E402
import torch  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq import FormatError  # noqa: E402
from cosmiq.pennylane import RydbergEvolution  # noqa: E402
from cosmiq.pennylane._operation import ProgramDrive  # noqa: E402
from plugin.shared import NAMES, THETA, T, drive, qnode  # noqa: E402

REG = cq.Register.chain(2, 7.0)


def block(params: Any = THETA, **changes: Any) -> RydbergEvolution:
    kwargs: dict[str, Any] = {
        "register": REG,
        "drive_fn": drive,
        "names": NAMES,
        "wires": [0, 1],
        **changes,
    }
    return RydbergEvolution(torch.tensor(params, dtype=torch.float64), **kwargs)


def test_the_operation_is_as_frozen() -> None:
    op = block(dt=0.004)
    assert (op.num_params, op.ndim_params, op.grad_method) == (1, (1,), "F")
    assert op.hyperparameters == {"register": REG, "drive_fn": drive, "names": NAMES, "dt": 0.004}
    assert len(op.data) == 1
    torch.testing.assert_close(op.data[0], torch.tensor(THETA, dtype=torch.float64))
    # The hyperparameters' keys are the constructor's keyword arguments.
    again = RydbergEvolution(op.data[0], wires=op.wires, **op.hyperparameters)
    assert again == op
    assert op.batch_size is None


def test_it_has_no_matrix_decomposition_generator_or_shift_rule() -> None:
    op = block()
    assert not op.has_matrix
    assert not op.has_decomposition
    assert not op.has_generator
    with pytest.raises(qml.operation.MatrixUndefinedError):
        op.matrix()
    with pytest.raises(qml.operation.DecompositionUndefinedError):
        op.decomposition()
    with pytest.raises(qml.operation.GeneratorUndefinedError):
        op.generator()
    with pytest.raises(qml.operation.ParameterFrequenciesUndefinedError):
        _ = op.parameter_frequencies
    assert op.grad_recipe == [None]


@pytest.mark.parametrize(
    "params",
    [np.array(THETA), torch.tensor(THETA, dtype=torch.float64), qml.numpy.array(THETA)],
)
def test_pennylanes_operator_checks_pass(params: Any) -> None:
    # Skipped, with the reason: differentiation runs the op on default.qubit, which it refuses
    # by design (no matrix, decomposition or shift rule: D5); cosmiq.emulator's gradients are
    # tested in test_gradients.py.
    op = RydbergEvolution(params, register=REG, drive_fn=drive, names=NAMES, wires=[0, 1])
    qml.ops.functions.assert_valid(op, skip_differentiation=True)


def test_the_checks_pass_for_a_programs_block_too() -> None:
    program = cq.program(REG, drive, dict(zip(NAMES, THETA, strict=True)))
    op = RydbergEvolution.from_program(program, wires=["a", "b"])
    # Skipped, with the reasons: pickling makes a new copy of the program, which isn't the
    # same drive_fn (ops compare their drive_fn by identity, so blocks of different programs
    # never compare equal); differentiation as above.
    qml.ops.functions.assert_valid(op, skip_pickle=True, skip_differentiation=True)


def test_a_block_copies_and_takes_new_values() -> None:
    op = block(dt=0.002)  # assert_valid pickles it
    assert copy.copy(op) == op
    assert copy.deepcopy(op) == op
    rebound = qml.ops.functions.bind_new_parameters(op, [torch.zeros(3, dtype=torch.float64)])
    assert isinstance(rebound, RydbergEvolution)
    assert rebound.hyperparameters == op.hyperparameters
    torch.testing.assert_close(rebound.data[0], torch.zeros(3, dtype=torch.float64))


def test_a_batch_of_values_broadcasts() -> None:
    op = block(np.tile(THETA, (4, 1)))
    assert op.batch_size == 4


def test_it_queues_like_any_operation() -> None:
    with qml.queuing.AnnotatedQueue() as queue:
        op = block()
    assert queue.queue == [op]


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"register": [[0, 0], [7, 0]]}, TypeError, "register must be a cq.Register, not list"),
        ({"drive_fn": "drive"}, TypeError, "drive_fn must be callable, not str"),
        ({"names": "omega"}, TypeError, "names is a sequence of parameter names, not str"),
        ({"names": 3}, TypeError, "not int"),
        ({"names": ()}, FormatError, "needs at least one parameter name"),
        ({"names": ("omega", "", "d1")}, FormatError, "non-empty strings, not ''"),
        ({"names": ("omega", 1, "d1")}, FormatError, "non-empty strings, not 1"),
        ({"names": ("d0", "d0", "d1")}, FormatError, "must be unique; repeated: d0"),
        ({"dt": True}, FormatError, "dt is a cell length in µs, not bool"),
        ({"dt": "1"}, FormatError, "not str"),
        ({"dt": -0.004}, FormatError, "dt must be positive and finite, got -0.004"),
        ({"dt": float("inf")}, FormatError, "got inf"),
        ({"wires": [0, 1, 2]}, FormatError, "acts on 3 wires, but its register has 2 atoms"),
    ],
)
def test_bad_arguments_are_refused(
    changes: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        block(**changes)


@pytest.mark.parametrize("params", [[9.0, -4.0], [[[9.0, -4.0, 4.0]]], 9.0])
def test_values_of_the_wrong_shape_are_refused(params: Any) -> None:
    with pytest.raises(FormatError, match=r"one 1-D tensor of 3 values \(one per name, in order"):
        block(params)


def schedule_of(op: RydbergEvolution) -> cq.Schedule:
    h = op.hyperparameters
    values = dict(zip(h["names"], torch.as_tensor(op.data[0]).unbind(), strict=True))
    return cq.Schedule.from_drive(h["register"], h["drive_fn"](values))


def assert_same(a: cq.Schedule, b: cq.Schedule) -> None:
    assert a.channels.keys() == b.channels.keys()
    for name, channel in a.channels.items():
        assert channel.times == b.channels[name].times
        torch.testing.assert_close(channel.values, b.channels[name].values)


def test_from_program_takes_a_programs_parameters_by_name() -> None:
    program = cq.program(REG, drive, dict(zip(NAMES, THETA, strict=True)))
    op = RydbergEvolution.from_program(program, wires=[0, 1])
    named = dict(program.named_parameters())
    assert set(op.hyperparameters["names"]) == {"params.omega", "params.d0", "params.d1"}
    assert op.hyperparameters["names"] == tuple(named)  # named_parameters' order
    expected = torch.stack([named[name].detach() for name in op.hyperparameters["names"]])
    torch.testing.assert_close(op.data[0], expected)
    assert not op.data[0].requires_grad
    assert op.hyperparameters["register"] == REG
    assert isinstance(op.hyperparameters["drive_fn"], ProgramDrive)
    assert_same(schedule_of(op), program())
    assert "ProgramDrive(_FunctionProgram, names=('params." in repr(op.hyperparameters["drive_fn"])


class Bounded(cq.AnalogProgram):
    """A bounded Ω and a vector of detunings: the layout from_program flattens."""

    def __init__(self) -> None:
        super().__init__(REG)
        self.omega = cq.bounded(9.0, low=0.0, high=15.0)
        self.delta = torch.nn.Parameter(torch.tensor([[-4.0], [4.0]], dtype=torch.float64))

    def drive(self) -> cq.GlobalDrive:
        omega = self.omega()
        return cq.GlobalDrive(
            cq.pwl(T, [0.0, omega, omega, 0.0]),
            cq.pwl([0.0, T[-1]], [self.delta[0, 0], self.delta[1, 0]]),
        )


def test_from_program_flattens_bounded_and_vector_parameters() -> None:
    program = Bounded()
    op = RydbergEvolution.from_program(program, wires=[0, 1])
    # A module's own parameters come first, then its submodules' (named_parameters' order).
    assert op.hyperparameters["names"] == ("delta[0]", "delta[1]", "omega.raw")
    raw = float(program.omega.raw.detach())
    torch.testing.assert_close(op.data[0], torch.tensor([-4.0, 4.0, raw], dtype=torch.float64))
    assert_same(schedule_of(op), program())
    # New values reach the drive (gradients too), and the program keeps its own.
    theta = torch.tensor([-2.0, 2.0, 0.0], dtype=torch.float64, requires_grad=True)
    values = dict(zip(op.hyperparameters["names"], theta.unbind(), strict=True))
    moved = cq.Schedule.from_drive(REG, op.hyperparameters["drive_fn"](values))
    torch.testing.assert_close(moved.channels["amplitude"].values[0, 1], torch.tensor(7.5).double())
    torch.testing.assert_close(moved.channels["detuning"].values[0], theta[:2].detach())
    moved.channels["amplitude"].values.sum().backward()  # type: ignore[no-untyped-call,unused-ignore]
    assert theta.grad is not None
    assert float(theta.grad[2]) == pytest.approx(2 * 15.0 * 0.25)  # 2 (high - low) sigmoid'(0)
    assert float(program.omega.raw.detach()) == raw


def test_a_programs_drive_is_shared_by_copies() -> None:
    op = RydbergEvolution.from_program(Bounded(), wires=[0, 1])
    fn = op.hyperparameters["drive_fn"]
    assert copy.copy(fn) is fn
    assert copy.deepcopy(fn) is fn
    assert copy.deepcopy(op) == op


def test_from_program_refuses_what_isnt_a_program_with_parameters() -> None:
    with pytest.raises(TypeError, match=r"needs a cq\.program or an AnalogProgram, not function"):
        RydbergEvolution.from_program(drive, wires=[0, 1])  # type: ignore[arg-type]
    empty = cq.program(
        REG, lambda p: drive(dict(zip(NAMES, map(torch.tensor, THETA), strict=True)))
    )
    with pytest.raises(FormatError, match="this program has no parameters"):
        RydbergEvolution.from_program(empty, wires=[0, 1])


def test_other_devices_refuse_it() -> None:
    @qnode(qml.device("default.qubit", wires=2))
    def circuit() -> Any:
        block()
        return qml.expval(qml.PauliZ(0))

    with pytest.raises(qml.exceptions.DeviceError, match=r"RydbergEvolution.*not supported"):
        circuit()


def test_a_blocks_limits_are_its_clamp_mode_values() -> None:
    low, high = block().limits()
    assert low.dtype == torch.float64
    assert low.tolist() == [-math.inf] * 3
    assert high.tolist() == [math.inf] * 3

    class Mixed(cq.AnalogProgram):
        def __init__(self) -> None:
            super().__init__(REG)
            self.omega = cq.bounded(9.0, low=0.0, high=10.0, mode="clamp")
            self.delta = cq.bounded(-4.0, low=-5.0, high=5.0)  # sigmoid: raw is unbounded
            self.below = cq.bounded(1.0, high=2.0, mode="clamp")
            self.d1 = torch.nn.Parameter(torch.tensor([4.0, 4.0], dtype=torch.float64))

        def drive(self) -> cq.GlobalDrive:
            omega = self.omega()
            return cq.GlobalDrive(
                cq.pwl(T, [0.0, omega, omega, 0.0]),
                cq.pwl([0.0, T[-1]], [self.delta(), self.d1[0] + self.below()]),
            )

    op = RydbergEvolution.from_program(Mixed(), wires=[0, 1])
    low, high = op.limits()
    by_name = dict(
        zip(op.hyperparameters["names"], zip(low.tolist(), high.tolist(), strict=True), strict=True)
    )
    assert by_name == {
        "d1[0]": (-math.inf, math.inf),
        "d1[1]": (-math.inf, math.inf),
        "omega.raw": (0.0, 10.0),
        "delta.raw": (-math.inf, math.inf),
        "below.raw": (-math.inf, 2.0),
    }
