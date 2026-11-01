"""A circuits job on the box (Stage 4b; contracts §10): `cosmiq.remote.execute` hands it here,
and only here is PennyLane needed.

Each circuit is rebuilt from its data, never from code: the gates as PennyLane's own, the
measurements and observables likewise, and each block as a `_SlotsBlock`, its one-row
schedule with the slots as its parameter (the user's drive_fn stayed on the laptop, which
built the schedule). The local device's executor runs it, so the numbers are the local
device's:

- **the values** come from a run without gradients, as `EmulatorDevice.execute` takes them;
- **the Jacobian** (`gradient: {"kind": "jacobian"}`) from a second, gradient run, in which
  the circuit's trainable parameters require grad, and only they, as in the local device's
  `compute_vjp` (an emulator run chooses its steps by whether a gradient is taken). Then one
  reverse pass per scalar output gives every column: the trainable gate angles in op order,
  then the trainable blocks' slots, in op order and slot order.

Each block is checked against its device as it came, rounding nothing again (D25).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pennylane as qml
import torch
from pennylane.devices.capabilities import observable_stopping_condition_factory
from pennylane.exceptions import DeviceError

from cosmiq._schedule import Schedule
from cosmiq._version import __version__
from cosmiq._wire import ScheduleData
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import Emulator
from cosmiq.formats import _document, _jobs
from cosmiq.formats._jobs import (
    BlockModel,
    CircuitModel,
    GateModel,
    JobDocument,
    PauliModel,
    ProbsModel,
    ProdModel,
    ProjectorLeaf,
    SProdModel,
)
from cosmiq.pennylane import _executor
from cosmiq.pennylane._device import EmulatorDevice, check_measurement
from cosmiq.remote._execute import (
    RefusedError,
    check_limits,
    device_for,
    emulator_for,
    f8,
    first_line,
    report_of,
    schedule_data,
)

NAME = "cosmiq.remote"
F64 = torch.float64
_PAULIS = {"PauliX": qml.PauliX, "PauliY": qml.PauliY, "PauliZ": qml.PauliZ}


class _SlotsBlock(qml.operation.Operation):
    """A block on the box: its parameter is the schedule's slots ([S]), its hyperparameters
    the schedule (`data`), the spec it runs on and its cell length (`dt`)."""

    num_params = 1
    ndim_params = (1,)
    grad_method = None

    def __init__(
        self, slots: Any, *, data: ScheduleData, spec: DeviceSpec, dt: float | None, wires: Any
    ) -> None:
        self._hyperparameters = {"data": data, "spec": spec, "dt": dt}
        super().__init__(slots, wires=wires)


@dataclass(frozen=True)
class _Circuit:
    """A circuit, rebuilt: its tape, its parameters' values ([1] an angle, [1, S] a block's
    slots, in tape order) and which are trainable."""

    tape: qml.tape.QuantumScript
    order: qml.wires.Wires
    values: list[torch.Tensor]
    trainable: list[int]
    blocks: frozenset[int]
    """The parameters that are blocks' slots."""


def run(job: JobDocument, digest: str) -> dict[str, Any]:
    """The `cosmiq.result/1` of a circuits job (its warnings and run time are execute's)."""
    emulator = emulator_for(job)
    circuits = [_rebuilt(job, model) for model in job.payload.circuits or []]
    jacobian = job.gradient is not None
    reports: list[dict[str, Any]] = []
    outputs = []
    derivatives = []
    for circuit in circuits:
        outputs.append({"measurements": [f8(v) for v in _values(circuit, emulator, reports)]})
        if jacobian:
            columns = _jacobian(circuit, emulator)
            width = int(columns[0].shape[-1])
            derivatives.append({"measurements": [f8(c) for c in columns], "parameters": width})
    specs = [
        op.hyperparameters["spec"]
        for c in circuits
        for op in c.tape.operations
        if isinstance(op, _SlotsBlock)
    ]
    return {
        "format": _jobs.RESULT_FORMAT,
        "job_digest": digest,
        "box": {
            "cosmiq": __version__,
            "torch": str(torch.__version__),
            "torch_device": str(emulator.device or torch.device("cpu")),
            "capabilities_version": specs[0].device.capabilities_version if specs else None,
        },
        "outputs": {"expectations": {}, "standard_error": {}, "shots": None, "circuits": outputs},
        "derivatives": {"kind": "jacobian", "circuits": derivatives} if jacobian else None,
        "reports": reports,
    }


# --- rebuilding a circuit ---------------------------------------------------------------------


def _rebuilt(job: JobDocument, model: CircuitModel) -> _Circuit:
    order = qml.wires.Wires(range(model.wires))
    ops: list[Any] = []
    values: list[torch.Tensor] = []
    blocks: set[int] = set()
    for op in model.ops:
        if isinstance(op, BlockModel):
            data, spec = _block(job, op)
            row = torch.tensor(_row(data), dtype=F64)
            blocks.add(len(values))
            values.append(row[None])
            ops.append(_SlotsBlock(row, data=data, spec=spec, dt=op.dt, wires=op.wires))
        else:
            values += [torch.tensor([angle], dtype=F64) for angle in op.params]
            ops.append(_gate(op))
    measurements = [_measurement(mp) for mp in model.measurements]
    observables = observable_stopping_condition_factory(EmulatorDevice.capabilities)
    for mp in measurements:
        try:
            check_measurement(mp, False, observables, NAME)
        except DeviceError as failure:
            raise RefusedError("invalid_job", first_line(failure)) from None
    trainable = list(range(len(values))) if model.trainable is None else list(model.trainable)
    tape = qml.tape.QuantumScript(ops, measurements)
    return _Circuit(tape, order, values, trainable, frozenset(blocks))


def _row(data: ScheduleData) -> list[float]:
    """The one row of a block's slots, in wire order."""
    return [float(data.channels[name].values[0, k]) for name, k in _document.slot_index(data)]


def _block(job: JobDocument, op: BlockModel) -> tuple[ScheduleData, DeviceSpec]:
    """A block's schedule and the spec it runs on, checked against it as it came (D25)."""
    data = schedule_data(op.block)
    spec = device_for(job, data)
    if data.device is not None:
        check_limits(data, spec)
    return data, spec


def _gate(op: GateModel) -> Any:
    gate = getattr(qml, op.gate)
    return gate(*op.params, wires=op.wires)


def _measurement(model: Any) -> Any:
    if isinstance(model, ProbsModel):
        if model.observable is not None:
            return qml.probs(op=_observable(model.observable))
        return qml.probs(wires=model.wires)
    observable = _observable(model.observable)
    return qml.expval(observable) if model.kind == "expval" else qml.var(observable)


def _observable(model: Any) -> Any:
    """PennyLane's observable for a tree of the job's (its structure kept as sent)."""
    if isinstance(model, PauliModel):
        if model.name == "Identity":
            return qml.Identity(wires=model.wires)
        return _PAULIS[model.name](wires=model.wires[0])
    if isinstance(model, ProjectorLeaf):
        return qml.Projector(model.basis_state, wires=model.wires)
    if isinstance(model, SProdModel):
        return qml.ops.SProd(model.sprod.scalar, _observable(model.sprod.base))
    if isinstance(model, ProdModel):
        return qml.ops.Prod(*(_observable(factor) for factor in model.prod))
    return qml.ops.Sum(*(_observable(term) for term in model.sum))


# --- running it -------------------------------------------------------------------------------


def _schedule(data: ScheduleData, slots: torch.Tensor) -> Schedule:
    """The block's schedule with `slots` ([1, S], perhaps requiring grad) in its free values."""
    schedule = Schedule.from_data(data)
    where = {key: j for j, key in enumerate(_document.slot_index(data))}
    values = {}
    for name, channel in schedule.channels.items():
        if any(channel.free):
            parts = [
                slots[:, where[(name, k)]] if (name, k) in where else channel.values[:, k]
                for k in range(channel.values.shape[1])
            ]
            values[name] = torch.stack(parts, 1)
    return schedule._with_values(values)


def _runner(emulator: Emulator, reports: list[dict[str, Any]] | None) -> _executor.BlockRunner:
    """Runs a block on the current state, as the local device does: `Emulator.run(schedule,
    spec=, dt=, initial=state, keep_state=True)`. Its report goes to `reports`, if given."""

    def run_block(op: Any, state: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        h = op.hyperparameters
        result = emulator.run(
            _schedule(h["data"], slots),
            spec=h["spec"],
            dt=h["dt"],
            initial=state,
            keep_state=True,
        )
        if reports is not None:
            reports.append(report_of(result.report))
        return cast(torch.Tensor, result.state)

    return run_block


def _values(
    circuit: _Circuit, emulator: Emulator, reports: list[dict[str, Any]]
) -> list[torch.Tensor]:
    """Each measurement's value, from a run without gradients."""
    with torch.no_grad():
        state = _executor.evolve(
            circuit.tape,
            circuit.values,
            circuit.order,
            _runner(emulator, reports),
            device=emulator.device,
        )
        return [
            _executor.exact(mp, state, circuit.order)[0].cpu() for mp in circuit.tape.measurements
        ]


def _jacobian(circuit: _Circuit, emulator: Emulator) -> list[torch.Tensor]:
    """Each measurement's Jacobian, [*value_shape, P]: a gradient run with the trainable
    parameters as leaves, then a reverse pass per scalar output."""
    trainable = circuit.trainable
    leaves = {i: circuit.values[i].clone().requires_grad_(True) for i in trainable}
    values = [leaves.get(i, v) for i, v in enumerate(circuit.values)]
    ordered = [i for i in trainable if i not in circuit.blocks] + [
        i for i in trainable if i in circuit.blocks
    ]
    shapes = [_shape(mp, circuit.order) for mp in circuit.tape.measurements]
    widths = [values[i].shape[-1] if i in circuit.blocks else 1 for i in ordered]
    width = sum(widths)
    if not ordered:
        return [torch.zeros(*shape, 0, dtype=F64) for shape in shapes]
    with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
        state = _executor.evolve(
            circuit.tape, values, circuit.order, _runner(emulator, None), device=emulator.device
        )
        flat = torch.cat(
            [
                _executor.exact(mp, state, circuit.order)[0].reshape(-1)
                for mp in circuit.tape.measurements
            ]
        )
        targets = [leaves[i] for i in ordered]
        rows = []
        for o in range(flat.numel()):
            grads: Sequence[torch.Tensor | None] = [None] * len(targets)
            if flat[o].requires_grad:  # not when no trainable value reaches it
                grads = torch.autograd.grad(
                    flat[o], targets, retain_graph=o < flat.numel() - 1, allow_unused=True
                )
            rows.append(
                torch.cat(
                    [
                        (torch.zeros_like(t) if g is None else g).detach().cpu().reshape(-1)
                        for t, g in zip(targets, grads, strict=True)
                    ]
                )
            )
    jacobian = torch.stack(rows).to(F64)
    out = []
    start = 0
    for shape in shapes:
        size = int(np.prod(shape, dtype=int))
        out.append(jacobian[start : start + size].reshape(*shape, width))
        start += size
    return out


def _shape(mp: Any, order: qml.wires.Wires) -> tuple[int, ...]:
    if type(mp).__name__ == "ProbabilityMP":
        return (1 << len(mp.wires or order),)
    return ()
