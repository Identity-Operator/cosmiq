"""RemoteDevice, "cosmiq.remote" (Stage 4b; plan §2, D47, D50; contracts §10): the local
device's circuits, run on your own box through a `cq.remote` session.

    with cq.remote.session("emu:gpu", max_minutes=30) as box:
        dev = qml.device("cosmiq.remote", wires=4, session=box)

A tape travels as data (`circuits` in a `cosmiq.job/1`): its gates with their angles, each
block as a one-row `cosmiq.schedule/1` built here from its drive_fn at the tape's values
(targeted and checked here, as the local device does; your code stays on your laptop), its
measurements and observables. The box rebuilds the circuit and runs it with the local
device's executor, so the numbers are the local device's.

**One request per training step.** PennyLane calls `execute` for the forward pass and
`compute_vjp` for the backward pass (`grad_on_execution=False`, `device_vjp=True`).
So `execute` sends every tape of the call in one job, asking for the Jacobian (every
measurement with respect to every trainable parameter) whenever a tape has trainable
parameters, and caches it by the tape's content. `compute_vjp` and `compute_derivatives`
contract against the cache here: a gate angle's column directly, a block's slots through its
drive_fn by autograd (the chain rule the local device's graph would take). A tape the cache
doesn't hold costs one more job, for its Jacobian, and is logged ("cosmiq.remote").

Analytic mode only (D50): shots are refused, naming the follow-up.
"""

import collections
import hashlib
import logging
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
import pennylane as qml
import torch
from pennylane.devices import ExecutionConfig
from pennylane.devices.modifiers import simulator_tracking, single_tape_support
from pennylane.exceptions import DeviceError
from pennylane.ops.qubit.observables import BasisStateProjector
from pennylane.transforms import broadcast_expand
from pennylane.transforms.core import CompilePipeline, transform

from cosmiq._errors import FormatError
from cosmiq._schedule import Schedule
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import Emulator
from cosmiq.formats import _canonical, _document, _jobs, _ndarray
from cosmiq.formats._jobs import JacobianValues, NDArray
from cosmiq.pennylane._device import (
    EmulatorDevice,
    _boxed,
    _check_limits,
    _Cotangents,
    _differentiated,
    _first,
    _flat,
    _shape,
    _size,
    _targeted,
)
from cosmiq.pennylane._operation import RydbergEvolution
from cosmiq.remote._build import (
    emulator_options,
    refuse_blockade,
    refuse_cells,
    refuse_unverified,
)
from cosmiq.remote._errors import RemoteError
from cosmiq.remote._session import _Session

NAME = "cosmiq.remote"
F64 = torch.float64
CACHED_TAPES = 64
"""Jacobians kept for tapes whose backward pass hasn't come yet (the oldest go first)."""
SHOTS = (
    f"shots are not supported on {NAME} yet: it runs in analytic mode, and its shot mode is a "
    "planned follow-up (it needs a seed protocol of its own); fix: drop the shots, or use "
    "cosmiq.emulator on this machine for shots"
)

log = logging.getLogger("cosmiq.remote")


@dataclass(frozen=True)
class _Built:
    """A tape as a job's circuit, and what reading its Jacobian takes."""

    circuit: dict[str, Any]
    size: int
    """The circuit's canonical JSON, in bytes."""
    key: str
    """The cache's key: the sha256 of the circuit's canonical JSON, with the emulator's
    options and the device spec it runs with."""
    shapes: list[tuple[int, ...]]
    """Each measurement's value shape."""
    trainable: list[int]
    columns: dict[int, tuple[int, int]]
    """Each trainable parameter's Jacobian columns, [start, stop)."""
    width: int
    """P, the Jacobian's columns."""
    slots: dict[int, tuple[torch.Tensor, torch.Tensor]]
    """Each trainable block's values (a leaf, when built for a backward pass) and its slots."""


@dataclass
class _Entry:
    jacobian: list[npt.NDArray[np.float64]]
    consumed: bool = False


@simulator_tracking
@single_tape_support
class RemoteDevice(EmulatorDevice):
    """The local device's circuits on your own box (see the PennyLane guide): RydbergEvolution
    blocks between ideal single-qubit gates, run where your session runs, in analytic mode.

    - `wires`: the atoms, in register order (a block's wires must be these, in order);
    - `shots`: refused; analytic mode only, for now;
    - `session`: a `cq.remote.session(...)` (your box) or `cq.remote.local()` (this process);
    - `target`: the device every block is targeted at here ("cosmiq-ref-1"); a `DeviceSpec`
      travels with each job;
    - `emulator`: the options the box runs blocks with (precision, method, ...); by default
      the session's `emulator`. Its torch device means nothing remotely: the session's target
      decides.
    """

    _applied_modifiers: ClassVar[list[Any]] = []
    _settings = "wires, session, target and emulator"

    def __init__(
        self,
        wires: Any = None,
        shots: Any = None,
        *,
        session: Any,
        target: str | DeviceSpec = "cosmiq-ref-1",
        emulator: Emulator | None = None,
    ) -> None:
        if shots is not None:
            raise DeviceError(SHOTS)
        if not isinstance(session, _Session):
            raise TypeError(
                "session must be a cq.remote session (cq.remote.session(...) or "
                f"cq.remote.local()), not {type(session).__name__}"
            )
        chosen = session.emulator if emulator is None else emulator
        if isinstance(chosen, Emulator):  # before the local device's own PL_UNVERIFIED
            refuse_unverified(chosen)
        super().__init__(wires=wires, target=target, emulator=chosen)
        refuse_unverified(self._emulator)  # a job carries no unverified=
        refuse_blockade(self._emulator)  # nor space
        refuse_cells(self._emulator)  # nor cells
        self._session = session
        self._sent_spec = None if isinstance(target, str) else self.target
        self._spec_digest = _canonical.sha256(self.target.model_dump(mode="json"))
        self._cache: collections.OrderedDict[str, _Entry] = collections.OrderedDict()

    @property
    def name(self) -> str:
        return NAME

    @property
    def session(self) -> Any:
        """The session jobs go to."""
        return self._session

    # --- configuration --------------------------------------------------------------------

    def setup_execution_config(
        self, config: ExecutionConfig | None = None, circuit: Any = None
    ) -> ExecutionConfig:
        """The local device's configuration, without gradient_kwargs:
        they set shot mode's SPSA, which this device doesn't have yet."""
        config = config or ExecutionConfig()
        if config.gradient_method in ("device", "best") and config.gradient_keyword_arguments:
            raise DeviceError(
                f"gradient_kwargs {sorted(config.gradient_keyword_arguments)} are not supported "
                f"on {NAME}: they set shot mode's SPSA, and {NAME} runs in analytic mode; fix: "
                "drop them"
            )
        return super().setup_execution_config(config, circuit)

    def preprocess_transforms(
        self, execution_config: ExecutionConfig | None = None
    ) -> CompilePipeline:
        """Shots refused, then the local device's checks and decomposition, then broadcasts
        expanded. Sums are measured whole, not split into terms: one output (and one reverse
        pass on the box) instead of one per term. Last, the parameters no gradient will be
        taken of are made constant, so `execute` asks for no Jacobian it won't use."""
        config = execution_config or ExecutionConfig()
        program = CompilePipeline()
        program.add_transform(_no_shots)
        program = self._checks(config, program)
        program.add_transform(broadcast_expand)
        program.add_transform(_untrained, gradient=config.gradient_method)
        return program

    # --- execution ------------------------------------------------------------------------

    def execute(self, circuits: Any, execution_config: ExecutionConfig | None = None) -> Any:
        """Every tape in one job; with a Jacobian when a tape has trainable parameters (and
        the device's gradient is taken), kept for the backward pass."""
        config = execution_config or ExecutionConfig()
        self._forget_consumed()
        if not circuits:
            return ()
        device_gradient = config.gradient_method == "device"
        trainables = [self._trainable(tape) if device_gradient else [] for tape in circuits]
        jacobian = any(trainables)
        built = [
            self._built(tape, trainable if jacobian else None)
            for tape, trainable in zip(circuits, trainables, strict=True)
        ]
        values, derivatives = self._run(built, jacobian)
        for one, found in zip(built, derivatives or [], strict=False):
            if one.trainable:
                self._store(one.key, found)
        return tuple(v[0] if len(v) == 1 else tuple(v) for v in values)

    def compute_vjp(
        self, circuits: Any, cotangents: Any, execution_config: ExecutionConfig | None = None
    ) -> Any:
        """Per tape, ∂(Σ dy·result)/∂ each trainable parameter, shaped like it: dy·J from the
        cached Jacobian, chained through each trainable block's drive_fn here."""
        out = []
        found = self._derivatives(circuits)
        for item, dy in zip(found, cotangents, strict=True):
            if item is None:
                out.append(_Cotangents())
                continue
            weights = torch.tensor(_flat(dy), dtype=F64)[None]
            grads = _pullback(*item, weights)
            out.append(_Cotangents(g[0].numpy() for g in grads))
        return tuple(out)

    def compute_derivatives(
        self, circuits: Any, execution_config: ExecutionConfig | None = None
    ) -> Any:
        """Per tape, the Jacobian in PennyLane's layout, from the cached one."""
        out = []
        found = self._derivatives(circuits)
        for tape, item in zip(circuits, found, strict=True):
            columns: list[npt.NDArray[np.float64]] = []
            if item is not None:
                size = sum(_size(mp, self._order(tape)) for mp in tape.measurements)
                columns = [g.numpy() for g in _pullback(*item, torch.eye(size, dtype=F64))]
            out.append(self._layout(tape, columns))
        return tuple(out)

    # --- the pieces -----------------------------------------------------------------------

    def _run(
        self, built: Sequence[_Built], jacobian: bool
    ) -> tuple[list[list[npt.NDArray[np.float64]]], list[list[npt.NDArray[np.float64]]] | None]:
        """These circuits' values, and with `jacobian` each circuit's Jacobian per measurement
        ([*value_shape, P]), from one job: or, past a job's 64 circuits or 1 MiB, from as few
        jobs as hold them, all sent before any is waited for."""
        parts = self._packed(built, jacobian)
        answers = self._session._send_all([self._job(part, jacobian) for part in parts])
        values: list[list[npt.NDArray[np.float64]]] = []
        derivatives: list[list[npt.NDArray[np.float64]]] = []
        for part, answer in zip(parts, answers, strict=True):
            found, jacobians = _decoded(answer, part, jacobian)
            values += found
            derivatives += jacobians or []
        return values, derivatives if jacobian else None

    def _job(self, built: Sequence[_Built], jacobian: bool) -> dict[str, Any]:
        job: dict[str, Any] = self._session._circuits_job(
            [one.circuit for one in built],
            emulator=self._emulator,
            spec=self._sent_spec,
            jacobian=jacobian,
            frontend=f"pennylane/{qml.__version__}",
        )
        return job

    def _packed(self, built: Sequence[_Built], jacobian: bool) -> list[list[_Built]]:
        """The circuits in order, in as few jobs as fit: at most 64 circuits and 1 MiB each."""
        envelope = len(_canonical.encode(self._job([], jacobian)).encode("utf-8"))
        parts: list[list[_Built]] = [[]]
        size = envelope
        for one in built:
            if envelope + one.size > _jobs.MAX_JOB_BYTES:
                raise DeviceError(
                    f"a circuit of {one.size} bytes is not supported on {NAME}: a job is at most "
                    f"{_jobs.MAX_JOB_BYTES} bytes; fix: a shorter circuit, or blocks with fewer "
                    "breakpoints"
                )
            full = len(parts[-1]) == _jobs.MAX_CIRCUITS
            if parts[-1] and (full or size + one.size + 1 > _jobs.MAX_JOB_BYTES):
                parts.append([])
                size = envelope
            parts[-1].append(one)
            size += one.size + 1  # and a comma
        if len(parts) > 1:
            log.info(
                "%d tapes in one execution: %d jobs (a job holds at most %d circuits and %d "
                "bytes), sent together",
                len(built),
                len(parts),
                _jobs.MAX_CIRCUITS,
                _jobs.MAX_JOB_BYTES,
            )
        return parts

    def _built(self, tape: Any, trainable: list[int] | None, *, attach: bool = False) -> _Built:
        """The tape as a circuit (contracts §10), with `trainable` when a Jacobian is asked
        for. `attach`: the trainable blocks' values are leaves, and their slots keep the graph
        from them, for the chain rule."""
        order = self._order(tape)
        if not 1 <= len(order) <= _jobs.MAX_WIRES:
            raise DeviceError(
                f"a circuit of {len(order)} wires is not supported on {NAME}: a job's circuits "
                f"have 1 to {_jobs.MAX_WIRES}"
            )
        if len(tape.operations) > _jobs.MAX_OPS or len(tape.measurements) > _jobs.MAX_MEASUREMENTS:
            raise DeviceError(
                f"a circuit of {len(tape.operations)} operations and {len(tape.measurements)} "
                f"measurements is not supported on {NAME}: a job's circuits have at most "
                f"{_jobs.MAX_OPS} and {_jobs.MAX_MEASUREMENTS}; fix: a shorter circuit, or "
                "fewer measurements (an expval of a sum counts once)"
            )
        chosen = set(trainable or ())
        params = tape.get_parameters(trainable_only=False, operations_only=True)
        ops: list[dict[str, Any]] = []
        blocks: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        k = 0
        for op in tape.operations:
            if isinstance(op, RydbergEvolution):
                values = torch.tensor(np.asarray(qml.math.to_numpy(params[k]), dtype=np.float64))
                if attach and k in chosen:
                    values.requires_grad_(True)
                schedule = self._schedule(op, values)
                data = schedule.to_data()
                index = _document.slot_index(data)
                columns = [schedule.channels[n].values[0, j] for n, j in index]
                slots = torch.stack(columns) if columns else torch.zeros(0, dtype=F64)
                ops.append(
                    {
                        "block": _document.document(data),
                        "wires": order.indices(op.wires),
                        "dt": op.hyperparameters["dt"],
                    }
                )
                blocks[k] = (values, slots)
            else:
                ops.append(_gate(op, order, params[k : k + len(op.data)]))
            k += len(op.data)
        circuit: dict[str, Any] = {
            "wires": len(order),
            "ops": ops,
            "measurements": [_measurement(mp, order) for mp in tape.measurements],
        }
        if trainable is not None:
            circuit["trainable"] = list(trainable)
        gates = [i for i in sorted(chosen) if i not in blocks]
        trained = [i for i in sorted(chosen) if i in blocks]
        spans = {}
        width = 0
        for i in gates + trained:  # the columns: gate angles, then blocks' slots (contracts §10)
            size = int(blocks[i][1].numel()) if i in blocks else 1
            spans[i] = (width, width + size)
            width += size
        text = _canonical.encode(circuit)
        settings = {
            "emulator": emulator_options(self._emulator, self._session._target(self._emulator)),
            "spec": self._spec_digest,
        }
        keyed = text + _canonical.encode(settings)
        key = hashlib.sha256(keyed.encode("utf-8")).hexdigest()
        shapes = [_shape(mp, order) for mp in tape.measurements]
        slots_of = {i: blocks[i] for i in trained}
        size = len(text.encode("utf-8"))
        return _Built(circuit, size, key, shapes, sorted(chosen), spans, width, slots_of)

    def _schedule(self, op: RydbergEvolution, values: torch.Tensor) -> Schedule:
        """A block's schedule at these values, targeted and checked as the local device's
        `_block` does before it runs one."""
        program = self._program(op)
        _check_limits(op, values)
        schedule = _targeted(program, list(values.unbind()))
        if schedule.batch_size != 1:
            raise FormatError(
                f"drive_fn returned a schedule of {schedule.batch_size} batch rows; a block's "
                "drive must not add a batch of its own (broadcast its params instead)"
            )
        return schedule

    def _derivatives(
        self, circuits: Sequence[Any]
    ) -> list[tuple[_Built, list[npt.NDArray[np.float64]]] | None]:
        """Each tape's built circuit (for a backward pass) and cached Jacobian, None for a tape
        without trainable parameters. The ones the cache doesn't hold come from one job."""
        found: list[tuple[_Built, list[npt.NDArray[np.float64]]] | None] = []
        missed: list[tuple[int, _Built]] = []
        with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
            for tape in circuits:
                trainable = self._trainable(tape)
                if not trainable:
                    found.append(None)
                    continue
                built = self._built(tape, trainable, attach=True)
                entry = self._cache.get(built.key)
                if entry is None:
                    missed.append((len(found), built))
                    found.append((built, []))
                else:
                    entry.consumed = True
                    found.append((built, entry.jacobian))
        if missed:
            log.info(
                "no cached Jacobian for %d of %d tape(s) (their forward pass ran elsewhere, or "
                "the cache let them go): one more job, for their Jacobian",
                len(missed),
                len(circuits),
            )
            _, derivatives = self._run([built for _, built in missed], True)
            for (i, built), jacobian in zip(missed, derivatives or [], strict=True):
                found[i] = (built, jacobian)
                self._store(built.key, jacobian, consumed=True)  # for the next vjp of a jacobian
        return found

    def _store(
        self, key: str, jacobian: list[npt.NDArray[np.float64]], *, consumed: bool = False
    ) -> None:
        self._cache.pop(key, None)
        self._cache[key] = _Entry(jacobian, consumed)
        while len(self._cache) > CACHED_TAPES:
            dropped, _ = self._cache.popitem(last=False)
            log.debug("cache full: dropped the Jacobian of tape %s", dropped[:12])

    def _forget_consumed(self) -> None:
        """Free the Jacobians a backward pass used. They stay until the next forward pass:
        autograd's qml.jacobian asks for one vjp per output of the same tapes."""
        for key in [k for k, entry in self._cache.items() if entry.consumed]:
            del self._cache[key]


# --- the compile pipeline ---------------------------------------------------------------------


def _no_shots_tape(tape: Any) -> tuple[Sequence[Any], Any]:
    if tape.shots:
        raise DeviceError(SHOTS)
    return (tape,), _first


def _untrained_tape(tape: Any, *, gradient: Any) -> tuple[Sequence[Any], Any]:
    """With the device's gradient, every parameter no gradient will be taken of (the local
    device's rule, `_differentiated`: torch under no_grad, a plain autograd call, the numpy
    interface) becomes a constant, so the tape's trainable parameters are only those a
    backward pass will ask for. PennyLane runs this before its interface boundary."""
    if gradient != "device":
        return (tape,), _first
    params = tape.get_parameters(trainable_only=False)
    traced = any(_boxed(p) for p in params)
    kept = [i for i, p in enumerate(params) if _differentiated(p, gradient, traced)]
    if len(kept) == len(params):
        return (tape,), _first
    values = [p if i in kept else np.asarray(qml.math.to_numpy(p)) for i, p in enumerate(params)]
    constant = tape.bind_new_parameters(values, list(range(len(params))))
    constant.trainable_params = kept
    return (constant,), _first


_no_shots = transform(_no_shots_tape)
_untrained = transform(_untrained_tape)


# --- a tape as data ---------------------------------------------------------------------------


def _gate(op: Any, order: Any, params: Sequence[Any]) -> dict[str, Any]:
    angles = []
    for param in params:
        angle = float(np.asarray(qml.math.to_numpy(param), dtype=np.float64))
        if not math.isfinite(angle):
            raise DeviceError(
                f"{op.name} with the angle {angle} is not supported on {NAME}: a job carries "
                "finite numbers only"
            )
        angles.append(angle)
    return {"gate": op.name, "wires": order.indices(op.wires), "params": angles}


def _measurement(mp: Any, order: Any) -> dict[str, Any]:
    kind = type(mp).__name__
    if kind == "ProbabilityMP":
        if mp.obs is not None:
            return {"kind": "probs", "observable": _tree(mp.obs, order)}
        return {"kind": "probs", "wires": order.indices(mp.wires or order)}
    return {
        "kind": "expval" if kind == "ExpectationMP" else "var",
        "observable": _tree(mp.obs, order),
    }


def _tree(obs: Any, order: Any) -> dict[str, Any]:
    """An observable as the job's tree, within its size limits."""
    tree, nodes, depth = _observable(obs, order)
    if nodes > _jobs.MAX_OBSERVABLE_NODES or depth > _jobs.MAX_OBSERVABLE_DEPTH:
        raise DeviceError(
            f"an observable of {nodes} terms and factors, {depth} levels deep, is not supported "
            f"on {NAME}: a job's observable has at most {_jobs.MAX_OBSERVABLE_NODES} and "
            f"{_jobs.MAX_OBSERVABLE_DEPTH}; fix: measure it in parts (several expvals)"
        )
    return tree


def _observable(obs: Any, order: Any) -> tuple[dict[str, Any], int, int]:
    """(tree, nodes, depth), the structure kept as it is (the executor's rules, on the box)."""
    if isinstance(obs, qml.ops.SProd):
        scalar = complex(np.asarray(qml.math.to_numpy(obs.scalar)))
        if scalar.imag != 0 or not math.isfinite(scalar.real):
            raise DeviceError(
                f"observable {obs!r} is not supported on {NAME}: a job's scalar factors are "
                "real and finite"
            )
        base, nodes, depth = _observable(obs.base, order)
        return {"sprod": {"scalar": scalar.real, "base": base}}, nodes + 1, depth + 1
    if isinstance(obs, qml.ops.Sum | qml.ops.Prod):
        parts = [_observable(o, order) for o in obs.operands]
        key = "sum" if isinstance(obs, qml.ops.Sum) else "prod"
        nodes = 1 + sum(p[1] for p in parts)
        return {key: [p[0] for p in parts]}, nodes, 1 + max(p[2] for p in parts)
    wires = order.indices(obs.wires)
    if obs.name in ("PauliX", "PauliY", "PauliZ", "Identity"):
        return {"name": obs.name, "wires": wires}, 1, 1
    if isinstance(obs, BasisStateProjector):
        bits = np.asarray(qml.math.to_numpy(obs.data[0])).reshape(-1)
        return {"name": "Projector", "wires": wires, "basis_state": [int(b) for b in bits]}, 1, 1
    raise DeviceError(
        f"observable {obs!r} is not supported on {NAME}: it measures PauliX, PauliY, PauliZ, "
        "Identity and Projector onto a basis state, and their products, sums and real "
        "multiples (a Projector onto a state vector isn't carried by a job)"
    )


# --- reading the answer -----------------------------------------------------------------------


def _bad(message: str) -> RemoteError:
    return RemoteError(f"the box's result doesn't fit the job: {message}", code="bad_response")


def _array(found: NDArray, shape: tuple[int, ...], what: str) -> npt.NDArray[np.float64]:
    values = _ndarray.decode(found.model_dump())
    if found.dtype != "f8" or tuple(values.shape) != shape:
        raise _bad(f"{what} is {found.dtype} {list(values.shape)}, not f8 {list(shape)}")
    return np.asarray(values, dtype=np.float64)


def _decoded(
    answer: dict[str, Any], built: Sequence[_Built], jacobian: bool
) -> tuple[list[list[npt.NDArray[np.float64]]], list[list[npt.NDArray[np.float64]]] | None]:
    result = _jobs.result(answer)
    for text in result.warnings:
        warnings.warn(f"the box warned: {text}", UserWarning, stacklevel=6)
    outputs = result.outputs.circuits
    if outputs is None or len(outputs) != len(built):
        raise _bad(f"{len(outputs or [])} circuits came back for {len(built)}")
    values = []
    for i, (one, found) in enumerate(zip(built, outputs, strict=True)):
        if len(found.measurements) != len(one.shapes):
            raise _bad(
                f"circuit {i} has {len(found.measurements)} measurements, not {len(one.shapes)}"
            )
        values.append(
            [
                _array(a, shape, f"circuit {i}'s measurement {j}")
                for j, (a, shape) in enumerate(zip(found.measurements, one.shapes, strict=True))
            ]
        )
    if not jacobian:
        return values, None
    derivatives = result.derivatives
    if not isinstance(derivatives, JacobianValues) or derivatives.circuits is None:
        raise _bad("no Jacobian came back")
    if len(derivatives.circuits) != len(built):
        raise _bad(f"{len(derivatives.circuits)} Jacobians came back for {len(built)} circuits")
    jacobians = []
    for i, (one, found_j) in enumerate(zip(built, derivatives.circuits, strict=True)):
        if found_j.parameters != one.width or len(found_j.measurements) != len(one.shapes):
            raise _bad(
                f"circuit {i}'s Jacobian has {found_j.parameters} columns and "
                f"{len(found_j.measurements)} measurements, not {one.width} and {len(one.shapes)}"
            )
        jacobians.append(
            [
                _array(a, (*shape, one.width), f"circuit {i}'s Jacobian {j}")
                for j, (a, shape) in enumerate(zip(found_j.measurements, one.shapes, strict=True))
            ]
        )
    return values, jacobians


def _pullback(
    built: _Built, jacobian: Sequence[npt.NDArray[np.float64]], weights: torch.Tensor
) -> list[torch.Tensor]:
    """∂(Σ_j weights[r, j]·output_j)/∂ each trainable parameter, [rows, *shape], from the
    Jacobian: a gate angle's column, a block's slots chained through its drive_fn."""
    matrix = torch.cat(
        [
            torch.from_numpy(np.ascontiguousarray(j)).reshape(math.prod(j.shape[:-1]), built.width)
            for j in jacobian
        ]
    )
    total = weights.to(F64) @ matrix
    out = []
    with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
        for i in built.trainable:
            start, stop = built.columns[i]
            if i not in built.slots:
                out.append(total[:, start])
                continue
            values, slots = built.slots[i]
            rows = []
            for row in total[:, start:stop]:
                grad = None
                if slots.requires_grad:  # not when the drive doesn't depend on the values
                    (grad,) = torch.autograd.grad(
                        (slots * row).sum(), [values], retain_graph=True, allow_unused=True
                    )
                rows.append(torch.zeros_like(values) if grad is None else grad)
            out.append(torch.stack(rows).detach())
    return out
