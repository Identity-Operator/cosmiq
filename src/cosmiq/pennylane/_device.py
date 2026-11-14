"""EmulatorDevice, "cosmiq.emulator" (Stage 3 WP5, agent B; plan §2.2, §4.2, M1, M6, m3): the
cosmiq emulator as a PennyLane device, on the Device API of PennyLane 0.45.

    dev = qml.device("cosmiq.emulator", wires=4)             # target="cosmiq-ref-1"

    @qml.qnode(dev, interface="torch", diff_method="device", device_vjp=True)
    def circuit(theta):
        qml.Hadamard(wires=0)
        RydbergEvolution(theta, register=register, drive_fn=drive, names=names, wires=range(4))
        return [qml.expval(qml.Projector([1], wires=w)) for w in range(4)]

A tape runs on one state vector from |g…g⟩ (`_executor`). Gradients are the device's own:
- **analytic mode:** cosmiq's adjoint, through one torch graph per tape: `compute_vjp`, and
  `compute_derivatives` for every output from one run of the tape (a reverse pass each);
- **shot mode:** SPSA (`cosmiq.gradients.spsa`), with `samples` and `step` from the QNode's
  `gradient_kwargs`, its directions and shots drawn from the device's `seed`.

`setup_execution_config` sets the configuration table of docs/dev/stage-3.md (plan M1), with
one change: with shots too, `use_device_jacobian_product` is what the QNode asks. A block's
parameter is a vector, and PennyLane can only contract a Jacobian of scalar parameters, so a
trainable block always needs the device's VJP (`device_vjp=True`); the compile pipeline
refuses the paths that would fail or give a wrong gradient. Everything the device can't do is
refused with a DeviceError that says "not supported".
"""

import collections
import dataclasses
import math
import numbers
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pennylane as qml
import torch
from pennylane.devices import Device, ExecutionConfig
from pennylane.devices.capabilities import observable_stopping_condition_factory
from pennylane.devices.modifiers import simulator_tracking, single_tape_support
from pennylane.devices.preprocess import decompose, validate_device_wires
from pennylane.exceptions import DeviceError
from pennylane.transforms import broadcast_expand, split_to_single_terms
from pennylane.transforms.core import CompilePipeline, Transform, transform

from cosmiq._errors import CapabilityError, ConstraintError, FormatError, refuse
from cosmiq._program import AnalogProgram
from cosmiq._register import Register
from cosmiq._schedule import Schedule
from cosmiq.devices import get
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import Emulator
from cosmiq.pennylane import _executor
from cosmiq.pennylane._operation import DriveFn, RydbergEvolution

NAME = "cosmiq.emulator"
INTERFACES = ("auto", "numpy", "autograd", "torch")
"""The ML interfaces the device works with (D38); jax and tf are refused."""
GRADIENT_KWARGS = ("samples", "step")
"""What `gradient_kwargs` may set: cosmiq.gradients.spsa's settings, used in shot mode."""
CACHED_BLOCKS = 32
"""Targeted block programs kept per device (a closure made per call is a new key)."""


class _Block(AnalogProgram):
    """A RydbergEvolution's schedule as a program whose inputs are its values, so targeting
    (rounding, the device check, naming the value behind a broken rule) is `to_target`'s."""

    def __init__(self, register: Register, drive_fn: DriveFn, names: tuple[str, ...]) -> None:
        super().__init__(register)
        self._fn = drive_fn
        self._names = names

    def drive(self, *values: Any) -> Any:
        return self._fn(dict(zip(self._names, values, strict=True)))

    def _input_names(self, count: int) -> list[str]:
        return list(self._names[:count])


class _Cotangents(tuple[npt.NDArray[np.float64], ...]):
    """One tape's VJP: an array per trainable parameter, shaped like it. PennyLane's torch
    interface calls np.squeeze on it, which fails for arrays of different shapes (a gate's
    angle beside a block's vector), so it converts to an object array instead."""

    def __array__(self, dtype: Any = None, copy: Any = None) -> npt.NDArray[np.object_]:
        out = np.empty(len(self), dtype=object)
        for i, value in enumerate(self):
            out[i] = value
        return out


@simulator_tracking
@single_tape_support
class EmulatorDevice(Device):
    """cosmiq's emulator as a PennyLane device: RydbergEvolution blocks between ideal
    single-qubit gates, on one state vector (docs/pennylane.md).

    - `wires`: the atoms, in register order (a block's wires must be these, in order);
    - `shots`: deprecated here, as on every PennyLane device: give the QNode its shots;
    - `target`: the device whose rounding, limits and C6 every block gets ("cosmiq-ref-1");
    - `seed`: the root of every shot and SPSA direction; None draws one;
    - `emulator`: the torch device and precision, `Emulator(device="cuda")`; `Emulator()`
      by default. v0.1 runs noise-free.
    """

    config_filepath = str(Path(__file__).with_name("emulator.toml"))
    _settings = "wires, target, seed and emulator"
    """What the constructor takes, for the error that refuses device options."""

    def __init__(
        self,
        wires: Any = None,
        shots: Any = None,
        *,
        target: str | DeviceSpec = "cosmiq-ref-1",
        seed: int | None = None,
        emulator: Emulator | None = None,
    ) -> None:
        super().__init__(wires=wires, shots=shots)
        self._spec = _spec(target)
        self._emulator = _emulator(emulator)
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0
        ):
            raise FormatError(f"seed must be a whole number >= 0, not {seed!r}")
        self._rng = np.random.default_rng(seed)
        self._blocks: collections.OrderedDict[tuple[Any, ...], _Block] = collections.OrderedDict()

    @property
    def name(self) -> str:
        return NAME

    @property
    def target(self) -> DeviceSpec:
        """The device every block is targeted at."""
        return self._spec

    @property
    def emulator(self) -> Emulator:
        return self._emulator

    # --- configuration --------------------------------------------------------------------

    def supports_derivatives(
        self, execution_config: ExecutionConfig | None = None, circuit: Any = None
    ) -> bool:
        """Device gradients: "device" (or "best"), first order, analytic or with shots."""
        if execution_config is None:
            return True
        return bool(
            execution_config.gradient_method in ("device", "best")
            and execution_config.derivative_order == 1
        )

    def supports_vjp(
        self, execution_config: ExecutionConfig | None = None, circuit: Any = None
    ) -> bool:
        return self.supports_derivatives(execution_config, circuit)

    def setup_execution_config(
        self, config: ExecutionConfig | None = None, circuit: Any = None
    ) -> ExecutionConfig:
        """The configuration table (docs/dev/stage-3.md): "device" and "best" become the
        device's own gradient, its VJP as the QNode asks, analytic or with shots; PennyLane's
        gradient transforms run on executions."""
        config = config or ExecutionConfig()
        interface = getattr(config.interface, "value", config.interface)
        if interface not in INTERFACES:
            raise DeviceError(
                f"the {interface!r} interface is not supported on {self.name}: it works with torch "
                "and autograd (PennyLane's numpy); fix: interface='torch' or 'autograd'"
            )
        if config.device_options:
            raise DeviceError(
                f"device options {sorted(config.device_options)} are not supported on "
                f"{self.name}; it takes {self._settings} on its constructor"
            )
        updated: dict[str, Any] = {"convert_to_numpy": True}
        method = config.gradient_method
        if method in ("device", "best"):
            unknown = sorted(set(config.gradient_keyword_arguments) - set(GRADIENT_KWARGS))
            if unknown:
                raise DeviceError(
                    f"gradient_kwargs {unknown} are not supported on {self.name}; with shots its "
                    f"SPSA takes {' and '.join(GRADIENT_KWARGS)} (cosmiq.gradients.spsa), and "
                    "the device's seed= seeds it"
                )
            updated.update(
                gradient_method="device",
                use_device_gradient=True,
                use_device_jacobian_product=bool(config.use_device_jacobian_product),
                grad_on_execution=False,
            )
        elif method is not None:
            updated.update(use_device_gradient=False, use_device_jacobian_product=False)
        return dataclasses.replace(config, **updated)

    def preprocess_transforms(
        self, execution_config: ExecutionConfig | None = None
    ) -> CompilePipeline:
        config = execution_config or ExecutionConfig()
        program = self._checks(config)
        program.add_transform(_split_sampled)
        program.add_transform(broadcast_expand)
        return program

    def _checks(
        self, config: ExecutionConfig, program: CompilePipeline | None = None
    ) -> CompilePipeline:
        """The pipeline's checks and decomposition, which every cosmiq device shares (added to
        `program`, if given): its wires, `_validate`, the decomposition into the gates, and
        `_gates_only`."""
        capabilities = self.capabilities
        program = CompilePipeline() if program is None else program
        program.add_transform(validate_device_wires, self.wires, name=self.name)
        program.add_transform(
            _validate,
            wires=self.wires,
            gradient=config.gradient_method,
            device_vjp=bool(config.use_device_jacobian_product),
            observables=observable_stopping_condition_factory(capabilities),
            detached=self._emulator.options.gradient == "none",
            name=self.name,
        )
        program.add_transform(
            decompose,
            stopping_condition=lambda op: _stops(op, capabilities),
            skip_initial_state_prep=False,
            name=self.name,
        )
        program.add_transform(
            _gates_only, supported=capabilities.supports_operation, name=self.name
        )
        return program

    # --- execution ------------------------------------------------------------------------

    def execute(self, circuits: Any, execution_config: ExecutionConfig | None = None) -> Any:
        return tuple(self._result(tape, self._values(tape)) for tape in circuits)

    def compute_vjp(
        self, circuits: Any, cotangents: Any, execution_config: ExecutionConfig | None = None
    ) -> Any:
        """Per tape, ∂(Σ dy·result)/∂ each trainable parameter, shaped like that parameter."""
        config = execution_config or ExecutionConfig()
        out = []
        for tape, dy in zip(circuits, cotangents, strict=True):
            trainable = self._trainable(tape)
            weights = torch.tensor(_flat(dy), dtype=torch.float64)
            if not trainable:
                out.append(_Cotangents())
            elif tape.shots:
                flat = weights @ self._spsa(tape, trainable, config)
                out.append(_Cotangents(_split(flat, self._shapes(tape, trainable))))
            else:
                grads = self._pullback(tape, trainable, weights[None])
                out.append(_Cotangents(g[0].numpy() for g in grads))
        return tuple(out)

    def compute_derivatives(
        self, circuits: Any, execution_config: ExecutionConfig | None = None
    ) -> Any:
        """Per tape, the Jacobian in PennyLane's layout ([measurement][parameter], each
        output-shape + parameter-shape, single entries unwrapped). Analytic mode runs the tape
        once for every output, then takes a reverse pass per output through the kept graph."""
        config = execution_config or ExecutionConfig()
        out = []
        for tape in circuits:
            trainable = self._trainable(tape)
            columns: list[npt.NDArray[np.float64]] = []
            if trainable and tape.shots:
                jacobian = self._spsa(tape, trainable, config)
                shapes = self._shapes(tape, trainable)
                sizes = [int(np.prod(s, dtype=int)) for s in shapes]
                parts = torch.split(jacobian, sizes, dim=1)
                columns = [p.reshape(-1, *s).numpy() for p, s in zip(parts, shapes, strict=True)]
            elif trainable:
                size = sum(_size(mp, self._order(tape)) for mp in tape.measurements)
                grads = self._pullback(tape, trainable, torch.eye(size, dtype=torch.float64))
                columns = [g.numpy() for g in grads]
            out.append(self._layout(tape, columns))
        return tuple(out)

    # --- the pieces -----------------------------------------------------------------------

    def _order(self, tape: Any) -> Any:
        """The atoms, in state order: the device's wires; without them, the blocks' (they
        all agree), or the tape's."""
        if self.wires is not None:
            return self.wires
        for op in tape.operations:
            if isinstance(op, RydbergEvolution):
                return op.wires
        return tape.wires

    def _values(self, tape: Any, trainable: Sequence[int] = ()) -> list[torch.Tensor]:
        """Each operation parameter as a float64 tensor with one row first ([1] for an angle,
        [1, P] for a block); the trainable ones require grad."""
        params = tape.get_parameters(trainable_only=False, operations_only=True)
        out = []
        for i, p in enumerate(params):
            value = torch.tensor(np.asarray(qml.math.to_numpy(p), dtype=np.float64))[None]
            if i in trainable:
                value.requires_grad_(True)
            out.append(value)
        return out

    def _state(self, tape: Any, values: Sequence[torch.Tensor]) -> torch.Tensor:
        return _executor.evolve(
            tape, values, self._order(tape), self._block, device=self._emulator.device
        )

    def _result(self, tape: Any, values: Sequence[torch.Tensor]) -> Any:
        """One tape's results, in PennyLane's layout (shot bins, then measurements)."""
        order = self._order(tape)
        with torch.no_grad():
            state = self._state(tape, values)
            if tape.shots:
                bins = _executor.sampled(tape, state, order, self._rng)
            else:
                bins = [
                    [_executor.exact(mp, state, order)[0].cpu().numpy() for mp in tape.measurements]
                ]
        results = [row[0] if len(row) == 1 else tuple(row) for row in bins]
        return tuple(results) if tape.shots.has_partitioned_shots else results[0]

    def _block(
        self, op: RydbergEvolution, state: torch.Tensor, values: torch.Tensor
    ) -> torch.Tensor:
        """Run one block on the current state: its schedule targeted at the device (as
        to_target does), then `Emulator.run(..., initial=state, keep_state=True)`."""
        program = self._program(op)
        _check_limits(op, values[0])
        schedule = _targeted(program, list(values[0].unbind()))  # 0-d values, by name
        if schedule.batch_size != 1:
            raise FormatError(
                f"drive_fn returned a schedule of {schedule.batch_size} batch rows; a block's "
                "drive must not add a batch of its own (broadcast its params instead)"
            )
        result = self._emulator.run(
            schedule,
            spec=self._spec,
            dt=op.hyperparameters["dt"],
            initial=state,
            keep_state=True,
        )
        out = cast(torch.Tensor, result.state)  # kept: keep_state=True
        carried = state.requires_grad or any(
            channel.values.requires_grad for channel in schedule.channels.values()
        )
        if torch.is_grad_enabled() and carried and not out.requires_grad:
            raise DeviceError(
                f"the emulator returned this block's state without its gradient (its gradient "
                f"is {self._emulator.options.gradient!r}), so every gradient through the block "
                "would be 0: that is not supported; fix: an Emulator whose gradient isn't "
                "'none'"
            )
        return out

    def _program(self, op: RydbergEvolution) -> _Block:
        """The block's program, targeted once (its register checked as to_target checks it)."""
        h = op.hyperparameters
        key = (h["register"], h["drive_fn"], h["names"])
        program = self._blocks.pop(key, None)
        if program is None:
            program = _Block(h["register"], h["drive_fn"], h["names"]).to_target(self._spec)
        self._blocks[key] = program
        while len(self._blocks) > CACHED_BLOCKS:
            self._blocks.popitem(last=False)
        return program

    def _trainable(self, tape: Any) -> list[int]:
        """The trainable parameters (operation parameters only), for a tape whose outputs
        have exact values."""
        count = len(tape.get_parameters(trainable_only=False, operations_only=True))
        trainable = list(tape.trainable_params)
        if any(i >= count for i in trainable):
            raise DeviceError(
                f"trainable observable parameters are not supported on {self.name}; fix: make the "
                "observable's data constant (a plain list or numpy array)"
            )
        if trainable and any(type(mp).__name__ not in _executor.EXACT for mp in tape.measurements):
            raise DeviceError(
                f"gradients of qml.sample and qml.counts are not supported on {self.name}; fix: "
                "differentiate expval, var or probs"
            )
        return trainable

    def _shapes(self, tape: Any, trainable: Sequence[int]) -> list[tuple[int, ...]]:
        params = tape.get_parameters(trainable_only=False, operations_only=True)
        return [tuple(np.shape(qml.math.to_numpy(params[i]))) for i in trainable]

    def _pullback(
        self, tape: Any, trainable: Sequence[int], weights: torch.Tensor
    ) -> list[torch.Tensor]:
        """∂(Σ_j weights[r, j]·output_j)/∂parameter for each row r of `weights`, [rows,
        *shape] per trainable parameter: the tape runs once, as one torch graph, then each row
        is a reverse pass through it (the emulator's adjoint for the blocks)."""
        order = self._order(tape)
        values = self._values(tape, trainable)
        leaves = [values[i] for i in trainable]
        rows: list[list[torch.Tensor]] = []
        with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
            state = self._state(tape, values)
            flat = torch.cat(
                [_executor.exact(mp, state, order)[0].reshape(-1) for mp in tape.measurements]
            )
            for r, row in enumerate(weights.to(flat.device)):
                total = (flat * row).sum()
                grads: Sequence[torch.Tensor | None] = [None] * len(leaves)
                if total.requires_grad:  # not when no trainable value reaches an output
                    keep = r < len(weights) - 1
                    grads = torch.autograd.grad(total, leaves, retain_graph=keep, allow_unused=True)
                rows.append(
                    [
                        (torch.zeros_like(leaf) if g is None else g)[0].detach().cpu()
                        for leaf, g in zip(leaves, grads, strict=True)
                    ]
                )
        return [torch.stack([row[k] for row in rows]) for k in range(len(leaves))]

    def _spsa(self, tape: Any, trainable: Sequence[int], config: ExecutionConfig) -> torch.Tensor:
        """The SPSA Jacobian of a shot-mode tape, [outputs, P] float64 for the trainable
        parameters flattened in order (cosmiq.gradients.spsa)."""
        from cosmiq import gradients  # lazily: the device imports without it

        values = self._values(tape)
        sizes = [values[i][0].numel() for i in trainable]

        def fn(theta: torch.Tensor) -> torch.Tensor:
            shifted = list(values)
            for i, piece in zip(trainable, torch.split(theta, sizes), strict=True):
                shifted[i] = piece.reshape(values[i].shape).to(torch.float64)
            return torch.tensor(_flat(self._result(tape, shifted)), dtype=torch.float64)

        theta = torch.cat([values[i].reshape(-1) for i in trainable])
        settings: dict[str, Any] = {
            k: v for k, v in config.gradient_keyword_arguments.items() if k in GRADIENT_KWARGS
        }
        low, high = _limits(tape, trainable, sizes)
        if bool(torch.isfinite(low).any() | torch.isfinite(high).any()):
            settings.update(low=low, high=high)  # a step can't leave a clamp-mode value's range
        seed = int(self._rng.integers(2**62))
        estimate = gradients.spsa(fn, theta.detach(), seed=seed, **settings)
        value: torch.Tensor = estimate.value.reshape(-1, len(theta)).to(torch.float64)
        return value

    def _layout(self, tape: Any, columns: Sequence[npt.NDArray[np.float64]]) -> Any:
        """PennyLane's Jacobian layout from one [outputs, *parameter shape] array per
        trainable parameter."""
        order = self._order(tape)
        bins = list(tape.shots.bins()) if tape.shots.has_partitioned_shots else [None]
        per_bin = []
        start = 0
        for _ in bins:
            rows = []
            for mp in tape.measurements:
                shape = _shape(mp, order)
                stop = start + int(np.prod(shape, dtype=int))
                rows.append([c[start:stop].reshape((*shape, *c.shape[1:])) for c in columns])
                start = stop
            entries = [row[0] if len(row) == 1 else tuple(row) for row in rows]
            per_bin.append(entries[0] if len(entries) == 1 else tuple(entries))
        return tuple(per_bin) if tape.shots.has_partitioned_shots else per_bin[0]


# --- the compile pipeline ---------------------------------------------------------------------


def _validate_tape(
    tape: Any,
    *,
    wires: Any,
    gradient: Any,
    device_vjp: bool,
    observables: Any,
    detached: bool,
    name: str = NAME,
) -> tuple[Sequence[Any], Any]:
    """Refuse what the device can't run, before anything is decomposed (plan M6): mid-circuit
    measurements, noise, unsupported measurements and observables, blocks on the wrong
    wires, and gradients the device can't give: a block's, other than through its VJP, and
    any exact one through a block when the emulator keeps no gradient (`detached`)."""
    traced = any(_boxed(p) for p in tape.get_parameters(trainable_only=False))
    order = None
    blocks = differentiated = False
    for op in tape.operations:
        differentiated |= any(_differentiated(d, gradient, traced) for d in op.data)
        if isinstance(op, qml.ops.MidMeasure | qml.ops.PauliMeasure | qml.ops.Conditional):
            raise DeviceError(
                f"mid-circuit measurements are not supported on {name}: an analog device reads "
                "every atom once, at the end; fix: measure at the end of the circuit"
            )
        if isinstance(op, qml.operation.Channel):
            raise DeviceError(
                f"{op.name} is a noise channel, and noise is not supported on {name}: v0.1 is "
                "noise-free; fix: drop the channel"
            )
        if isinstance(op, RydbergEvolution):
            blocks = True
            order = _check_block(op, wires, order, tape)
            if _differentiated(op.data[0], gradient, traced):
                _check_gradient(gradient, device_vjp)
    if detached and blocks and differentiated and gradient == "device" and not tape.shots:
        raise DeviceError(
            "exact gradients through RydbergEvolution are not supported with an "
            "Emulator(gradient='none'): it keeps no gradient, so they would all be 0; fix: an "
            "Emulator with gradient 'auto', 'adjoint' or 'checkpoint' (or shots, for SPSA)"
        )
    for mp in tape.measurements:
        check_measurement(mp, bool(tape.shots), observables, name)
    return (tape,), _first


def _check_block(op: RydbergEvolution, wires: Any, order: Any, tape: Any) -> Any:
    expected = wires if wires is not None else (order if order is not None else op.wires)
    if op.wires != expected:
        raise DeviceError(
            f"RydbergEvolution on wires {op.wires.tolist()} is not supported here: wire i is "
            f"atom i, so a block's wires must be the device's, in order "
            f"({expected.tolist()}); fix: wires={expected.tolist()}"
        )
    if wires is None and not set(tape.wires) <= set(op.wires):
        extra = sorted(set(tape.wires) - set(op.wires), key=str)
        raise DeviceError(
            f"wires {extra} are not atoms of this tape's blocks, which is not supported: "
            "every wire is an atom of the register; fix: give the device wires="
        )
    return expected


def _differentiated(value: Any, gradient: Any, traced: bool) -> bool:
    """Whether PennyLane will ask for this value's gradient.

    - torch: a tensor that requires grad. With the device's gradient, this check runs before
      PennyLane's torch boundary, so torch's grad mode counts too (a forward pass under
      torch.no_grad() takes no gradient). PennyLane's gradient transforms run it inside the
      boundary, where grad mode is always off, so there requiring grad is enough.
    - autograd: a box, which exists only while qml.grad or qml.jacobian traces the call; and,
      while one traces (`traced`), every PennyLane numpy array that requires grad (its
      default), which PennyLane differentiates too. A call that nothing traces takes none."""
    if isinstance(value, torch.Tensor):
        return value.requires_grad and (isinstance(gradient, Transform) or torch.is_grad_enabled())
    if isinstance(value, np.ndarray):
        return traced and bool(getattr(value, "requires_grad", False))
    return bool(qml.math.requires_grad(value))


def _boxed(value: Any) -> bool:
    """An autograd box: qml.grad or qml.jacobian is tracing this value."""
    return not isinstance(value, np.ndarray) and qml.math.get_interface(value) == "autograd"


def _check_gradient(gradient: Any, device_vjp: bool) -> None:
    """A trainable block's gradient must be the device's, through its VJP (plan M1, D5)."""
    fix = "fix: qml.qnode(..., diff_method='device', device_vjp=True)"
    if isinstance(gradient, Transform):
        if gradient is qml.gradients.param_shift:
            raise DeviceError(
                f"parameter-shift on RydbergEvolution is not supported: an analog block has no "
                f"shift rule (D5), and PennyLane would fall back to its finite differences; {fix}"
            )
        raise DeviceError(
            f"diff_method={gradient.__name__!r} on RydbergEvolution is not supported: "
            "PennyLane's gradient transforms shift a parameter as one number, and a block's is "
            f"a vector, so they'd give a wrong gradient; {fix} (exact, or SPSA with shots)"
        )
    if gradient == "device" and not device_vjp:
        raise DeviceError(
            "diff_method='device' without device_vjp=True is not supported for a trainable "
            "RydbergEvolution: PennyLane can't contract a Jacobian with a vector parameter, so "
            f"the device gives the vector-Jacobian product itself; {fix}"
        )


def check_measurement(mp: Any, shots: bool, observables: Any, name: str = NAME) -> None:
    """Refuse a measurement the device can't make, or an observable it can't measure (also
    a box's check of a remote circuit's measurements, `_circuits`)."""
    kind = type(mp).__name__
    allowed = _executor.SAMPLED if shots else _executor.EXACT
    if kind not in allowed:
        if kind in _executor.SAMPLED:
            raise DeviceError(
                f"{mp} is not supported without shots on {name}; fix: give the QNode shots "
                "(qml.set_shots), or measure expval, var or probs"
            )
        raise DeviceError(
            f"measurement {mp} is not supported on {name}; it measures expval, var, probs, "
            "sample and counts"
        )
    obs = mp.obs
    if obs is None:
        return
    if not observables(obs):
        raise DeviceError(
            f"observable {obs!r} is not supported on {name}; it measures PauliX, PauliY, "
            "PauliZ, Identity and Projector, and their products and sums (nᵢ = "
            "qml.Projector([1], wires=i))"
        )
    if kind != "ExpectationMP":
        if isinstance(obs, qml.ops.SProd | qml.ops.Prod):
            obs = obs.simplify()
        if isinstance(obs, qml.ops.Sum):
            short = {"VarianceMP": "var", "ProbabilityMP": "probs"}.get(kind, kind[:-2].lower())
            raise DeviceError(
                f"{short} of a sum of observables is not supported on {name}; fix: measure each "
                "term, or the sum's expval"
            )


def _stops(op: Any, capabilities: Any) -> bool:
    """Decomposition stops at what the device runs, and at multi-qubit gates (refused next,
    by name, instead of decomposing into each other forever)."""
    return bool(capabilities.supports_operation(op.name)) or (
        len(op.wires) > 1 and bool(op.has_matrix)
    )


def _gates_only_tape(tape: Any, *, supported: Any, name: str = NAME) -> tuple[Sequence[Any], Any]:
    for op in tape.operations:
        if not supported(op.name):
            raise DeviceError(
                f"{op.name} on wires {op.wires.tolist()} is not supported on {name}: it runs "
                f"the single-qubit gates {', '.join(_executor.GATES)} and RydbergEvolution; "
                "atoms interact only through a block's drive, so multi-qubit gates are not "
                "supported"
            )
    return (tape,), _first


def _first(results: Sequence[Any]) -> Any:
    return results[0]


def _split_sampled_tape(tape: Any) -> tuple[Sequence[Any], Any]:
    """With shots, sums are split into their terms (`split_to_single_terms`): each term is
    sampled in its own basis. Analytically the executor measures a sum whole, in float64:
    PennyLane's recombination of the terms casts their coefficients to the interface's
    default dtype (float32 under torch), which lost about 7 digits on an expval returned
    alone."""
    if tape.shots:
        batch: tuple[Sequence[Any], Any] = split_to_single_terms(tape)
        return batch
    return (tape,), _first


_validate = transform(_validate_tape)
_gates_only = transform(_gates_only_tape)
_split_sampled = transform(_split_sampled_tape)


# --- helpers ----------------------------------------------------------------------------------


def _spec(target: object) -> DeviceSpec:
    if isinstance(target, DeviceSpec):
        spec = target
    elif isinstance(target, str):
        try:
            spec = get(target)
        except KeyError as error:
            raise FormatError(f"{error.args[0]}; or pass a DeviceSpec") from None
    else:
        raise TypeError(f"target is a device id or a DeviceSpec, not {type(target).__name__}")
    if spec.geometry.requires_layout:
        raise CapabilityError(
            f"[R5] {spec.ref} needs the atoms placed on a trap layout, which cosmiq doesn't "
            "support yet; choose a device without requires_layout"
        )
    return spec


def _emulator(emulator: object) -> Emulator:
    if emulator is None:
        return Emulator()
    if not isinstance(emulator, Emulator):
        raise TypeError(f"emulator must be a cq.Emulator, not {type(emulator).__name__}")
    if emulator.unverified is not None:  # its results would carry no provenance (6c-1, C6)
        refuse("PL_UNVERIFIED")
    if emulator.space == "tensor":  # Stage 8.2: in this process, through Emulator.run only
        refuse("TN_PATH", where="the PennyLane device")
    if emulator.samples_only:
        raise FormatError(
            "a samples-only Emulator starts every atom in g and returns no state, so it can't "
            "run a block after a gate; fix: Emulator() (shots come from the tape)"
        )
    return emulator


def _targeted(program: _Block, columns: Sequence[torch.Tensor]) -> Schedule:
    """The block's schedule, discretised and checked. A broken rule found without autograd is
    checked again with it, so the error names the parameter behind it."""
    try:
        schedule: Schedule = program(*columns)
        return schedule
    except ConstraintError:
        if any(c.requires_grad for c in columns):
            raise
        with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
            return cast(Schedule, program(*(c.detach().requires_grad_(True) for c in columns)))


def _check_limits(op: RydbergEvolution, values: torch.Tensor) -> None:
    """A from_program block's clamp-mode values must be inside their limits, as the program's
    own would be; the fix is to clamp the tensor PennyLane trains (`cq.project_` can't)."""
    low, high = op.limits()
    plain = values.detach().cpu()
    outside = (plain < low) | (plain > high)
    if bool(outside.any()):
        k = int(outside.nonzero()[0])
        name = op.hyperparameters["names"][k]
        raise FormatError(
            f"RydbergEvolution's {name} is {float(plain[k])}, outside its clamp-mode limits "
            f"[{float(low[k])}, {float(high[k])}]: an optimiser step moved it there; fix: clamp "
            "the tensor PennyLane trains after each step, `with torch.no_grad(): "
            "theta.clamp_(*op.limits())`, op being the RydbergEvolution.from_program block"
        )


def _limits(
    tape: Any, trainable: Sequence[int], sizes: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The trainable entries' limits, flattened in order ([P] float64 each, ±inf for none): a
    block's from `RydbergEvolution.limits`, a gate angle's none."""
    owners = [op for op in tape.operations for _ in op.data]
    low, high = [], []
    for i, size in zip(trainable, sizes, strict=True):
        op = owners[i]
        if isinstance(op, RydbergEvolution):
            lo, hi = op.limits()
        else:
            lo = torch.full((size,), -math.inf, dtype=torch.float64)
            hi = torch.full((size,), math.inf, dtype=torch.float64)
        low.append(lo)
        high.append(hi)
    return torch.cat(low), torch.cat(high)


def _flat(values: Any) -> npt.NDArray[np.float64]:
    """Results or cotangents (nested tuples of arrays, torch or NumPy) as one float64 vector,
    in PennyLane's order: shot bins, then measurements, then entries."""
    if isinstance(values, tuple | list):
        parts = [_flat(v) for v in values]
        return np.concatenate(parts) if parts else np.zeros(0)
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(qml.math.to_numpy(values), dtype=np.float64).reshape(-1)


def _split(flat: Any, shapes: Sequence[tuple[int, ...]]) -> list[npt.NDArray[np.float64]]:
    out = []
    start = 0
    array = np.asarray(flat.detach().cpu().numpy() if isinstance(flat, torch.Tensor) else flat)
    for shape in shapes:
        stop = start + int(np.prod(shape, dtype=int))
        out.append(array[start:stop].reshape(shape))
        start = stop
    return out


def _shape(mp: Any, order: Any) -> tuple[int, ...]:
    """An exact measurement's value shape: () for expval and var, [2^k] for probs."""
    if type(mp).__name__ == "ProbabilityMP":
        return (1 << len(mp.wires or order),)
    return ()


def _size(mp: Any, order: Any) -> int:
    return int(np.prod(_shape(mp, order), dtype=int))
