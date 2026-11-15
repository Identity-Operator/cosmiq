"""RydbergEvolution (Stage 3 WP4, agent B; plan §2.3, M2, M3, m1): a cosmiq analog block as a
PennyLane operation, between single-qubit gates on `cosmiq.emulator`.

    def drive(p):                                  # cosmiq's named parameters
        return cq.GlobalDrive(cq.pwl(t, [0, p["omega"], p["omega"], 0]), cq.constant(3.0, 0.0))
    RydbergEvolution(theta, register=register, drive_fn=drive, names=("omega",), wires=range(4))

The op is data and nothing else: one 1-D tensor of values in `names` order, and the
hyperparameters that turn them into a schedule. It has no matrix, decomposition, generator or
shift rule (D5): `cosmiq.emulator` runs it, its gradients come from the emulator's adjoint
(analytic) or SPSA (shots), and every other device refuses it.
"""

import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pennylane as qml
import torch

from cosmiq._drives import Drive, GlobalDrive
from cosmiq._errors import FormatError
from cosmiq._program import AnalogProgram, Bounded
from cosmiq._register import Register

DriveFn = Callable[[Mapping[str, torch.Tensor]], Drive | GlobalDrive]
"""`drive_fn(params)`: cosmiq's named parameters (0-d float64 tensors) to the block's drive."""


class RydbergEvolution(qml.operation.Operation):
    """A cosmiq drive over the whole register, run by the emulator on the current state.

    - `params`: the values, one 1-D tensor in `names` order ([B, P] for a broadcast batch);
    - `register`: the atoms; `op.wires[i]` is atom i, and the wires must be the device's, in
      order;
    - `drive_fn(params)`: the drive, from a mapping of name to value (each a 0-d float64
      tensor), as `cq.program`'s functions take them;
    - `names`: the parameter names, in data order;
    - `dt`: the cell length in µs; the device clock by default.

    `from_program` builds one from a `cq.program` or any `AnalogProgram`.
    """

    num_params = 1
    ndim_params = (1,)
    grad_method = "F"
    """No recipe and no generator (D5): parameter-shift has nothing to shift with, and
    cosmiq.emulator refuses it. Gradients come from the device."""

    def __init__(
        self,
        params: Any,
        *,
        register: Register,
        drive_fn: DriveFn,
        names: Sequence[str],
        wires: Any,
        dt: float | None = None,
        id: str | None = None,
    ) -> None:
        if not isinstance(register, Register):
            raise TypeError(f"register must be a cq.Register, not {type(register).__name__}")
        if not callable(drive_fn):
            raise TypeError(f"drive_fn must be callable, not {type(drive_fn).__name__}")
        names = _names(names)
        if dt is not None:
            dt = _positive(dt)
        count = len(qml.wires.Wires(wires))
        if count != len(register):
            raise FormatError(
                f"RydbergEvolution acts on {count} wires, but its register has {len(register)} "
                "atoms; wire i is atom i, so give one wire per atom"
            )
        shape = tuple(qml.math.shape(params))
        if len(shape) not in (1, 2) or shape[-1] != len(names):
            raise FormatError(
                f"RydbergEvolution's params must be one 1-D tensor of {len(names)} values (one "
                f"per name, in order: {', '.join(names)}), or [B, {len(names)}] for a batch; "
                f"got shape {shape}"
            )
        self._hyperparameters = {
            "register": register,
            "drive_fn": drive_fn,
            "names": names,
            "dt": dt,
        }
        super().__init__(params, wires=wires, id=id)

    def limits(self) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Each value's closed limits, (low, high), [P] float64 each in `names` order,
        :math:`\pm\infty` where there is none. A `from_program` block's clamp-mode `bounded` values
        keep their limits (the device keeps them inside, and so must you); nothing else has any.
        After each optimiser step: `with torch.no_grad(): theta.clamp_(*op.limits())`."""
        drive_fn = self.hyperparameters["drive_fn"]
        if isinstance(drive_fn, ProgramDrive):
            return drive_fn.limits()
        count = len(self.hyperparameters["names"])
        return (
            torch.full((count,), -math.inf, dtype=torch.float64),
            torch.full((count,), math.inf, dtype=torch.float64),
        )

    @classmethod
    def from_program(cls, program: AnalogProgram, wires: Any) -> "RydbergEvolution":
        """The block of a `cq.program` or any `AnalogProgram`: its register, a drive_fn that
        evaluates `program.drive()` with the given values in place of its parameters, and
        those parameters' current values (detached, float64) as data.

        Parameters keep their `named_parameters()` names ("params.omega", "omega.raw" for a
        `bounded` value); a parameter of several values gives one name per value
        ("w[0]", "w[1]", ...). Train a copy with your own tensor:
        `RydbergEvolution(theta, wires=op.wires, **op.hyperparameters)`."""
        if not isinstance(program, AnalogProgram):
            raise TypeError(
                f"from_program needs a cq.program or an AnalogProgram, not {type(program).__name__}"
            )
        layout = tuple((name, tuple(p.shape)) for name, p in program.named_parameters())
        if not layout:
            raise FormatError(
                "this program has no parameters, so nothing for PennyLane to set; give it at "
                "least one (cq.program's parameters, an nn.Parameter or cq.bounded)"
            )
        values = torch.cat(
            [p.detach().to(torch.float64).reshape(-1) for _, p in program.named_parameters()]
        )
        drive = ProgramDrive(program, layout)
        return cls(
            values, register=program.register, drive_fn=drive, names=drive.names, wires=wires
        )


class ProgramDrive:
    """`from_program`'s drive_fn: `program.drive()` with each parameter replaced by the given
    values (torch.func.functional_call), so gradients reach those values."""

    def __init__(self, program: AnalogProgram, layout: tuple[tuple[str, tuple[int, ...]], ...]):
        self.program = program
        self.layout = layout
        self.names = tuple(
            name if not shape else f"{name}[{k}]"
            for name, shape in layout
            for k in range(math.prod(shape))
        )
        self._module = _DriveOf(program)

    def __call__(self, params: Mapping[str, torch.Tensor]) -> Drive | GlobalDrive:
        tensors = {}
        for name, shape in self.layout:
            if not shape:
                tensors[f"program.{name}"] = params[name]
                continue
            parts = [params[f"{name}[{k}]"] for k in range(math.prod(shape))]
            stacked = torch.stack(parts, -1)  # [*batch, size]
            tensors[f"program.{name}"] = stacked.reshape(*stacked.shape[:-1], *shape)
        call = torch.func.functional_call  # type: ignore[attr-defined,unused-ignore]  # exported in torch >= 2.5 stubs
        drive: Drive | GlobalDrive = call(self._module, tensors, ())
        return drive

    def limits(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Each value's limits, in `names` order: a clamp-mode `bounded` value's raw parameter
        is the value, with closed limits; every other one is unbounded (±inf)."""
        low: list[float] = []
        high: list[float] = []
        for name, shape in self.layout:
            path, _, leaf = name.rpartition(".")
            module = self.program.get_submodule(path)
            bounds = (-math.inf, math.inf)
            if isinstance(module, Bounded) and leaf == "raw" and module.mode == "clamp":
                bounds = (
                    -math.inf if module.low is None else module.low,
                    math.inf if module.high is None else module.high,
                )
            low += [bounds[0]] * math.prod(shape)
            high += [bounds[1]] * math.prod(shape)
        return (
            torch.tensor(low, dtype=torch.float64),
            torch.tensor(high, dtype=torch.float64),
        )

    def __repr__(self) -> str:
        return f"ProgramDrive({type(self.program).__name__}, names={self.names!r})"

    def __copy__(self) -> "ProgramDrive":
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> "ProgramDrive":
        """Itself: it stands for the user's program, which PennyLane's copies of the op (it
        deep-copies hyperparameters) must share, and the device caches blocks by it."""
        return self


class _DriveOf(torch.nn.Module):
    """A module whose forward is the program's drive(), for functional_call."""

    def __init__(self, program: AnalogProgram) -> None:
        super().__init__()
        self.program = program

    def forward(self) -> Drive | GlobalDrive:
        return self.program.drive()


def _names(names: object) -> tuple[str, ...]:
    if isinstance(names, str) or not isinstance(names, Sequence):
        raise TypeError(f"names is a sequence of parameter names, not {type(names).__name__}")
    out = tuple(names)
    if not out:
        raise FormatError("RydbergEvolution needs at least one parameter name")
    for name in out:
        if not isinstance(name, str) or not name:
            raise FormatError(f"parameter names are non-empty strings, not {name!r}")
    if len(set(out)) != len(out):
        repeated = sorted({n for n in out if out.count(n) > 1})
        raise FormatError(f"parameter names must be unique; repeated: {', '.join(repeated)}")
    return out


def _positive(dt: object) -> float:
    if isinstance(dt, bool) or not isinstance(dt, numbers.Real):
        raise FormatError(f"dt is a cell length in µs, not {type(dt).__name__}")
    out = float(dt)
    if not (math.isfinite(out) and out > 0):
        raise FormatError(f"dt must be positive and finite, got {out}")
    return out
