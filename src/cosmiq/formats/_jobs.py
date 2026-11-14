"""`cosmiq.job/1` and `cosmiq.result/1` as pydantic v2 models (Stage 4 contracts §0-§2).

- A job **forbids unknown fields**, everywhere in it: a box that doesn't know a field refuses
  the job (`unsupported_field`), because a dropped option could silently change the physics.
- A result **ignores unknown fields**, so an older client reads a newer box's result.
- A newer format version is refused with "upgrade cosmiq to ≥ X", X being the writer's own
  cosmiq version (the job's `client.cosmiq`, the result's `box.cosmiq`).
- Seeds are decimal strings, since JavaScript can't hold integers above 2^53. Large numeric
  outputs are `ndarray` objects (`_ndarray`). NaN and infinities are refused, as in every
  cosmiq format.
- A job's payload is a schedule (Stage 4a) or a list of circuits (Stage 4b, contracts §10):
  the remote PennyLane device's tapes as data, single-qubit gates around analog blocks, each
  block a one-row `cosmiq.schedule/1` built on the laptop.
- A `vqpu:*` target (Stage 5a, contracts §A5) is the virtual QPU: the box owns its physics, so
  such a job carries exactly the fields `_check_vqpu` allows, and its result only shots, the
  whitelisted reports and a `vqpu` block.
"""

import math
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StringConstraints,
    Tag,
    ValidationError,
    model_validator,
)

from cosmiq._errors import FormatError
from cosmiq._version import __version__
from cosmiq.devices._spec import DeviceSpec
from cosmiq.formats import _canonical, _digital, _ndarray
from cosmiq.formats._digital import DigitalOutputs, DigitalPayload
from cosmiq.formats._models import MAX_ATOMS, MAX_ROWS, ScheduleDocument

JOB_FORMAT = "cosmiq.job/1"
RESULT_FORMAT = "cosmiq.result/1"
MAX_JOB_BYTES = 1_048_576
"""A job's canonical JSON, in bytes (1 MiB)."""
MAX_RESULT_BYTES = 8_388_608
"""A result's canonical JSON, in bytes (8 MiB): the inline cap."""
MAX_METADATA_BYTES = 4096
MAX_SHOTS = 10**6
"""Shots per row."""
MAX_TOTAL_SHOTS = 10**7
"""Shots over every row of a job."""
MAX_SECONDS = 86_400
MAX_TRAJECTORIES = 10**6
MAX_OBSERVABLES = 256
MAX_DIAGONAL = 2**20
"""Entries of one diagonal observable's weights (2^N); the job's 1 MiB holds far fewer."""
MAX_DIMS = 8
"""Axes of one ndarray (a Jacobian of correlations has four)."""
DEFAULT_SECONDS = 600
MAX_CIRCUITS = 64
"""Circuits in one job (contracts §10)."""
MAX_OPS = 10_000
"""Operations in one circuit."""
MAX_MEASUREMENTS = 64
"""Measurements in one circuit."""
MAX_WIRES = 30
"""A circuit's wires (its state has 2^N amplitudes)."""
MAX_BLOCKS = MAX_ROWS
"""Analog blocks over every circuit of a job (each runs, and is reported, on its own)."""
MAX_OBSERVABLE_DEPTH = 16
"""Levels of one observable tree (a leaf alone is one)."""
MAX_OBSERVABLE_NODES = 1024
"""Nodes of one observable tree."""
VQPU_TARGETS = ("vqpu:cosmiq-ref-1", "vqpu:cosmiq-ref-1-ideal", "vqpu:cosmiq-ref-1-future")
"""The virtual QPU's targets: `vqpu:` and a bundled device's id."""
MAX_VQPU_SHOTS = 1000
"""A vQPU job's shots per row: each shot is its own trajectory (`Emulator.run`'s K_MAX)."""
VQPU_EMULATOR: dict[str, Any] = {
    "precision": "double",
    "method": "split",
    "backend": "torch-kron",
    "gradient": "none",
    "tol": None,
    "n_sub": None,
    "order": None,
    "samples_only": True,
    "max_memory": None,
}
"""A vQPU job's `emulator`, exactly: complex128 and torch-kron until a priced CUDA check."""
VQPU_RUN: dict[str, Any] = {"noise": "hardware", "trajectories": None, "dt": None}
"""A vQPU job's `run`, exactly: the device's full noise, its clock, one trajectory per shot."""
REPORT_WHITELIST = ("device", "dt", "n_cells", "shots", "calibration_id", "wall_seconds")
"""What a vQPU result's reports keep."""
VQPU_MAX_SECONDS = 3600
"""A vQPU job's `limits.max_seconds`, at most (contracts §A9)."""
REPORT_FIELDS = ("torch_device", "batch_size", "trajectories", "chunks", "checkpointed")
"""The report fields beyond the whitelist that every other result's reports must carry."""
GATES: dict[str, int] = {
    "RX": 1,
    "RY": 1,
    "RZ": 1,
    "Hadamard": 0,
    "PhaseShift": 1,
    "Rot": 3,
    "Identity": 0,
    "GlobalPhase": 1,
}
"""The gates a circuit carries, with their number of parameters: the local device's set."""

_JOB = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)
_RESULT = ConfigDict(extra="ignore", frozen=True, allow_inf_nan=False, strict=True)

Seed = Annotated[str, StringConstraints(pattern=r"^(0|[1-9][0-9]{0,38})$")]
"""A seed >= 0 as a decimal string."""
Version = Annotated[str, StringConstraints(min_length=1, max_length=64)]
Name = Annotated[str, StringConstraints(min_length=1, max_length=256)]
Bitstring = Annotated[str, StringConstraints(pattern=rf"^[01]{{1,{MAX_ATOMS}}}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]


class UnsupportedFieldError(FormatError):
    """A field, observable kind or format version this cosmiq doesn't know: a box answers
    `unsupported_field`, naming `field` and its own cosmiq version."""

    def __init__(self, message: str, field: str) -> None:
        super().__init__(message)
        self.field = field


# --- cosmiq.job/1 ---------------------------------------------------------------------------


def _numbers(value: list[Any]) -> list[Any]:
    """A cotangent: nested lists of finite numbers, rectangular, at most MAX_DIMS deep."""

    def walk(item: Any, depth: int) -> None:
        if depth > MAX_DIMS:
            raise ValueError(f"a cotangent is nested more than {MAX_DIMS} deep")
        if isinstance(item, list):
            for inner in item:
                walk(inner, depth + 1)
        elif isinstance(item, bool) or not isinstance(item, int | float):
            raise ValueError("a cotangent holds numbers only")

    walk(value, 1)
    try:
        array = np.asarray(value, dtype=np.float64)
    except (ValueError, OverflowError, TypeError):  # ragged, or an integer past float64
        raise ValueError("a cotangent must be a rectangular array of float64 numbers") from None
    if not bool(np.isfinite(array).all()):
        raise ValueError("a cotangent must be finite")
    return value


class CotangentArray(BaseModel):
    """A cotangent as an `ndarray` object (contracts §9): float64, at most MAX_DIMS axes, every
    value finite."""

    model_config = _JOB
    dtype: Literal["f8"]
    shape: list[Annotated[int, Field(ge=0, le=2**31)]] = Field(max_length=MAX_DIMS)
    b64: str = Field(max_length=2 * MAX_JOB_BYTES)

    @model_validator(mode="after")
    def _finite(self) -> "CotangentArray":
        values = _ndarray.decode({"dtype": self.dtype, "shape": self.shape, "b64": self.b64})
        if not bool(np.isfinite(values).all()):
            raise ValueError("a cotangent must be finite")
        return self


def _cotangent_kind(value: Any) -> str:
    return "ndarray" if isinstance(value, dict | CotangentArray) else "numbers"


Cotangent = Annotated[
    Annotated[Annotated[list[Any], AfterValidator(_numbers)], Tag("numbers")]
    | Annotated[CotangentArray, Tag("ndarray")],
    Discriminator(_cotangent_kind),
]


class ClientModel(BaseModel):
    """Who wrote the job: the client's cosmiq version and front end ("cosmiq",
    "pennylane/0.45.1")."""

    model_config = _JOB
    cosmiq: Version
    frontend: Version


# --- circuits (contracts §10) ---------------------------------------------------------------

Wire = Annotated[int, Field(ge=0, lt=MAX_WIRES)]
"""A wire's index in the circuit's order (wire i is atom i)."""


def _distinct(wires: Sequence[int], what: str) -> None:
    if len(set(wires)) != len(wires):
        raise ValueError(f"{what} names a wire twice")


class GateModel(BaseModel):
    """An ideal single-qubit gate (`GlobalPhase` and `Identity` may name any wires): its
    PennyLane name, its wires and its angles in radians."""

    model_config = _JOB
    gate: Literal["RX", "RY", "RZ", "Hadamard", "PhaseShift", "Rot", "Identity", "GlobalPhase"]
    wires: list[Wire] = Field(max_length=MAX_WIRES)
    params: list[float] = Field(max_length=3)

    @model_validator(mode="after")
    def _shape(self) -> "GateModel":
        if len(self.params) != GATES[self.gate]:
            raise ValueError(f"{self.gate} takes {GATES[self.gate]} parameter(s)")
        if self.gate not in ("Identity", "GlobalPhase") and len(self.wires) != 1:
            raise ValueError(f"{self.gate} acts on one wire")
        _distinct(self.wires, self.gate)
        return self


class BlockModel(BaseModel):
    """An analog block: its schedule as a `cosmiq.schedule/1` document of exactly one row,
    built on the laptop, on every wire in order, with its cell length (`dt`, µs; null for the
    device clock)."""

    model_config = _JOB
    block: ScheduleDocument
    wires: list[Wire] = Field(min_length=1, max_length=MAX_WIRES)
    dt: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one_row(self) -> "BlockModel":
        if len(self.block.rows) != 1:
            raise ValueError(f"a block's schedule has exactly 1 row, not {len(self.block.rows)}")
        return self


def _op_kind(value: Any) -> str:
    """An op with a "block" is a block; anything else is read as a gate."""
    block = isinstance(value, BlockModel) or (isinstance(value, dict) and "block" in value)
    return "block" if block else "gate"


OpModel = Annotated[
    Annotated[GateModel, Tag("gate")] | Annotated[BlockModel, Tag("block")],
    Discriminator(_op_kind),
]


class PauliModel(BaseModel):
    """A Pauli observable on one wire, or the identity on any."""

    model_config = _JOB
    name: Literal["PauliX", "PauliY", "PauliZ", "Identity"]
    wires: list[Wire] = Field(max_length=MAX_WIRES)

    @model_validator(mode="after")
    def _wires(self) -> "PauliModel":
        if self.name != "Identity" and len(self.wires) != 1:
            raise ValueError(f"{self.name} acts on one wire")
        _distinct(self.wires, self.name)
        return self


class ProjectorLeaf(BaseModel):
    """`qml.Projector(basis_state, wires)`: onto a computational basis state of its wires."""

    model_config = _JOB
    name: Literal["Projector"]
    wires: list[Wire] = Field(min_length=1, max_length=MAX_WIRES)
    basis_state: list[Annotated[int, Field(ge=0, le=1)]] = Field(min_length=1, max_length=MAX_WIRES)

    @model_validator(mode="after")
    def _state(self) -> "ProjectorLeaf":
        if len(self.basis_state) != len(self.wires):
            raise ValueError("a Projector's basis_state has one bit per wire")
        _distinct(self.wires, "Projector")
        return self


class ProdModel(BaseModel):
    """A product of observables, applied right to left (`qml.prod`)."""

    model_config = _JOB
    prod: list["CircuitObservable"] = Field(min_length=1, max_length=MAX_OBSERVABLE_NODES)


class ScaledModel(BaseModel):
    model_config = _JOB
    scalar: float
    base: "CircuitObservable"


class SProdModel(BaseModel):
    """A real multiple of an observable (`qml.s_prod`)."""

    model_config = _JOB
    sprod: ScaledModel


class SumModel(BaseModel):
    """A sum of observables (`qml.sum`)."""

    model_config = _JOB
    sum: list["CircuitObservable"] = Field(min_length=1, max_length=MAX_OBSERVABLE_NODES)


_NODES = ("prod", "sprod", "sum")


def _observable_kind(value: Any) -> str | None:
    """The tag of an observable: "pauli" and "projector" for leaves (by name), else its node
    key. Another name or key is its own tag, which no member has: a kind this cosmiq doesn't
    know (`unsupported_field`). Anything that isn't an object has none."""
    if isinstance(value, BaseModel):
        return {
            PauliModel: "pauli",
            ProjectorLeaf: "projector",
            ProdModel: "prod",
            SProdModel: "sprod",
            SumModel: "sum",
        }.get(type(value))
    if not isinstance(value, dict) or not value:
        return None
    name = value.get("name")
    if name in ("PauliX", "PauliY", "PauliZ", "Identity"):
        return "pauli"
    if name == "Projector":
        return "projector"
    if "name" in value:
        return f"name={name}"
    for key in _NODES:
        if key in value:
            return key
    return str(next(iter(value)))


CircuitObservable = Annotated[
    Annotated[PauliModel, Tag("pauli")]
    | Annotated[ProjectorLeaf, Tag("projector")]
    | Annotated[ProdModel, Tag("prod")]
    | Annotated[SProdModel, Tag("sprod")]
    | Annotated[SumModel, Tag("sum")],
    Discriminator(_observable_kind),
]

ProdModel.model_rebuild()
ScaledModel.model_rebuild()
SumModel.model_rebuild()


def leaves(observable: Any) -> list[PauliModel | ProjectorLeaf]:
    """An observable tree's leaves, depth first."""
    out: list[PauliModel | ProjectorLeaf] = []
    stack = [observable]
    while stack:
        node = stack.pop()
        if isinstance(node, PauliModel | ProjectorLeaf):
            out.append(node)
        elif isinstance(node, SProdModel):
            stack.append(node.sprod.base)
        else:
            stack.extend(reversed(node.prod if isinstance(node, ProdModel) else node.sum))
    return out


class ExpvalModel(BaseModel):
    model_config = _JOB
    kind: Literal["expval"]
    observable: CircuitObservable


class VarModel(BaseModel):
    model_config = _JOB
    kind: Literal["var"]
    observable: CircuitObservable


class ProbsModel(BaseModel):
    """`qml.probs(wires=...)` (in that order), or `qml.probs(op=...)`: one of the two."""

    model_config = _JOB
    kind: Literal["probs"]
    wires: list[Wire] | None = Field(default=None, min_length=1, max_length=MAX_WIRES)
    observable: CircuitObservable | None = None

    @model_validator(mode="after")
    def _one(self) -> "ProbsModel":
        if (self.wires is None) == (self.observable is None):
            raise ValueError("probs takes wires or an observable, not both or neither")
        if self.wires is not None:
            _distinct(self.wires, "probs")
        return self


MeasurementModel = Annotated[ExpvalModel | VarModel | ProbsModel, Field(discriminator="kind")]


class CircuitModel(BaseModel):
    """One tape: its wires (N; wire i is atom i), its operations in tape order, its
    measurements, and, for a Jacobian, which of its parameters are trainable.

    The parameters are the operations' in tape order: each gate angle is one, and each block
    is one (its slots). `trainable` lists the trainable ones by that index, increasing; null
    means all of them. The Jacobian's columns are the trainable gate angles in op order, then
    the trainable blocks' slots, in op order and slot order."""

    model_config = _JOB
    wires: int = Field(ge=1, le=MAX_WIRES)
    ops: list[OpModel] = Field(max_length=MAX_OPS)
    measurements: list[MeasurementModel] = Field(min_length=1, max_length=MAX_MEASUREMENTS)
    trainable: list[Annotated[int, Field(ge=0)]] | None = Field(
        default=None, max_length=3 * MAX_OPS
    )

    def parameter_count(self) -> int:
        """Gate angles, and one per block."""
        return sum(len(op.params) if isinstance(op, GateModel) else 1 for op in self.ops)

    @model_validator(mode="after")
    def _within(self) -> "CircuitModel":
        n = self.wires
        for k, op in enumerate(self.ops):
            if isinstance(op, BlockModel):
                if op.wires != list(range(n)):
                    raise ValueError(f"ops[{k}]: a block acts on every wire, in order (0..{n - 1})")
                atoms = len(op.block.skeleton.register_.labels)
                if atoms != n:
                    raise ValueError(
                        f"ops[{k}]: the block's register has {atoms} atoms for {n} wires"
                    )
            elif any(w >= n for w in op.wires):
                raise ValueError(f"ops[{k}]: a wire is outside the circuit's {n}")
        for k, mp in enumerate(self.measurements):
            if isinstance(mp.observable, PauliModel) and not mp.observable.wires:
                raise ValueError(  # PennyLane measures no Identity without wires
                    f"measurements[{k}]: a measured Identity names its wires"
                )
            named = list(mp.wires or []) if isinstance(mp, ProbsModel) else []
            if mp.observable is not None:
                named += [w for leaf in leaves(mp.observable) for w in leaf.wires]
            if any(w >= n for w in named):
                raise ValueError(f"measurements[{k}]: a wire is outside the circuit's {n}")
        if self.trainable is not None:
            count = self.parameter_count()
            ordered = all(a < b for a, b in zip(self.trainable, self.trainable[1:], strict=False))
            if not ordered or any(i >= count for i in self.trainable):
                raise ValueError(
                    f"trainable lists distinct parameter indices, increasing, below {count}"
                )
        return self


def observable_shape(doc: Mapping[str, Any]) -> None:
    """Refuse an observable tree deeper than MAX_OBSERVABLE_DEPTH or larger than
    MAX_OBSERVABLE_NODES in a job's circuits, before the models parse it (recursively)."""
    payload = doc.get("payload")
    circuits = payload.get("circuits") if isinstance(payload, Mapping) else None
    if not isinstance(circuits, list):
        return
    for i, circuit in enumerate(circuits):
        found = circuit.get("measurements") if isinstance(circuit, Mapping) else None
        for j, measurement in enumerate(found if isinstance(found, list) else []):
            if isinstance(measurement, Mapping) and "observable" in measurement:
                _tree(measurement["observable"], f"payload.circuits[{i}].measurements[{j}]")


def _tree(root: Any, where: str) -> None:
    nodes = 0
    stack = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if depth > MAX_OBSERVABLE_DEPTH or nodes > MAX_OBSERVABLE_NODES:
            raise FormatError(
                f"not a valid {JOB_FORMAT} document: {where}: an observable is at most "
                f"{MAX_OBSERVABLE_DEPTH} levels deep and {MAX_OBSERVABLE_NODES} nodes"
            )
        if not isinstance(node, Mapping):
            continue
        children: list[Any] = []
        if isinstance(node.get("sprod"), Mapping):
            children.append(node["sprod"].get("base"))
        for key in ("prod", "sum"):
            if isinstance(node.get(key), list):
                children.extend(node[key])
        stack.extend((child, depth + 1) for child in children)


class PayloadModel(BaseModel):
    """What to run: a `cosmiq.schedule/1` document, circuits (contracts §10) or a digital
    circuit (Stage 8.1b, `_digital`): one of the three."""

    model_config = _JOB
    schedule: ScheduleDocument | None = None
    circuits: list[CircuitModel] | None = Field(default=None, min_length=1, max_length=MAX_CIRCUITS)
    digital: DigitalPayload | None = None

    @model_validator(mode="after")
    def _one(self) -> "PayloadModel":
        named = {"schedule", "circuits", "digital"} & self.model_fields_set  # even if null
        given = [v for v in (self.schedule, self.circuits, self.digital) if v is not None]
        if len(named) != 1 or len(given) != 1:
            if "digital" in named:
                raise ValueError("the payload is a schedule, circuits or digital: one of the three")
            raise ValueError("the payload is a schedule or circuits: one of the two")
        return self


class GroupModel(BaseModel):
    """Rows [start, stop) of the schedule, run as one `Emulator.run` with this seed."""

    model_config = _JOB
    start: int = Field(ge=0, le=MAX_ROWS)
    stop: int = Field(ge=1, le=MAX_ROWS)
    seed: Seed | None = None


class DensityModel(BaseModel):
    model_config = _JOB
    kind: Literal["density"]


class CorrelationModel(BaseModel):
    model_config = _JOB
    kind: Literal["correlation"]


class ProbabilitiesModel(BaseModel):
    model_config = _JOB
    kind: Literal["probabilities"]


class ProjectorModel(BaseModel):
    """`projector(bitstrings, name=)`: bitstrings of 0 and 1, atom 0 first."""

    model_config = _JOB
    kind: Literal["projector"]
    name: Name
    bitstrings: list[Bitstring] = Field(min_length=1, max_length=MAX_DIAGONAL)


class DiagonalModel(BaseModel):
    """`diagonal(weights, name=)`: 2^N weights."""

    model_config = _JOB
    kind: Literal["diagonal"]
    name: Name
    weights: list[float] = Field(min_length=1, max_length=MAX_DIAGONAL)


ObservableModel = Annotated[
    DensityModel | CorrelationModel | ProbabilitiesModel | ProjectorModel | DiagonalModel,
    Field(discriminator="kind"),
]


class EmulatorModel(BaseModel):
    """The emulator's options, resolved on the client: `precision` is never "auto"."""

    model_config = _JOB
    precision: Literal["single", "double"]
    method: Literal["auto", "split", "krylov", "dense"] = "auto"
    backend: Literal["auto", "torch-ref", "torch-kron", "triton"] = "auto"
    gradient: Literal["auto", "adjoint", "checkpoint", "none"] = "auto"
    tol: float | None = Field(default=None, gt=0)
    n_sub: int | None = Field(default=None, ge=1, le=2**20)
    order: Literal[2, 4] | None = None
    samples_only: bool = False
    max_memory: int | None = Field(default=None, ge=1, le=2**53)


class RunModel(BaseModel):
    """`Emulator.run`'s options: `noise` is the device's calibrated model by name ("device",
    or "hardware" with T2, ramps and mid-sequence loss, forward only), or off."""

    model_config = _JOB
    noise: Literal["device", "hardware"] | None = None
    trajectories: int | None = Field(default=None, ge=1, le=MAX_TRAJECTORIES)
    dt: float | None = Field(default=None, gt=0)


class JacobianRequest(BaseModel):
    """∂y/∂slots for every observable."""

    model_config = _JOB
    kind: Literal["jacobian"]


class VjpRequest(BaseModel):
    """∂L/∂slots for L = Σ cotangent·value: one array per observable name, shaped like its
    value [B, ...], as nested numbers or an `ndarray` object (cosmiq sends ndarrays)."""

    model_config = _JOB
    kind: Literal["vjp"]
    cotangents: dict[Name, Cotangent]


GradientModel = Annotated[JacobianRequest | VjpRequest, Field(discriminator="kind")]


class LimitsModel(BaseModel):
    model_config = _JOB
    max_seconds: int = Field(ge=1, le=MAX_SECONDS)


def _default_limits() -> LimitsModel:
    return LimitsModel(max_seconds=DEFAULT_SECONDS)


class VqpuModel(BaseModel):
    """A vQPU job's own options: the shot clock (5b's site keeps it; D15)."""

    model_config = _JOB
    clock: Literal["fast", "realistic"] = "fast"


class JobDocument(BaseModel):
    """`cosmiq.job/1`: one schedule to run on a session's box, with its observables, shots,
    per-row-group seeds, resolved emulator options and an optional gradient request."""

    model_config = _JOB
    format: Literal["cosmiq.job/1"]
    client: ClientModel
    target: Literal[
        "emu:cpu",
        "emu:gpu",
        "vqpu:cosmiq-ref-1",
        "vqpu:cosmiq-ref-1-ideal",
        "vqpu:cosmiq-ref-1-future",
    ]
    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    payload: PayloadModel
    spec: DeviceSpec | None = None
    groups: list[GroupModel] = Field(default_factory=list, max_length=MAX_ROWS)
    observables: list[ObservableModel] = Field(default_factory=list, max_length=MAX_OBSERVABLES)
    shots: int | None = Field(default=None, ge=1, le=MAX_SHOTS)
    emulator: EmulatorModel
    run: RunModel = Field(default_factory=RunModel)
    gradient: GradientModel | None = None
    limits: LimitsModel = Field(default_factory=_default_limits)
    metadata: dict[str, Any] = Field(default_factory=dict)
    vqpu: VqpuModel | None = None

    @property
    def is_vqpu(self) -> bool:
        """True for a `vqpu:*` target."""
        return self.target in VQPU_TARGETS

    @model_validator(mode="after")
    def _rules(self) -> "JobDocument":
        digital = self.payload.digital is not None  # Stage 8.1b: `_digital` checks the job
        if digital:
            _digital.check_job(self)
        elif self.is_vqpu:
            _check_vqpu(self)
        elif self.vqpu is not None:
            raise ValueError(f"vqpu: only a vqpu:* target takes it (this job's is {self.target})")
        schedule = self.payload.schedule
        if schedule is None and not digital:
            _check_circuits(self)
        elif schedule is not None:
            rows = len(schedule.rows)
            _check_groups(self.groups, rows)
            if self.shots is not None and self.shots * rows > MAX_TOTAL_SHOTS:
                raise ValueError(
                    f"{self.shots} shots on each of {rows} rows is above the {MAX_TOTAL_SHOTS} "
                    "shots a job may take"
                )
            names = [observable_name(o) for o in self.observables]
            if len(set(names)) != len(names):
                raise ValueError("two observables have one name")
            if self.gradient is not None:
                _check_gradient(self, names)
        try:
            size = len(_canonical.encode(self.metadata).encode("utf-8"))
        except (TypeError, ValueError, RecursionError):
            raise ValueError("metadata must be plain JSON") from None
        if not _safe_integers(self.metadata):
            raise ValueError("metadata holds an integer beyond ±2^53, which JavaScript can't hold")
        if size > MAX_METADATA_BYTES:
            raise ValueError(f"metadata is {size} bytes, above {MAX_METADATA_BYTES}")
        return self


def _safe_integers(value: Any) -> bool:
    """No integer beyond ±2^53 anywhere in `value` (contracts §0)."""
    if isinstance(value, dict):
        return all(_safe_integers(v) for v in value.values())
    if isinstance(value, list):
        return all(_safe_integers(v) for v in value)
    return not isinstance(value, int) or isinstance(value, bool) or abs(value) <= 2**53


def observable_name(
    observable: DensityModel
    | CorrelationModel
    | ProbabilitiesModel
    | ProjectorModel
    | DiagonalModel,
) -> str:
    """The name an observable's value has in the result: the kind's own for density,
    correlation and probabilities."""
    if isinstance(observable, ProjectorModel | DiagonalModel):
        return observable.name
    return observable.kind


def _check_groups(groups: Sequence[GroupModel], rows: int) -> None:
    if not groups:
        return
    edge = 0
    for group in groups:
        if group.start != edge or group.stop <= group.start:
            raise ValueError(
                f"groups must be contiguous and non-empty, in row order: one starts at "
                f"{group.start} (expected {edge}) and stops at {group.stop}"
            )
        edge = group.stop
    if edge != rows:
        raise ValueError(f"the groups cover rows 0-{edge - 1}, but the schedule has {rows} rows")


def _check_circuits(job: JobDocument) -> None:
    """A circuits job (contracts §10) runs in analytic mode, noise-free, one block at a time:
    no groups, shots, observables of its own, noise, trajectories, run-wide dt or samples-only
    mode, and its gradient is a Jacobian."""
    circuits = job.payload.circuits or []
    if job.groups:
        raise ValueError("a circuits job has no groups (groups is absent or [])")
    if job.shots is not None:
        raise ValueError("a circuits job runs in analytic mode: shots is null")
    if job.observables:
        raise ValueError("a circuits job measures in its circuits: observables is absent or []")
    if job.run != RunModel():
        raise ValueError(
            "a circuits job is noise-free, with each block's dt in the block: run's noise, "
            "trajectories and dt are null"
        )
    if job.emulator.samples_only:
        raise ValueError("a circuits job can't run in samples-only mode (a block needs a state)")
    if isinstance(job.gradient, VjpRequest):
        raise ValueError("a circuits job's gradient is {'kind': 'jacobian'}: vjp isn't offered")
    blocks = sum(isinstance(op, BlockModel) for circuit in circuits for op in circuit.ops)
    if blocks > MAX_BLOCKS:
        raise ValueError(f"a job holds at most {MAX_BLOCKS} blocks over its circuits, not {blocks}")
    if isinstance(job.gradient, JacobianRequest) and job.emulator.gradient == "none":
        for k, circuit in enumerate(circuits):
            _detached(circuit, k)


def _detached(circuit: CircuitModel, k: int) -> None:
    """With `emulator.gradient: "none"` a block keeps no gradient, so a trainable parameter in
    or before a block would get a derivative of 0 (the local device refuses it: `_validate`,
    `_block`). Gate angles after the last block need no emulator gradient."""
    last = -1  # the last block's parameter index
    index = 0
    for op in circuit.ops:
        if isinstance(op, BlockModel):
            last = index
            index += 1
        else:
            index += len(op.params)
    trainable = range(index) if circuit.trainable is None else circuit.trainable
    behind = [i for i in trainable if i <= last]
    if behind:
        raise ValueError(
            "exact gradients through RydbergEvolution are not supported with an "
            "Emulator(gradient='none'): it keeps no gradient, so they would all be 0 (circuits"
            f"[{k}]'s trainable parameter {behind[0]} is in or before a block); fix: an Emulator "
            "with gradient 'auto', 'adjoint' or 'checkpoint'"
        )


def _check_vqpu(job: JobDocument) -> None:
    """A vQPU job carries exactly what contracts §A5 lists: the box owns every option that
    changes the physics (gaps/C §5.10). Each refusal names the field and the rule."""
    rule = "the virtual QPU owns its physics (gaps/C §5.10)"
    device = job.target.removeprefix("vqpu:")
    schedule = job.payload.schedule
    if job.session_id is not None:
        raise ValueError("session_id: a vqpu job has none (null): it runs on the shared queue")
    if schedule is None:
        raise ValueError("payload: a vqpu job carries a schedule, not circuits")
    found = None if schedule.skeleton.device is None else schedule.skeleton.device.id
    if found != device:
        raise ValueError(
            f"payload.schedule: its device is {found!r}, but the target is {job.target}; a vqpu "
            "job runs a schedule built for the target's device"
        )
    if job.spec is not None:
        raise ValueError(f"spec: a vqpu job has none (null): the device is the target's; {rule}")
    if job.observables:
        raise ValueError(
            f"observables: a vqpu job has none ([]): it returns shots only, as hardware; {rule}"
        )
    if job.gradient is not None:
        raise ValueError(f"gradient: a vqpu job has none (null): shots only; {rule}")
    if job.shots is None or not 1 <= job.shots <= MAX_VQPU_SHOTS:
        raise ValueError(
            f"shots: a vqpu job takes 1 to {MAX_VQPU_SHOTS} shots per row (each shot its own "
            f"trajectory), not {job.shots}"
        )
    seeded = [k for k, group in enumerate(job.groups) if group.seed is not None]
    if seeded:
        raise ValueError(
            f"groups[{seeded[0]}].seed: a vqpu job's seeds are null: the box draws them from "
            f"the site's lease; {rule}"
        )
    emulator = job.emulator.model_dump()
    wrong = [key for key, value in VQPU_EMULATOR.items() if emulator[key] != value]
    if wrong:
        raise ValueError(
            f"emulator.{wrong[0]}: a vqpu job's emulator is exactly {VQPU_EMULATOR}; {rule}"
        )
    run = job.run.model_dump()
    wrong = [key for key, value in VQPU_RUN.items() if run[key] != value]
    if wrong:
        raise ValueError(f"run.{wrong[0]}: a vqpu job's run is exactly {VQPU_RUN}; {rule}")
    if job.limits.max_seconds > VQPU_MAX_SECONDS:
        raise ValueError(
            f"limits.max_seconds: a vqpu job takes at most {VQPU_MAX_SECONDS} s, not "
            f"{job.limits.max_seconds}"
        )
    if schedule.jacobian is not None:
        raise ValueError(
            "payload.schedule.jacobian: a vqpu job's schedule carries no Jacobian (null): the "
            "virtual QPU returns shots only"
        )


SCHEDULE_KEYS = frozenset(ScheduleDocument.model_fields)
"""The keys a schedule document defines (its model ignores others: a vQPU job refuses them)."""


def _exact_schedule(doc: Mapping[str, Any]) -> None:
    """A vQPU job's schedule document holds only the keys the format defines (contracts §A9):
    its model would ignore another one, which a vQPU job doesn't allow."""
    if doc.get("target") not in VQPU_TARGETS:
        return
    payload = doc.get("payload")
    schedule = payload.get("schedule") if isinstance(payload, Mapping) else None
    if not isinstance(schedule, Mapping):
        return  # the model says what's wrong
    extra = sorted(str(key) for key in schedule if key not in SCHEDULE_KEYS)
    if extra:
        raise FormatError(
            f"not a valid {JOB_FORMAT} document: payload.schedule.{extra[0]}: a vqpu job's "
            f"schedule document holds only {', '.join(sorted(SCHEDULE_KEYS))}"
        )


def _check_gradient(job: JobDocument, names: list[str]) -> None:
    if job.run.noise == "hardware":
        raise ValueError(
            "noise='hardware' (T2, ramps, mid-sequence loss) is forward-only until Stage 6; "
            "for a gradient use noise 'device'"
        )
    if job.shots is not None:
        raise ValueError("a gradient is for expectation mode; drop shots or the gradient")
    if job.emulator.samples_only:
        raise ValueError("samples-only mode exposes no gradient")
    if job.emulator.gradient == "none":
        raise ValueError("emulator.gradient is 'none', so no gradient can be taken")
    if not names:
        raise ValueError("a gradient needs at least one observable")
    if isinstance(job.gradient, VjpRequest) and set(job.gradient.cotangents) != set(names):
        raise ValueError(
            f"cotangents must have one entry per observable, {sorted(names)}; got "
            f"{sorted(job.gradient.cotangents)}"
        )


# --- cosmiq.result/1 ------------------------------------------------------------------------


class NDArray(BaseModel):
    """{"dtype", "shape", "b64"}: the raw little-endian C-order buffer, checked against the
    shape on load."""

    model_config = _RESULT
    dtype: Literal["f8", "u1"]
    shape: list[Annotated[int, Field(ge=0, le=2**31)]] = Field(max_length=MAX_DIMS)
    b64: str = Field(max_length=2 * MAX_RESULT_BYTES)

    @model_validator(mode="after")
    def _fits(self) -> "NDArray":
        _ndarray.raw({"dtype": self.dtype, "shape": self.shape, "b64": self.b64})
        return self


class BoxModel(BaseModel):
    """The box that ran the job: its versions, torch device, and the capabilities version of
    the device it ran on. A vQPU result's carries `cosmiq` and `capabilities_version` only
    (contracts §A9); every other result's has `torch` and `torch_device` too."""

    model_config = _RESULT
    cosmiq: Version
    torch: Version | None = None
    torch_device: str | None = Field(default=None, max_length=64)
    capabilities_version: str | None = Field(default=None, max_length=64)


class ShotsModel(BaseModel):
    """One row's `Shots`."""

    model_config = _RESULT
    labels: NDArray
    pre: NDArray | None = None
    post: NDArray | None = None
    seed: Seed | None = None
    device: str | None = Field(default=None, max_length=128)
    conventions_version: str = Field(default="1", max_length=16)


class CircuitValues(BaseModel):
    """One circuit's measured values, in order: each an f8 ndarray of the value's shape ([]
    for expval and var, [2^k] for probs)."""

    model_config = _RESULT
    measurements: list[NDArray] = Field(max_length=MAX_MEASUREMENTS)


class OutputsModel(BaseModel):
    model_config = _RESULT
    expectations: dict[Name, NDArray] = Field(default_factory=dict)
    standard_error: dict[Name, NDArray] = Field(default_factory=dict)
    shots: list[ShotsModel] | None = None
    circuits: list[CircuitValues] | None = Field(default=None, max_length=MAX_CIRCUITS)
    digital: DigitalOutputs | None = None


class CircuitJacobian(BaseModel):
    """One circuit's Jacobian: per measurement, [*value_shape, P] for its P columns."""

    model_config = _RESULT
    measurements: list[NDArray] = Field(max_length=MAX_MEASUREMENTS)
    parameters: int = Field(ge=0)


class JacobianValues(BaseModel):
    """∂y/∂slots, [B, *value_shape, S] per observable; or, for circuits, each circuit's
    Jacobian."""

    model_config = _RESULT
    kind: Literal["jacobian"]
    values: dict[Name, NDArray] = Field(default_factory=dict)
    circuits: list[CircuitJacobian] | None = Field(default=None, max_length=MAX_CIRCUITS)


class VjpValues(BaseModel):
    """∂L/∂slots, [B, S]."""

    model_config = _RESULT
    kind: Literal["vjp"]
    values: NDArray


Derivatives = Annotated[JacobianValues | VjpValues, Field(discriminator="kind")]


class EngineModel(BaseModel):
    """One chunk's `EngineInfo`: `precision` is its dtype ("complex128", "complex64")."""

    model_config = _RESULT
    method: str = Field(max_length=64)
    backend: str | None = Field(default=None, max_length=64)
    precision: str = Field(max_length=64)
    order: int | None = None
    n_sub: int | None = None
    error_estimate: float | None = None
    re_estimated: bool = False
    estimate_seconds: float = 0.0
    wall_seconds: float = 0.0
    peak_memory: int | None = None
    certificate: float | None = None
    gradient_mode: str | None = Field(default=None, max_length=64)
    notes: list[str] = Field(default_factory=list)


class ReportModel(BaseModel):
    """One group's `EmulationReport`, its fields in JSON types (the seed a decimal string,
    `standard_error` in the outputs, the engines' `EngineInfo` in `engines`). A vQPU result's
    reports keep only `REPORT_WHITELIST`, so the rest may be absent."""

    model_config = _RESULT
    device: str = Field(max_length=256)
    torch_device: str | None = Field(default=None, max_length=64)
    dt: float
    n_cells: int = Field(ge=0)
    batch_size: int | None = Field(default=None, ge=1)
    trajectories: int | None = Field(default=None, ge=1)
    shots: int | None = None
    shots_per_trajectory: int | None = None
    effective_sample_size: int | None = None
    noise_used: list[str] = Field(default_factory=list)
    noise_unused: dict[str, str] = Field(default_factory=dict)
    calibration_id: str | None = None
    seed: Seed | None = None
    chunks: int = Field(default=0, ge=0)
    checkpointed: bool = False
    wall_seconds: float
    notes: list[str] = Field(default_factory=list)
    engines: list[EngineModel] = Field(default_factory=list)


class VqpuResult(BaseModel):
    """A vQPU result's own block (contracts §A5): the device and calibration it ran, the
    emulator behind it, the shots and the run's seconds."""

    model_config = _RESULT
    device_id: str = Field(max_length=128)
    capabilities_version: str = Field(max_length=64)
    calibration_id: str | None = Field(default=None, max_length=256)
    emulator: str = Field(max_length=128)
    shots_total: int = Field(ge=0)
    run_seconds: float = Field(ge=0)
    profile_version: str | None = Field(default=None, max_length=64)
    """A digital job's: the digital profile it ran (Stage 8.1b); absent on an analog one."""


class ResultDocument(BaseModel):
    """`cosmiq.result/1`: a job's outputs, the derivatives it asked for, one report per row
    group (a circuits job: per block run, none for gates alone), the box's versions, the run
    time and any warnings; a vQPU job's result also its `vqpu` block."""

    model_config = _RESULT
    format: Literal["cosmiq.result/1"]
    job_digest: Digest
    box: BoxModel
    outputs: OutputsModel
    derivatives: Derivatives | None = None
    reports: list[ReportModel] = Field(max_length=MAX_BLOCKS)
    run_seconds: float = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)
    vqpu: VqpuResult | None = None

    @model_validator(mode="after")
    def _reported(self) -> "ResultDocument":
        if self.outputs.circuits is None and self.outputs.digital is None and not self.reports:
            raise ValueError("a schedule's result has a report per row group: at least one")
        if self.vqpu is None:  # only a vQPU result's box and reports are whitelisted
            if self.box.torch is None or self.box.torch_device is None:
                raise ValueError("box: a result's box names its torch and torch_device")
            for k, report in enumerate(self.reports):
                absent = [f for f in REPORT_FIELDS if f not in report.model_fields_set]
                if absent:
                    raise ValueError(f"reports[{k}] has no {absent[0]}")
        return self


# --- loading -------------------------------------------------------------------------------


_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[\[\]{}]')
"""A JSON string, or a bracket: what `sniff` steps through (numbers and the rest are skipped)."""
_COLON = re.compile(r"\s*:")
SNIFF_TOKENS = 100_000


def sniff(text: str) -> Literal["job", "result"] | None:
    """The kind of a document, read from its top-level "format" before any parsing, so its
    size cap can be checked first: "job", "result", or None (another format, or one this
    cheap scan can't tell within SNIFF_TOKENS strings and brackets)."""
    depth = 0
    value_next = False
    for count, match in enumerate(_TOKEN.finditer(text)):
        piece = match.group()
        if count >= SNIFF_TOKENS or (value_next and piece in "[]{}"):
            return None
        if piece in "[{":
            depth += 1
        elif piece in "]}":
            depth -= 1
            if depth <= 0:
                return None
        elif value_next:
            return kind_of({"format": piece[1:-1]})
        elif depth == 1 and piece == '"format"':
            value_next = _COLON.match(text, match.end()) is not None
    return None


def kind_of(doc: Mapping[str, Any]) -> Literal["job", "result"] | None:
    """ "job" or "result" by the document's format family (any version), else None."""
    found = doc.get("format")
    if isinstance(found, str):
        if found.startswith("cosmiq.job/"):
            return "job"
        if found.startswith("cosmiq.result/"):
            return "result"
    return None


def job(doc: Mapping[str, Any]) -> JobDocument:
    """The validated job. Raises `UnsupportedFieldError` for an unknown field, observable kind or a
    newer version, FormatError for anything else wrong."""
    _version(doc, JOB_FORMAT, _stamp(doc, "client"))
    observable_shape(doc)
    _exact_schedule(doc)
    try:
        return JobDocument.model_validate(dict(doc))
    except ValidationError as error:
        raise explain(error, JOB_FORMAT) from None


def result(doc: Mapping[str, Any]) -> ResultDocument:
    """The validated result (unknown fields ignored). Raises FormatError."""
    _version(doc, RESULT_FORMAT, _stamp(doc, "box"))
    try:
        return ResultDocument.model_validate(dict(doc))
    except ValidationError as error:
        raise explain(error, RESULT_FORMAT) from None


def check_size(size: int, kind: Literal["job", "result"]) -> None:
    """FormatError when `size` bytes is above the cap of a job (1 MiB) or a result (8 MiB)."""
    cap = MAX_JOB_BYTES if kind == "job" else MAX_RESULT_BYTES
    if size > cap:
        name = JOB_FORMAT if kind == "job" else RESULT_FORMAT
        raise FormatError(f"the {name} document is {size} bytes, above the {cap}-byte cap")


def _stamp(doc: Mapping[str, Any], section: str) -> str | None:
    """The writer's cosmiq version, when the document says it plainly."""
    part = doc.get(section)
    found = part.get("cosmiq") if isinstance(part, Mapping) else None
    return found if isinstance(found, str) and len(found) <= 64 else None


def _version(doc: Mapping[str, Any], expected: str, writer: str | None) -> None:
    found = doc.get("format")
    if found == expected:
        return
    family = expected.rpartition("/")[0]
    newer = isinstance(found, str) and re.fullmatch(
        rf"{re.escape(family)}/([1-9][0-9]{{0,8}})", found
    )
    if newer and int(newer.group(1)) > int(expected.rpartition("/")[2]):
        at_least = writer if writer is not None else "the version that wrote it"
        raise UnsupportedFieldError(
            f"this document is {found}, but this cosmiq ({__version__}) reads {expected}; "
            f"fix: upgrade cosmiq to ≥ {at_least}",
            "format",
        )
    raise FormatError(f"not a {expected} document: its format is {found!r}")


def explain(error: ValidationError, name: str) -> FormatError:
    """A ValidationError as one readable line (no input values echoed). An unknown field or
    observable kind becomes `UnsupportedFieldError`."""
    errors = error.errors(include_url=False, include_input=False, include_context=False)
    for item in errors:
        where = _path(item["loc"])
        if item["type"] == "extra_forbidden":
            return UnsupportedFieldError(
                f"{where} isn't a field this cosmiq ({__version__}) knows in {name}; fix: "
                f"upgrade cosmiq where the job runs, or drop the field",
                where,
            )
        if item["type"] == "union_tag_invalid":
            return UnsupportedFieldError(
                f"{where}: a kind this cosmiq ({__version__}) doesn't know in {name}; fix: "
                f"upgrade cosmiq where the job runs",
                where,
            )
    first = errors[0]
    message = str(first["msg"]).removeprefix("Value error, ")
    where = _path(first["loc"])
    more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
    return FormatError(f"not a valid {name} document: {where or 'the document'}: {message}{more}")


def _path(loc: Sequence[int | str]) -> str:
    text = ""
    for part in loc:
        text += f"[{part}]" if isinstance(part, int) else (f".{part}" if text else str(part))
    return text


def finite_or_none(value: float | None) -> float | None:
    """A float JSON can hold: None for NaN and infinities."""
    return None if value is None or not math.isfinite(value) else float(value)
