"""`cosmiq.job/1` and `cosmiq.result/1` as pydantic v2 models (Stage 4 contracts §0-§2).

- A job **forbids unknown fields**, everywhere in it: a box that doesn't know a field refuses
  the job (`unsupported_field`), because a dropped option could silently change the physics.
- A result **ignores unknown fields**, so an older client reads a newer box's result.
- A newer format version is refused with "upgrade cosmiq to ≥ X", X being the writer's own
  cosmiq version (the job's `client.cosmiq`, the result's `box.cosmiq`).
- Seeds are decimal strings, since JavaScript can't hold integers above 2^53. Large numeric
  outputs are `ndarray` objects (`_ndarray`). NaN and infinities are refused, as in every
  cosmiq format.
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
from cosmiq.formats import _canonical, _ndarray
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


class PayloadModel(BaseModel):
    """What to run: a `cosmiq.schedule/1` document. (4b adds `circuits`.)"""

    model_config = _JOB
    schedule: ScheduleDocument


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
    """`Emulator.run`'s options: `noise` is the device's calibrated model by name, or off."""

    model_config = _JOB
    noise: Literal["device"] | None = None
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


class JobDocument(BaseModel):
    """`cosmiq.job/1`: one schedule to run on a session's box, with its observables, shots,
    per-row-group seeds, resolved emulator options and an optional gradient request."""

    model_config = _JOB
    format: Literal["cosmiq.job/1"]
    client: ClientModel
    target: Literal["emu:cpu", "emu:gpu"]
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

    @model_validator(mode="after")
    def _rules(self) -> "JobDocument":
        rows = len(self.payload.schedule.rows)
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


def _check_gradient(job: JobDocument, names: list[str]) -> None:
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
    the device it ran on."""

    model_config = _RESULT
    cosmiq: Version
    torch: Version
    torch_device: str = Field(max_length=64)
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


class OutputsModel(BaseModel):
    model_config = _RESULT
    expectations: dict[Name, NDArray] = Field(default_factory=dict)
    standard_error: dict[Name, NDArray] = Field(default_factory=dict)
    shots: list[ShotsModel] | None = None


class JacobianValues(BaseModel):
    """∂y/∂slots, [B, *value_shape, S] per observable."""

    model_config = _RESULT
    kind: Literal["jacobian"]
    values: dict[Name, NDArray]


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
    `standard_error` in the outputs, the engines' `EngineInfo` in `engines`)."""

    model_config = _RESULT
    device: str = Field(max_length=256)
    torch_device: str = Field(max_length=64)
    dt: float
    n_cells: int = Field(ge=0)
    batch_size: int = Field(ge=1)
    trajectories: int = Field(ge=1)
    shots: int | None = None
    shots_per_trajectory: int | None = None
    effective_sample_size: int | None = None
    noise_used: list[str] = Field(default_factory=list)
    noise_unused: dict[str, str] = Field(default_factory=dict)
    calibration_id: str | None = None
    seed: Seed | None = None
    chunks: int = Field(ge=0)
    checkpointed: bool
    wall_seconds: float
    notes: list[str] = Field(default_factory=list)
    engines: list[EngineModel] = Field(default_factory=list)


class ResultDocument(BaseModel):
    """`cosmiq.result/1`: a job's outputs, the derivatives it asked for, one report per row
    group, the box's versions, the run time and any warnings."""

    model_config = _RESULT
    format: Literal["cosmiq.result/1"]
    job_digest: Digest
    box: BoxModel
    outputs: OutputsModel
    derivatives: Derivatives | None = None
    reports: list[ReportModel] = Field(min_length=1, max_length=MAX_ROWS)
    run_seconds: float = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)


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
