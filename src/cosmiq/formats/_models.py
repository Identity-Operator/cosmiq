"""The `cosmiq.schedule/1` document as pydantic v2 models (D24, plan §4.1, §4.2).

Physics content forbids unknown fields (an ignored field would silently change the
physics); only the envelope ignores them, and `metadata` is free-form. NaN and inf are
rejected, and sizes are capped, because Stage 4 parses untrusted documents.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_DOCUMENT_CHARS = 64 * 2**20
"""The longest document `loads` parses."""
MAX_ATOMS = 1024
MAX_BREAKPOINTS = 10_000
"""Per channel: times of a pwl channel, values of a pwc one."""
MAX_ROWS = 4096
MAX_SLOTS = 4 * MAX_BREAKPOINTS
MAX_ROW_VALUES = 2**24
"""rows x slots."""
MAX_PARAMETERS = 65_536
MAX_NONZEROS = 2**24
"""Entries of one Jacobian matrix (`per_row` may hold MAX_ROWS of them; the document's
length limit, MAX_DOCUMENT_CHARS, bounds the total)."""

SCHEDULE_FORMAT = "cosmiq.schedule/1"
DEVICE_FORMAT = "cosmiq.device/1"

_PHYSICS = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)

Label = Annotated[str, StringConstraints(min_length=1, max_length=64)]
SlotId = Annotated[str, StringConstraints(pattern=r"^[a-z_]+\.v\[\d+\]$", max_length=64)]
Point = Annotated[list[float], Field(min_length=2, max_length=2)]
Index = Annotated[int, Field(ge=0)]


class RegisterModel(BaseModel):
    """Atom positions in µm, absolute (the beam axis at the origin), in register order."""

    model_config = _PHYSICS
    positions: list[Point] = Field(min_length=1, max_length=MAX_ATOMS)
    labels: list[Label] = Field(min_length=1, max_length=MAX_ATOMS)


class DeviceRef(BaseModel):
    """The device the schedule was discretised and checked for, with the capabilities
    version it was checked against. cosmiq labels a schedule only after its check passed (a
    program's forward, devices.discretize); Schedule.from_drive(device=...) and a hand-built
    ScheduleData name a device without a check, so check a document from elsewhere before
    trusting it (devices.check refuses one labelled for another device)."""

    model_config = _PHYSICS
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=128)
    capabilities_version: str | None = Field(default=None, pattern=r"^\d+\.\d+\.\d+$")


class ChannelModel(BaseModel):
    """One channel: µs times; values in rad/µs (rad for the phase). A null value is a slot,
    whose numbers are in `rows`."""

    model_config = _PHYSICS
    name: Literal["amplitude", "detuning", "phase", "local_detuning"]
    kind: Literal["pwl", "pwc"]
    times: list[float] = Field(min_length=2, max_length=MAX_BREAKPOINTS + 1)
    values: list[float | None] = Field(min_length=1, max_length=MAX_BREAKPOINTS)


class Skeleton(BaseModel):
    """Everything but the slot values. Its canonical encoding is what `digest` hashes."""

    model_config = _PHYSICS
    conventions: str = Field(max_length=16, description="cosmiq.conventions.CONVENTIONS.version")
    register_: RegisterModel = Field(alias="register")
    device: DeviceRef | None
    channels: list[ChannelModel] = Field(min_length=3, max_length=4)
    local_weights: list[float] | None = Field(default=None, max_length=MAX_ATOMS)
    slots: list[SlotId] = Field(
        max_length=MAX_SLOTS, description="the null values, in channel order then index order"
    )


class SparseMatrix(BaseModel):
    """A [n_slots x n_parameters] matrix as (row, column, value) triplets."""

    model_config = _PHYSICS
    rows: list[Index] = Field(max_length=MAX_NONZEROS)
    columns: list[Index] = Field(max_length=MAX_NONZEROS)
    values: list[float] = Field(max_length=MAX_NONZEROS)


class Jacobian(BaseModel):
    r""":math:`\partial\,\mathrm{slots}/\partial\,\mathrm{parameters}`, at the parameters the rows
    were computed at. With `affine: false`, one matrix per row in `per_row`, exact there only. With
    `affine: true`, one shared `matrix` :math:`J`, an `intercept` :math:`s_0` and the parameters'
    `values` :math:`\theta`, with :math:`\mathrm{slots} = s_0 + J\theta` in every row (before
    discretisation, see docs): the writer's claim that this holds at any :math:`\theta`, which
    cosmiq makes only when asked (`assume_affine=True`), after checks that can't see control flow in
    drive()."""

    model_config = _PHYSICS
    parameters: list[Annotated[str, StringConstraints(min_length=1, max_length=256)]] = Field(
        max_length=MAX_PARAMETERS
    )
    affine: bool
    matrix: SparseMatrix | None = None
    intercept: list[float] | None = Field(default=None, max_length=MAX_SLOTS)
    values: list[float] | None = Field(
        default=None, max_length=MAX_PARAMETERS, description="θ, the parameters' values"
    )
    per_row: list[SparseMatrix] | None = Field(default=None, max_length=MAX_ROWS)


class ScheduleDocument(BaseModel):
    """`cosmiq.schedule/1`: a skeleton, one row of slot values per batch entry, an optional
    Jacobian, and the skeleton's digest."""

    model_config = ConfigDict(extra="ignore", frozen=True, allow_inf_nan=False, strict=True)
    format: Literal["cosmiq.schedule/1"]
    skeleton: Skeleton
    rows: list[Annotated[list[float], Field(max_length=MAX_SLOTS)]] = Field(
        min_length=1, max_length=MAX_ROWS
    )
    jacobian: Jacobian | None = None
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    metadata: dict[str, Any] = Field(default_factory=dict)
