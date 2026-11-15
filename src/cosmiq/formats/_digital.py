"""The `digital` payload of `cosmiq.job/1` (Stage 8.1b, notes/stage-8-contracts-a.md): one native
circuit, sent **once**, with up to 256 parameter rows that the box binds itself (no Qiskit
there), and its result's `digital` block.

    "payload": {"digital": {
        "profile_version": "1.0.0",           # the digital profile the client checked it on
        "register": [[x, y], ...],            # the atoms, µm (1 to 16); qubit q is atom q
        "qubits": 4,                          # N, at most the atoms
        "parameters": 8,                      # P: each row's length
        "ops": [{"gate": "r", "qubits": [0], "angles": [θ, φ]}, ...],
        "measured": [3, 0, 1],                # the qubits read, in the result's column order
        "rows": [[θ₀, ..., θ₇], ...],         # 1 to 256 parameter points
        "seed": null}}                        # null on the virtual QPU (the site's lease)

- **An op** is `r` (angles θ, φ), `rz` (λ), `cz` (none) or `barrier` (none), on qubits of the
  circuit. An angle is a number, or `{"const": b, "index": [k, ...], "coeff": [a, ...]}` for
  b + Σ aᵢ·row[kᵢ] (indices increasing, coefficients non-zero): `cosmiq.digital`'s affine angle.
- **The job around it** is a virtual QPU's (`vqpu:*` target only: an `emu:*` digital job is
  refused, and `cosmiq.qiskit` refuses it first as `DIGITAL_TARGET`): no session, spec, groups,
  observables or gradient; the box's fixed emulator and run (`VQPU_EMULATOR`, `VQPU_RUN`); 1 to
  1,000 shots a row and 100,000 in all; at most 3,600 s.
- **The seed** is null on the virtual QPU: the box takes the site's lease seed, and the site
  refuses any other. `cq.remote.local()` has no site and no lease, so its jobs carry their seed
  here. The box uses that one seed as the simulator's root.
- **The result** (`DigitalOutputs`): `outputs.digital.bits`, a `u1` ndarray [rows, shots,
  len(measured)] of read bits, and `vqpu.profile_version`. The shot clock is unchanged: the
  site counts `shots_total = shots x rows` (`shots_total`).

`rows(job)` and `shots_total(job)` read a job document (a dict) of either payload, for 7a-2's
rehearsal and 8.5's caps.
"""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StringConstraints,
    Tag,
    model_validator,
)

from cosmiq.formats import _ndarray

MAX_QUBITS = 16
"""Atoms in the register, and qubits in the circuit (the digital path's tested sizes)."""
MAX_OPS = 10_000
"""Ops in the circuit."""
MAX_ROWS = 256
"""Parameter rows in one job: the virtual QPU's row cap."""
MAX_SHOTS = 1000
"""Shots per row: each its own trajectory."""
MAX_SHOTS_TOTAL = 100_000
"""Shots over every row of a job: the site's cap (validate.ts)."""
MAX_PARAMETERS = 2 * MAX_OPS
"""A row's length: no circuit of `MAX_OPS` ops has more distinct angles."""
ARITY: dict[str, tuple[int, int]] = {"r": (1, 2), "rz": (1, 1), "cz": (2, 0)}
"""Each gate's (qubits, angles); a barrier takes 1 to 16 qubits and no angle."""

_JOB = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)
_RESULT = ConfigDict(extra="ignore", frozen=True, allow_inf_nan=False, strict=True)

Qubit = Annotated[int, Field(ge=0, lt=MAX_QUBITS)]
Seed = Annotated[str, StringConstraints(pattern=r"^(0|[1-9][0-9]{0,18})$")]


class DigitalAngle(BaseModel):
    """b + Σ coeff[i]·row[index[i]]: indices increasing, coefficients non-zero."""

    model_config = _JOB
    const: float
    index: list[Annotated[int, Field(ge=0, lt=MAX_PARAMETERS)]] = Field(max_length=MAX_PARAMETERS)
    coeff: list[float] = Field(max_length=MAX_PARAMETERS)

    @model_validator(mode="after")
    def _terms(self) -> "DigitalAngle":
        if len(self.index) != len(self.coeff):
            raise ValueError("an angle's index and coeff have one entry each per term")
        if any(a >= b for a, b in zip(self.index, self.index[1:], strict=False)):
            raise ValueError("an angle's index lists parameters in increasing order, once each")
        if any(c == 0.0 for c in self.coeff):
            raise ValueError("an angle's coefficients are non-zero (a zero term is left out)")
        return self


def _angle_kind(value: Any) -> str:
    return "affine" if isinstance(value, Mapping) else "number"


Angle = Annotated[
    Annotated[float, Tag("number")] | Annotated[DigitalAngle, Tag("affine")],
    Discriminator(_angle_kind),
]
"""A number, or an affine form: only the one it looks like is checked, so its error is named."""


class DigitalOp(BaseModel):
    """One native op: its gate, its qubits and its angles."""

    model_config = _JOB
    gate: Literal["r", "rz", "cz", "barrier"]
    qubits: list[Qubit] = Field(min_length=1, max_length=MAX_QUBITS)
    angles: list[Angle] = Field(default_factory=list, max_length=2)

    @model_validator(mode="after")
    def _arity(self) -> "DigitalOp":
        want = (len(self.qubits), 0) if self.gate == "barrier" else ARITY[self.gate]
        if (len(self.qubits), len(self.angles)) != want:
            raise ValueError(f"a {self.gate} op takes {want[0]} qubit(s) and {want[1]} angle(s)")
        return self


class DigitalPayload(BaseModel):
    """`payload.digital`: one native circuit and its parameter rows (the module's format)."""

    model_config = _JOB
    profile_version: str = Field(min_length=1, max_length=64)
    atoms: list[list[float]] = Field(
        alias="register", title="Register", min_length=1, max_length=MAX_QUBITS
    )
    """`register` on the wire (a field named so would shadow pydantic's `register`)."""
    qubits: int = Field(ge=1, le=MAX_QUBITS)
    parameters: int = Field(ge=0, le=MAX_PARAMETERS)
    ops: list[DigitalOp] = Field(max_length=MAX_OPS)
    measured: list[Qubit] = Field(max_length=MAX_QUBITS)
    rows: list[list[float]] = Field(min_length=1, max_length=MAX_ROWS)
    seed: Seed | None = None

    @model_validator(mode="after")
    def _shape(self) -> "DigitalPayload":
        if any(len(atom) != 2 for atom in self.atoms):
            raise ValueError("register: each atom is [x, y], in µm")
        if self.qubits > len(self.atoms):
            raise ValueError(
                f"qubits: the circuit's {self.qubits} qubits are atoms of the register, which "
                f"has {len(self.atoms)}"
            )
        for k, op in enumerate(self.ops):
            if any(q >= self.qubits for q in op.qubits):
                raise ValueError(f"ops[{k}]: a qubit is outside the circuit's {self.qubits}")
            named = [i for a in op.angles if isinstance(a, DigitalAngle) for i in a.index]
            if any(i >= self.parameters for i in named):
                raise ValueError(
                    f"ops[{k}]: an angle names a parameter outside the rows' {self.parameters}"
                )
        distinct = len(set(self.measured)) == len(self.measured)
        if not distinct or any(q >= self.qubits for q in self.measured):
            raise ValueError(f"measured: distinct qubits of the circuit's {self.qubits}")
        bad = next((i for i, row in enumerate(self.rows) if len(row) != self.parameters), None)
        if bad is not None:
            raise ValueError(f"rows[{bad}] has {len(self.rows[bad])} values, not {self.parameters}")
        return self


def check_job(job: Any) -> None:
    """A digital job's rules beyond its payload (a `JobDocument`): a virtual QPU's job, with the
    box's fixed physics. Raises ValueError naming the field and the rule."""
    from cosmiq.formats import _jobs  # here: _jobs imports this module for its models

    rule = "the virtual QPU owns its physics (gaps/C §5.10)"
    if not job.is_vqpu:
        raise ValueError(
            f"payload.digital: a digital job runs on the virtual QPU (a vqpu:* target), not "
            f"{job.target}: emu:* digital jobs aren't offered"
        )
    if job.session_id is not None:
        raise ValueError("session_id: a vqpu job has none (null): it runs on the shared queue")
    if job.spec is not None:
        raise ValueError(f"spec: a digital job has none (null): the device is the target's; {rule}")
    if job.groups:
        raise ValueError("groups: a digital job has none ([]): its rows are one run")
    if job.observables:
        raise ValueError(f"observables: a digital job has none ([]): it returns shots; {rule}")
    if job.gradient is not None:
        raise ValueError(f"gradient: a digital job has none (null): shots only; {rule}")
    rows = len(job.payload.digital.rows)
    if job.shots is None or not 1 <= job.shots <= MAX_SHOTS:
        raise ValueError(
            f"shots: a digital job takes 1 to {MAX_SHOTS} shots per row (each shot its own "
            f"trajectory), not {job.shots}"
        )
    if job.shots * rows > MAX_SHOTS_TOTAL:
        raise ValueError(
            f"shots: {job.shots} shots on each of {rows} rows is above the {MAX_SHOTS_TOTAL} "
            "shots a digital job may take in all (shots x rows)"
        )
    emulator = job.emulator.model_dump()
    if emulator != _jobs.VQPU_EMULATOR:
        raise ValueError(f"emulator: a digital job's is exactly {_jobs.VQPU_EMULATOR}; {rule}")
    if job.run.model_dump() != _jobs.VQPU_RUN:
        raise ValueError(f"run: a digital job's is exactly {_jobs.VQPU_RUN}; {rule}")
    if job.limits.max_seconds > _jobs.VQPU_MAX_SECONDS:
        raise ValueError(
            f"limits.max_seconds: a vqpu job takes at most {_jobs.VQPU_MAX_SECONDS} s, not "
            f"{job.limits.max_seconds}"
        )


class DigitalBits(BaseModel):
    """A `u1` ndarray of read bits, [rows, shots, measured qubits]."""

    model_config = _RESULT
    dtype: Literal["u1"]
    shape: list[Annotated[int, Field(ge=0, le=2**31)]] = Field(min_length=3, max_length=3)
    b64: str

    @model_validator(mode="after")
    def _fits(self) -> "DigitalBits":
        _ndarray.raw({"dtype": self.dtype, "shape": self.shape, "b64": self.b64})
        return self


class DigitalOutputs(BaseModel):
    """A digital result's `outputs.digital`."""

    model_config = _RESULT
    bits: DigitalBits


def rows(job: Mapping[str, Any]) -> int:
    """A job document's rows: its digital payload's parameter rows, or its schedule's rows."""
    payload = job["payload"]
    if payload.get("digital") is not None:
        return len(payload["digital"]["rows"])
    return len(payload["schedule"]["rows"])


def shots_total(job: Mapping[str, Any]) -> int:
    """The shots the site's shot clock counts for a vQPU job: shots x rows, either payload."""
    return int(job["shots"]) * rows(job)


def chunk_rows(shots: int) -> int:
    """The rows one job takes at this many shots a row: min(256, ⌊100,000 / shots⌋)."""
    return min(MAX_ROWS, MAX_SHOTS_TOTAL // shots)


def chunks(count: int, shots: int) -> list[tuple[int, int]]:
    """The [start, stop) row ranges of the jobs for `count` rows at `shots` a row."""
    size = chunk_rows(shots)
    return [(start, min(start + size, count)) for start in range(0, count, size)]
