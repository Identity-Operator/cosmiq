"""`SamplerV2(session=...)` and `EstimatorV2(session=...)` (Stage 8.1b; docs/qiskit.md,
"Remote"): the digital path's primitives on the virtual QPU, or in `cq.remote.local()`.

- **One job per pub chunk:** a pub's circuit is converted and checked here (refusals raise at
  `run()`), then sent **once** per job with up to min(256, ⌊100,000 / shots⌋) of its parameter
  rows (`formats/_digital.py`). The box binds the rows itself: nothing here binds a parameter
  into the circuit.
- **Sessions:** a `vqpu:*` session (`cq.remote.session("vqpu:cosmiq-ref-1")`), whose jobs carry
  no seed (the box takes the site's lease seed), or `cq.remote.local()`, whose jobs carry theirs
  (`seed=`, else a fresh one per pub). A pub's job 0 runs on that seed itself and job k ≥ 1 on
  `child_seed(seed, "digital-job", k)`, so a pub of one job matches the local `SamplerV2(...,
  noise=True, seed=seed)` bit for bit (exit B2). An `emu:*` session is refused
  (`DIGITAL_TARGET`), as is a device with no digital profile (`DIGITAL_DEVICE`).
- **Physics:** the box's own: the profile's full noise, readout errors included, one trajectory
  per shot. So `noise`, `trajectories` and `max_memory` aren't taken.
- **The Estimator** measures each pub's Pauli terms in qubit-wise commuting groups (greedy, in
  the order the terms come), one sampler job per group and row chunk at
  shots = ⌈1/precision²⌉ (at most 1,000). It computes `evs` = Σ cᵢ·⟨Pᵢ⟩ and
  `stds` = √(Σ cᵢ²·(1 - ⟨Pᵢ⟩²) / shots), the method of Qiskit's `BackendEstimatorV2` (a
  description of the method; no exit compares their statistics). Readout errors enter, as on
  hardware.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import qiskit
from qiskit.primitives import (
    BitArray,
    DataBin,
    EstimatorPub,
    EstimatorPubLike,
    PrimitiveJob,
    PrimitiveResult,
    PubResult,
    SamplerPub,
    SamplerPubLike,
    SamplerPubResult,
)

from cosmiq._errors import FormatError, refuse
from cosmiq._register import Register
from cosmiq._version import __version__
from cosmiq.digital._check import check_size
from cosmiq.digital._ir import Angle, Op, Program
from cosmiq.digital._profile import DigitalProfile, load
from cosmiq.digital._simulate import seed_or_random
from cosmiq.emulator._noise import child_seed
from cosmiq.formats import _digital, _jobs, _ndarray
from cosmiq.qiskit._convert import prepare
from cosmiq.qiskit._estimator import EstimatorV2, _items, _terms
from cosmiq.qiskit._sampler import SamplerV2, whole
from cosmiq.remote._session import LocalSession, RemoteSession, _Session

HONESTY = (
    "the virtual QPU owns its physics (the profile's full noise, readout errors included, one "
    "trajectory per shot)"
)
MAX_SEED = 2**63
DEFAULT_PRECISION = 0.05
"""The remote Estimator's default precision: ⌈1/0.05²⌉ = 400 shots a row."""
QUARTER = math.pi / 2


@dataclass(frozen=True)
class Remote:
    """A remote primitive's checked arguments: where its jobs go and what they carry."""

    session: _Session
    target: str
    """The jobs' target: `vqpu:<device>` (`local()` runs the virtual QPU's box path here)."""
    device: str
    profile: DigitalProfile
    positions: npt.NDArray[np.float64]
    seed: int | None
    """`local()`'s root (None: a fresh one per pub); always None on a vqpu:* session."""
    local: bool


def remote(
    session: object,
    register: object,
    device: str | None,
    seed: int | None,
    options: dict[str, Any],
) -> Remote:
    """Checks a remote primitive's arguments (the module's rules)."""
    if not isinstance(session, _Session):
        raise TypeError(
            "session must be a cq.remote session (cq.remote.session('vqpu:cosmiq-ref-1') or "
            f"cq.remote.local()), not {type(session).__name__}"
        )
    if options:
        raise FormatError(f"{sorted(options)[0]}= isn't taken by a remote digital run: {HONESTY}")
    local = isinstance(session, LocalSession)
    if local:
        if device is None:
            raise TypeError("SamplerV2 and EstimatorV2 on cq.remote.local() need device=")
        target = f"vqpu:{device}"
        if seed is not None:
            whole(seed, "seed", 0)
            if seed >= MAX_SEED:
                raise ValueError(f"seed must be below 2**63, not {seed!r}")
    else:
        target = _target(cast(RemoteSession, session))
        found = target.removeprefix("vqpu:")
        if device is not None and device != found:
            raise FormatError(f"device={device!r}, but the session is {target}: leave device out")
        if seed is not None:
            raise FormatError(f"seed= isn't taken by a vQPU run: the site draws it; {HONESTY}")
        device = found
    profile = load(device)
    if not isinstance(register, Register):
        raise TypeError(f"register must be a cosmiq Register, not {type(register).__name__}")
    check_size(len(register))
    return Remote(session, target, device, profile, register.positions, seed, local)


def _target(session: RemoteSession) -> str:
    """The session's vqpu:* target, or DIGITAL_TARGET."""
    target = session.target
    if target not in _jobs.VQPU_TARGETS:
        refuse("DIGITAL_TARGET", target=target)
    return target


def angle(value: Angle) -> float | dict[str, Any]:
    """An angle on the wire: a number, or its affine form (`formats/_digital.py`)."""
    index = [k for k, coeff in enumerate(value.coeffs) if coeff != 0.0]
    if not index:
        return value.const
    return {"const": value.const, "index": index, "coeff": [value.coeffs[k] for k in index]}


def payload(
    program: Program,
    measured: Sequence[int],
    r: Remote,
    rows: npt.NDArray[np.float64],
    seed: int | None,
) -> dict[str, Any]:
    """`payload.digital` for these rows ([k, P])."""
    return {
        "profile_version": r.profile.profile_version,
        "register": [[float(x), float(y)] for x, y in r.positions],
        "qubits": program.num_qubits,
        "parameters": len(program.parameters),
        "ops": [
            {"gate": op.name, "qubits": list(op.qubits), "angles": [angle(a) for a in op.angles]}
            for op in program.ops
        ],
        "measured": list(measured),
        "rows": rows.tolist(),
        "seed": None if seed is None else str(seed),
    }


def jobs(
    program: Program,
    measured: Sequence[int],
    r: Remote,
    points: npt.NDArray[np.float64],
    shots: int,
    seed: int | None,
    first: int,
) -> list[dict[str, Any]]:
    """The jobs of these rows, each with the circuit once and one chunk of rows. `first` is the
    pub's number of the first job: `local()`'s job k runs on `seed` for k = 0, else on
    `child_seed(seed, "digital-job", k)`."""
    out: list[dict[str, Any]] = []
    for k, (start, stop) in enumerate(_digital.chunks(points.shape[0], shots), start=first):
        own = None if seed is None else (seed if k == 0 else child_seed(seed, "digital-job", k))
        out.append(
            {
                "format": _jobs.JOB_FORMAT,
                "client": {"cosmiq": __version__, "frontend": f"qiskit/{qiskit.__version__}"},
                "target": r.target,
                "session_id": None,
                "payload": {"digital": payload(program, measured, r, points[start:stop], own)},
                "spec": None,
                "groups": [],
                "observables": [],
                "shots": shots,
                "emulator": dict(_jobs.VQPU_EMULATOR),
                "run": dict(_jobs.VQPU_RUN),
                "gradient": None,
                "limits": {"max_seconds": _jobs.VQPU_MAX_SECONDS},
                "metadata": {},
                "vqpu": {"clock": "fast"},
            }
        )
    return out


def vqpu_shots(shots: object) -> int:
    """Shots a row, 1 to 1,000: FormatError otherwise."""
    if (
        isinstance(shots, bool)
        or not isinstance(shots, int)
        or not 1 <= shots <= _digital.MAX_SHOTS
    ):
        raise FormatError(
            f"a remote digital run takes 1 to {_digital.MAX_SHOTS} shots per row (each shot its "
            f"own trajectory), not {shots!r}"
        )
    return shots


def bits(results: Sequence[dict[str, Any]], shots: int, columns: int) -> npt.NDArray[np.bool_]:
    """The read bits of a pub's jobs, rows in order: [rows, shots, columns]. FormatError when a
    result isn't a digital one of this shape."""
    parts: list[npt.NDArray[np.bool_]] = []
    for doc in results:
        model = _jobs.result(doc)
        block = model.outputs.digital
        if block is None or model.vqpu is None:
            raise FormatError("the result isn't a digital job's: it has no outputs.digital")
        shape = block.bits.shape
        if shape[1:] != [shots, columns]:
            raise FormatError(f"the result's bits are {shape}, not [rows, {shots}, {columns}]")
        parts.append(_ndarray.decode(block.bits.model_dump()).astype(bool))
    return np.concatenate(parts, axis=0)


def profile_of(results: Sequence[dict[str, Any]]) -> str | None:
    """The digital profile the box ran (the first result's)."""
    found: str | None = results[0]["vqpu"].get("profile_version")
    return found


class RemoteSamplerV2(SamplerV2):
    """`SamplerV2(session=..., register=..., device=None, seed=None, default_shots=None)`: the
    module's sampler. `default_shots=None` is the target's maximum, 1,000 shots a row (not
    Qiskit's 1,024, which the virtual QPU would refuse). Results have the local `SamplerV2`'s
    shapes."""

    def __init__(
        self,
        *,
        session: object,
        register: Register,
        device: str | None = None,
        seed: int | None = None,
        default_shots: int | None = None,
        **options: Any,
    ) -> None:
        self._remote = remote(session, register, device, seed, options)
        if default_shots is None:
            default_shots = _digital.MAX_SHOTS  # the target's maximum (the lead's ruling)
        whole(default_shots, "default_shots", 1)
        self._default_shots = vqpu_shots(default_shots)

    def run(self, pubs: Iterable[SamplerPubLike], *, shots: int | None = None) -> PrimitiveJob:
        """Converts and checks every pub and builds its jobs now (refusals raise here); the job
        sends them and reads the bits."""
        r = self._remote
        work: list[tuple[SamplerPub, Program, list[int], list[dict[str, Any]], int | None]] = []
        for pub in pubs:
            coerced = SamplerPub.coerce(pub, self._default_shots if shots is None else shots)
            count = vqpu_shots(int(coerced.shots))
            program = prepare(coerced.circuit, r.profile, r.positions, False).program
            clbits = sorted(program.measures)
            measured = [program.measures[c] for c in clbits]
            rows = math.prod(coerced.shape)
            values = coerced.parameter_values.as_array(coerced.circuit.parameters)
            points = np.asarray(values, np.float64).reshape(rows, len(program.parameters))
            seed = seed_or_random(r.seed) if r.local else None
            built = jobs(program, measured, r, points, count, seed, 0)
            work.append((coerced, program, clbits, built, seed))
        job = PrimitiveJob(self._send, work)
        job._submit()
        return job

    def _send(self, work: list[tuple[SamplerPub, Program, list[int], list[Any], Any]]) -> Any:
        return PrimitiveResult(
            [self._read(*item) for item in work], metadata={"version": 2, "remote": True}
        )

    def _read(
        self,
        pub: SamplerPub,
        program: Program,
        clbits: list[int],
        built: list[dict[str, Any]],
        seed: int | None,
    ) -> SamplerPubResult:
        r = self._remote
        shape, shots = tuple(pub.shape), int(pub.shots)
        results = r.session._send_all(built)
        got = bits(results, shots, len(clbits))
        rows = got.shape[0]
        column = {clbit: i for i, clbit in enumerate(clbits)}
        data: dict[str, BitArray] = {}
        for name, members in program.registers:
            out = np.zeros((rows, shots, len(members)), dtype=bool)
            for i, clbit in enumerate(members):
                if clbit in column:
                    out[:, :, i] = got[:, :, column[clbit]]
            data[name] = BitArray.from_bool_array(
                out.reshape((*shape, shots, len(members))), order="little"
            )
        metadata = {
            "shots": shots,
            "circuit_metadata": pub.circuit.metadata,
            "device": r.device,
            "profile_version": profile_of(results),
            "target": r.target,
            "seed": seed,
            "jobs": len(built),
        }
        return SamplerPubResult(DataBin(**data, shape=shape), metadata=metadata)


@dataclass(frozen=True)
class _Group:
    """One qubit-wise commuting group's labels, and the rows that need one of them."""

    labels: list[str]
    rows: list[int]


def groups(labels: Sequence[str]) -> list[tuple[dict[int, str], list[str]]]:
    """Greedy qubit-wise commuting groups of Pauli labels (Qiskit's order: qubit 0 last), in
    the order they come: each label joins the first group it agrees with on every qubit. Each
    group: its basis per qubit, and its labels."""
    out: list[tuple[dict[int, str], list[str]]] = []
    for label in labels:
        mine = {q: c for q, c in enumerate(reversed(label)) if c != "I"}
        for basis, members in out:
            if all(basis.get(q, c) == c for q, c in mine.items()):
                basis.update(mine)
                members.append(label)
                break
        else:
            out.append((dict(mine), [label]))
    return out


def basis_ops(basis: dict[int, str], parameters: int) -> tuple[Op, ...]:
    """The rotations that map each qubit's basis onto Z: X by r(-π/2, π/2) (RY(-π/2)), Y by
    r(π/2, 0) (RX(π/2)), Z by nothing."""
    zero = (0.0,) * parameters
    angles = {"X": (-QUARTER, QUARTER), "Y": (QUARTER, 0.0)}
    return tuple(
        Op("r", (q,), (Angle(zero, angles[c][0]), Angle(zero, angles[c][1])))
        for q, c in sorted(basis.items())
        if c != "Z"
    )


class RemoteEstimatorV2(EstimatorV2):
    """`EstimatorV2(session=..., register=..., device=None, seed=None,
    default_precision=0.05)`: the module's estimator. Results have the local `EstimatorV2`'s
    shapes; a pub's precision sets its shots, ⌈1/precision²⌉, at most 1,000."""

    def __init__(
        self,
        *,
        session: object,
        register: Register,
        device: str | None = None,
        seed: int | None = None,
        default_precision: float = DEFAULT_PRECISION,
        **options: Any,
    ) -> None:
        self._remote = remote(session, register, device, seed, options)
        self._default_precision = default_precision

    def run(
        self, pubs: Iterable[EstimatorPubLike], *, precision: float | None = None
    ) -> PrimitiveJob:
        """Converts and checks every pub, groups its terms and builds its jobs now (refusals
        raise here); the job sends them and reads the values."""
        value = self._default_precision if precision is None else precision
        work = [self._prepare(EstimatorPub.coerce(pub, value)) for pub in pubs]
        job = PrimitiveJob(self._send, work)
        job._submit()
        return job

    def _prepare(self, pub: EstimatorPub) -> tuple[Any, ...]:
        r = self._remote
        precision = float(pub.precision)
        if not precision > 0:
            raise FormatError(f"a remote estimate needs a precision above 0, not {precision!r}")
        shots = math.ceil(1.0 / precision**2)
        if shots > _digital.MAX_SHOTS:
            raise FormatError(
                f"precision {precision!r} needs ⌈1/precision²⌉ = {shots} shots a row; the virtual "
                f"QPU takes at most {_digital.MAX_SHOTS}: a precision of at least 0.0317"
            )
        program = prepare(pub.circuit, r.profile, r.positions, False).program
        terms = [_terms(item) for item in _items(pub.observables)]
        bindings = pub.parameter_values
        rows, kinds, shape = math.prod(bindings.shape), len(terms), tuple(pub.shape)
        points = np.asarray(bindings.as_array(pub.circuit.parameters), np.float64)
        points = points.reshape(rows, len(program.parameters))
        row_of = np.broadcast_to(np.arange(rows).reshape(bindings.shape), shape)
        obs_of = np.broadcast_to(np.arange(kinds).reshape(pub.observables.shape), shape)
        need = sorted(set(zip(row_of.ravel().tolist(), obs_of.ravel().tolist(), strict=True)))
        labels = list(dict.fromkeys(lb for t in terms for lb, _ in t if not set(lb) <= {"I"}))
        seed = seed_or_random(r.seed) if r.local else None
        plan: list[tuple[_Group, list[dict[str, Any]], list[int]]] = []
        first = 0
        for basis, mine in groups(labels):
            wanted = set(mine)
            used = sorted({i for i, k in need if any(lb in wanted for lb, _ in terms[k])})
            ops = program.ops + basis_ops(basis, len(program.parameters))
            measured = sorted(basis)
            sub = Program(program.num_qubits, program.parameters, ops, dict(enumerate(measured)))
            built = jobs(sub, measured, r, points[used], shots, seed, first)
            first += len(built)
            plan.append((_Group(mine, used), built, measured))
        return pub, terms, rows, row_of, obs_of, need, plan, shots, seed

    def _send(self, work: list[tuple[Any, ...]]) -> Any:
        return PrimitiveResult(
            [self._read(*item) for item in work], metadata={"version": 2, "remote": True}
        )

    def _read(
        self,
        pub: EstimatorPub,
        terms: list[list[tuple[str, float]]],
        rows: int,
        row_of: npt.NDArray[np.int64],
        obs_of: npt.NDArray[np.int64],
        need: list[tuple[int, int]],
        plan: list[tuple[_Group, list[dict[str, Any]], list[int]]],
        shots: int,
        seed: int | None,
    ) -> PubResult:
        r = self._remote
        means: dict[tuple[int, str], float] = {}
        profile: str | None = None
        count = 0
        for group, built, measured in plan:
            results = r.session._send_all(built)
            got = bits(results, shots, len(measured))
            profile = profile or profile_of(results)
            count += len(built)
            column = {q: i for i, q in enumerate(measured)}
            for label in group.labels:
                support = [column[q] for q, c in enumerate(reversed(label)) if c != "I"]
                parity = got[:, :, support].sum(axis=2) % 2
                values = 1.0 - 2.0 * parity.mean(axis=1)
                for i, row in enumerate(group.rows):
                    means[(row, label)] = float(values[i])
        evs = np.zeros((rows, len(terms)), dtype=np.float64)
        variances = np.zeros_like(evs)
        for row, k in need:
            for label, coeff in terms[k]:
                mean = 1.0 if set(label) <= {"I"} else means[(row, label)]
                evs[row, k] += coeff * mean
                variances[row, k] += coeff**2 * (1.0 - mean**2)
        metadata = {
            "target_precision": pub.precision,
            "shots": shots,
            "circuit_metadata": pub.circuit.metadata,
            "device": r.device,
            "profile_version": profile,
            "target": r.target,
            "seed": seed,
            "jobs": count,
        }
        data = DataBin(
            evs=np.asarray(evs[row_of, obs_of], dtype=np.float64),
            stds=np.asarray(np.sqrt(variances[row_of, obs_of] / shots), dtype=np.float64),
            shape=tuple(pub.shape),
        )
        return PubResult(data, metadata=metadata)
