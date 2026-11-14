"""`cosmiq.qiskit.SamplerV2` (Stage 8.1a): Qiskit's sampler interface on the digital path's
simulator, on this machine.

Results have `StatevectorSampler`'s shapes: per classical register a `BitArray` of the pub's
shape x shots. With `noise=True`, each shot comes from a Pauli trajectory (`trajectories=None`:
one per shot; else shot j uses trajectory j mod T), with the readout errors of the device's
digital profile; with `noise=False`, from the ideal state."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from qiskit.primitives import (
    BaseSamplerV2,
    BitArray,
    DataBin,
    PrimitiveJob,
    PrimitiveResult,
    SamplerPub,
    SamplerPubLike,
    SamplerPubResult,
)

from cosmiq._register import Register
from cosmiq.digital import _noise
from cosmiq.digital._check import check_size
from cosmiq.digital._profile import DigitalProfile, load
from cosmiq.digital._simulate import (
    DEFAULT_MEMORY,
    Chunk,
    Compiled,
    evolve,
    plan,
    probabilities,
    sample_outcomes,
    seed_or_random,
)
from cosmiq.qiskit._convert import prepare


@dataclass(frozen=True)
class Setup:
    """A primitive's checked arguments."""

    device: str
    profile: DigitalProfile
    positions: npt.NDArray[np.float64]
    noise: bool
    seed: int | None
    max_memory: int


def setup(
    device: str | None, register: Register, noise: bool, seed: int | None, max_memory: int
) -> Setup:
    """Checks a primitive's arguments: the device's profile (`DIGITAL_DEVICE`, None included),
    the register (`DIGITAL_SIZE` above 16 atoms), and the types and ranges of the rest."""
    profile = load(device)
    if not isinstance(register, Register):
        raise TypeError(f"register must be a cosmiq Register, not {type(register).__name__}")
    check_size(len(register))
    if not isinstance(noise, bool):
        raise TypeError(f"noise must be True or False, not {noise!r}")
    if seed is not None:
        whole(seed, "seed", 0)
    whole(max_memory, "max_memory", 1)
    return Setup(profile.device, profile, register.positions, noise, seed, max_memory)


def whole(value: object, name: str, low: int) -> None:
    """Raises unless `value` is an int (not a bool) of at least `low`."""
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an int >= {low}, not {value!r}")


class SamplerV2(BaseSamplerV2):
    """Qiskit's `SamplerV2` on the digital path, on this machine (docs/qiskit.md).

    - `device`: "cosmiq-ref-1" or "cosmiq-ref-1-ideal"; `register`: the atoms, qubit q on atom
      q (at most 16).
    - `noise`: the profile's Pauli trajectories and readout errors, or none.
    - `seed`: the root of every draw (None: a fresh one per pub, in its metadata).
    - `trajectories`: None for one per shot, else at most that many per parameter point.
    - `max_memory`: a planning budget in bytes for the states that run together, from a memory
      model; not a bound on the process (default 2 GiB).

    Circuits must be native (`cosmiq.qiskit.target`), measured at the end only.

    With `session=` (a vqpu:* session or `cq.remote.local()`) it's the remote sampler instead
    (Stage 8.1b, `cosmiq.qiskit._remote`): `SamplerV2(session=..., register=..., device=None,
    seed=None, default_shots=None)`, whose default is the target's maximum, 1,000 shots."""

    def __new__(cls, *args: Any, session: object = None, **kwargs: Any) -> "SamplerV2":
        if session is not None:  # Stage 8.1b: the remote sampler
            from cosmiq.qiskit._remote import RemoteSamplerV2

            remote: SamplerV2 = super().__new__(RemoteSamplerV2)
            return remote
        instance: SamplerV2 = super().__new__(cls)
        return instance

    def __init__(
        self,
        *,
        device: str | None = None,
        register: Register,
        session: object = None,
        noise: bool = True,
        seed: int | None = None,
        trajectories: int | None = None,
        default_shots: int = 1024,
        max_memory: int = DEFAULT_MEMORY,
    ) -> None:
        self._setup = setup(device, register, noise, seed, max_memory)
        if trajectories is not None:
            whole(trajectories, "trajectories", 1)
        whole(default_shots, "default_shots", 1)
        self._trajectories = trajectories
        self._default_shots = default_shots
        self._profile = self._setup.profile

    def run(self, pubs: Iterable[SamplerPubLike], *, shots: int | None = None) -> PrimitiveJob:
        """Converts and checks every pub now (refusals raise here), then samples them in a
        job."""
        coerced = [
            SamplerPub.coerce(pub, self._default_shots if shots is None else shots) for pub in pubs
        ]
        s = self._setup
        work = [(pub, prepare(pub.circuit, self._profile, s.positions, s.noise)) for pub in coerced]
        job = PrimitiveJob(self._run, work)
        job._submit()
        return job

    def _run(self, work: list[tuple[SamplerPub, Compiled]]) -> PrimitiveResult:
        return PrimitiveResult(
            [self._pub(pub, compiled) for pub, compiled in work], metadata={"version": 2}
        )

    def _pub(self, pub: SamplerPub, compiled: Compiled) -> SamplerPubResult:
        s, program = self._setup, compiled.program
        shape, shots, n = tuple(pub.shape), int(pub.shots), program.num_qubits
        rows = math.prod(shape)
        points = np.asarray(pub.parameter_values.as_array(pub.circuit.parameters), np.float64)
        points = points.reshape(rows, len(program.parameters))
        count = 1
        if s.noise:
            count = shots if self._trajectories is None else min(self._trajectories, shots)
        seed = seed_or_random(s.seed)
        chunks = plan(n, rows * count, compiled.width, s.max_memory)
        bits = np.zeros((rows, shots, n), dtype=bool)
        for chunk in evolve(compiled, points, trajectories=count, seed=seed, chunks=chunks):
            _read(chunk, bits, compiled, count, shots, seed)
        data = {}
        for name, clbits in program.registers:
            out = np.zeros((rows, shots, len(clbits)), dtype=bool)
            for i, clbit in enumerate(clbits):
                if clbit in program.measures:
                    out[:, :, i] = bits[:, :, program.measures[clbit]]
            data[name] = BitArray.from_bool_array(
                out.reshape((*shape, shots, len(clbits))), order="little"
            )
        metadata = {
            "shots": shots,
            "circuit_metadata": pub.circuit.metadata,
            "device": s.device,
            "profile_version": compiled.profile.profile_version,
            "noise": s.noise,
            "seed": seed,
            "trajectories": count,
            "chunks": len(chunks),
        }
        return SamplerPubResult(DataBin(**data, shape=shape), metadata=metadata)


def _read(
    chunk: Chunk,
    bits: npt.NDArray[np.bool_],
    compiled: Compiled,
    count: int,
    shots: int,
    seed: int,
) -> None:
    """Samples this chunk's shots into `bits` ([rows, shots, qubits]): shot j of a row comes
    from its trajectory j mod `count`, with the row's own outcome and readout uniforms."""
    n = compiled.program.num_qubits
    states = chunk.rows.shape[0]
    cdf = torch.cumsum(probabilities(chunk.psi), dim=1)
    most = (shots - 1) // count + 1
    j = chunk.trajectories[:, None] + count * torch.arange(most)[None, :]  # [states, most]
    valid = j < shots
    safe = torch.where(valid, j, 0)
    u = torch.empty((states, most), dtype=torch.float64)
    flips = torch.empty((states, most, n), dtype=torch.float64)
    for row in torch.unique(chunk.rows).tolist():
        here = chunk.rows == row
        u[here] = _noise.row_stream(seed, row, "digital-outcomes", shots)[safe[here]]
        if chunk.lost is not None:
            stream = _noise.row_stream(seed, row, "digital-readout", shots * n).reshape(shots, n)
            flips[here] = stream[safe[here]]
    found = sample_outcomes(cdf, u)
    read = ((found[..., None] >> torch.arange(n)) & 1).to(torch.bool)
    if chunk.lost is not None:
        read = _noise.readout(read, flips, chunk.lost[:, None, :], compiled.profile)
    rows = chunk.rows[:, None].expand(states, most)[valid].numpy()
    bits[rows, j[valid].numpy()] = read[valid].numpy()
