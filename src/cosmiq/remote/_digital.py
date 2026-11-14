"""A digital job on the box (Stage 8.1b; `formats/_digital.py` has the payload): `execute`'s
branch for `payload.digital`, without Qiskit.

The box rebuilds the native program from the payload, checks it against the device's digital
profile on the job's register (`cosmiq.digital._check`), and runs 8.1a's simulator on the CPU at
the profile's full noise, one trajectory per shot, binding the rows itself. The seed is the
site's lease seed on the virtual QPU (the payload's is null), or, with no lease
(`cq.remote.local()`), the payload's own; either is the simulator's root, so a job equals
`cosmiq.qiskit.SamplerV2(..., noise=True, seed=that)` on the same rows, bit for bit (exit B2).

Its result holds the read bits of the measured qubits ([rows, shots, measured], `u1`) and the
`vqpu` block, which names the digital profile it ran (`profile_version`)."""

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import CosmiqError
from cosmiq._version import __version__
from cosmiq.devices._registry import cached
from cosmiq.digital import _noise
from cosmiq.digital._ir import Angle, Op, Program
from cosmiq.digital._profile import _bundled
from cosmiq.digital._simulate import (
    DEFAULT_MEMORY,
    Chunk,
    Compiled,
    compile_program,
    evolve,
    plan,
    probabilities,
    sample_outcomes,
)
from cosmiq.formats import _jobs, _ndarray
from cosmiq.formats._digital import DigitalAngle, DigitalPayload
from cosmiq.formats._jobs import JobDocument


def refused(code: str, message: str, details: Mapping[str, Any] | None = None) -> Exception:
    """`_execute.RefusedError` (imported here: `_execute` imports this module)."""
    from cosmiq.remote._execute import RefusedError

    return RefusedError(code, message, details)


def run(job: JobDocument, digest: str, lease: object) -> dict[str, Any]:
    """The digital job's result. `lease` is the site's (`_execute._lease`), or None in
    `cq.remote.local()`."""
    from cosmiq.remote._execute import _lease, first_line

    payload = cast(DigitalPayload, job.payload.digital)  # the caller's branch: not None
    seed, max_atoms = (None, None) if lease is None else _lease(lease)
    device = job.target.removeprefix("vqpu:")
    root = _root(payload, seed)
    profiles = _bundled()
    if device not in profiles:
        raise refused(
            "invalid_job",
            f"{device} has no digital profile on this box's cosmiq ({__version__}); profiles: "
            f"{', '.join(sorted(profiles))}",
        )
    profile = profiles[device]
    if payload.profile_version != profile.profile_version:
        raise refused(
            "unsupported_capabilities",
            f"the circuit was checked on {device}'s digital profile {payload.profile_version}, but "
            f"this box's cosmiq ({__version__}) has {profile.profile_version}; fix: run it with a "
            f"cosmiq that has profile {payload.profile_version}",
            {"device": device, "job": payload.profile_version, "box": profile.profile_version},
        )
    atoms = len(payload.register)
    if max_atoms is not None and atoms > max_atoms:
        raise refused(
            "invalid_job",
            f"the register has {atoms} atoms, above the virtual QPU's {max_atoms} (the emulated "
            "atoms the site allows); fix: fewer atoms",
            {"atoms": atoms, "max_atoms": max_atoms},
        )
    positions = np.asarray(payload.register, dtype=np.float64)
    try:
        compiled = compile_program(program(payload), profile, positions, True)
    except CosmiqError as failure:
        raise refused("invalid_job", first_line(failure)) from None
    shape = (len(payload.rows), payload.parameters)
    points = np.asarray(payload.rows, dtype=np.float64).reshape(shape)
    shots = int(job.shots or 1)  # 1..1000: the job's rules
    bits = sample(compiled, points, shots, root)
    spec = cached(device)
    read = bits[:, :, list(payload.measured)]
    return {
        "format": _jobs.RESULT_FORMAT,
        "job_digest": digest,
        "box": {"cosmiq": __version__, "capabilities_version": spec.device.capabilities_version},
        "outputs": {
            "expectations": {},
            "standard_error": {},
            "digital": {"bits": _ndarray.encode(read, "u1")},
        },
        "derivatives": None,
        "reports": [],
        "vqpu": {
            "device_id": spec.device.id,
            "capabilities_version": spec.device.capabilities_version,
            "calibration_id": spec.calibration.id,
            "emulator": f"cosmiq {__version__}",
            "shots_total": shots * len(payload.rows),
            "run_seconds": 0.0,  # `execute` writes the run's
            "profile_version": profile.profile_version,
        },
    }


def _root(payload: DigitalPayload, seed: int | None) -> int:
    """The simulator's root seed: the lease's (the payload's must be null), else the payload's."""
    if seed is not None:
        if payload.seed is not None:
            raise refused(
                "invalid_job",
                "payload.digital.seed: a virtual QPU job's seed is null: the box draws it from "
                "the site's lease",
            )
        return seed
    if payload.seed is None:
        raise refused(
            "invalid_job",
            "a digital job runs with the site's lease, or, in cq.remote.local(), with the seed "
            "in payload.digital.seed",
        )
    return int(payload.seed)


def program(payload: DigitalPayload) -> Program:
    """The payload as `cosmiq.digital`'s program: each angle dense over the parameters, and the
    measured qubits as clbits 0, 1, ... in order."""
    count = payload.parameters
    ops = tuple(
        Op(op.gate, tuple(op.qubits), tuple(_angle(a, count) for a in op.angles))
        for op in payload.ops
    )
    measures = dict(enumerate(payload.measured))
    names = tuple(f"p{k}" for k in range(count))
    return Program(payload.qubits, names, ops, measures)


def _angle(angle: float | DigitalAngle, count: int) -> Angle:
    coeffs = [0.0] * count
    if isinstance(angle, DigitalAngle):
        for k, a in zip(angle.index, angle.coeff, strict=True):
            coeffs[k] = a
        return Angle(tuple(coeffs), angle.const)
    return Angle(tuple(coeffs), float(angle))


def sample(
    compiled: Compiled, points: npt.NDArray[np.float64], shots: int, seed: int
) -> npt.NDArray[np.bool_]:
    """Every qubit's read bits, [rows, shots, N]: `cosmiq.qiskit.SamplerV2`'s with `noise=True`
    and one trajectory per shot (its `_pub`, without Qiskit)."""
    n = compiled.program.num_qubits
    rows = points.shape[0]
    chunks = plan(n, rows * shots, compiled.width, DEFAULT_MEMORY)
    bits = np.zeros((rows, shots, n), dtype=bool)
    for chunk in evolve(compiled, points, trajectories=shots, seed=seed, chunks=chunks):
        read(chunk, bits, compiled, shots, shots, seed)
    return bits


def read(
    chunk: Chunk,
    bits: npt.NDArray[np.bool_],
    compiled: Compiled,
    count: int,
    shots: int,
    seed: int,
) -> None:
    """`cosmiq.qiskit._sampler._read` with noise on, copied so the box needs no Qiskit (exit B2
    checks the two agree bit for bit): this chunk's shots into `bits`, shot j of a row from its
    trajectory j mod `count`, with the row's own outcome and readout uniforms."""
    n = compiled.program.num_qubits
    states = chunk.rows.shape[0]
    cdf = torch.cumsum(probabilities(chunk.psi), dim=1)
    most = (shots - 1) // count + 1
    j = chunk.trajectories[:, None] + count * torch.arange(most)[None, :]  # [states, most]
    valid = j < shots
    safe = torch.where(valid, j, 0)
    u = torch.empty((states, most), dtype=torch.float64)
    flips = torch.empty((states, most, n), dtype=torch.float64)
    lost = cast(torch.Tensor, chunk.lost)  # noise is always on here: never None
    for row in torch.unique(chunk.rows).tolist():
        here = chunk.rows == row
        u[here] = _noise.row_stream(seed, row, "digital-outcomes", shots)[safe[here]]
        stream = _noise.row_stream(seed, row, "digital-readout", shots * n).reshape(shots, n)
        flips[here] = stream[safe[here]]
    found = sample_outcomes(cdf, u)
    got = ((found[..., None] >> torch.arange(n)) & 1).to(torch.bool)
    got = _noise.readout(got, flips, lost[:, None, :], compiled.profile)
    rows = chunk.rows[:, None].expand(states, most)[valid].numpy()
    bits[rows, j[valid].numpy()] = got[valid].numpy()
