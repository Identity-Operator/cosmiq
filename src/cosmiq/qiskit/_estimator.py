"""`cosmiq.qiskit.EstimatorV2` (Stage 8.1a): Qiskit's estimator interface on the digital path's
simulator, on this machine.

- `noise=False`: exact expectation values of the ideal state; `stds` are 0.
- `noise=True` (exit A9): the mean over `trajectories` Pauli trajectories per parameter point,
  with `stds` the standard error over them (their standard deviation, ddof 1, over √T). The
  readout errors don't enter: an expectation value is of the state. A lost atom is held in 1.
- No shot noise: a pub's `precision` is recorded in the metadata, not applied.

Results have `StatevectorEstimator`'s shapes: `evs` and `stds` of the pub's shape (its
parameter values broadcast with its observables). Observables are Pauli sums (I, X, Y, Z)."""

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from qiskit.primitives import (
    BaseEstimatorV2,
    DataBin,
    EstimatorPub,
    EstimatorPubLike,
    PrimitiveJob,
    PrimitiveResult,
    PubResult,
)

from cosmiq._register import Register
from cosmiq.digital._simulate import (
    DEFAULT_MEMORY,
    Compiled,
    evolve,
    expectation,
    plan,
    seed_or_random,
)
from cosmiq.qiskit._convert import prepare
from cosmiq.qiskit._sampler import setup, whole

PAULIS = frozenset("IXYZ")


class EstimatorV2(BaseEstimatorV2):
    """Qiskit's `EstimatorV2` on the digital path, on this machine (docs/qiskit.md).

    - `device`, `register`, `seed`, `max_memory`: as `SamplerV2`'s.
    - `noise`: False for exact values, True for the trajectory mean and its standard error.
    - `trajectories`: per parameter point with noise (at least 2; default 4096).
    - `default_precision`: recorded, never applied (no shot noise).

    With `session=` (a vqpu:* session or `cq.remote.local()`) it's the remote estimator instead
    (Stage 8.1b, `cosmiq.qiskit._remote`): `EstimatorV2(session=..., register=..., device=None,
    seed=None, default_precision=0.05)`, with shot noise."""

    def __new__(cls, *args: Any, session: object = None, **kwargs: Any) -> "EstimatorV2":
        if session is not None:  # Stage 8.1b: the remote estimator
            from cosmiq.qiskit._remote import RemoteEstimatorV2

            remote: EstimatorV2 = super().__new__(RemoteEstimatorV2)
            return remote
        instance: EstimatorV2 = super().__new__(cls)
        return instance

    def __init__(
        self,
        *,
        device: str | None = None,
        register: Register,
        session: object = None,
        noise: bool = False,
        seed: int | None = None,
        trajectories: int = 4096,
        default_precision: float = 0.0,
        max_memory: int = DEFAULT_MEMORY,
    ) -> None:
        self._setup = setup(device, register, noise, seed, max_memory)
        whole(trajectories, "trajectories", 2)
        self._trajectories = trajectories
        self._default_precision = default_precision
        self._profile = self._setup.profile

    def run(
        self, pubs: Iterable[EstimatorPubLike], *, precision: float | None = None
    ) -> PrimitiveJob:
        """Converts and checks every pub now (refusals raise here), then runs them in a job."""
        value = self._default_precision if precision is None else precision
        coerced = [EstimatorPub.coerce(pub, value) for pub in pubs]
        s = self._setup
        work = []
        for pub in coerced:
            terms = [_terms(item) for item in _items(pub.observables)]
            work.append((pub, prepare(pub.circuit, self._profile, s.positions, s.noise), terms))
        job = PrimitiveJob(self._run, work)
        job._submit()
        return job

    def _run(
        self, work: list[tuple[EstimatorPub, Compiled, list[list[tuple[str, float]]]]]
    ) -> PrimitiveResult:
        results = [self._pub(pub, compiled, terms) for pub, compiled, terms in work]
        return PrimitiveResult(results, metadata={"version": 2})

    def _pub(
        self, pub: EstimatorPub, compiled: Compiled, terms: list[list[tuple[str, float]]]
    ) -> PubResult:
        s, program = self._setup, compiled.program
        n, shape = program.num_qubits, tuple(pub.shape)
        bindings = pub.parameter_values
        rows, kinds = math.prod(bindings.shape), len(terms)
        points = np.asarray(bindings.as_array(pub.circuit.parameters), np.float64)
        points = points.reshape(rows, len(program.parameters))
        row_of = np.broadcast_to(np.arange(rows).reshape(bindings.shape), shape)
        obs_of = np.broadcast_to(np.arange(kinds).reshape(pub.observables.shape), shape)
        need = np.zeros((rows, kinds), dtype=bool)
        need[row_of.ravel(), obs_of.ravel()] = True
        count = self._trajectories if s.noise else 1
        seed = seed_or_random(s.seed)
        chunks = plan(n, rows * count, compiled.width, s.max_memory)
        values = np.zeros((rows, count, kinds), dtype=np.float64)
        for chunk in evolve(compiled, points, trajectories=count, seed=seed, chunks=chunks):
            wanted = torch.from_numpy(need)[chunk.rows]  # [states, kinds]
            for k, observable in enumerate(terms):
                here = wanted[:, k]
                if not bool(here.any()):
                    continue
                psi = chunk.psi[here]
                total = torch.zeros(psi.shape[0], dtype=torch.float64)
                for label, coeff in observable:
                    total = total + coeff * expectation(psi, n, label)
                values[chunk.rows[here].numpy(), chunk.trajectories[here].numpy(), k] = (
                    total.numpy()
                )
        means = values.mean(axis=1)
        errors = np.zeros_like(means)
        if count > 1:
            errors = np.asarray(values.std(axis=1, ddof=1) / math.sqrt(count), dtype=np.float64)
        evs = np.asarray(means[row_of, obs_of], dtype=np.float64)
        stds = np.asarray(errors[row_of, obs_of], dtype=np.float64)
        metadata = {
            "target_precision": pub.precision,
            "circuit_metadata": pub.circuit.metadata,
            "device": s.device,
            "profile_version": compiled.profile.profile_version,
            "noise": s.noise,
            "seed": seed,
            "trajectories": count,
            "chunks": len(chunks),
        }
        return PubResult(DataBin(evs=evs, stds=stds, shape=shape), metadata=metadata)


def _items(observables: Any) -> list[Any]:
    """The pub's observables, flat, each a mapping from a Pauli string to its coefficient."""
    flat = observables.ravel()
    return [flat[i] for i in range(flat.size)]


def _terms(observable: Any) -> list[tuple[str, float]]:
    """(label, coefficient) pairs; a term with a projector (0, 1, +, -, r, l) raises
    ValueError, as Qiskit's StatevectorEstimator can't take it either."""
    pairs = [(str(label), float(np.real(coeff))) for label, coeff in observable.items()]
    for label, _ in pairs:
        if not set(label) <= PAULIS:
            raise ValueError(f"the observable term {label!r} isn't a Pauli string (I, X, Y, Z)")
    return pairs
