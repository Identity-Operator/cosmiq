"""The memory experiment (Stage 8.4): sample a code's circuit, read the heralds, decode.

The read is frozen (contracts 8.4), one code path for the decoder and the herald count:
1. measurements from `circuit.compile_sampler(seed=...)`;
2. the herald columns, by the record indices kept in the code's erasure locations;
3. detection events and observables from `compile_m2d_converter()` on the same record.
`compile_detector_sampler()` is never used: it would drop the heralds."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import stim

from cosmiq.qec._codes import code as _code
from cosmiq.qec._decode import decoder as _decoder
from cosmiq.qec._decode import decoding_graph
from cosmiq.qec._noise import Noise
from cosmiq.qec._protocols import Erasure


@dataclass(frozen=True, eq=False)
class Samples:
    """One sampling of a circuit: `detectors` and `observables` (shots x each, bool) and
    `erased` (shots x erasure locations: which heralds fired)."""

    detectors: npt.NDArray[np.bool_]
    observables: npt.NDArray[np.bool_]
    erased: npt.NDArray[np.bool_]


def sample(
    circuit: stim.Circuit, erasures: Sequence[Erasure], shots: int, seed: int | None = None
) -> Samples:
    """`shots` shots of `circuit`, read the frozen way: the measurement record, its herald
    columns at `erasures`' record indices, and its detection events and observables."""
    measurements = circuit.compile_sampler(seed=seed).sample(shots)
    columns = np.asarray([erasure.record for erasure in erasures], dtype=np.intp)
    erased = np.asarray(measurements[:, columns], dtype=bool)
    detectors, observables = circuit.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True
    )
    return Samples(np.asarray(detectors, dtype=bool), np.asarray(observables, dtype=bool), erased)


@dataclass(frozen=True, eq=False)
class Result:
    """A memory experiment's outcome.

    - `logical_error_rate`: the fraction of shots where a predicted observable flip was wrong;
    - `sigma`: its binomial standard error, sqrt(r (1 - r) / shots);
    - `heralds_per_shot`: the mean number of heralds that fired;
    - `samples` and `predictions`: the shots themselves and the decoder's predictions."""

    code: str
    distance: int
    noise: Noise
    decoder: str
    shots: int
    seed: int | None
    logical_error_rate: float
    sigma: float
    heralds_per_shot: float
    samples: Samples
    predictions: npt.NDArray[np.bool_]

    @property
    def failures(self) -> npt.NDArray[np.bool_]:
        """Per shot: True where the prediction was wrong."""
        wrong: npt.NDArray[np.bool_] = np.any(
            self.predictions != self.samples.observables, axis=1
        )
        return wrong


def memory_experiment(
    code: str,
    d: int,
    noise: Noise,
    shots: int,
    decoder: str = "loss_aware",
    seed: int | None = None,
) -> Result:
    """A memory experiment: `code` ("surface", "repetition" or a registered one) at distance
    `d` with rounds = d, `shots` shots at `noise`, decoded by `decoder` ("loss_aware",
    "loss_blind" or a registered one). The same seed gives the same detection events and
    decisions on the same Stim version, machine architecture and SIMD width (as Stim documents
    its seeds); nothing is claimed across machines."""
    if not isinstance(noise, Noise):
        raise TypeError(f"noise must be a qec.Noise, not {type(noise).__name__}")
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
        raise ValueError(f"shots must be a positive integer, not {shots!r}")
    made = _code(code, d)
    solver = _decoder(decoder)
    circuit = made.circuit(noise, made.distance)
    erasures = made.erasure_locations()
    samples = sample(circuit, erasures, shots, seed)
    predictions = np.asarray(
        solver.decode(decoding_graph(circuit, erasures), samples.detectors, samples.erased),
        dtype=bool,
    )
    rate = float(np.mean(np.any(predictions != samples.observables, axis=1)))
    return Result(
        code=code,
        distance=made.distance,
        noise=noise,
        decoder=decoder,
        shots=shots,
        seed=seed,
        logical_error_rate=rate,
        sigma=math.sqrt(rate * (1 - rate) / shots),
        heralds_per_shot=float(samples.erased.sum(axis=1).mean()),
        samples=samples,
        predictions=predictions,
    )
