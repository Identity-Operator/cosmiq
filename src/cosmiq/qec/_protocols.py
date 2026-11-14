"""The plug-in seams (Stage 8.4, D88): what a code and a decoder must provide, so that other
codes and decoders (qLDPC's, once a path to them needs no legal judgment) can be added later
through `qec.register_code` and `qec.register_decoder`."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from cosmiq.qec._decode import Problem
    from cosmiq.qec._noise import Noise


@dataclass(frozen=True)
class Erasure:
    """One place where an atom can be lost and replaced: a heralded erasure. When it fires, its
    herald bit in the measurement record is 1 and the qubit gets I, X, Y or Z, each with
    probability 1/4."""

    qubit: int
    round: int
    """0-based."""
    record: int
    """The herald's absolute index in the circuit's measurement record."""


class Code(Protocol):
    """A code: its memory-experiment circuit and where its erasures are.

    `circuit(noise, rounds)` returns a Stim circuit whose measurement record holds one herald
    bit per erasure location; `erasure_locations()` lists those locations for the circuit built
    with `rounds = distance`, which is what `memory_experiment` builds."""

    @property
    def distance(self) -> int:
        """The code distance."""

    def circuit(self, noise: "Noise", rounds: int) -> Any:
        """The memory experiment as a `stim.Circuit`, with its heralded erasures."""

    def erasure_locations(self) -> tuple[Erasure, ...]:
        """Every erasure location of `circuit(noise, rounds=distance)`, by herald record index."""


class Decoder(Protocol):
    """A decoder: observable flips predicted from detection events and heralds.

    Both methods take the `Problem` (the circuit, its erasure locations, its undecomposed
    detector error model and the erasure map keyed by error mechanism), `detectors` (shots x
    detectors, bool) and `erased` (shots x erasure locations, bool: which heralds fired). Nothing
    asks for a graphlike error model: a decoder that needs a matching graph builds it."""

    def decode(
        self,
        problem: "Problem",
        detectors: npt.NDArray[np.bool_],
        erased: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.bool_]:
        """The predicted observable flips, shots x observables."""

    def weight(
        self,
        problem: "Problem",
        detectors: npt.NDArray[np.bool_],
        erased: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.float64]:
        """The total weight of each shot's correction (the exits compare it to a reference's)."""
