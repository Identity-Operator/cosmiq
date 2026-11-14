"""The built-in codes (Stage 8.4): Stim's generated `repetition_code:memory` and
`surface_code:rotated_memory_z`, at d = 3 or 5 with rounds = d (the tested sizes), each with a
heralded erasure on every qubit in every round. Other codes come in through `register_code`."""

import functools
from collections.abc import Callable

import stim

from cosmiq._errors import refuse
from cosmiq.qec._erasure import with_erasure
from cosmiq.qec._noise import Noise
from cosmiq.qec._protocols import Code, Erasure

TASKS = {"surface": "surface_code:rotated_memory_z", "repetition": "repetition_code:memory"}
"""Each built-in code's Stim task."""
DISTANCES = (3, 5)
"""The tested distances (exits Q1-Q4); rounds = d."""


class StimCode:
    """A built-in code at distance d (`qec.code("surface", 5)`): its memory circuit, with rounds =
    d, and its erasure locations."""

    def __init__(self, name: str, distance: int) -> None:
        if type(distance) is not int or distance not in DISTANCES:
            refuse("QEC_DISTANCE", name=name, d=repr(distance), rounds="d")
        self.name = name
        self._distance = distance

    @property
    def distance(self) -> int:
        """The code distance: 3 or 5."""
        return self._distance

    def circuit(self, noise: Noise, rounds: int) -> stim.Circuit:
        """Stim's generated circuit at `noise`, with a heralded erasure on every qubit in every
        round. Only rounds = d is tested; any other is refused (`QEC_DISTANCE`)."""
        if type(rounds) is not int or rounds != self._distance:
            refuse("QEC_DISTANCE", name=self.name, d=self._distance, rounds=repr(rounds))
        return self._build(noise)[0]

    def erasure_locations(self) -> tuple[Erasure, ...]:
        """Every erasure location, by herald record index: the same at every noise."""
        return self._build(Noise(0.0))[1]

    def _build(self, noise: Noise) -> tuple[stim.Circuit, tuple[Erasure, ...]]:
        base = stim.Circuit.generated(
            TASKS[self.name],
            distance=self._distance,
            rounds=self._distance,
            after_clifford_depolarization=noise.p,
            before_round_data_depolarization=noise.p_idle or 0.0,
            before_measure_flip_probability=noise.p_measure or 0.0,
            after_reset_flip_probability=noise.p_reset or 0.0,
        )
        return with_erasure(base, noise.p_loss, self._distance)


_CODES: dict[str, Callable[[int], Code]] = {
    name: functools.partial(StimCode, name) for name in TASKS
}


def register_code(name: str, factory: Callable[[int], Code]) -> None:
    """Adds a code: `memory_experiment(name, d=..., ...)` then calls `factory(d)` for a `Code`.
    A name that's taken is refused (ValueError)."""
    if not isinstance(name, str) or not name:
        raise TypeError("a code's name is a non-empty string")
    if not callable(factory):
        raise TypeError("a code's factory must be callable")
    if name in _CODES:
        raise ValueError(f"code {name!r} is already registered")
    _CODES[name] = factory


def code(name: str, d: int) -> Code:
    """A code by name at distance d: "surface" or "repetition" (d = 3 or 5), or a registered
    one. Any other name is refused (`QEC_CODE`)."""
    if not isinstance(name, str) or name not in _CODES:
        refuse("QEC_CODE", name=repr(name), available=", ".join(sorted(_CODES)))
    return _CODES[name](d)
