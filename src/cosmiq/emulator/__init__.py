"""The emulator: run a cosmiq program and get its final state, probabilities, expectation
values and shots, with exact gradients (Stage 2; docs/emulator.md).

The front end (`Emulator`, `NoiseModel`, the observables) and the engine (`_engine.evolve`)
meet at `_contracts.Problem`; docs/dev/stage-2.md has the split.
"""

from cosmiq.emulator._api import EmulationResult, Emulator
from cosmiq.emulator._noise import NoiseModel
from cosmiq.emulator._observables import (
    Observable,
    correlation,
    density,
    diagonal,
    probabilities,
    projector,
)
from cosmiq.emulator._report import EmulationReport

__all__ = [
    "EmulationReport",
    "EmulationResult",
    "Emulator",
    "NoiseModel",
    "Observable",
    "correlation",
    "density",
    "diagonal",
    "probabilities",
    "projector",
]
