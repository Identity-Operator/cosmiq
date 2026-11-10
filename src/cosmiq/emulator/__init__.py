"""The emulator: run a cosmiq program and get its final state, probabilities, expectation
values and shots, with exact gradients (Stage 2; docs/emulator.md).

`unverified_bypass_count()` is the number of calls in this process that ran past a refusal
through an `Emulator(..., unverified=...)` (Stage 6c-1); `UnverifiedWarning` is what each such
call warns.

The front end (`Emulator`, `NoiseModel`, the observables) and the engine (`_engine.evolve`)
meet at `_contracts.Problem`; docs/dev/stage-2.md has the split.
"""

from cosmiq._errors import UnverifiedWarning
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
from cosmiq.emulator._provenance import unverified_bypass_count
from cosmiq.emulator._report import EmulationReport

__all__ = [
    "EmulationReport",
    "EmulationResult",
    "Emulator",
    "NoiseModel",
    "Observable",
    "UnverifiedWarning",
    "correlation",
    "density",
    "diagonal",
    "probabilities",
    "projector",
    "unverified_bypass_count",
]
