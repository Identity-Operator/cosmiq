"""The emulator: run a cosmiq program and get its final state, probabilities, expectation
values and shots, with exact gradients (Stage 2; docs/emulator.md).

The front end (`Emulator`, `NoiseModel`, the observables) and the engine (`_engine.evolve`)
meet at `_contracts.Problem`; docs/dev/stage-2.md has the split.
"""

__all__: list[str] = []
