"""Export conformance on Pulser (Stage 8.6, D87; notes/stage-8-contracts-a.md, 8.6): X2, and
X3 under X2's rule. Each corpus program (tests/reference/_corpus.py) is exported with
`to_pulser(schedule, spec=cosmiq-ref-1)`, rebuilt by `Sequence.from_abstract_repr` on the
device built from the schedule, and run offline on `QutipEmulator`. The solver is at the same
tight options as test_emulator_pulser.py, and the deprecation warning is filtered by its exact
text (warnings are errors here). Pulser's basis is [r, g], so its index is D-1-b in ours. The
reference is cosmiq's emulator, noise off, on 1 ns cells.

X2 passes when the total variation distance between the probability vectors is <= 1e-3 for
every program, and the Ramsey programs' probabilities are each within 1e-3.

X3's controls corrupt the export's JSON (the exporter isn't touched). Each must fail X2's rule
on its programs: (a) every pulse's detuning x 1.02 on at least half of the programs with
Δ != 0; (b) every pulse's phase sign flipped on at least one Ramsey program; (c) the detuning
map's weights reversed on at least one local program.

Reported, not graded: the same exports with each ramp re-encoded through the PWL's midpoint
samples. Pulser samples a ramp of d ns as start + k·(stop - start)/(d - 1); this puts
PWL(a + k + 1/2) at sample k instead, a test of how much X2's distance comes from the ramp
encoding.

With COSMIQ_CONFORMANCE_OUT set, every number is written there as JSON, unrounded.
"""

import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.reference._corpus import REF, Program, programs, reference

from cosmiq.export import to_pulser

pytest.importorskip("pulser")
pytest.importorskip("pulser_simulation")

from pulser import Sequence
from pulser_simulation import QutipEmulator

CORPUS = programs()
IDS = [p.name for p in CORPUS]
DT = 0.001
"""µs: cosmiq's cells, X2's reference."""
TVD_MAX = 1e-3
RAMSEY_MAX = 1e-3
TIGHT = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 100_000, "max_step": 1e-4}
OUT = os.environ.get("COSMIQ_CONFORMANCE_OUT")
_REFERENCES: dict[str, Any] = {}


def record(name: str, payload: dict[str, Any]) -> None:
    if OUT:
        Path(OUT).mkdir(parents=True, exist_ok=True)
        (Path(OUT) / f"{name}.json").write_text(json.dumps(payload, indent=1))


def ours(program: Program) -> Any:
    if program.name not in _REFERENCES:
        _REFERENCES[program.name] = reference(program, DT)
    return _REFERENCES[program.name]


def pulser_probabilities(text: str) -> Any:
    """Pulser's final probabilities, in our state order."""
    sequence = Sequence.from_abstract_repr(text)
    assert sequence.device.interaction_coeff == REF.species.c6
    emulator = QutipEmulator.from_sequence(sequence)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="QutipEmulator is deprecated", category=DeprecationWarning
        )
        result = emulator.run(**TIGHT)
    final = np.asarray(result.get_final_state(ignore_global_phase=False).full()).ravel()
    return np.abs(final[::-1]) ** 2


def x2(text: str, program: Program) -> dict[str, Any]:
    theirs = pulser_probabilities(text)
    difference = np.abs(ours(program) - theirs)
    tvd = 0.5 * float(difference.sum())
    worst = float(difference.max())
    passes = tvd <= TVD_MAX and (not program.ramsey or worst <= RAMSEY_MAX)
    return {"tvd": tvd, "max_abs_difference": worst, "ramsey": program.ramsey, "passes": passes}


def native(program: Program) -> str:
    return to_pulser(program.schedule, spec=REF)


def _scaled(waveform: dict[str, Any], factor: float) -> dict[str, Any]:
    if waveform["kind"] == "constant":
        return {**waveform, "value": waveform["value"] * factor}
    if waveform["kind"] == "ramp":
        return {**waveform, "start": waveform["start"] * factor, "stop": waveform["stop"] * factor}
    return {**waveform, "waveforms": [_scaled(w, factor) for w in waveform["waveforms"]]}


def corrupted(text: str, how: str) -> str:
    """X3's controls on the export's JSON: "delta" (x 1.02), "phase" (sign) or "pattern"."""
    sequence = json.loads(text)
    for op in sequence["operations"]:
        if how == "delta" and op["op"] == "pulse":
            op["detuning"] = _scaled(op["detuning"], 1.02)
        elif how == "phase" and op["op"] == "pulse":
            op["phase"] = -op["phase"]
        elif how == "pattern" and op["op"] == "config_detuning_map":
            traps = op["detuning_map"]["traps"]
            weights = [trap["weight"] for trap in traps][::-1]
            for trap, weight in zip(traps, weights, strict=True):
                trap["weight"] = weight
    out = json.dumps(sequence)
    assert json.loads(out) != json.loads(text)
    return out


@pytest.mark.parametrize("program", CORPUS, ids=IDS)
def test_x2_pulser_matches_cosmiq(program: Program) -> None:
    result = x2(native(program), program)
    record(f"pulser-x2-{program.name}", result)
    assert result["tvd"] <= TVD_MAX, result
    if program.ramsey:
        assert result["max_abs_difference"] <= RAMSEY_MAX, result


def _control(how: str, chosen: list[Program]) -> list[str]:
    """The programs on which the corrupted export fails X2's rule; every number recorded."""
    failed = []
    for program in chosen:
        result = x2(corrupted(native(program), how), program)
        record(f"pulser-x3-{how}-{program.name}", result)
        if not result["passes"]:
            failed.append(program.name)
    record(f"pulser-x3-{how}", {"programs": [p.name for p in chosen], "failed": failed})
    return failed


def test_x3a_pulser_delta_scaled_fails_on_half_the_detuned_programs() -> None:
    detuned = [p for p in CORPUS if p.detuned]
    assert len(detuned) == 11
    failed = _control("delta", detuned)
    assert 2 * len(failed) >= len(detuned), failed


def test_x3b_pulser_phase_flipped_fails_on_a_ramsey_program() -> None:
    assert len(_control("phase", [p for p in CORPUS if p.ramsey])) >= 1


def test_x3c_pulser_pattern_reversed_fails_on_a_local_program() -> None:
    assert len(_control("pattern", [p for p in CORPUS if p.local])) >= 1


def _midpoints(waveform: dict[str, Any]) -> dict[str, Any]:
    if waveform["kind"] == "composite":
        return {**waveform, "waveforms": [_midpoints(w) for w in waveform["waveforms"]]}
    if waveform["kind"] == "constant":
        return waveform
    start, stop, d = waveform["start"], waveform["stop"], waveform["duration"]
    half = 0.5 * (stop - start) / d
    return {**waveform, "start": start + half, "stop": stop - half}


@pytest.mark.parametrize("program", CORPUS, ids=IDS)
def test_reported_pulser_with_midpoint_ramps(program: Program) -> None:
    sequence = json.loads(native(program))
    for op in sequence["operations"]:
        if op["op"] == "pulse":
            op["amplitude"] = _midpoints(op["amplitude"])
            op["detuning"] = _midpoints(op["detuning"])
        elif op["op"] == "add_dmm_detuning":
            op["waveform"] = _midpoints(op["waveform"])
    result = x2(json.dumps(sequence), program)
    record(f"pulser-extra-midpoints-{program.name}", result)
    assert result["tvd"] >= 0.0  # reported, not graded
