"""Export conformance on Braket (Stage 8.6, D87; notes/stage-8-contracts-a.md, 8.6): X1, and
X3 under X1's rule. Each corpus program (tests/reference/_corpus.py) is exported as a user
would, `to_braket_ahs(schedule, local_detuning=mode, spec=cosmiq-ref-1)`, so the rewrite is
re-checked against the device. It is then parsed as `braket.ir.ahs.Program` and run on
`RydbergAtomSimulator`, the simulator `LocalSimulator("braket_ahs")` dispatches to, offline,
with cosmiq-ref-1's C6, for 10^5 shots. Warnings are errors.

Braket's steps are 0.5 ns, the lead's ruling. Braket holds H at the left point of each step,
which delays the drive by half a step against a phase edge. At 0.5 ns that's about 9e-4 in
the probabilities at most, well under what 10^5 shots resolve (about 3e-3). The reference is
cosmiq's emulator, noise off, on 1 ns cells.

X1 passes when a G-test of the shot counts against cosmiq's probabilities gives p >= 1e-4 for
every program. The bins: every configuration whose expected count is below 5 is pooled into
one bin (Cochran's rule); if that pool still expects fewer than 5, it joins the smallest other
bin. df = bins - 1, p = chi2.sf(G, df). Fixed before the run.

X3's controls corrupt the export's dict (the exporter isn't touched). Each must fail X1's rule
on its programs: (a) the global detuning x 1.02 on at least half of the programs with Δ != 0;
(b) the phase sign flipped on at least one Ramsey program; (c) the local pattern reversed on at
least one local program.

Reported, not graded: the same programs as their own 4 ns cells, a PWL through each cell's
midpoint sample at its left point (`cq.sampled`), exported without spec= (4 ns segments
aren't a device program) and run at 4 ns steps against cosmiq on 4 ns cells. Both then
evolve the same piecewise-constant H, as in test_emulator_braket.py.

With COSMIQ_CONFORMANCE_OUT set, every number is written there as JSON, unrounded.
"""

import copy
import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from tests.reference._corpus import REF, Program, programs, reference

import cosmiq as cq
from cosmiq.devices import check
from cosmiq.export import to_braket_ahs

pytest.importorskip("braket.ir.ahs")
pytest.importorskip("braket.analog_hamiltonian_simulator")

from braket.analog_hamiltonian_simulator.rydberg.rydberg_simulator import RydbergAtomSimulator
from braket.ir.ahs import Program as AhsProgram
from scipy.stats import chi2

CORPUS = programs()
IDS = [p.name for p in CORPUS]
SHOTS = 100_000
STEP = 0.0005
"""µs: Braket's steps for X1 and X3."""
DT = 0.001
"""µs: cosmiq's cells, X1's reference."""
CELL = 0.004
"""µs: the reported extra's cells and steps."""
P_MIN = 1e-4
C6_SI = REF.species.c6 * 1e-30
"""rad·m⁶/s, Braket's unit."""
OUT = os.environ.get("COSMIQ_CONFORMANCE_OUT")
_REFERENCES: dict[tuple[str, float], Any] = {}


def record(name: str, payload: dict[str, Any]) -> None:
    if OUT:
        Path(OUT).mkdir(parents=True, exist_ok=True)
        (Path(OUT) / f"{name}.json").write_text(json.dumps(payload, indent=1))


def ours(program: Program, dt: float) -> Any:
    key = (program.name, dt)
    if key not in _REFERENCES:
        _REFERENCES[key] = reference(program, dt)
    return _REFERENCES[key]


def counts(export: dict[str, Any], program: Program, step: float, seed: int) -> Any:
    """Braket's shot counts, indexed in cosmiq's state order (post 1 = ground = bit 0)."""
    parsed = AhsProgram.parse_obj(export)
    steps = round(program.schedule.duration / step) + 1
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = RydbergAtomSimulator().run(
                parsed, shots=SHOTS, steps=steps, rydberg_interaction_coef=C6_SI
            )
    finally:
        np.random.set_state(state)
    out = np.zeros(2**program.atoms, dtype=np.int64)
    for measurement in result.measurements:
        post = measurement.shotResult.postSequence
        out[int("".join("0" if bit == 1 else "1" for bit in post), 2)] += 1
    assert int(out.sum()) == SHOTS
    return out


def g_test(observed: Any, probabilities: Any) -> dict[str, Any]:
    """G, df and p, with Cochran's pooling (module docstring)."""
    expected = observed.sum() * probabilities / probabilities.sum()
    big = expected >= 5
    o, e = list(observed[big].astype(float)), list(expected[big])
    if not big.all():
        pooled_o, pooled_e = float(observed[~big].sum()), float(expected[~big].sum())
        if pooled_e >= 5 or not e:
            o.append(pooled_o)
            e.append(pooled_e)
        else:
            k = int(np.argmin(e))
            o[k] += pooled_o
            e[k] += pooled_e
    o_bins, e_bins = np.asarray(o), np.asarray(e)
    seen = o_bins > 0
    g = 2.0 * float(np.sum(o_bins[seen] * np.log(o_bins[seen] / e_bins[seen])))
    df = len(o_bins) - 1
    return {"G": g, "df": df, "p": float(chi2.sf(g, df)), "bins": len(o_bins)}


def x1(export: dict[str, Any], program: Program, seed: int) -> dict[str, Any]:
    observed = counts(export, program, STEP, seed)
    probabilities = ours(program, DT)
    result = g_test(observed, probabilities)
    result["max_abs_frequency_error"] = float(np.abs(observed / SHOTS - probabilities).max())
    result["passes"] = result["df"] >= 1 and result["p"] >= P_MIN
    return result


def native(program: Program) -> dict[str, Any]:
    return to_braket_ahs(program.schedule, local_detuning=program.mode, spec=REF)


def corrupted(export: dict[str, Any], how: str) -> dict[str, Any]:
    """X3's controls on the export's dict: "delta" (x 1.02), "phase" (sign) or "pattern"."""
    out = copy.deepcopy(export)
    field = out["hamiltonian"]["drivingFields"][0]
    if how == "delta":
        series = field["detuning"]["time_series"]
        series["values"] = [v * 1.02 for v in series["values"]]
    elif how == "phase":
        series = field["phase"]["time_series"]
        series["values"] = [-v for v in series["values"]]
    else:
        shift = out["hamiltonian"]["localDetuning"][0]["magnitude"]
        shift["pattern"] = shift["pattern"][::-1]
    assert out != export
    return out


def test_the_corpus_is_inside_ref1s_limits() -> None:
    assert len(CORPUS) == 12
    assert sorted({p.atoms for p in CORPUS}) == [1, 2, 3, 4, 5, 6]
    for program in CORPUS:
        assert check(program.schedule, REF) == [], program.name
    assert {p.mode for p in CORPUS if p.local} == {"rewrite", "direct"}
    for program in CORPUS:  # X3(c) reverses the pattern: a palindrome couldn't be corrupted
        weights = list(program.schedule.local_weights or [])
        assert weights == [] or weights != weights[::-1], program.name
    assert [p.name for p in CORPUS if p.ramsey] == ["ramsey-1", "ramsey-local-2"]
    assert len({p.seed for p in CORPUS}) == 12


@pytest.mark.parametrize("program", CORPUS, ids=IDS)
def test_x1_braket_shots_match_cosmiq(program: Program) -> None:
    result = x1(native(program), program, program.seed)
    record(f"braket-x1-{program.name}", result)
    assert result["df"] >= 1
    assert result["p"] >= P_MIN, result


def _control(how: str, chosen: list[Program], offset: int) -> list[str]:
    """The programs on which the corrupted export fails X1's rule; every number recorded."""
    failed = []
    for program in chosen:
        result = x1(corrupted(native(program), how), program, program.seed + offset)
        record(f"braket-x3-{how}-{program.name}", result)
        if not result["passes"]:
            failed.append(program.name)
    record(f"braket-x3-{how}", {"programs": [p.name for p in chosen], "failed": failed})
    return failed


def test_x3a_braket_delta_scaled_fails_on_half_the_detuned_programs() -> None:
    detuned = [p for p in CORPUS if p.detuned]
    assert len(detuned) == 11
    failed = _control("delta", detuned, 100)
    assert 2 * len(failed) >= len(detuned), failed


def test_x3b_braket_phase_flipped_fails_on_a_ramsey_program() -> None:
    assert len(_control("phase", [p for p in CORPUS if p.ramsey], 200)) >= 1


def test_x3c_braket_pattern_reversed_fails_on_a_local_program() -> None:
    assert len(_control("pattern", [p for p in CORPUS if p.local], 300)) >= 1


def cells(s: cq.Schedule) -> cq.Schedule:
    """The schedule's own 4 ns cells, as a PWL through each cell's midpoint sample at its
    left point, where Braket reads H; untargeted (4 ns segments aren't a device program)."""
    samples = s.sample(CELL)

    def through(values: torch.Tensor) -> cq.Waveform:
        row = values[0].detach()
        return cq.sampled(CELL, torch.cat([row, row[-1:]]))

    phase = s.channels["phase"]
    drive = cq.GlobalDrive(
        through(samples.amplitude),
        through(samples.detuning),
        phase=cq.pwc(phase.times, phase.values[0].tolist()),
    )
    local = None
    if samples.local_detuning is not None and s.local_weights is not None:
        local = cq.LocalDetuning(list(s.local_weights), through(samples.local_detuning))
    return cq.Schedule.from_drive(s.register, cq.Drive(drive, local))


@pytest.mark.parametrize("program", CORPUS, ids=IDS)
def test_reported_braket_on_4ns_cells(program: Program) -> None:
    export = to_braket_ahs(cells(program.schedule), local_detuning=program.mode)
    observed = counts(export, program, CELL, program.seed + 400)
    probabilities = ours(program, CELL)
    result = g_test(observed, probabilities)
    result["max_abs_frequency_error"] = float(np.abs(observed / SHOTS - probabilities).max())
    record(f"braket-extra-4ns-{program.name}", result)
    assert result["df"] >= 1  # reported, not graded: p isn't asserted
