"""E7 with Braket's own code: our export parses as `braket.ir.ahs.Program` (the pydantic.v1
model), and Braket's simulator validators, which warn on values that look non-SI, raise
nothing with warnings as errors. Plus E8 on Braket's local simulator, in both local-detuning
modes, against our reference: the pair resonance (the signs of Δ and δ, against the
interaction) and the Ramsey sequence (φ's sign against δ's)."""

import math
import warnings
from typing import Any

import numpy as np
import pytest
from tests.reference._expm import evolve, rydberg_probabilities
from tests.reference._ramsey import expected, ramsey
from tests.reference._resonance import HALF_V, negated_braket, pair
from tests.reference._schedules import schedule

from cosmiq.devices import get
from cosmiq.export import shots_to_braket_bits, to_braket_ahs
from cosmiq.export._braket import braket_bits_to_shots
from cosmiq.results import RYDBERG

pytest.importorskip("braket.ir.ahs")
pytest.importorskip("braket.analog_hamiltonian_simulator")

from braket.analog_hamiltonian_simulator.rydberg.constants import (
    capabilities_constants,
)
from braket.analog_hamiltonian_simulator.rydberg.numpy_solver import rk_run
from braket.analog_hamiltonian_simulator.rydberg.rydberg_simulator import (
    RydbergAtomSimulator,
)
from braket.analog_hamiltonian_simulator.rydberg.rydberg_simulator_helpers import (
    get_blockade_configurations,
)
from braket.analog_hamiltonian_simulator.rydberg.rydberg_simulator_unit_converter import (
    convert_unit,
)
from braket.analog_hamiltonian_simulator.rydberg.validators.ir_validator import (
    validate_program,
)
from braket.ir.ahs import Program

C6 = get("cosmiq-ref-1").species.c6


def _parse(program: dict[str, Any]) -> Program:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parsed = Program.parse_obj(program)
        validate_program(parsed, capabilities_constants())
    return parsed


@pytest.mark.parametrize(
    "data",
    [schedule(), schedule(weights=[1.0, 0.5]), ramsey(0.7, 2.0), pair(HALF_V)],
    ids=["global", "local", "ramsey", "pair"],
)
@pytest.mark.parametrize("mode", ["rewrite", "direct"])
def test_braket_parses_and_validates_our_export(data: Any, mode: Any) -> None:
    program = to_braket_ahs(data, local_detuning=mode)
    parsed = _parse(program)
    if data.local_weights is None:
        assert program["hamiltonian"]["localDetuning"] == []
        assert parsed.hamiltonian.localDetuning == []
    # SI magnitudes: 1 µs is 1e-6 s, 3 µm is 3e-6 m, 10 rad/µs is 1e7 rad/s.
    times = parsed.hamiltonian.drivingFields[0].amplitude.time_series.times
    assert float(times[-1]) == pytest.approx(data.duration * 1e-6)
    assert float(parsed.setup.ahs_register.sites[0][0]) == pytest.approx(
        data.positions[0][0] * 1e-6
    )


def test_a_non_si_program_would_have_warned() -> None:
    # The validators are a units test only if they do warn on µs-scale numbers.
    program = to_braket_ahs(schedule())
    program["hamiltonian"]["drivingFields"][0]["amplitude"]["time_series"]["times"] = [
        0,
        0.1,
        0.9,
        30.0,
    ]
    for field in ("phase", "detuning"):
        program["hamiltonian"]["drivingFields"][0][field]["time_series"]["times"][-1] = 30.0
    with pytest.raises(UserWarning, match="SI units"):
        _parse(program)


def _braket_configurations(program: dict[str, Any], steps: int = 500) -> dict[str, float]:
    """The probability of each configuration ("gr": atom 0 in g, atom 1 in r) from Braket's
    own solver, exactly (no shot noise)."""
    converted = convert_unit(_parse(program))
    configurations = get_blockade_configurations(converted.setup.ahs_register, 0.0)
    end = float(converted.hamiltonian.drivingFields[0].amplitude.time_series.times[-1])
    states = rk_run(converted, configurations, np.linspace(0, end, steps), C6)
    probabilities = np.abs(np.asarray(states[-1])) ** 2
    return {config: float(p) for config, p in zip(configurations, probabilities, strict=True)}


def _braket_probabilities(program: dict[str, Any], steps: int = 500) -> np.ndarray[Any, Any]:
    """P_r per atom from Braket's own solver."""
    configurations = _braket_configurations(program, steps)
    count = len(program["setup"]["ahs_register"]["sites"])
    return np.array(
        [sum(p for config, p in configurations.items() if config[i] == "r") for i in range(count)]
    )


@pytest.mark.parametrize(("phi", "depth"), [(0.7, 2.0), (-0.7, 2.0), (1.3, 5.0), (2.5, 3.0)])
@pytest.mark.parametrize("mode", ["rewrite", "direct"])
def test_the_ramsey_signs_agree_with_braket(phi: float, depth: float, mode: Any) -> None:
    data = ramsey(phi, depth)
    ours = rydberg_probabilities(evolve(data, c6=C6))
    theirs = _braket_probabilities(to_braket_ahs(data, local_detuning=mode))
    assert theirs == pytest.approx(ours, abs=2e-3)
    assert theirs == pytest.approx(expected(phi, depth), abs=2e-3)
    # φ or δ flipped alone (one number: cos is even) would be far off. A joint flip of φ, Δ
    # and δ would not, with V ≈ 0: the pair resonance below catches that.
    flipped = (1 + math.cos(-depth * 0.596 + phi)) / 2
    if abs(flipped - expected(phi, depth)[0]) > 0.1:
        assert abs(theirs[0] - flipped) > 0.05


@pytest.mark.parametrize("mode", ["rewrite", "direct"])
def test_the_pair_resonance_agrees_with_braket(mode: Any) -> None:
    # P-M1 on Braket's own simulator: the pair, resonant at Δ + δ = +V/2 under our
    # convention, ends in |rr⟩ there; at -V/2, or with φ, Δ and δ negated, it doesn't.
    ours = np.abs(evolve(pair(HALF_V), c6=C6, dt=0.004)) ** 2
    program = to_braket_ahs(pair(HALF_V), local_detuning=mode)
    theirs = _braket_configurations(program, steps=1000)
    assert [theirs[c] for c in ("gg", "gr", "rg", "rr")] == pytest.approx(ours.tolist(), abs=2e-3)
    assert theirs["rr"] > 0.98
    assert _braket_configurations(negated_braket(program), steps=1000)["rr"] < 0.01
    opposite = to_braket_ahs(pair(-HALF_V), local_detuning=mode)
    assert _braket_configurations(opposite, steps=1000)["rr"] < 0.01


def test_braket_simulator_runs_the_export() -> None:
    program = Program.parse_obj(to_braket_ahs(ramsey(0.0, 0.0)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = RydbergAtomSimulator().run(
            program, shots=50, steps=400, rydberg_interaction_coef=C6 * 1e-30
        )
    # φ = 0 and δ = 0: two π/2 pulses make a π pulse, so every atom ends in |r⟩ (post 0).
    bits = {
        "pre_sequence": [m.shotResult.preSequence for m in result.measurements],
        "post_sequence": [m.shotResult.postSequence for m in result.measurements],
    }
    shots = braket_bits_to_shots(bits)
    assert shots.labels.tolist() == [[RYDBERG, RYDBERG]] * 50
    assert shots_to_braket_bits(shots) == bits
