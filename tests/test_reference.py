"""The test-only reference simulator (tests/reference/_expm.py) against closed forms, so the
sign tests that use it (E8) rest on something checked, and the sign tests themselves: the
pair resonance pins the signs of Δ and δ against the interaction, and the Ramsey sequence
pins φ's against δ's."""

import math
from typing import Any

import numpy as np
import pytest

from cosmiq._wire import ScheduleData
from cosmiq.devices import check, get
from cosmiq.export import to_braket_ahs, to_pulser
from reference._expm import evolve, evolve_braket, hamiltonian, rydberg_probabilities
from reference._ramsey import OMEGA, expected, ramsey
from reference._resonance import DEPTH, HALF_V, V, negated, negated_braket, pair
from reference._schedules import channel, schedule

C6 = get("cosmiq-ref-1").species.c6
PAIR_DT = 0.01
"""µs: the pair's reference step (P_rr is within 1e-5 of a 1 ns step)."""


def _constant(omega: float, delta: float, duration: float, positions: Any) -> ScheduleData:
    return schedule(
        positions=positions,
        channels=[
            channel("amplitude", [0.0, duration], [omega, omega]),
            channel("detuning", [0.0, duration], [delta, delta]),
            channel("phase", [0.0, duration], [0.3]),
        ],
    )


@pytest.mark.parametrize("delta", [0.0, 3.0, -3.0])
def test_rabi_oscillations_match_the_closed_form(delta: float) -> None:
    omega, duration = 5.0, 0.7
    data = _constant(omega, delta, duration, [[0.0, 0.0]])
    (p,) = rydberg_probabilities(evolve(data, c6=C6, dt=0.05))
    rate = math.hypot(omega, delta)
    assert p == pytest.approx(omega**2 / rate**2 * math.sin(rate * duration / 2) ** 2, abs=1e-12)


def test_two_close_atoms_are_blockaded() -> None:
    data = _constant(5.0, 0.0, 0.628, [[-2.5, 0.0], [2.5, 0.0]])  # V = 347 rad/µs >> Ω
    state = evolve(data, c6=C6, dt=0.002)
    assert abs(state[3]) ** 2 < 1e-3
    # The pair oscillates at √2·Ω between |gg⟩ and the symmetric single excitation.
    assert np.sum(rydberg_probabilities(state)) == pytest.approx(
        math.sin(math.sqrt(2) * 5.0 * 0.628 / 2) ** 2, abs=2e-3
    )


@pytest.mark.parametrize(("phi", "depth"), [(0.7, 2.0), (-0.7, 2.0), (1.3, 5.0), (0.0, 0.0)])
def test_the_ramsey_sequence_matches_its_formula(phi: float, depth: float) -> None:
    p = rydberg_probabilities(evolve(ramsey(phi, depth), c6=C6))
    assert p.tolist() == pytest.approx(expected(phi, depth), abs=1e-4)


def test_the_ramsey_sequence_sees_one_flipped_sign_but_not_two() -> None:
    # cos(cδT - φ): flipping φ alone, or δ alone, gives cos(cδT + φ) (one number, since cos
    # is even), far from the right answer. Flipping both gives the right answer back, and
    # with V ≈ 0 so does flipping φ, Δ and δ together: the pair resonance covers that.
    right = expected(0.7, 2.0)[0]
    one_flipped = (1 + math.cos(-2.0 * 0.596 + 0.7)) / 2
    assert abs(right - one_flipped) > 0.5
    assert expected(-0.7, -2.0) == pytest.approx(expected(0.7, 2.0), abs=1e-15)
    assert pytest.approx(math.pi / 2) == OMEGA * 0.08


def test_the_hamiltonian_is_hermitian_and_follows_the_conventions() -> None:
    data = ramsey(0.7, 2.0)
    h = hamiltonian(data, 0.3, C6)
    assert np.allclose(h, h.conj().T)
    # During the free evolution only atom 0 (c = 1) is shifted: -(Δ + cδ) n = +2 n.
    assert h[2, 2].real == pytest.approx(2.0 + 0.0, abs=1e-3)
    assert h[1, 1].real == pytest.approx(0.0, abs=1e-3)
    one = _constant(4.0, 0.0, 1.0, [[0.0, 0.0]])
    single = hamiltonian(one, 0.5, C6)
    assert single[1, 0] == pytest.approx(2.0 * np.exp(1j * 0.3))  # +φ on |r⟩⟨g| (D9)
    with pytest.raises(ValueError, match="one or two atoms"):
        hamiltonian(_constant(1.0, 0.0, 1.0, [[0, 0], [9, 0], [18, 0]]), 0.1, C6)


@pytest.mark.parametrize(("phi", "depth"), [(0.7, 2.0), (-0.7, 2.0), (1.3, 5.0)])
@pytest.mark.parametrize("mode", ["rewrite", "direct"])
def test_the_braket_export_keeps_the_ramsey_signs(phi: float, depth: float, mode: Any) -> None:
    # E8 without Braket installed: our export, run under Braket's convention (above), gives
    # the closed form; φ or δ flipped alone would not (a joint flip: the pair resonance).
    program = to_braket_ahs(ramsey(phi, depth), local_detuning=mode)
    p = rydberg_probabilities(evolve_braket(program, c6=C6))
    assert p.tolist() == pytest.approx(expected(phi, depth), abs=1e-4)
    assert abs(p[0] - (1 + math.cos(-depth * 0.596 + phi)) / 2) > 0.05


def test_one_flipped_sign_fails_the_closed_form() -> None:
    # The reference itself, against the closed form with φ or δ flipped (the same number).
    for phi, depth in [(0.7, 2.0), (1.3, 5.0)]:
        (p, _) = rydberg_probabilities(evolve(ramsey(phi, depth), c6=C6))
        assert p == pytest.approx(expected(phi, depth)[0], abs=1e-4)
        assert abs(p - (1 + math.cos(-depth * 0.596 + phi)) / 2) > 0.05


# --- the pair resonance (P-M1) ----------------------------------------------------------------


def _p_rr(data: ScheduleData) -> float:
    return float(abs(evolve(data, c6=C6, dt=PAIR_DT)[3]) ** 2)  # |rr⟩: both bits set


@pytest.mark.parametrize("depth", [0.0, DEPTH], ids=["delta only", "delta and local"])
def test_the_pair_resonance_sits_at_plus_half_v(depth: float) -> None:
    # Under -(Δ + cδ)n, |rr⟩ (energy V - 2(Δ + δ)) meets |gg⟩ at Δ + δ = +V/2, not -V/2.
    assert pytest.approx(20.676, abs=1e-3) == V
    resonant, opposite = pair(HALF_V, depth=depth), pair(-HALF_V, depth=depth)
    assert _p_rr(resonant) > 0.99
    assert _p_rr(opposite) < 1e-3
    # Both are device programs: on cosmiq-ref-1's grids, inside its limits, exportable.
    for data in (resonant, opposite):
        assert check(data, get("cosmiq-ref-1")) == []
        assert to_pulser(data)


def test_every_wrong_detuning_sign_fails_the_pair_resonance() -> None:
    # The joint flip (φ, Δ and δ negated) that the Ramsey test can't see, and each sign of
    # the detuning alone: the pair is no longer resonant (it is, P_rr > 0.99, when right).
    right = pair(HALF_V)
    assert _p_rr(negated(right)) < 1e-3
    assert _p_rr(negated(right, "detuning")) < 0.05
    assert _p_rr(negated(right, "local_detuning")) < 0.05


@pytest.mark.parametrize("mode", ["rewrite", "direct"])
def test_the_braket_export_keeps_the_pair_resonance(mode: Any) -> None:
    # P-M1 without Braket installed: our export, run under Braket's convention, gives the
    # reference's populations; the same export with φ, Δ and δ negated does not.
    data = pair(HALF_V)
    ours = np.abs(evolve(data, c6=C6, dt=PAIR_DT)) ** 2
    program = to_braket_ahs(data, local_detuning=mode)
    theirs = np.abs(evolve_braket(program, c6=C6, dt=PAIR_DT)) ** 2
    assert theirs.tolist() == pytest.approx(ours.tolist(), abs=1e-9)
    assert theirs[3] > 0.99
    wrong = np.abs(evolve_braket(negated_braket(program), c6=C6, dt=PAIR_DT)) ** 2
    assert wrong[3] < 1e-3
