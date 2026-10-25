"""The test-only reference simulator (tests/reference/_expm.py) against closed forms, so the
sign tests that use it (E8) rest on something checked."""

import math
from typing import Any

import numpy as np
import pytest

from cosmiq._wire import ScheduleData
from cosmiq.devices import get
from reference._expm import evolve, hamiltonian, rydberg_probabilities
from reference._ramsey import OMEGA, expected, ramsey
from reference._schedules import channel, schedule

C6 = get("cosmiq-ref-1").species.c6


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


def test_the_ramsey_signs_are_visible() -> None:
    # cos(cδT - φ): flipping either sign moves P_r by far more than the tolerance above.
    right = expected(0.7, 2.0)[0]
    flipped_phi = (1 + math.cos(-2.0 * 0.596 + 0.7)) / 2
    flipped_delta = (1 + math.cos(2.0 * 0.596 - 0.7)) / 2
    assert abs(right - flipped_phi) > 0.5
    assert abs(right - flipped_delta) > 0.5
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
    # the closed form; a flipped φ or δ sign would not.
    from cosmiq.export import to_braket_ahs
    from reference._expm import evolve_braket

    program = to_braket_ahs(ramsey(phi, depth), local_detuning=mode)
    p = rydberg_probabilities(evolve_braket(program, c6=C6))
    assert p.tolist() == pytest.approx(expected(phi, depth), abs=1e-4)
    for flipped in (
        (1 + math.cos(-depth * 0.596 + phi)) / 2,
        (1 + math.cos(depth * 0.596 - phi)) / 2,
    ):
        assert abs(p[0] - flipped) > 0.05


def test_flipped_signs_fail_the_closed_form() -> None:
    # The reference itself, against the closed form with either sign flipped: each fails.
    for phi, depth in [(0.7, 2.0), (1.3, 5.0)]:
        (p, _) = rydberg_probabilities(evolve(ramsey(phi, depth), c6=C6))
        assert p == pytest.approx(expected(phi, depth)[0], abs=1e-4)
        assert abs(p - (1 + math.cos(-depth * 0.596 + phi)) / 2) > 0.05  # φ flipped
        assert abs(p - (1 + math.cos(depth * 0.596 - phi)) / 2) > 0.05  # δ flipped
