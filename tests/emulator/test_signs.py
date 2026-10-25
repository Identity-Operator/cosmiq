"""The sign tests through the emulator (plan §6 exit 2, audit M4): the Stage 1 Ramsey sequence
and the pair resonance against their closed forms, and a π/2 pulse at φ = π/2 at the state
level (D9). Together they pin the signs of Δ, δ and φ, and the basis order."""

import math

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import Emulator, density
from reference._expm import evolve as reference_evolve
from reference._ramsey import OMEGA, PULSE, RAMP, expected, ramsey
from reference._resonance import HALF_V, negated, pair

REF = get("cosmiq-ref-1")
C6 = REF.species.c6
DENSE = Emulator(method="dense")


@pytest.mark.parametrize(("phi", "depth"), [(0.7, 2.0), (-0.7, 2.0), (1.3, 5.0), (0.0, 0.0)])
def test_the_ramsey_sequence_matches_its_closed_form(phi: float, depth: float) -> None:
    # Every time is on the 4 ns clock, so the cells are exact: each ramp cell holds its
    # midpoint, half the step, as the closed form counts it. V at 70 µm is 5e-5 rad/µs.
    result = DENSE.run(ramsey(phi, depth), spec=REF, observables=[density()])
    p = result.expectations["density"][0].tolist()
    assert p == pytest.approx(expected(phi, depth), abs=1e-5)
    # φ or δ flipped alone would give cos(cδT + φ): far from it.
    flipped = (1 + math.cos(-depth * 0.596 + phi)) / 2
    if abs(flipped - expected(phi, depth)[0]) > 0.1:
        assert abs(p[0] - flipped) > 0.05


def test_the_pair_resonance_sits_at_plus_half_v() -> None:
    # Under -(Δ + cδ)n, |rr⟩ meets |gg⟩ at Δ + δ = +V/2 (P_rr ≈ 0.995), not at -V/2; and the
    # joint flip of φ, Δ and δ, which the Ramsey test can't see, breaks it.
    def p_rr(data: cq.ScheduleData) -> float:
        state = DENSE.run(data, spec=REF, keep_state=True).state
        assert state is not None
        return float(state[0, 3].abs() ** 2)  # |rr⟩: both bits set

    resonant = pair(HALF_V)
    assert p_rr(resonant) > 0.99
    assert p_rr(pair(-HALF_V)) < 1e-3
    assert p_rr(negated(resonant)) < 1e-3
    # And the populations equal the numpy reference on the same 4 ns cells.
    state = DENSE.run(resonant, keep_state=True).state
    assert state is not None
    reference = reference_evolve(resonant, c6=C6, dt=0.004)
    assert np.abs(state[0].numpy() - reference).max() < 1e-8


def test_a_pi_half_pulse_at_phase_pi_half_gives_the_d9_state() -> None:
    # +φ on |r⟩⟨g| (D9): from |g⟩, a resonant π/2 pulse at φ = π/2 gives
    # cos(π/4)|g⟩ - i·sin(π/4)·e^{iφ}|r⟩ = (|g⟩ + |r⟩)/√2. With e^{-iφ} on |r⟩⟨g| instead,
    # |r⟩ would get -1/√2: invisible in populations, visible here.
    duration = 0.08
    omega = math.pi / 2 / duration
    drive = cq.GlobalDrive(
        cq.constant(duration, omega), cq.constant(duration, 0.0), phase=math.pi / 2
    )
    atom = cq.Schedule.from_drive(cq.Register([(0.0, 0.0)]), cq.Drive(drive))
    state = DENSE.run(atom, spec=REF, keep_state=True).state
    assert state is not None
    expected_state = torch.tensor([1.0, 1.0], dtype=torch.complex128) / math.sqrt(2)
    # 1e-8: torch 2.2's complex128 matrix_exp is good to about 1e-10 per cell.
    torch.testing.assert_close(state[0], expected_state, atol=1e-8, rtol=0)
    wrong = torch.tensor([1.0, -1.0], dtype=torch.complex128) / math.sqrt(2)
    assert float((state[0] - wrong).abs().max()) > 1.0


def test_atom_zero_is_the_most_significant_bit_of_the_state() -> None:
    # A π pulse on both atoms, far apart, with a large local detuning on atom 0 only: atom 1
    # flips, atom 0 barely moves. Index 0b01 (atom 1 in r) takes the population.
    omega, t, shift = 10 * math.pi, 0.1, 300.0
    drive = cq.GlobalDrive(cq.constant(t, omega), cq.constant(t, 0.0))
    local = cq.LocalDetuning([1.0, 0.0], cq.constant(t, -shift))
    atoms = cq.Schedule.from_drive(cq.Register([(0.0, 0.0), (40.0, 0.0)]), cq.Drive(drive, local))
    state = DENSE.run(atoms, spec=REF, keep_state=True).state
    assert state is not None
    rate = math.hypot(omega, shift)
    p0 = omega**2 / rate**2 * math.sin(rate * t / 2) ** 2
    p = (state[0].abs() ** 2).tolist()
    assert p[1] == pytest.approx(1 - p0, abs=1e-6)
    assert p[2] == pytest.approx(0.0, abs=1e-6)
    assert p[3] == pytest.approx(p0, abs=1e-6)


def test_the_ramsey_constants() -> None:
    assert pytest.approx(math.pi / 2) == OMEGA * (PULSE - RAMP)
