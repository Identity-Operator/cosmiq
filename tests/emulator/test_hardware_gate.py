"""The physics gate of `noise="hardware"`'s T2 (Stage 5a exit 1, plan §2.3): quantum-jump
trajectories against a dense two-level Lindblad solver (`reference._lindblad`, double
precision), at rates scaled up so the effect is large.

- **A fixed tolerance:** each compared density and correlation within GATE = 0.005 absolute,
  with K trajectories such that 4·SE <= GATE, the standard error computed from the
  trajectories themselves (the report's). Every test asserts both.
- **Relaxation alone, dephasing alone, and both,** at N = 1, 2 and 3 (interacting atoms 8 µm
  apart), on cosmiq-ref-1's 4 ns clock, from |g…g⟩ under a constant drive Ω = 2π·1 MHz.
- **A power test:** a deliberately 2x-wrong pair of rates fails the same gate.

The trajectories run Strang at one substep a cell (`n_sub=1`, `order=2`): the cell model's
split error is then about 1e-5 here (`test_the_splitting_is_far_below_the_gate`), and the run
costs one u-build instead of the error control's three. The jump scheme itself is first order
in the cell (a jump lands at the end of the cell in which its clock passes, ~dt late on
average): with a dephasing rate of 1/µs it was measured at about +0.003 in a density, half of
that at 0.5/µs, and it shrinks with dt. The independent check against QuTiP is in
`tests_upstream/test_hardware_qutip.py`.
"""

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import Emulator, NoiseModel, correlation, density
from reference import _lindblad

GATE = 0.005
REF = get("cosmiq-ref-1")
C6 = REF.species.c6
OMEGA = 2 * math.pi * 1.0
DT = REF.timing.clock_period
K = 60_000


def schedule(atoms: list[tuple[float, float]], duration: float) -> cq.Schedule:
    drive = cq.GlobalDrive(cq.constant(duration, OMEGA), cq.constant(duration, 0.0))
    return cq.Schedule.from_drive(cq.Register(atoms), cq.Drive(drive, None))


def strang() -> Emulator:
    emulator = Emulator()
    emulator.options = dataclasses.replace(emulator.options, n_sub=1, order=2)
    return emulator


def reference(
    atoms: list[tuple[float, float]], duration: float, relaxation: float, dephasing: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    cells = round(duration / DT)
    drive = ([OMEGA] * len(atoms), [0.0] * len(atoms), 0.0)
    rho = _lindblad.evolve([drive] * cells, DT, atoms, C6, relaxation, dephasing)
    return _lindblad.densities(rho)


def compared(
    atoms: list[tuple[float, float]],
    duration: float,
    *,
    t1: float | None,
    dephasing: float,
    against: tuple[float, float] | None = None,
    seed: int = 11,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """(|trajectories - reference|, 4·SE) over every density and every off-diagonal
    correlation. `against`: the reference's (relaxation, dephasing), when they differ from the
    run's (the power test)."""
    values: dict[str, float] = {}
    if t1 is not None:
        values["coherence.t1_rydberg"] = t1
    if dephasing:
        values["coherence.dephasing_rate"] = dephasing
    model = NoiseModel(values, hardware=True)
    result = strang().run(
        schedule(atoms, duration),
        spec=REF,
        noise=model,
        observables=[density(), correlation()],
        trajectories=K,
        seed=seed,
    )
    assert result.report.trajectories == K
    rates = (0.0 if t1 is None else 1 / t1, dephasing) if against is None else against
    n, pairs = reference(atoms, duration, *rates)
    upper = np.triu_indices(len(atoms), 1)
    got_n = result.expectations["density"][0].numpy()
    got_pairs = result.expectations["correlation"][0].numpy()[upper]
    se_n = result.report.standard_error["density"][0].numpy()
    se_pairs = result.report.standard_error["correlation"][0].numpy()[upper]
    diff = np.abs(np.concatenate([got_n - n, got_pairs - pairs[upper]]))
    return diff, 4 * np.concatenate([se_n, se_pairs])


def test_the_splitting_is_far_below_the_gate() -> None:
    """Strang at one substep a cell against the same cell model, noiseless."""
    atoms = [(0.0, 0.0), (8.0, 0.0), (16.0, 0.0)]
    result = strang().run(schedule(atoms, 0.6), spec=REF, observables=[density()])
    n, _ = reference(atoms, 0.6, 0.0, 0.0)
    assert np.abs(result.expectations["density"][0].numpy() - n).max() < 1e-4


def test_relaxation_alone_agrees_with_lindblad() -> None:
    diff, four_se = compared([(0.0, 0.0)], 0.8, t1=0.8, dephasing=0.0)
    assert four_se.max() <= GATE
    assert diff.max() <= GATE, (diff, four_se)


def test_dephasing_alone_agrees_with_lindblad() -> None:
    diff, four_se = compared([(0.0, 0.0)], 0.8, t1=None, dephasing=0.5)
    assert four_se.max() <= GATE
    assert diff.max() <= GATE, (diff, four_se)


def test_both_channels_on_an_interacting_pair_agree_with_lindblad() -> None:
    diff, four_se = compared([(0.0, 0.0), (8.0, 0.0)], 0.8, t1=1.5, dephasing=0.5)
    assert four_se.max() <= GATE
    assert diff.max() <= GATE, (diff, four_se)


def test_both_channels_on_three_atoms_agree_with_lindblad() -> None:
    atoms = [(0.0, 0.0), (8.0, 0.0), (16.0, 0.0)]
    diff, four_se = compared(atoms, 0.6, t1=1.5, dephasing=0.5, seed=12)
    assert four_se.max() <= GATE
    assert diff.max() <= GATE, (diff, four_se)


def test_twice_the_rates_fail_the_gate() -> None:
    """The power test: rates 2x the reference's (T1 halved, the dephasing rate doubled)."""
    diff, four_se = compared(
        [(0.0, 0.0), (8.0, 0.0)], 0.8, t1=0.75, dephasing=1.0, against=(1 / 1.5, 0.5)
    )
    assert four_se.max() <= GATE
    assert diff.max() > GATE, (diff, four_se)
    assert diff.max() > 4 * GATE  # not marginal: the wrong rates miss by far


def test_the_reference_is_the_master_equation() -> None:
    """The reference's own checks: trace and positivity kept, a lone atom held in r (Ω = 0)
    decays as exp(-t/T1) and loses its coherence at the dephasing rate (Pulser's √(2·rate)·n)."""
    rho = np.zeros((2, 2), dtype=np.complex128)
    rho[1, 1] = 1.0
    lone = _lindblad.Lindblad(_lindblad.hamiltonian([0.0], [0.0], 0.0, [(0, 0)], C6), 2.0, 0.0)
    after = lone.step(rho, 0.3)
    assert after[1, 1].real == pytest.approx(math.exp(-0.6), abs=1e-12)
    assert np.trace(after).real == pytest.approx(1.0, abs=1e-12)
    plus = np.full((2, 2), 0.5, dtype=np.complex128)
    dephased = _lindblad.Lindblad(
        _lindblad.hamiltonian([0.0], [0.0], 0.0, [(0, 0)], C6), 0.0, 0.7
    ).step(plus, 0.5)
    assert abs(dephased[0, 1]) == pytest.approx(0.5 * math.exp(-0.7 * 0.5), abs=1e-12)
    rho4 = _lindblad.evolve(
        [([OMEGA, OMEGA], [1.0, -2.0], 0.4)] * 20, DT, [(0, 0), (7, 0)], C6, 1.0, 0.3
    )
    assert np.trace(rho4).real == pytest.approx(1.0, abs=1e-12)
    assert float(np.min(np.linalg.eigvalsh(rho4))) > -1e-12
