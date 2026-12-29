"""The physics gate of `noise="hardware"`'s T2 (Stage 5a exit 1, plan §2.3): quantum-jump
trajectories against a dense two-level Lindblad solver (`reference._lindblad`, double
precision), at rates scaled up so the effect is large.

- **A fixed tolerance:** each compared density and correlation within GATE = 0.005 absolute,
  with K trajectories such that 4·SE <= GATE, the standard error computed from the
  trajectories themselves (the report's). Every test asserts both.
- **Relaxation alone, dephasing alone, and both,** at N = 1, 2 and 3 (interacting atoms 8 µm
  apart), on cosmiq-ref-1's 4 ns clock, from |g…g⟩ under a constant drive Ω = 2π·1 MHz; and
  one case with a detuning sweep, a phase step, an unequal local detuning and the ramp filter
  on (the filter checked by `_lindblad.ramp_filtered`, a quadrature of its own).
- **A power test:** a deliberately 2x-wrong pair of rates fails the same gate.

The trajectories run Strang at one substep a cell (`n_sub=1`, `order=2`): the cell model's
split error is then at most about 1e-5 here (`test_the_splitting_is_far_below_the_gate`), and
the run costs one u-build instead of the error control's three.

**The bias budget.** The jump scheme is second order in the cell: a jump is placed at the cell
boundary nearer to where its clock (each cell's norm decay, contracts §A9) passes its threshold,
and a cell whose jump lands at its start runs again from the jumped state. Its exact expectation
for one atom (`reference._scheme`, no sampling noise) puts that bias, on the 4 ns clock, at
-1.6e-6 (relaxation alone, T1 = 0.8 µs), +3.9e-6 (dephasing alone, 0.5/µs) and +2.2e-6 (both)
in a density: under 0.1% of the gate's 0.005, against effects of the rates of 0.045 to 0.11, so
the gate is the statistics' (4·SE here is 0.0034 to 0.0043, so a fixed seed fails by chance with
a probability of order 1e-4). The bias falls as dt²
(`test_the_schemes_bias_is_second_order_in_the_cell`): +5.5e-6 at a dephasing rate of 1/µs;
+5.3e-6 at cosmiq-ref-1's own rates on a detuned 2π·2.5 MHz drive over 4 µs. The first-order
rule of 0.2.0 to 0.3.0 (every jump at the end of its cell, about dt/2 late) had -0.0013, +0.0014
and +0.0003 there, halving with dt. The independent check against QuTiP is in
`tests_upstream/test_hardware_qutip.py`.
"""

import dataclasses
import itertools
import math
from typing import Any

import numpy as np
import pytest

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import Emulator, NoiseModel, correlation, density
from reference import _lindblad, _scheme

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


# --- the scheme's bias -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("omega", "delta", "relaxation", "dephasing", "duration"),
    [
        (OMEGA, 0.0, 0.0, 0.5, 0.8),  # the gate's dephasing case
        (OMEGA, 0.0, 0.0, 1.0, 0.8),
        (OMEGA, 0.0, 1 / 0.8, 0.0, 0.8),  # the gate's relaxation case
        (2 * math.pi * 2.5, 2 * math.pi * 2.0, 1 / 80, 0.05, 4.0),  # cosmiq-ref-1's rates
    ],
)
def test_the_schemes_bias_is_second_order_in_the_cell(
    omega: float, delta: float, relaxation: float, dephasing: float, duration: float
) -> None:
    """The scheme's exact expectation (one atom, no sampling noise) against Lindblad on the
    same cells: the bias quarters as the cell halves, stays within the budget above, and is
    far below the first-order rule's (0.2.0 to 0.3.0), which halves."""
    biases, olds = [], []
    for dt in (0.004, 0.002, 0.001):
        cells = [([omega], [delta], 0.0)] * round(duration / dt)
        rho = _lindblad.evolve(cells, dt, [(0.0, 0.0)], C6, relaxation, dephasing)
        exact = float(_lindblad.densities(rho)[0][0])
        scheme = _scheme.expected_density(omega, delta, relaxation, dephasing, duration, dt)
        biases.append(scheme - exact)
        end = _scheme.expected_density(
            omega, delta, relaxation, dephasing, duration, dt, rule="end"
        )
        olds.append(end - exact)
    assert abs(biases[0]) <= 1e-5
    assert abs(olds[0]) > 50 * abs(biases[0])
    for coarse, fine in itertools.pairwise(biases):
        assert fine / coarse == pytest.approx(0.25, abs=0.01)  # second order: dt/2, bias/4
    for coarse, fine in itertools.pairwise(olds):
        assert fine / coarse == pytest.approx(0.5, abs=0.03)  # first order: dt/2, bias/2


def test_the_trajectories_are_the_scheme() -> None:
    """The emulator's trajectories average to the scheme's exact expectation (dephasing at
    1/µs, where its bias is +5.5e-6 and the first-order rule's was +0.0025): within 4 standard
    errors."""
    duration, dephasing = 0.8, 1.0
    result = strang().run(
        schedule([(0.0, 0.0)], duration),
        spec=REF,
        noise=NoiseModel({"coherence.dephasing_rate": dephasing}, hardware=True),
        observables=[density()],
        trajectories=40_000,
        seed=7,
    )
    got = float(result.expectations["density"][0, 0])
    error = float(result.report.standard_error["density"][0, 0])
    expected = _scheme.expected_density(OMEGA, 0.0, 0.0, dephasing, duration, DT)
    assert abs(got - expected) <= 4 * error, (got, expected, error)


# --- the drive's other terms, with the ramp filter --------------------------------------------


def test_detuning_phase_local_detuning_and_the_ramp_filter_agree_with_lindblad() -> None:
    """Three atoms 8 µm apart; Ω ramped to 2π·1.5 MHz through the ramp filter (cosmiq-ref-1's
    corrections), Δ swept from -2π·1 to +2π·1.5 MHz, a phase step 0 -> 1 rad halfway, a local
    detuning δ = -4 rad/µs on weights (1, 0.5, 0); T1 = 1.5 µs, dephasing 0.5/µs."""
    duration, omega, atoms = 0.6, 2 * math.pi * 1.5, [(0.0, 0.0), (8.0, 0.0), (16.0, 0.0)]
    drive = cq.GlobalDrive(
        amplitude=cq.pwl([0.0, 0.1, 0.5, duration], [0.0, omega, omega, 0.0]),
        detuning=cq.pwl([0.0, duration], [-2 * math.pi * 1.0, 2 * math.pi * 1.5]),
        phase=cq.pwc([0.0, duration / 2, duration], [0.0, 1.0]),
    )
    local = cq.LocalDetuning([1.0, 0.5, 0.0], cq.pwl([0.0, 0.1, duration], [0.0, -4.0, -4.0]))
    built = cq.Schedule.from_drive(cq.Register(atoms), cq.Drive(drive, local))
    ramps = {k: v.value for k, v in REF.calibration.values.items() if k.startswith("ramp.")}
    values = {"coherence.t1_rydberg": 1.5, "coherence.dephasing_rate": 0.5, **ramps}
    result = strang().run(
        built,
        spec=REF,
        noise=NoiseModel(values, hardware=True),
        observables=[density(), correlation()],
        trajectories=K,
        seed=13,
    )
    samples = built.sample(DT)
    assert samples.local_detuning is not None
    times = {0.052: ramps["ramp.rabi_correction_52ns"], 0.1: ramps["ramp.rabi_correction_100ns"]}
    times[0.2] = ramps["ramp.rabi_correction_200ns"]
    amplitude = _lindblad.ramp_filtered(samples.amplitude[0].numpy(), DT, times)
    weights = np.array([1.0, 0.5, 0.0])
    cells = [
        (
            [float(amplitude[k])] * 3,
            list(float(samples.detuning[0, k]) + weights * float(samples.local_detuning[0, k])),
            float(samples.phase[0, k]),
        )
        for k in range(len(amplitude))
    ]

    def reference(relaxation: float, dephasing: float) -> tuple[Any, Any]:
        n, pairs = _lindblad.densities(
            _lindblad.evolve(cells, DT, atoms, C6, relaxation, dephasing)
        )
        return n, pairs

    n, pairs = reference(1 / 1.5, 0.5)
    noiseless, _ = reference(0.0, 0.0)
    assert np.abs(n - noiseless).max() > 10 * GATE  # the rates' effect, for scale
    plain = strang().run(
        built, spec=REF, observables=[density()], noise=NoiseModel(ramps, hardware=True)
    )
    assert np.abs(plain.expectations["density"][0].numpy() - noiseless).max() < 1e-4  # split
    upper = np.triu_indices(3, 1)
    diff = np.abs(
        np.concatenate(
            [
                result.expectations["density"][0].numpy() - n,
                result.expectations["correlation"][0].numpy()[upper] - pairs[upper],
            ]
        )
    )
    four_se = 4 * np.concatenate(
        [
            result.report.standard_error["density"][0].numpy(),
            result.report.standard_error["correlation"][0].numpy()[upper],
        ]
    )
    assert four_se.max() <= GATE
    assert diff.max() <= GATE, (diff, four_se)
