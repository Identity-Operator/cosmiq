"""`noise="hardware"`'s T2 against independent references (Stage 5a exit 1, D34): QuTiP's own
master-equation solver, and Pulser's noise model through pulser-simulation.

- **The convention** (audit B1): Pulser's `NoiseModel(relaxation_rate=Γ₁, dephasing_rate=Γ₂)`
  runs √Γ₁·sigma_gr and √(2Γ₂)·sigma_rr. A resonant pulse under it agrees with `qutip.mesolve`
  given exactly those operators, and not with √Γ₂·n (a dephasing rate off by 2). Pulser holds the
  cubic interpolation of its per-ns samples, which falls to 0 over the pulse's last ns; that
  costs up to about 1e-3 here, so the tolerance is 2e-3, against misses of 1.0e-2 to 2.2e-2
  for √Γ₂·n.
- **The trajectories** (contracts §A2) against `qutip.mesolve` with those operators, at N = 1,
  2 and 4 on a constant drive (so the continuous model is the emulator's cell model): each
  density and correlation within 0.005, with K such that 4·SE <= 0.005 (the trajectories' own
  standard error), as in `tests/emulator/test_hardware_gate.py`.
"""

import dataclasses
import math
import warnings
from typing import Any

import numpy as np
import pytest

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import Emulator, NoiseModel, correlation, density

pytest.importorskip("qutip")
pytest.importorskip("pulser")
pytest.importorskip("pulser_simulation")

import qutip
from pulser import NoiseModel as PulserNoise
from pulser import Pulse, Register, Sequence
from pulser.devices import MockDevice
from pulser_simulation import QutipEmulator

GATE = 0.005
REF = get("cosmiq-ref-1")
C6 = REF.species.c6
OMEGA = 2 * math.pi * 1.0
K = 60_000
TIGHT = {"atol": 1e-12, "rtol": 1e-10}


def mesolve(
    atoms: list[tuple[float, float]],
    duration: float,
    relaxation: float,
    dephasing: float,
    *,
    factor: float = 2.0,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """(⟨nᵢ⟩, ⟨nᵢnⱼ⟩) at `duration` µs from |g…g⟩ under Ω = 2π·1 MHz, Δ = 0, the interaction
    C6/r⁶ and the collapse operators √Γ₁·|g⟩⟨r|ᵢ and √(factor·Γ₂)·nᵢ, qutip's basis(2, 0)
    being g and atom 0 the first factor (cosmiq's state order)."""
    count = len(atoms)
    g, r = qutip.basis(2, 0), qutip.basis(2, 1)
    n_one, lower, flip = r * r.dag(), g * r.dag(), r * g.dag() + g * r.dag()

    def on(op: Any, i: int) -> Any:
        return qutip.tensor([op if k == i else qutip.qeye(2) for k in range(count)])

    n = [on(n_one, i) for i in range(count)]
    h = sum((OMEGA / 2 * on(flip, i) for i in range(count)), 0 * n[0])
    for i in range(count):
        for j in range(i + 1, count):
            distance = math.dist(atoms[i], atoms[j])
            h += C6 / distance**6 * n[i] * n[j]
    collapse = []
    for i in range(count):
        if relaxation:
            collapse.append(math.sqrt(relaxation) * on(lower, i))
        if dephasing:
            collapse.append(math.sqrt(factor * dephasing) * n[i])
    ground = qutip.tensor([g] * count)
    pairs = [(i, j) for i in range(count) for j in range(count)]
    measured = [*n, *(n[i] * n[j] for i, j in pairs)]
    out = qutip.mesolve(
        h, ground * ground.dag(), [0.0, duration], c_ops=collapse, e_ops=measured, options=TIGHT
    )
    final = np.array([float(np.real(values[-1])) for values in out.expect])
    return final[:count], final[count:].reshape(count, count)


def pulser_rydberg(duration_ns: int, relaxation: float, dephasing: float) -> float:
    """⟨n⟩ of one atom after a resonant Ω = 2π·1 MHz pulse, by pulser-simulation with Pulser's
    own noise model. Pulser's basis is (r, g)."""
    sequence = Sequence(Register.from_coordinates(np.array([[0.0, 0.0]]), prefix="q"), MockDevice)
    sequence.declare_channel("ch", "rydberg_global")
    sequence.add(Pulse.ConstantPulse(duration_ns, OMEGA, 0.0, 0.0), "ch")
    noise = PulserNoise(relaxation_rate=relaxation, dephasing_rate=dephasing)
    emulator = QutipEmulator.from_sequence(sequence, noise_model=noise)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # its deprecation and solver notices
        result = emulator.run(nsteps=100_000, max_step=1e-3, **TIGHT)
    return float(np.real(result.get_final_state().full()[0, 0]))


@pytest.mark.parametrize(("relaxation", "dephasing"), [(0.0, 0.5), (1 / 1.5, 0.0), (1 / 1.5, 0.5)])
def test_pulsers_noise_is_the_contracts(relaxation: float, dephasing: float) -> None:
    pulser = pulser_rydberg(800, relaxation, dephasing)
    ours, _ = mesolve([(0.0, 0.0)], 0.8, relaxation, dephasing)
    assert abs(pulser - float(ours[0])) <= 2e-3
    if dephasing:
        halved, _ = mesolve([(0.0, 0.0)], 0.8, relaxation, dephasing, factor=1.0)
        assert abs(pulser - float(halved[0])) > 3 * 2e-3


def trajectories(
    atoms: list[tuple[float, float]], duration: float, t1: float, dephasing: float, seed: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """(|trajectories - mesolve|, 4·SE) over every density and off-diagonal correlation."""
    drive = cq.GlobalDrive(cq.constant(duration, OMEGA), cq.constant(duration, 0.0))
    schedule = cq.Schedule.from_drive(cq.Register(atoms), cq.Drive(drive, None))
    model = NoiseModel(
        {"coherence.t1_rydberg": t1, "coherence.dephasing_rate": dephasing}, hardware=True
    )
    emulator = Emulator()
    emulator.options = dataclasses.replace(emulator.options, n_sub=1, order=2)
    result = emulator.run(
        schedule,
        spec=REF,
        noise=model,
        observables=[density(), correlation()],
        trajectories=K,
        seed=seed,
    )
    n, pairs = mesolve(atoms, duration, 1 / t1, dephasing)
    upper = np.triu_indices(len(atoms), 1)
    got = np.concatenate(
        [
            result.expectations["density"][0].numpy() - n,
            result.expectations["correlation"][0].numpy()[upper] - pairs[upper],
        ]
    )
    errors = np.concatenate(
        [
            result.report.standard_error["density"][0].numpy(),
            result.report.standard_error["correlation"][0].numpy()[upper],
        ]
    )
    return np.abs(got), 4 * errors


@pytest.mark.parametrize(
    ("atoms", "duration", "seed"),
    [
        ([(0.0, 0.0)], 0.8, 31),
        ([(0.0, 0.0), (8.0, 0.0)], 0.8, 32),
        ([(0.0, 0.0), (8.0, 0.0), (16.0, 0.0), (24.0, 0.0)], 0.4, 33),
    ],
)
def test_trajectories_agree_with_qutip(
    atoms: list[tuple[float, float]], duration: float, seed: int
) -> None:
    diff, four_se = trajectories(atoms, duration, 1.5, 0.5, seed)
    assert four_se.max() <= GATE
    assert diff.max() <= GATE, (diff, four_se)
