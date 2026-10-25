"""The emulator against Pulser's own simulator, QuTiP (plan §6.1 as revised by audit M3):
final states, so the phase sign shows (audit M4), with Pulser's index mapped (b -> D-1-b).

Each pulse is built in Pulser's exact time semantics. Pulser samples every channel once per
ns, appends one zero sample, and QuTiP holds the cubic interpolation of those samples. We
take the same samples (`pulser.sampler.sample`), give them to cosmiq as a PWL
(`cq.sampled(0.001, ...)`) and step on 1 ns cells (`dt=0.001`). The pulses are smooth and
end at 0, so the interpolations agree to second order.

The error budget, measured on these cases (25 Oct 2026, torch 2.2.2, QuTiP 5.3.1):
- our 1 ns cells against the PWL they sample: about 2.3e-5 in the state (it's second order:
  1.7e-5 between 1 and 0.5 ns cells, 4.3e-6 between 0.5 and 0.25 ns);
- QuTiP's cubic interpolation against that PWL: about 2.5e-5;
- QuTiP's solver at atol 1e-12, rtol 1e-10: about 1e-7 (its default options: 5e-6);
- our engine: dense to 1e-9 (torch 2.2's matrix_exp), split to its tol, 1e-6.
In all, 4.0e-5 to 5.4e-5 in the amplitudes and 2e-6 to 8e-6 in the probabilities. The
tolerances are four times that: 2e-4 and 3e-5. A flipped phase sign is off by 0.26 to 0.67.

`QutipBackendV2` can't take solver options, so this runs `QutipEmulator`, whose deprecation
warning is filtered by its exact text (warnings are errors here).
"""

import math
import warnings
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import Emulator

pytest.importorskip("pulser")
pytest.importorskip("pulser_simulation")

from pulser import Pulse, Register, Sequence
from pulser.devices import MockDevice
from pulser.register.weight_maps import DetuningMap
from pulser.sampler import sample
from pulser.waveforms import CustomWaveform
from pulser_simulation import QutipEmulator

REF = get("cosmiq-ref-1")
DURATION = 500
"""ns."""
PHI = 0.8
STATE_TOL = 2e-4
PROBABILITY_TOL = 3e-5
TIGHT = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 100_000, "max_step": 1e-4}


def sequence(atoms: int, spacing: float, weights: list[float] | None) -> tuple[Any, Any]:
    """A smooth sweep: Ω = 2π·2 MHz·sin²(πt/T), Δ from +2π·3 MHz to -2π·3 MHz under the same
    envelope, φ = 0.8, and optionally a local detuning map δ = -2π·1.5 MHz·sin²(πt/T)."""
    coords = np.array([[spacing * i - spacing * (atoms - 1) / 2, 0.0] for i in range(atoms)])
    seq = Sequence(Register.from_coordinates(coords, prefix="q"), MockDevice)
    seq.declare_channel("ch", "rydberg_global")
    t = np.arange(DURATION) / DURATION
    envelope = np.sin(np.pi * t) ** 2
    omega = CustomWaveform(2 * math.pi * 2.0 * envelope)
    delta = CustomWaveform(2 * math.pi * 3.0 * envelope * 2 * np.cos(np.pi * t))
    seq.add(Pulse(omega, delta, PHI), "ch")
    if weights is not None:
        seq.config_detuning_map(DetuningMap([tuple(c) for c in coords], weights), "dmm_0")
        seq.add_dmm_detuning(CustomWaveform(-2 * math.pi * 1.5 * envelope), "dmm_0")
    return seq, coords


def pulser_state(seq: Any) -> Any:
    """Pulser's final state in our basis order: its basis is [r, g], so its index is D-1-b."""
    emulator = QutipEmulator.from_sequence(seq)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="QutipEmulator is deprecated", category=DeprecationWarning
        )
        result = emulator.run(**TIGHT)
    # Pulser makes the largest amplitude real by default; we compare raw states.
    final = result.get_final_state(ignore_global_phase=False).full()
    return np.asarray(final).ravel()[::-1]


def our_schedule(seq: Any, coords: Any, weights: list[float] | None) -> cq.Schedule:
    """Pulser's own samples, plus the zero it appends, as PWLs on 1 ns."""
    channels = sample(seq).channel_samples

    def series(values: Any) -> cq.Waveform:
        padded = np.append(np.asarray(values, dtype=np.float64), 0.0)
        return cq.sampled(0.001, torch.tensor(padded))

    drive = cq.GlobalDrive(series(channels["ch"].amp), series(channels["ch"].det), phase=PHI)
    local = None
    if weights is not None:
        local = cq.LocalDetuning(weights, series(channels["dmm_0"].det))
    return cq.Schedule.from_drive(cq.Register(coords), cq.Drive(drive, local))


@pytest.mark.parametrize(
    ("atoms", "spacing", "weights", "method"),
    [
        (3, 6.0, None, "dense"),
        (3, 6.0, [1.0, 0.5, 0.0], "dense"),
        (9, 7.0, None, "auto"),
        (9, 7.0, [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5], "auto"),
    ],
    ids=["3 atoms", "3 atoms, local map", "9 atoms", "9 atoms, local map"],
)
def test_the_final_state_matches_pulsers(
    atoms: int, spacing: float, weights: list[float] | None, method: Any
) -> None:
    seq, coords = sequence(atoms, spacing, weights)
    assert MockDevice.interaction_coeff == REF.species.c6
    theirs = pulser_state(seq)
    result = Emulator(method=method).run(
        our_schedule(seq, coords, weights), spec=REF, dt=0.001, keep_state=True
    )
    assert result.state is not None
    ours = result.state[0].numpy()
    assert np.abs(ours - theirs).max() < STATE_TOL
    probabilities = result.probabilities()[0].numpy()
    assert np.abs(probabilities - np.abs(theirs) ** 2).max() < PROBABILITY_TOL
    # The comparison sees the phase sign: the conjugate state (φ flipped) is far off.
    assert np.abs(ours - np.conj(theirs)).max() > 0.1
