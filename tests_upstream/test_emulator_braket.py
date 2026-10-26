"""The emulator against Braket's local simulator (plan §6.1 as revised by audit M3): final
states, through our Braket export, in both local-detuning modes.

Braket holds H at the left point of each of its steps and advances it with a 3-stage
Gauss-Legendre Runge-Kutta, the (3, 3) Padé approximant of the exponential (`rk_run`). So
its steps are set to our 4 ns cells, and it's given our cells' own values: each cell's
midpoint sample (`Schedule.sample`) becomes the left point of a PWL through them
(`cq.sampled`). Both then evolve the same piecewise-constant Hamiltonian.

The error budget, measured on these cases (25 Oct 2026, Braket's default simulator 1.26+):
- Braket's per-step Padé error, bounded by Σₖ |R₃₃(-ixₖ) - e^(-ixₖ)| with xₖ = ‖Hₖ‖·dt:
  1.9e-5 at 3 atoms, 1.4e-3 at 8 (the norm bound is loose);
- our engine: dense to 1e-9 (torch 2.2's matrix_exp), split to its tol, 1e-6.
Measured: 1.2e-8 (3 atoms) and 2.1e-7 (8 atoms) in the amplitudes, 4e-11 and 2e-8 in the
probabilities. The tolerances are 1e-6 and 2e-6 for the amplitudes.
"""

from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import Emulator
from cosmiq.export import to_braket_ahs

pytest.importorskip("braket.ir.ahs")
pytest.importorskip("braket.analog_hamiltonian_simulator")

from braket.analog_hamiltonian_simulator.rydberg.numpy_solver import rk_run
from braket.analog_hamiltonian_simulator.rydberg.rydberg_simulator_helpers import (
    get_blockade_configurations,
)
from braket.analog_hamiltonian_simulator.rydberg.rydberg_simulator_unit_converter import (
    convert_unit,
)
from braket.ir.ahs import Program

REF = get("cosmiq-ref-1")
C6 = REF.species.c6
DT = 0.004
"""µs: our cells, and Braket's steps."""


def schedule(atoms: int, spacing: float, local: bool) -> cq.Schedule:
    """A ramped Ω, a Δ sweep, a phase jump at 0.4 µs and, optionally, a local detuning."""
    drive = cq.GlobalDrive(
        cq.pwl([0.0, 0.2, 0.8, 1.0], [0.0, 8.0, 8.0, 0.0]),
        cq.pwl([0.0, 1.0], [-12.0, 14.0]),
        phase=cq.pwc([0.0, 0.4, 1.0], [0.0, 0.9]),
    )
    detuning = None
    if local:
        weights = [1.0, 0.4] + [0.0] * (atoms - 2)
        detuning = cq.LocalDetuning(weights, cq.pwl([0.0, 0.3, 0.7, 1.0], [0.0, -6.0, -6.0, 0.0]))
    return cq.Schedule.from_drive(cq.Register.chain(atoms, spacing), cq.Drive(drive, detuning))


def left_points(s: cq.Schedule) -> cq.Schedule:
    """The same cells as a PWL through its left points, where Braket reads H."""
    samples = s.sample(DT)

    def through(values: torch.Tensor) -> cq.Waveform:
        row = values[0].detach()
        return cq.sampled(DT, torch.cat([row, row[-1:]]))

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


def braket_state(s: cq.Schedule, mode: Any) -> Any:
    """Braket's final state, by configuration ("gr": atom 0 in g), in our basis order."""
    program = convert_unit(Program.parse_obj(to_braket_ahs(left_points(s), local_detuning=mode)))
    configurations = get_blockade_configurations(program.setup.ahs_register, 0.0)
    end = float(program.hamiltonian.drivingFields[0].amplitude.time_series.times[-1])
    steps = round(s.duration / DT)
    final = np.asarray(rk_run(program, configurations, np.linspace(0, end, steps + 1), C6)[-1])
    state = np.zeros(2 ** len(s.register), dtype=complex)
    for configuration, amplitude in zip(configurations, final, strict=True):
        state[int("".join("1" if c == "r" else "0" for c in configuration), 2)] = amplitude
    return state


@pytest.mark.parametrize(
    ("atoms", "spacing", "local", "mode", "tol"),
    [
        (3, 7.0, False, "rewrite", 1e-6),
        (3, 7.0, True, "rewrite", 1e-6),
        (3, 7.0, True, "direct", 1e-6),
        (8, 8.0, False, "rewrite", 2e-6),
        (8, 8.0, True, "rewrite", 2e-6),
    ],
    ids=["3 atoms", "3 atoms, local", "3 atoms, local direct", "8 atoms", "8 atoms, local"],
)
def test_the_final_state_matches_braket(
    atoms: int, spacing: float, local: bool, mode: Any, tol: float
) -> None:
    s = schedule(atoms, spacing, local)
    method = "dense" if atoms <= 4 else "auto"
    result = Emulator(method=method).run(s, spec=REF, dt=DT, keep_state=True)
    assert result.state is not None
    ours = result.state[0].numpy()
    theirs = braket_state(s, mode)
    assert np.abs(ours - theirs).max() < tol
    assert np.abs(ours - np.conj(theirs)).max() > 0.1  # a flipped phase sign would show
