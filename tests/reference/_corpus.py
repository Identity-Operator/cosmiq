"""Stage 8.6's export-conformance corpus (D87; notes/stage-8-contracts-a.md, 8.6): 12 programs
inside cosmiq-ref-1's limits, N = 1 to 6, fixed before the first run.

What it covers: global Ω and Δ; both of Braket's local-detuning modes ("rewrite" and
"direct"); phase steps, while Ω is on and in two Ramsey sequences, so the phase sign shows;
PWL and constant waveforms; one blockaded pair and one 2D triangle.

Every time is on the 4 ns clock, every segment lasts at least 52 ns, Ω's slew stays under
200 rad/µs², positions are on the 0.05 µm grid and at least 4.8 µm apart, and the local
programs in "rewrite" mode keep Δ + δ's union grid at least 52 ns apart, so the export's
re-check against cosmiq-ref-1 passes. The tests assert all of it (`cosmiq.devices.check`).

`seed` is the root of the Braket shots' draws (numpy's global generator, which Braket's
simulator samples from): X1 draws with `seed`, the controls with seed + 100, 200 and 300,
and the reported 4 ns extra with seed + 400.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import Emulator

DEVICE = "cosmiq-ref-1"
REF = get(DEVICE)
Mode = Literal["rewrite", "direct"]


@dataclass(frozen=True)
class Program:
    name: str
    schedule: cq.Schedule
    mode: Mode
    """Braket's local_detuning= (the global programs take the default, "rewrite")."""
    ramsey: bool
    seed: int

    @property
    def atoms(self) -> int:
        return len(self.schedule.register)

    @property
    def local(self) -> bool:
        return self.schedule.local_weights is not None

    @property
    def detuned(self) -> bool:
        """Δ != 0 somewhere: the programs control (a) counts."""
        return bool(self.schedule.channels["detuning"].values.abs().max() > 0)


def _schedule(
    positions: Sequence[tuple[float, float]],
    amplitude: cq.Waveform,
    detuning: cq.Waveform,
    phase: cq.Waveform | float = 0.0,
    local: tuple[Sequence[float], cq.Waveform] | None = None,
) -> cq.Schedule:
    drive = cq.GlobalDrive(amplitude, detuning, phase=phase)
    shift = None if local is None else cq.LocalDetuning(list(local[0]), local[1])
    register = cq.Register.from_coordinates([list(p) for p in positions])
    return cq.Schedule.from_drive(register, cq.Drive(drive, shift), device=DEVICE)


def _chain(n: int, spacing: float) -> list[tuple[float, float]]:
    return [(spacing * i - spacing * (n - 1) / 2, 0.0) for i in range(n)]


def _ramsey_amplitude() -> cq.Waveform:
    """Two pulses, at 0 and 0.596 µs: 64 ns up to Ω = 12 rad/µs (187.5 rad/µs²), 68 ns flat,
    64 ns down, an area of 1.584 rad (close to π/2), with 400 ns of free evolution between."""
    return cq.pwl(
        [0.0, 0.064, 0.132, 0.196, 0.596, 0.66, 0.728, 0.792], [0.0, 12.0, 12.0, 0.0] * 2
    )


def programs() -> list[Program]:
    """The corpus, in a fixed order."""
    return [
        Program(
            "rabi-1",
            _schedule(
                [(0.0, 0.0)],
                cq.pwl([0.0, 0.1, 0.5, 0.6], [0.0, 10.0, 10.0, 0.0]),
                cq.constant(0.6, 6.0),
            ),
            "rewrite",
            False,
            8601,
        ),
        Program(
            # Δ during the 400 ns of free evolution; the phase steps there, while Ω = 0.
            "ramsey-1",
            _schedule(
                [(0.0, 0.0)],
                _ramsey_amplitude(),
                cq.constant(0.792, 4.0),
                cq.pwc([0.0, 0.396, 0.792], [0.0, 1.1]),
            ),
            "rewrite",
            True,
            8602,
        ),
        Program(
            # The sign test's shape inside the limits: δ = -8 rad/µs during the free
            # evolution on weights 1 and 0.25, 30 µm apart (V = 0.0074 rad/µs).
            "ramsey-local-2",
            _schedule(
                [(-15.0, 0.0), (15.0, 0.0)],
                _ramsey_amplitude(),
                cq.constant(0.792, 0.0),
                cq.pwc([0.0, 0.396, 0.792], [0.0, -0.7]),
                (
                    [1.0, 0.25],
                    cq.pwl(
                        [0.0, 0.196, 0.256, 0.536, 0.596, 0.792],
                        [0.0, 0.0, -8.0, -8.0, 0.0, 0.0],
                    ),
                ),
            ),
            "rewrite",
            True,
            8603,
        ),
        Program(
            # 6 µm apart: V = 116.2 rad/µs against Ω = 12, so |rr> stays out.
            "pair-blockade",
            _schedule(
                _chain(2, 6.0),
                cq.pwl([0.0, 0.08, 0.52, 0.6], [0.0, 12.0, 12.0, 0.0]),
                cq.constant(0.6, 5.0),
            ),
            "rewrite",
            False,
            8604,
        ),
        Program(
            # Sides 6.5, 6.518 and 6.518 µm; the phase steps while Ω = 10.
            "triangle-2d",
            _schedule(
                [(-3.25, 0.0), (3.25, 0.0), (0.0, 5.65)],
                cq.pwl([0.0, 0.08, 0.72, 0.8], [0.0, 10.0, 10.0, 0.0]),
                cq.pwl([0.0, 0.8], [-4.0, 8.0]),
                cq.pwc([0.0, 0.4, 0.8], [0.0, 0.6]),
            ),
            "rewrite",
            False,
            8605,
        ),
        Program(
            "sweep-chain-4",
            _schedule(
                _chain(4, 7.0),
                cq.pwl([0.0, 0.1, 1.1, 1.2], [0.0, 8.0, 8.0, 0.0]),
                cq.pwl([0.0, 0.1, 1.1, 1.2], [-10.0, -10.0, 12.0, 12.0]),
            ),
            "rewrite",
            False,
            8606,
        ),
        Program(
            "local-rewrite-3",
            _schedule(
                _chain(3, 8.0),
                cq.pwl([0.0, 0.08, 0.72, 0.8], [0.0, 9.0, 9.0, 0.0]),
                cq.constant(0.8, 3.0),
                local=([1.0, 0.5, 0.0], cq.pwl([0.0, 0.2, 0.6, 0.8], [0.0, -6.0, -6.0, 0.0])),
            ),
            "rewrite",
            False,
            8607,
        ),
        Program(
            "local-direct-3",
            _schedule(
                _chain(3, 7.5),
                cq.pwl([0.0, 0.1, 0.7, 0.8], [0.0, 11.0, 11.0, 0.0]),
                cq.pwl([0.0, 0.8], [-5.0, 5.0]),
                local=(
                    [0.0, 0.3, 1.0],
                    cq.pwl([0.0, 0.16, 0.64, 0.8], [0.0, -10.0, -10.0, 0.0]),
                ),
            ),
            "direct",
            False,
            8608,
        ),
        Program(
            "local-rewrite-5",
            _schedule(
                _chain(5, 9.0),
                cq.pwl([0.0, 0.1, 0.9, 1.0], [0.0, 7.0, 7.0, 0.0]),
                cq.pwl([0.0, 1.0], [-4.0, 6.0]),
                cq.pwc([0.0, 0.5, 1.0], [0.0, -0.4]),
                ([1.0, 0.0, 0.6, 0.0, 0.2], cq.pwl([0.0, 0.3, 0.7, 1.0], [0.0, -5.0, -5.0, 0.0])),
            ),
            "rewrite",
            False,
            8609,
        ),
        Program(
            "chain-6",
            _schedule(
                _chain(6, 8.5),
                cq.pwl([0.0, 0.12, 0.88, 1.0], [0.0, 9.0, 9.0, 0.0]),
                cq.pwl([0.0, 0.12, 0.88, 1.0], [-6.0, -6.0, 5.0, 5.0]),
            ),
            "rewrite",
            False,
            8610,
        ),
        Program(
            # Constant Δ, δ and φ (a 2 x 2 square, 7 µm sides).
            "constant-local-4",
            _schedule(
                [(-3.5, -3.5), (3.5, -3.5), (-3.5, 3.5), (3.5, 3.5)],
                cq.pwl([0.0, 0.1, 0.6, 0.7], [0.0, 10.0, 10.0, 0.0]),
                cq.constant(0.7, 5.0),
                0.3,
                ([1.0, 0.0, 0.0, 0.5], cq.constant(0.7, -3.0)),
            ),
            "direct",
            False,
            8611,
        ),
        Program(
            # Three phase steps while Ω = 8, and a Δ with a kink.
            "phase-steps-2",
            _schedule(
                _chain(2, 10.0),
                cq.pwl([0.0, 0.08, 0.92, 1.0], [0.0, 8.0, 8.0, 0.0]),
                cq.pwl([0.0, 0.5, 1.0], [-8.0, 6.0, 2.0]),
                cq.pwc([0.0, 0.2, 0.44, 0.72, 1.0], [0.0, 0.8, -0.5, 1.6]),
            ),
            "rewrite",
            False,
            8612,
        ),
    ]


def reference(program: Program, dt: float) -> npt.NDArray[np.float64]:
    """cosmiq's probabilities in its state order (atom 0 the most significant bit, 1 = r),
    noise off, on `dt` cells: dense up to 4 atoms, the engine's choice above."""
    emulator = Emulator(method="dense") if program.atoms <= 4 else Emulator()
    result = emulator.run(program.schedule, spec=REF, dt=dt, keep_state=True)
    out: npt.NDArray[np.float64] = result.probabilities()[0].numpy()
    return out
