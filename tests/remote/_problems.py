"""Schedule problems for the remote tests (Stage 4 exits 2-4): programs on cosmiq-ref-1, N <= 8,
double precision, with the run options each is measured with."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

import cosmiq as cq
from cosmiq.emulator import Emulator, correlation, density, diagonal, probabilities, projector

F64 = torch.float64
REF = "cosmiq-ref-1"


def ramp(duration: float) -> list[float]:
    return [0.0, 0.052, duration - 0.052, duration]


def affine(params: Any, x: torch.Tensor | None = None) -> cq.GlobalDrive:
    omega = params["omega"] if x is None else params["omega"] * x
    return cq.GlobalDrive(
        amplitude=cq.pwl(ramp(0.2), [0.0, omega, omega, 0.0]),
        detuning=cq.pwl([0.0, 0.2], [params["delta"], -params["delta"]]),
        phase=cq.pwc([0.0, 0.1, 0.2], [0.0, params["phi"]]),
    )


def nonaffine(params: Any, x: torch.Tensor | None = None) -> cq.GlobalDrive:
    """Sigmoid, tanh and products of parameters: autograd's chain rule, not a matrix."""
    omega = 12.0 * torch.sigmoid(params["omega"])
    if x is not None:
        omega = omega * x
    middle = omega * torch.tanh(params["delta"] / 5.0) ** 2
    return cq.GlobalDrive(
        amplitude=cq.pwl([0.0, 0.052, 0.124, 0.2], [0.0, omega, middle, 0.0]),
        detuning=cq.pwl([0.0, 0.2], [params["delta"] * params["phi"], -params["delta"]]),
        phase=cq.pwc([0.0, 0.1, 0.2], [0.0, torch.sin(params["phi"])]),
    )


def local(params: Any, x: torch.Tensor | None = None) -> cq.Drive:
    """A global drive and a local detuning on every other atom."""
    drive = affine(params, x)
    atoms = int(params["atoms"].item())
    weights = [1.0 if i % 2 == 0 else 0.5 for i in range(atoms)]
    shift = -10.0 * torch.sigmoid(params["phi"])
    return cq.Drive(
        drive,
        local_detuning=cq.LocalDetuning(weights, cq.pwl(ramp(0.2), [0.0, shift, shift, 0.0])),
    )


DRIVES: dict[str, Callable[..., Any]] = {"affine": affine, "nonaffine": nonaffine, "local": local}


def make(
    atoms: int, drive: str = "affine", spacing: float = 7.0, **values: float
) -> cq.AnalogProgram:
    params: dict[str, Any] = {"omega": 9.0, "delta": 4.0, "phi": 0.7, **values}
    fn = DRIVES[drive]
    if drive == "local":
        params["atoms"] = torch.nn.Parameter(
            torch.tensor(float(atoms), dtype=F64), requires_grad=False
        )
    if drive == "nonaffine":
        params["omega"] = values.get("omega", 1.0)
    return cq.program(cq.Register.chain(atoms, spacing), fn, params).to_target(REF)


@dataclass
class Problem:
    name: str
    program: cq.AnalogProgram
    inputs: tuple[Any, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)
    emulator: Emulator = field(default_factory=lambda: Emulator(precision="double"))

    def schedule(self) -> cq.Schedule:
        schedule: cq.Schedule = self.program(*self.inputs)
        return schedule


def batch(*values: float) -> tuple[torch.Tensor]:
    return (torch.tensor(values, dtype=F64),)


def problems() -> list[Problem]:
    """Twenty problems: every observable, batches, shots, noise, the local detuning,
    non-affine drives and samples-only mode."""
    noisy = {"noise": "device"}
    return [
        Problem("one atom", make(1), options={"observables": [density()]}),
        Problem("pair", make(2), options={"observables": [density(), correlation()]}),
        Problem(
            "batch of two",
            make(3),
            batch(1.0, 0.6),
            {"observables": [density(), probabilities()]},
        ),
        Problem(
            "projector and diagonal",
            make(4, spacing=6.0),
            options={
                "observables": [
                    projector(["1010", "0101"], name="neel"),
                    diagonal([float(i % 3) for i in range(16)], name="weights"),
                ]
            },
        ),
        Problem("shots", make(5), options={"observables": [density()], "shots": 50, "seed": 1}),
        Problem(
            "noise",
            make(6),
            options={
                "observables": [density(), correlation()],
                "trajectories": 5,
                "seed": 2,
                **noisy,
            },
        ),
        Problem(
            "noisy shots",
            make(7),
            options={"observables": [density()], "shots": 20, "seed": 3, **noisy},
        ),
        Problem("eight atoms", make(8), options={"observables": [density()]}),
        Problem("local detuning", make(3, "local"), options={"observables": [density()]}),
        Problem(
            "noisy local detuning",
            make(4, "local"),
            options={"observables": [density()], "trajectories": 3, "seed": 5, **noisy},
        ),
        Problem(
            "batch shots",
            make(2),
            batch(1.0, 0.8, 0.5),
            {"observables": [density()], "shots": 10, "seed": 9, **noisy},
        ),
        Problem(
            "non-affine",
            make(5, "nonaffine"),
            options={"observables": [density(), projector("10101", name="p")]},
        ),
        Problem("probabilities", make(6, spacing=6.5), options={"observables": [probabilities()]}),
        Problem(
            "samples only",
            make(2),
            options={"shots": 30, "seed": 4, **noisy},
            emulator=Emulator(precision="double", samples_only=True),
        ),
        Problem("correlations", make(8, spacing=6.0), options={"observables": [correlation()]}),
        Problem(
            "noisy trajectories",
            make(3, "nonaffine"),
            options={"observables": [density()], "trajectories": 4, "seed": 6, **noisy},
        ),
        Problem(
            "batch shots without noise",
            make(4),
            batch(1.0, 0.7),
            {"observables": [density(), correlation()], "shots": 15, "seed": 11},
        ),
        Problem("batch of four", make(1), batch(1.0, 0.9, 0.8, 0.7), {"observables": [density()]}),
        Problem("seven local", make(7, "local", spacing=6.0), options={"observables": [density()]}),
        Problem(
            "dense",
            make(4),
            options={"observables": [density(), projector("0000", name="ground")]},
            emulator=Emulator(precision="double", method="dense"),
        ),
    ]
