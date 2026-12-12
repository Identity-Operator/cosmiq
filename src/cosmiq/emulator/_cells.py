"""cells="cf4" (0.2.0 B1-a): two Gauss-point sub-cells of dt/2 per cell, the fourth-order
commutator-free Magnus step (contracts §2.1). The front end builds them; the engine evolves
them as any cells."""

import math

import torch

from cosmiq._errors import refuse
from cosmiq._schedule import Samples

ALPHA = ((3 - 2 * math.sqrt(3)) / 12, (3 + 2 * math.sqrt(3)) / 12)
GAUSS = (0.5 - math.sqrt(3) / 6, 0.5 + math.sqrt(3) / 6)


def check_phase(early: Samples, late: Samples) -> None:
    """CF4_PHASE at the first row and cell whose phase differs between the two Gauss points."""
    differs = (early.phase.detach() != late.phase.detach()).nonzero()
    if differs.numel():
        row, cell = (int(i) for i in differs[0])
        refuse(
            "CF4_PHASE",
            row=row,
            cell=cell,
            early=float(early.phase[row, cell]),
            late=float(late.phase[row, cell]),
        )


def blend(early: Samples, late: Samples) -> Samples:
    """The sub-cells of `cells="cf4"` from `_schedule._gauss`'s two samples: 2·n_t entries of
    dt/2, a then b per cell. With (a₁, a₂) = ALPHA, sub-cell a (the cell's first half) holds
    2a₂·H(t₋) + 2a₁·H(t₊) and sub-cell b 2a₁·H(t₋) + 2a₂·H(t₊), so their two exponentials of
    dt/2 make the fourth-order commutator-free Magnus step exp(-i·(dt/2)·H_b)·exp(-i·(dt/2)·H_a)
    (contracts §2.1). H is affine in Ω (at a fixed phase), Δ and the local detuning, so each is
    blended alone; the phase must be the same at both points (`check_phase` first, CF4_PHASE
    otherwise) and is early's. Since 2·(a₁ + a₂) = 1, a constant channel (PWC) keeps its value.
    `t` holds the sub-cells' midpoints. Differentiable in every channel."""
    check_phase(early, late)
    low, high = 2 * ALPHA[0], 2 * ALPHA[1]

    def mix(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        a = high * first + low * second
        b = low * first + high * second
        return torch.stack((a, b), dim=-1).flatten(-2)

    def twice(values: torch.Tensor) -> torch.Tensor:
        return values.repeat_interleave(2, dim=-1)

    local: torch.Tensor | None = None
    if early.local_detuning is not None and late.local_detuning is not None:
        local = mix(early.local_detuning, late.local_detuning)
    half = early.dt / 2
    start = early.t - GAUSS[0] * early.dt
    return Samples(
        dt=half,
        t=torch.stack((start + half / 2, start + 3 * half / 2), dim=-1).flatten(),
        amplitude=mix(early.amplitude, late.amplitude),
        detuning=mix(early.detuning, late.detuning),
        phase=twice(early.phase),
        local_detuning=local,
        local_weights=early.local_weights,
    )
