"""cells="cf4" (0.2.0 B1-a): two Gauss-point sub-cells of dt/2 per cell, the fourth-order
commutator-free Magnus step (contracts §2.1). The front end builds them; the engine evolves
them as any cells."""

import math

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
