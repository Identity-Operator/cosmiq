"""Measured shots (WP7, agent B). Nothing produces them until Stage 2's emulator; their JSON
format arrives in Stage 4 (D26).

Labels are uint8: 0 ground, 1 Rydberg, 2 lost (D10, D11). `pre` and `post` are the raw
occupancy images (1 = atom seen) when the backend has them: a lost atom and a Rydberg atom
both read dark in `post`, which is why the labels carry loss separately.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from cosmiq._errors import FormatError
from cosmiq.conventions import CONVENTIONS

__all__ = ["GROUND", "LOST", "RYDBERG", "Shots"]

GROUND = 0
RYDBERG = 1
LOST = 2

UInt8s = npt.NDArray[np.uint8]


@dataclass(frozen=True, eq=False)
class Shots:
    """Shots compare by identity (their fields are arrays); compare the arrays."""

    labels: UInt8s  # [S, N]
    pre: UInt8s | None = None  # [S, N]
    post: UInt8s | None = None  # [S, N]
    seed: int | None = None
    device: str | None = None
    conventions_version: str = CONVENTIONS.version

    def __post_init__(self) -> None:
        """Shapes agree; labels only 0/1/2; images only 0/1; a label of 2 needs pre == 1.

        Each array is copied to a read-only uint8 array. An empty site (pre == 0) may carry
        any label but 2; `rydberg_density` leaves it out. Raises FormatError."""
        labels = _uint8(self.labels, "labels", 2)
        if labels.ndim != 2:
            raise FormatError(f"labels must be [shots, atoms], not shape {labels.shape}")
        object.__setattr__(self, "labels", labels)
        for name in ("pre", "post"):
            image = getattr(self, name)
            if image is not None:
                image = _uint8(image, name, 1)
                if image.shape != labels.shape:
                    raise FormatError(f"{name} has shape {image.shape}, labels {labels.shape}")
                object.__setattr__(self, name, image)
        if self.pre is not None:
            empty_but_lost = (labels == LOST) & (self.pre == 0)
            if empty_but_lost.any():
                shot, atom = (int(i[0]) for i in np.nonzero(empty_but_lost))
                raise FormatError(
                    f"shot {shot}, atom {atom}: an empty site (pre = 0) can't be lost (label 2)"
                )

    @property
    def rydberg_density(self) -> npt.NDArray[np.float64]:
        """[N]: the fraction of shots with label 1, over shots where the atom wasn't lost.

        Empty sites (pre == 0) count as absent too. An atom that is never present gives NaN."""
        present = self.labels != LOST
        if self.pre is not None:
            present &= self.pre == 1
        counts = present.sum(axis=0).astype(np.float64)
        rydberg = ((self.labels == RYDBERG) & present).sum(axis=0).astype(np.float64)
        density = np.full(counts.shape, np.nan)
        np.divide(rydberg, counts, out=density, where=counts > 0)
        return density


def _uint8(values: object, name: str, top: int) -> UInt8s:
    array = np.asarray(values)
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.integer):
        raise FormatError(f"{name} must hold integers, not {array.dtype}")
    if array.size and (array.min() < 0 or array.max() > top):
        raise FormatError(f"{name} may only hold 0..{top}")
    out = array.astype(np.uint8, copy=True)
    out.setflags(write=False)
    return out
