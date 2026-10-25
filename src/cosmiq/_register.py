"""Register: where the atoms are (WP3, agent A).

Positions are absolute, in µm, with the beam axis at the origin. The constructors centre the
array on the origin unless told otherwise. A Register is immutable.
"""

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import FormatError

_Floats = npt.NDArray[np.float64]
Positions = Sequence[Sequence[float]] | npt.NDArray[np.floating[Any]] | torch.Tensor
"""(x, y) pairs in µm: nested sequences, an [N, 2] float array, or an [N, 2] tensor."""


class Register:
    """N atoms in 2D, in a fixed order (atom 0 first), with labels "q0", "q1", ..."""

    __slots__ = ("_labels", "_positions")

    _labels: tuple[str, ...]
    _positions: _Floats

    def __init__(self, positions: Positions, labels: Sequence[str] | None = None) -> None:
        """Structural checks only: 2D (RD), finite (RF), N >= 1, unique labels, no two atoms
        at the same point. Device limits (count, field of view, spacing) are checked when a
        program is targeted, not here. Raises FormatError."""
        if isinstance(positions, torch.Tensor):
            # Explicitly, not through np.array: older torch's __array__ warns under NumPy 2.
            if positions.requires_grad:
                raise FormatError(
                    "[RD] positions are fixed numbers in µm; got a tensor that requires grad "
                    "(trainable positions aren't supported)"
                )
            positions = positions.detach().cpu().numpy()
        try:
            array = np.array(positions, dtype=np.float64)
        except (TypeError, ValueError, RuntimeError) as error:
            raise FormatError(
                f"[RD] positions must be a list of (x, y) pairs of numbers, in µm ({error})"
            ) from None
        if array.size == 0:
            raise FormatError("a register needs at least one atom")
        if array.ndim != 2 or array.shape[1] != 2:
            raise FormatError(
                f"[RD] positions must be (x, y) pairs, shape [N, 2]; got shape {array.shape}"
            )
        names = _labels(labels, len(array))
        finite = np.isfinite(array).all(axis=1)
        if not finite.all():
            i = int(np.flatnonzero(~finite)[0])
            raise FormatError(f"[RF] atom {names[i]} has a non-finite position {_pair(array[i])}")
        _check_distinct(array, names)
        array = array + 0.0  # turns -0.0 into 0.0, so equal registers hash alike
        array.setflags(write=False)
        object.__setattr__(self, "_positions", array)
        object.__setattr__(self, "_labels", names)

    @classmethod
    def chain(cls, n: int, spacing: float, *, center: bool = True) -> "Register":
        """n atoms on the x axis, `spacing` µm apart."""
        _check_count(n, "n")
        return cls._lattice([(float(i), 0.0) for i in range(n)], spacing, 1.0, center)

    @classmethod
    def square(cls, side: int, spacing: float, *, center: bool = True) -> "Register":
        """side by side atoms on a square grid, row by row."""
        return cls.rectangular(side, side, spacing, center=center)

    @classmethod
    def rectangular(
        cls, rows: int, cols: int, spacing: float, *, center: bool = True
    ) -> "Register":
        """rows by cols atoms on a square grid, row by row (atom index = row · cols + col)."""
        _check_count(rows, "rows")
        _check_count(cols, "cols")
        grid = [(float(c), float(r)) for r in range(rows) for c in range(cols)]
        return cls._lattice(grid, spacing, 1.0, center)

    @classmethod
    def triangular(cls, rows: int, cols: int, spacing: float, *, center: bool = True) -> "Register":
        """rows of `cols` atoms, nearest neighbours `spacing` apart; odd rows are shifted by
        half a spacing. Row by row, like `rectangular`."""
        _check_count(rows, "rows")
        _check_count(cols, "cols")
        grid = [(c + 0.5 * (r % 2), float(r)) for r in range(rows) for c in range(cols)]
        return cls._lattice(grid, spacing, math.sqrt(3) / 2, center)

    @classmethod
    def from_coordinates(
        cls, coordinates: Positions, labels: Sequence[str] | None = None
    ) -> "Register":
        """Atoms at these absolute (x, y) positions, in µm. Nothing is moved."""
        return cls(coordinates, labels)

    @classmethod
    def _lattice(
        cls, grid: list[tuple[float, float]], spacing: float, row_pitch: float, center: bool
    ) -> "Register":
        # `grid` is in lattice units (multiples of 1/4), so centring there is exact and the
        # centred register is exactly symmetric about the origin.
        if isinstance(spacing, bool) or not isinstance(spacing, numbers.Real):
            raise FormatError(f"spacing must be a number of µm, got {spacing!r}")
        if not (math.isfinite(spacing) and spacing > 0):
            raise FormatError(f"spacing must be a positive, finite number of µm, got {spacing}")
        units = np.array(grid, dtype=np.float64)
        if center:
            units = units - (units.max(axis=0) + units.min(axis=0)) / 2
        scale = np.array([float(spacing), float(spacing) * row_pitch])
        return cls(units * scale)

    @property
    def positions(self) -> npt.NDArray[np.float64]:
        """A read-only [N, 2] float64 copy, µm."""
        copy = self._positions.copy()
        copy.setflags(write=False)
        return copy

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    def __len__(self) -> int:
        return len(self._labels)

    def distances(self) -> npt.NDArray[np.float64]:
        """[N, N] pairwise distances, µm."""
        delta = self._positions[:, None, :] - self._positions[None, :, :]
        return np.asarray(np.hypot(delta[..., 0], delta[..., 1]), dtype=np.float64)

    def translated(self, dx: float, dy: float) -> "Register":
        """The same atoms, moved by (dx, dy) µm, with the same labels."""
        return Register(self._positions + np.array([float(dx), float(dy)]), self._labels)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("a Register is immutable; build a new one")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("a Register is immutable")

    def __copy__(self) -> "Register":
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> "Register":
        return self

    def __reduce__(self) -> tuple[type["Register"], tuple[list[list[float]], tuple[str, ...]]]:
        return (Register, (self._positions.tolist(), self._labels))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Register):
            return NotImplemented
        return self._labels == other._labels and np.array_equal(self._positions, other._positions)

    def __hash__(self) -> int:
        return hash((self._labels, self._positions.tobytes()))

    def __repr__(self) -> str:
        pairs = ", ".join(_pair(p) for p in self._positions)
        default = self._labels == _default_labels(len(self))
        tail = "" if default else f", labels={self._labels!r}"
        return f"Register([{pairs}]{tail})"

    def to_dict(self) -> dict[str, Any]:
        """{"positions": [[x, y], ...] in µm, "labels": [...]}: plain JSON-ready values."""
        return {"positions": self._positions.tolist(), "labels": list(self._labels)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Register":
        """The inverse of `to_dict`. Unknown keys raise FormatError: they would be ignored
        physics."""
        if not isinstance(data, Mapping):
            raise FormatError(f"a register must be a mapping, got {type(data).__name__}")
        unknown = sorted(set(data) - {"positions", "labels"})
        if unknown:
            raise FormatError(f"unknown register fields: {', '.join(map(str, unknown))}")
        if "positions" not in data:
            raise FormatError("a register needs 'positions'")
        return cls(data["positions"], data.get("labels"))


def _default_labels(n: int) -> tuple[str, ...]:
    return tuple(f"q{i}" for i in range(n))


def _labels(labels: Sequence[str] | None, n: int) -> tuple[str, ...]:
    if labels is None:
        return _default_labels(n)
    if isinstance(labels, str):
        raise FormatError("labels must be a sequence of strings, not one string")
    names = tuple(labels)
    if len(names) != n:
        raise FormatError(f"{len(names)} labels for {n} atoms")
    for name in names:
        if not isinstance(name, str) or not name:
            raise FormatError(f"labels must be non-empty strings, got {name!r}")
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise FormatError(f"the label {name!r} is used twice")
        seen.add(name)
    return names


def _check_distinct(array: _Floats, names: tuple[str, ...]) -> None:
    order = np.lexsort((array[:, 1], array[:, 0]))
    ordered = array[order]
    same = np.flatnonzero((ordered[1:] == ordered[:-1]).all(axis=1))
    if same.size:
        first, second = sorted((int(order[same[0]]), int(order[same[0] + 1])))
        raise FormatError(
            f"atoms {names[first]} and {names[second]} are both at {_pair(array[first])} µm"
        )


def _check_count(n: int, name: str) -> None:
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1:
        raise FormatError(f"{name} must be a whole number >= 1, got {n!r}")


def _pair(point: _Floats) -> str:
    return f"({float(point[0])!r}, {float(point[1])!r})"
