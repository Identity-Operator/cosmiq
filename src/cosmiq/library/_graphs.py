r"""`cosmiq.library.graphs` (Stage 8.3, docs/library.md): graphs on atoms, and the lattices
whose unit-disk graph the device's interaction makes.

A pair of atoms is an edge when its interaction is strong, :math:`V = C_6/r^6 \ge 2.5\,\Omega`, and
a non-edge when it is weak, :math:`V \le 0.5\,\Omega`, at the drive's :math:`\Omega`. A register
with a pair in between has no clean unit-disk graph, and is refused (`LIB_MARGIN`). There's no
embedder for arbitrary graphs: a graph is either a lattice family with a filling mask, or the
unit-disk graph of given positions."""

import math
from collections.abc import Callable, Iterable
from typing import Any, NoReturn

import numpy as np
import numpy.typing as npt

from cosmiq import devices
from cosmiq._errors import refuse
from cosmiq._register import Positions, Register
from cosmiq.devices import DeviceSpec
from cosmiq.results import Shots

__all__ = ["EDGE", "NON_EDGE", "Graph", "from_positions", "kings", "square", "triangular"]

EDGE = 2.5
r"""An edge's interaction is at least this many :math:`\Omega`."""
NON_EDGE = 0.5
r"""A non-edge's interaction is at most this many :math:`\Omega`."""

Bools = npt.NDArray[np.bool_]


class Graph:
    """An undirected simple graph on vertices 0..n-1 (vertex i is atom i)."""

    __slots__ = ("_adjacency", "_edges", "_n")

    _adjacency: Bools
    _edges: tuple[tuple[int, int], ...]
    _n: int

    def __init__(self, n: int, edges: Iterable[tuple[int, int]] = ()) -> None:
        """`n` vertices and the `edges` between them, as (i, j) pairs in any order. Raises
        ValueError for a loop, a vertex out of range or n < 1."""
        _count(n, "n")
        pairs: set[tuple[int, int]] = set()
        for edge in edges:
            i, j = (_index(v, n) for v in edge)
            if i == j:
                raise ValueError(f"a graph has no loops: the edge {edge!r} joins {i} to itself")
            pairs.add((min(i, j), max(i, j)))
        adjacency = np.zeros((n, n), dtype=bool)
        for i, j in pairs:
            adjacency[i, j] = adjacency[j, i] = True
        adjacency.setflags(write=False)
        object.__setattr__(self, "_n", n)
        object.__setattr__(self, "_edges", tuple(sorted(pairs)))
        object.__setattr__(self, "_adjacency", adjacency)

    @property
    def n(self) -> int:
        return self._n

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        """Every edge once, as (i, j) with i < j, sorted."""
        return self._edges

    @property
    def adjacency(self) -> Bools:
        """The [n, n] read-only adjacency matrix."""
        return self._adjacency

    def degrees(self) -> npt.NDArray[np.int64]:
        """Each vertex's number of neighbours."""
        return np.asarray(self._adjacency.sum(axis=1), dtype=np.int64)

    def neighbours(self, i: int) -> tuple[int, ...]:
        return tuple(int(j) for j in np.flatnonzero(self._adjacency[_index(i, self._n)]))

    def independent(self, bits: object) -> Bools:
        """Per shot: no two chosen vertices share an edge. `bits` as `mis.postprocess` takes."""
        x = as_bits(bits, self._n).astype(np.int64)
        return np.asarray(((x @ self._adjacency) * x).sum(axis=1) == 0)

    def maximal(self, bits: object) -> Bools:
        """Per shot: independent, and no vertex can be added."""
        x = as_bits(bits, self._n)
        blocked = x | ((x.astype(np.int64) @ self._adjacency) > 0)
        return self.independent(x) & blocked.all(axis=1)

    def __len__(self) -> int:
        return self._n

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Graph):
            return NotImplemented
        return self._n == other._n and self._edges == other._edges

    def __hash__(self) -> int:
        return hash((self._n, self._edges))

    def __repr__(self) -> str:
        return f"Graph(n={self._n}, edges={list(self._edges)})"

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("a Graph is immutable; build a new one")

    def __reduce__(self) -> tuple[type["Graph"], tuple[int, tuple[tuple[int, int], ...]]]:
        return (Graph, (self._n, self._edges))


def as_bits(bits: object, n: int) -> Bools:
    """Shots as an [S, n] bool array (True: in the set). Takes an [S, n] or [n] array of 0, 1 and
    2 (lost, read as not in the set), a `cosmiq.results.Shots`, or an `EmulationResult` of one
    batch row run with `shots=`."""
    if isinstance(bits, Shots):
        bits = bits.labels
    elif not isinstance(bits, np.ndarray | list | tuple):
        from cosmiq.emulator import EmulationResult  # loaded already when there's a result

        if isinstance(bits, EmulationResult):
            shots = bits.shots
            if shots is None:
                raise ValueError("this result has no shots: run with shots=")
            if len(shots) != 1:
                raise ValueError(f"this result has {len(shots)} rows: pass result.shots[b]")
            bits = shots[0].labels
    array = np.asarray(bits)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != n:
        raise ValueError(f"bits must be [shots, {n}], got shape {np.asarray(bits).shape}")
    if array.dtype != np.bool_ and not np.isin(array, (0, 1, 2)).all():
        raise ValueError("bits must be 0 (ground), 1 (Rydberg) or 2 (lost)")
    return np.asarray(array == 1)


# --- lattices --------------------------------------------------------------------------------

_Edge = Callable[[int, int, int, int], bool]


def _kings_edge(r: int, c: int, r2: int, c2: int) -> bool:
    return max(abs(r - r2), abs(c - c2)) == 1


def _square_edge(r: int, c: int, r2: int, c2: int) -> bool:
    return abs(r - r2) + abs(c - c2) == 1


def _triangular_edge(r: int, c: int, r2: int, c2: int) -> bool:
    if r == r2:
        return abs(c - c2) == 1
    if abs(r - r2) != 1:
        return False
    shift = r % 2  # odd rows sit half a spacing to the right
    return c2 - c in (shift - 1, shift)


_FAMILIES: dict[str, tuple[float, float, float, _Edge]] = {
    # name: (row pitch, longest edge, shortest non-edge) in spacings, and the intended edges
    "kings": (1.0, math.sqrt(2.0), 2.0, _kings_edge),
    "square": (1.0, 1.0, math.sqrt(2.0), _square_edge),
    "triangular": (math.sqrt(3.0) / 2.0, 1.0, math.sqrt(3.0), _triangular_edge),
}


def kings(
    rows: int,
    cols: int,
    *,
    spacing: float | None = None,
    filling: object = None,
    device: str | DeviceSpec = "cosmiq-ref-1",
    omega: float | None = None,
) -> tuple[Register, Graph]:
    """A rows x cols square grid whose graph joins each site to its eight neighbours
    (diagonals included), with the sites of `filling` occupied. See `square`."""
    return _lattice("kings", rows, cols, spacing, filling, device, omega)


def square(
    rows: int,
    cols: int,
    *,
    spacing: float | None = None,
    filling: object = None,
    device: str | DeviceSpec = "cosmiq-ref-1",
    omega: float | None = None,
) -> tuple[Register, Graph]:
    r"""A rows x cols square grid whose graph joins nearest neighbours.

    - `filling`: a [rows, cols] bool mask of the occupied sites (all by default). Atom :math:`k` is
      the :math:`k`-th occupied site, row by row; the lattice is centred on the origin whatever the
      mask.
    - `spacing`: µm; by default the middle of the window where the margins hold, on twice the
      device's position grid.
    - `omega`: the drive's :math:`\Omega` in rad/µs; by default the device's largest
      :math:`\Omega` on its grid.

    Positions are rounded onto the device's grid, and every pair is checked there: an edge needs
    :math:`V \ge 2.5\,\Omega` and a non-edge :math:`V \le 0.5\,\Omega` (`LIB_MARGIN`). The device's
    own register rules are checked when a program is targeted."""
    return _lattice("square", rows, cols, spacing, filling, device, omega)


def triangular(
    rows: int,
    cols: int,
    *,
    spacing: float | None = None,
    filling: object = None,
    device: str | DeviceSpec = "cosmiq-ref-1",
    omega: float | None = None,
) -> tuple[Register, Graph]:
    """Rows of `cols` sites, odd rows shifted by half a spacing, whose graph joins each site to
    its six nearest neighbours. See `square`."""
    return _lattice("triangular", rows, cols, spacing, filling, device, omega)


def from_positions(
    positions: Positions,
    *,
    device: str | DeviceSpec = "cosmiq-ref-1",
    omega: float | None = None,
) -> tuple[Register, Graph]:
    r"""The unit-disk graph of atoms at these (x, y) positions, µm: an edge where
    :math:`V \ge 2.5\,\Omega`. Positions are rounded onto the device's grid first. A pair with
    :math:`0.5\,\Omega < V < 2.5\,\Omega` is refused (`LIB_MARGIN`): its graph would depend on more
    than the blockade."""
    spec = _spec(device)
    rounded = _round(Register(positions).positions, spec)
    rule = "an edge needs V >= 2.5 Ω and a non-edge V <= 0.5 Ω"
    ratio = check_margins("from_positions", rounded, spec, omega_of(spec, omega), rule)
    upper = np.triu(np.ones(ratio.shape, dtype=bool), 1)
    pairs = [(int(i), int(j)) for i, j in np.argwhere(upper & (ratio >= EDGE))]
    return Register(rounded), Graph(len(rounded), pairs)


def check_margins(
    what: str, positions: npt.NDArray[np.float64], spec: DeviceSpec, omega: float, rule: str
) -> npt.NDArray[np.float64]:
    """V/Ω between every two atoms at `omega`; a pair with 0.5 Ω < V < 2.5 Ω is refused
    (`LIB_MARGIN`, with `rule` as its reason)."""
    ratio = _ratios(positions, spec) / omega
    upper = np.triu(np.ones(ratio.shape, dtype=bool), 1)
    gap = upper & (ratio > NON_EDGE) & (ratio < EDGE)
    if gap.any():
        i, j = (int(k) for k in np.argwhere(gap)[0])
        _refuse_margin(what, positions, ratio, omega, i, j, rule)
    return ratio


def omega_of(spec: DeviceSpec, omega: float | None) -> float:
    """`omega`, or the device's largest Ω on its grid when it's None."""
    if omega is None:
        limits = spec.analog.rydberg_global.amplitude
        return math.floor(limits.max / limits.resolution + 1e-9) * limits.resolution
    if isinstance(omega, bool) or not isinstance(omega, int | float) or not omega > 0:
        raise ValueError(f"omega must be a positive number of rad/µs, got {omega!r}")
    return float(omega)


def _lattice(
    family: str,
    rows: int,
    cols: int,
    spacing: float | None,
    filling: object,
    device: str | DeviceSpec,
    omega: float | None,
) -> tuple[Register, Graph]:
    _count(rows, "rows")
    _count(cols, "cols")
    spec = _spec(device)
    strength = omega_of(spec, omega)
    pitch, longest, shortest, joined = _FAMILIES[family]
    if spacing is None:
        spacing = _default_spacing(spec, strength, longest, shortest)
    if isinstance(spacing, bool) or not isinstance(spacing, int | float) or not spacing > 0:
        raise ValueError(f"spacing must be a positive number of µm, got {spacing!r}")
    mask = _mask(filling, rows, cols)
    shift = 0.5 if family == "triangular" else 0.0  # odd rows, in spacings
    grid = np.array([(c + shift * (r % 2), r * pitch) for r in range(rows) for c in range(cols)])
    centre = (grid.max(axis=0) + grid.min(axis=0)) / 2.0  # the whole lattice's, whatever the mask
    sites = [(r, c) for r in range(rows) for c in range(cols) if mask[r, c]]
    units = grid[mask.reshape(-1)]
    rounded = _round((units - centre) * float(spacing), spec)
    pairs = [
        (a, b)
        for a in range(len(sites))
        for b in range(a + 1, len(sites))
        if joined(*sites[a], *sites[b])
    ]
    graph = Graph(len(sites), pairs)
    ratio = _ratios(rounded, spec) / strength
    edge = graph.adjacency
    upper = np.triu(np.ones(edge.shape, dtype=bool), 1)
    weak = upper & edge & (ratio < EDGE)
    if weak.any():
        i, j = _worst(np.where(weak, ratio, np.inf), np.argmin)
        _refuse_margin(family, rounded, ratio, strength, i, j, "an edge needs V >= 2.5 Ω")
    strong = upper & ~edge & (ratio > NON_EDGE)
    if strong.any():
        i, j = _worst(np.where(strong, ratio, -np.inf), np.argmax)
        _refuse_margin(family, rounded, ratio, strength, i, j, "a non-edge needs V <= 0.5 Ω")
    return Register(rounded), graph


def _default_spacing(spec: DeviceSpec, omega: float, longest: float, shortest: float) -> float:
    c6 = spec.species.c6
    high = (c6 / (EDGE * omega)) ** (1 / 6) / longest
    low = max((c6 / (NON_EDGE * omega)) ** (1 / 6) / shortest, spec.geometry.min_spacing)
    step = 2.0 * spec.geometry.position_resolution  # half a spacing stays on the grid
    return round(math.sqrt(low * high) / step) * step


def _worst(values: npt.NDArray[np.float64], pick: Callable[..., Any]) -> tuple[int, int]:
    i, j = np.unravel_index(int(pick(values)), values.shape)
    return int(i), int(j)


def _refuse_margin(
    what: str,
    positions: npt.NDArray[np.float64],
    ratio: npt.NDArray[np.float64],
    omega: float,
    i: int,
    j: int,
    rule: str,
) -> NoReturn:
    distance = float(np.hypot(*(positions[i] - positions[j])))
    refuse(
        "LIB_MARGIN",
        what=what,
        i=i,
        j=j,
        distance=distance,
        v=float(ratio[i, j]) * omega,
        ratio=float(ratio[i, j]),
        omega=omega,
        rule=rule,
    )


def _ratios(positions: npt.NDArray[np.float64], spec: DeviceSpec) -> npt.NDArray[np.float64]:
    """V = C6/r⁶ between every two atoms, rad/µs (0 on the diagonal)."""
    delta = positions[:, None, :] - positions[None, :, :]
    r2 = (delta**2).sum(axis=-1)
    np.fill_diagonal(r2, np.inf)
    return np.asarray(spec.species.c6 / r2**3, dtype=np.float64)


def _round(positions: npt.NDArray[np.float64], spec: DeviceSpec) -> npt.NDArray[np.float64]:
    step = spec.geometry.position_resolution
    return np.asarray(np.round(np.asarray(positions, dtype=np.float64) / step) * step + 0.0)


def _mask(filling: object, rows: int, cols: int) -> Bools:
    if filling is None:
        return np.ones((rows, cols), dtype=bool)
    mask = np.asarray(filling)
    if mask.shape != (rows, cols) or not np.isin(mask, (0, 1)).all():
        raise ValueError(f"filling must be a [{rows}, {cols}] mask of 0/1 or bools")
    if not mask.any():
        raise ValueError("filling leaves every site empty")
    return np.asarray(mask.astype(bool))


def _spec(device: str | DeviceSpec) -> DeviceSpec:
    if isinstance(device, DeviceSpec):
        return device
    if not isinstance(device, str):
        raise TypeError(f"device must be a device id or a DeviceSpec, not {type(device).__name__}")
    return devices.get(device)


def _count(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")


def _index(value: object, n: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or not 0 <= value < n:
        raise ValueError(f"a vertex must be an int in [0, {n}), got {value!r}")
    return int(value)
