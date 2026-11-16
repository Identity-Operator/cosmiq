"""`cosmiq.library.mis` (Stage 8.3, docs/library.md): maximum independent sets on the unit-disk
graph of a register, after Pichler et al. 2018 and Ebadi et al. 2022.

- `program`: the standard adiabatic sweep, inside cosmiq-ref-1's limits;
- `postprocess`: greedy repair, then greedy fill, so every shot becomes a maximal independent
  set;
- `exact_size` and `count_sets`: exact answers by exhaustive search, up to 24 vertices;
- `report`: how close a set of shots came.

The quality claim covers the default sweep at 4 µs on kings graphs of 8-12 atoms, noise off
(exit L3). Other durations and graphs run, ungraded."""

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt

from cosmiq._drives import GlobalDrive
from cosmiq._errors import refuse
from cosmiq._program import AnalogProgram
from cosmiq._program import program as _program
from cosmiq._register import Register
from cosmiq._waveforms import pwl
from cosmiq.devices import DeviceSpec
from cosmiq.library._graphs import Graph, _spec, as_bits, check_margins, omega_of

__all__ = [
    "DELTA_END",
    "DELTA_START",
    "DURATION",
    "LIMIT",
    "RAMP",
    "Counts",
    "Report",
    "count_sets",
    "exact_size",
    "postprocess",
    "program",
    "report",
]

DURATION = 4.0
"""The graded sweep's length, µs (exit L3)."""
RAMP = 0.3
r""":math:`\Omega`'s ramp up and down, µs; :math:`\Delta` holds at its ends meanwhile."""
DELTA_START = -2 * math.pi * 5.0
r""":math:`\Delta` before the sweep, rad/µs (:math:`-2\pi \cdot 5\,\mathrm{MHz}`)."""
DELTA_END = 2 * math.pi * 4.5
r""":math:`\Delta` after the sweep, rad/µs (:math:`2\pi \cdot 4.5\,\mathrm{MHz}`): below a kings
edge's :math:`V` at the default spacing, above the tails of the interaction beyond it."""
LIMIT = 24
"""The largest graph `exact_size`, `count_sets` and `report` take (exit L4)."""


def program(
    register: Register,
    *,
    device: str | DeviceSpec = "cosmiq-ref-1",
    duration: float = DURATION,
    omega: float | None = None,
    delta_start: float = DELTA_START,
    delta_end: float = DELTA_END,
    ramp: float = RAMP,
) -> AnalogProgram:
    r"""The sweep, targeted at `device`: :math:`\Omega` ramps from 0 to `omega` (by default the
    device's largest :math:`\Omega` on its grid) over `ramp`, :math:`\Delta` goes linearly from
    `delta_start` to `delta_end` while :math:`\Omega` holds, and :math:`\Omega` ramps back to 0
    with :math:`\Delta` at `delta_end`. `omega`, `delta_start` and
    `delta_end` are the program's parameters ("params.omega" and so on). Times are µs and must
    sit on the device's clock; the device's check runs now (ConstraintError).

    The register's margins are checked at this `omega` (`LIB_MARGIN`): a graph built at one
    :math:`\Omega` and driven at another, with a pair between :math:`0.5\,\Omega` and
    :math:`2.5\,\Omega` at the drive, is refused. Build
    the graph with the same `omega` and `device` as the program."""
    spec = _spec(device)
    for name, value in (("duration", duration), ("ramp", ramp)):
        if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
            raise ValueError(f"{name} must be a positive number of µs, got {value!r}")
    if not duration > 2 * ramp:
        raise ValueError(f"duration ({duration} µs) must be longer than two ramps ({ramp} µs)")
    times = [0.0, float(ramp), float(duration) - float(ramp), float(duration)]
    strength = omega_of(spec, omega)
    rule = "the graph's margins must hold at the program's Ω; build it with the same omega"
    check_margins("mis.program", np.asarray(register.positions), spec, strength, rule)

    def drive(p: Any) -> GlobalDrive:
        start, end = p["delta_start"], p["delta_end"]
        return GlobalDrive(
            amplitude=pwl(times, [0.0, p["omega"], p["omega"], 0.0]),
            detuning=pwl(times, [start, start, end, end]),
        )

    parameters = {
        "omega": strength,
        "delta_start": float(delta_start),
        "delta_end": float(delta_end),
    }
    return _program(register, drive, parameters).to_target(spec)


def postprocess(bits: object, graph: Graph) -> npt.NDArray[np.uint8]:
    """Every shot made a maximal independent set, [S, n] uint8.

    - **Repair:** while two chosen vertices share an edge, drop the chosen vertex with the most
      chosen neighbours (the lowest index on a tie).
    - **Fill:** add each vertex with no chosen neighbour, lowest degree first (then lowest
      index).

    `bits`: an [S, n] or [n] array of 0, 1 and 2 (lost: not in the set), a `Shots`, or an
    `EmulationResult` of one row run with `shots=`."""
    x = as_bits(bits, graph.n).copy()
    adjacency = graph.adjacency.astype(np.int64)
    rows = np.arange(x.shape[0])
    while True:
        conflicts = (x.astype(np.int64) @ adjacency) * x
        bad = conflicts.max(axis=1) > 0
        if not bad.any():
            break
        x[rows[bad], conflicts[bad].argmax(axis=1)] = False
    order = np.lexsort((np.arange(graph.n), graph.degrees()))
    for i in order:
        x[:, i] |= ~(x & graph.adjacency[i]).any(axis=1)
    return x.astype(np.uint8)


def exact_size(graph: Graph) -> int:
    r"""The size of a maximum independent set, by exhaustive branching (:math:`n \le 24`,
    `LIB_SIZE`): a
    vertex of degree 0 or 1 is always taken, any other is tried both ways."""
    _check_size(graph, "exact_size")
    neighbours = _masks(graph)

    def best(left: int) -> int:
        if not left:
            return 0
        v = (left & -left).bit_length() - 1
        rest = left & ~(1 << v)
        if (neighbours[v] & left).bit_count() <= 1:  # some maximum set holds v
            return 1 + best(rest & ~neighbours[v])
        return max(best(rest), 1 + best(rest & ~neighbours[v]))

    return best((1 << graph.n) - 1)


@dataclass(frozen=True)
class Counts:
    """`count_sets`' answer: the maximum size, and how many independent sets are maximum and
    maximal (every maximum set is maximal)."""

    size: int
    maximum: int
    maximal: int

    @property
    def p0(self) -> float:
        """maximum / maximal: the chance a uniformly random maximal independent set is maximum
        (exit L3(b)'s baseline)."""
        return self.maximum / self.maximal


def count_sets(graph: Graph) -> Counts:
    r"""Every maximal independent set enumerated (Bron-Kerbosch with a pivot, on the complement;
    :math:`n \le 24`, `LIB_SIZE`), counted by size."""
    _check_size(graph, "count_sets")
    n = graph.n
    full = (1 << n) - 1
    neighbours = _masks(graph)
    others = [full & ~neighbours[v] & ~(1 << v) for v in range(n)]  # the complement's
    tally: dict[int, int] = {}

    def extend(size: int, candidates: int, excluded: int) -> None:
        if not candidates and not excluded:
            tally[size] = tally.get(size, 0) + 1
            return
        pool = candidates | excluded
        pivot = max(_bits_of(pool), key=lambda u: (candidates & others[u]).bit_count())
        for v in _bits_of(candidates & ~others[pivot]):
            extend(size + 1, candidates & others[v], excluded & others[v])
            candidates &= ~(1 << v)
            excluded |= 1 << v

    extend(0, full, 0)
    size = max(tally)
    return Counts(size, tally[size], sum(tally.values()))


@dataclass(frozen=True)
class Report:
    """How a set of shots did on a graph.

    - `shots`; `mis_size`, the exact maximum (`exact_size`);
    - `best_size`: the largest independent set among the shots (0 when none is independent);
    - `independent`, `maximal`, `maximum`: the fraction of shots that are independent, maximal
      and maximum independent sets;
    - `sizes`: size -> the number of independent shots of that size."""

    shots: int
    mis_size: int
    best_size: int
    independent: float
    maximal: float
    maximum: float
    sizes: MappingProxyType[int, int]


def report(bits: object, graph: Graph) -> Report:
    r"""`bits` (raw or post-processed, as `postprocess` takes them) measured against the exact
    maximum independent set of `graph` (:math:`n \le 24`, `LIB_SIZE`)."""
    _check_size(graph, "report")
    x = as_bits(bits, graph.n)
    independent = graph.independent(x)
    maximal = graph.maximal(x)
    size = x.sum(axis=1)
    mis = exact_size(graph)
    found, counts = np.unique(size[independent], return_counts=True)
    return Report(
        shots=int(x.shape[0]),
        mis_size=mis,
        best_size=int(max(size[independent].tolist(), default=0)),
        independent=float(independent.mean()),
        maximal=float(maximal.mean()),
        maximum=float((independent & (size == mis)).mean()),
        sizes=MappingProxyType({int(s): int(c) for s, c in zip(found, counts, strict=True)}),
    )


def _check_size(graph: Graph, what: str) -> None:
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a cosmiq.library.Graph, not {type(graph).__name__}")
    if graph.n > LIMIT:
        refuse("LIB_SIZE", what=what, n=graph.n, limit=LIMIT)


def _masks(graph: Graph) -> list[int]:
    return [sum(1 << j for j in graph.neighbours(v)) for v in range(graph.n)]


def _bits_of(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out
