"""`cosmiq.library.graphs`, and exit L1 (lattices): 30 seeded fillings pass the device check,
their unit-disk graph is the intended graph and the margins hold; 5 fixed infeasible spacings are
refused with `LIB_MARGIN`."""

import math
import pickle
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch

import cosmiq as cq
from cosmiq._errors import CapabilityRefusal
from cosmiq.library import Graph, graphs, mis
from cosmiq.library._graphs import as_bits
from cosmiq.results import Shots

from ._stats import write

REF = cq.devices.get("cosmiq-ref-1")
C6 = REF.species.c6
OMEGA = 15.079  # ref-1's largest Ω on its 1e-3 grid


def ratios(positions: Any, omega: float = OMEGA) -> npt.NDArray[np.float64]:
    d = np.hypot(*(positions[:, None, :] - positions[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    return np.asarray(C6 / d**6 / omega)


def intended(family: str, rows: int, cols: int, mask: npt.NDArray[Any]) -> set[tuple[int, int]]:
    """The family's graph from lattice coordinates alone (the test's own, by unit distance)."""
    shift = 0.5 if family == "triangular" else 0.0
    pitch = math.sqrt(3) / 2 if family == "triangular" else 1.0
    reach = math.sqrt(2) if family == "kings" else 1.0
    sites = [
        (c + shift * (r % 2), r * pitch) for r in range(rows) for c in range(cols) if mask[r, c]
    ]
    return {
        (a, b)
        for a in range(len(sites))
        for b in range(a + 1, len(sites))
        if math.dist(sites[a], sites[b]) <= reach + 1e-9
    }


# --- Graph -----------------------------------------------------------------------------------


def test_a_graph_holds_its_edges_once() -> None:
    edges: list[Any] = [(0, 1), (2, 1), (1, 0), (np.int64(3), 2)]  # numpy ints too
    g = Graph(4, edges)
    assert g.n == len(g) == 4
    assert g.edges == ((0, 1), (1, 2), (2, 3))
    assert g.adjacency.tolist() == [
        [False, True, False, False],
        [True, False, True, False],
        [False, True, False, True],
        [False, False, True, False],
    ]
    assert not g.adjacency.flags.writeable
    assert g.degrees().tolist() == [1, 2, 2, 1]
    assert g.neighbours(1) == (0, 2)
    assert g == Graph(4, [(2, 3), (0, 1), (1, 2)])
    assert g != Graph(4, [(0, 1)])
    assert g != "a graph"
    assert hash(g) == hash(Graph(4, [(2, 3), (1, 2), (0, 1)]))
    assert repr(g) == "Graph(n=4, edges=[(0, 1), (1, 2), (2, 3)])"
    assert Graph(3).edges == ()
    with pytest.raises(AttributeError, match="immutable"):
        g.extra = 1
    assert pickle.loads(pickle.dumps(g)) == g  # noqa: S301 (our own bytes)


@pytest.mark.parametrize(
    ("n", "edges", "match"),
    [
        (0, [], "n must be"),
        (True, [], "n must be"),
        (2.0, [], "n must be"),
        (2, [(0, 0)], "no loops"),
        (2, [(0, 2)], "a vertex"),
        (2, [(0, 1.0)], "a vertex"),
        (2, [(True, 1)], "a vertex"),
    ],
)
def test_a_bad_graph_is_refused(n: Any, edges: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Graph(n, edges)


def test_independent_and_maximal_per_shot() -> None:
    path = Graph(3, [(0, 1), (1, 2)])
    bits = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 0]])
    assert path.independent(bits).tolist() == [True, True, False, True, True]
    assert path.maximal(bits).tolist() == [True, True, False, False, False]
    assert path.independent([1, 0, 1]).tolist() == [True]


def small_run(shots: int | None, batch: int) -> Any:
    reg = cq.Register.chain(2, 10.0)
    program = cq.program(
        reg,
        lambda p, x: cq.GlobalDrive(
            amplitude=cq.pwl([0.0, 0.1, 0.9, 1.0], [0.0, x, x, 0.0]),
            detuning=cq.constant(1.0, 0.0),
        ),
    ).to_target("cosmiq-ref-1")
    schedule = program(torch.linspace(5.0, 8.0, batch, dtype=torch.float64))
    if shots is None:
        return cq.Emulator().run(schedule, observables=[cq.emulator.density()])
    return cq.Emulator().run(schedule, shots=shots, seed=4)


def test_shots_arrays_and_results_become_bits() -> None:
    labels = np.array([[0, 1], [2, 1], [1, 0]], dtype=np.uint8)
    expected = [[False, True], [False, True], [True, False]]  # lost (2) is not in the set
    assert as_bits(labels, 2).tolist() == expected
    assert as_bits(Shots(labels), 2).tolist() == expected
    assert as_bits([0, 1], 2).tolist() == [[False, True]]
    assert as_bits(np.array([[True, False]]), 2).tolist() == [[True, False]]
    assert as_bits((1, 1), 2).tolist() == [[True, True]]
    result = small_run(shots=6, batch=1)
    assert as_bits(result, 2).tolist() == (result.shots[0].labels == 1).tolist()


def test_bad_bits_are_refused() -> None:
    with pytest.raises(ValueError, match="no shots"):
        as_bits(small_run(shots=None, batch=1), 2)
    with pytest.raises(ValueError, match=r"2 rows: pass result.shots\[b\]"):
        as_bits(small_run(shots=3, batch=2), 2)
    with pytest.raises(ValueError, match=r"bits must be \[shots, 3\]"):
        as_bits(np.zeros((4, 2)), 3)
    with pytest.raises(ValueError, match=r"bits must be \[shots, 2\]"):
        as_bits(np.zeros((1, 1, 2)), 2)
    with pytest.raises(ValueError, match="0 \\(ground\\), 1"):
        as_bits([[0, 3]], 2)
    with pytest.raises(ValueError, match="bits must be"):
        as_bits(torch.zeros(1, 3), 2)


# --- the lattices ----------------------------------------------------------------------------


def test_the_default_spacings_sit_mid_window_on_the_grid() -> None:
    for family, spacing in (("kings", 5.0), ("square", 7.0), ("triangular", 6.3)):
        reg, g = getattr(graphs, family)(1, 2)
        assert reg.distances()[0, 1] == pytest.approx(spacing, abs=1e-12), family
        assert g.edges == ((0, 1),)


def test_kings_at_the_api_example() -> None:
    mask = np.array([[1, 1, 0, 1], [0, 1, 1, 1], [1, 0, 1, 1]], dtype=bool)
    reg, g = graphs.kings(3, 4, filling=mask, device="cosmiq-ref-1", omega=2 * math.pi * 2.4)
    assert len(reg) == g.n == 9
    assert set(g.edges) == intended("kings", 3, 4, mask)
    # centred on the whole lattice, not the filled sites: site (0, 0) stays at (-7.5, -5)
    assert reg.positions[0].tolist() == [-7.5, -5.0]


def test_lattice_arguments_are_checked() -> None:
    with pytest.raises(ValueError, match="rows must be"):
        graphs.kings(0, 3)
    with pytest.raises(ValueError, match="cols must be"):
        graphs.square(2, True)
    with pytest.raises(ValueError, match="spacing must be"):
        graphs.square(2, 2, spacing=-1.0)
    with pytest.raises(ValueError, match="spacing must be"):
        graphs.square(2, 2, spacing=True)
    with pytest.raises(ValueError, match=r"filling must be a \[2, 2\] mask"):
        graphs.kings(2, 2, filling=[[1, 0, 1]])
    with pytest.raises(ValueError, match="filling must be"):
        graphs.kings(2, 2, filling=[[1, 0], [2, 1]])
    with pytest.raises(ValueError, match="every site empty"):
        graphs.kings(2, 2, filling=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="omega must be"):
        graphs.kings(2, 2, omega=0.0)
    with pytest.raises(ValueError, match="omega must be"):
        graphs.kings(2, 2, omega=True)
    with pytest.raises(TypeError, match="device must be"):
        graphs.kings(2, 2, device=3)  # type: ignore[arg-type]
    reg, _ = graphs.kings(2, 2, device=REF)  # a DeviceSpec as is
    assert len(reg) == 4


def test_l1_lattices() -> None:
    """Exit L1: 30 seeded fillings (10 per family) of 4 x 4 lattices, N <= 16."""
    rng = np.random.default_rng(20261114)
    rows: list[dict[str, Any]] = []
    for family in ("kings", "square", "triangular"):
        for k in range(10):
            mask = rng.random((4, 4)) < rng.uniform(0.5, 1.0)
            mask[rng.integers(4), rng.integers(4)] = True
            reg, g = getattr(graphs, family)(4, 4, filling=mask)
            program = mis.program(reg)  # targets: the register rules and a trial forward
            violations = cq.devices.check(program(), REF)
            r = ratios(reg.positions)
            upper = np.triu(np.ones_like(r, dtype=bool), 1)
            edge = g.adjacency
            unit_disk = {(int(a), int(b)) for a, b in np.argwhere(upper & (r >= 2.5))}
            rows.append(
                {
                    "family": family,
                    "k": k,
                    "n": len(reg),
                    "device_check": len(violations),
                    "intended": set(g.edges) == intended(family, 4, 4, mask) == unit_disk,
                    "min_edge": float(r[upper & edge].min(initial=np.inf)),
                    "max_non_edge": float(r[upper & ~edge].max(initial=0.0)),
                }
            )
    write("L1", rows)
    assert all(row["n"] <= 16 for row in rows)
    passed = [
        row["device_check"] == 0
        and row["intended"]
        and row["min_edge"] >= 2.5
        and row["max_non_edge"] <= 0.5
        for row in rows
    ]
    assert sum(passed) == 30, rows


INFEASIBLE = [("kings", 4.6), ("kings", 5.3), ("square", 6.5), ("square", 7.5), ("triangular", 5.2)]


@pytest.mark.parametrize(("family", "spacing"), INFEASIBLE)
def test_l1_infeasible_spacings_are_refused(family: str, spacing: float) -> None:
    with pytest.raises(CapabilityRefusal) as caught:
        getattr(graphs, family)(3, 3, spacing=spacing)
    assert caught.value.codes == ("LIB_MARGIN",)
    assert family in str(caught.value)
    assert "fix: a spacing where every edge has V >= 2.5 Ω" in str(caught.value)


def test_a_weak_edge_names_the_worst_pair() -> None:
    with pytest.raises(CapabilityRefusal, match=r"an edge needs V >= 2\.5 Ω") as caught:
        graphs.kings(2, 2, spacing=5.3)
    assert "atoms 0 and 3 are 7.495 µm apart" in str(caught.value)  # a diagonal
    with pytest.raises(CapabilityRefusal, match=r"a non-edge needs V <= 0\.5 Ω"):
        graphs.kings(1, 3, spacing=4.6)


# --- given positions -------------------------------------------------------------------------


def test_from_positions_joins_the_strong_pairs() -> None:
    positions = [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (25.0, 0.0), (15.02, 0.0)]
    reg, g = graphs.from_positions(positions)
    assert reg.positions[4].tolist() == [15.0, 0.0]  # onto the 0.05 µm grid
    assert g.edges == ((0, 1), (0, 2), (1, 2))
    r = ratios(reg.positions)
    assert all(r[i, j] >= 2.5 for i, j in g.edges)


def test_from_positions_refuses_a_pair_in_the_gap() -> None:
    with pytest.raises(CapabilityRefusal) as caught:
        graphs.from_positions([(0.0, 0.0), (8.0, 0.0)])  # V = 1.37 Ω
    assert caught.value.codes == ("LIB_MARGIN",)
    assert "from_positions: atoms 0 and 1 are 8.000 µm apart" in str(caught.value)
    reg, g = graphs.from_positions([(0.0, 0.0), (8.0, 0.0)], omega=2.0)  # V = 10.3 Ω at Ω = 2
    assert g.edges == ((0, 1),)
    assert len(reg) == 2
