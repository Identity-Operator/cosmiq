"""`cosmiq.library.mis` without the emulator, and exits L2 (a valid MIS: `postprocess` on 10⁴
random bitstrings over 20 graphs is 100% independent and maximal) and L4 (the exact MIS: the
brute force agrees with networkx's maximum clique of the complement, test only, on 50/50
graphs)."""

import math
from fractions import Fraction
from typing import Any

import networkx as nx
import numpy as np
import pytest

import cosmiq as cq
from cosmiq._errors import CapabilityRefusal
from cosmiq.library import Graph, graphs, mis

from ._stats import binomial_upper, fisher_greater, write

REF = cq.devices.get("cosmiq-ref-1")


def random_graph(rng: np.random.Generator, n: int, p: float) -> Graph:
    return Graph(n, [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p])


def test_the_sweep_is_the_standard_one_inside_ref_1() -> None:
    reg, _ = graphs.kings(3, 3)
    program = mis.program(reg)
    schedule = program()
    amplitude, detuning = schedule.channels["amplitude"], schedule.channels["detuning"]
    assert amplitude.times == detuning.times == pytest.approx((0.0, 0.3, 3.7, 4.0), abs=1e-12)
    assert amplitude.values.shape == detuning.values.shape == (1, 4)
    assert amplitude.values[0].tolist() == pytest.approx([0.0, 15.079, 15.079, 0.0], abs=1e-9)
    start, end = -2 * math.pi * 5.0, 2 * math.pi * 4.5
    assert detuning.values[0].tolist() == pytest.approx([start, start, end, end], abs=1e-6)
    assert cq.devices.check(schedule, REF) == []
    assert set(dict(program.named_parameters())) == {
        "params.omega",
        "params.delta_start",
        "params.delta_end",
    }
    other = mis.program(reg, device=REF, duration=2.0, omega=12.0, ramp=0.2)
    assert other().channels["amplitude"].times == pytest.approx((0.0, 0.2, 1.8, 2.0), abs=1e-12)


def test_a_graph_built_at_another_omega_is_refused_by_name() -> None:
    reg, _ = graphs.kings(3, 3)  # at the default Ω = 15.079: a non-edge (10 µm) is 0.359 Ω
    with pytest.raises(CapabilityRefusal) as caught:
        mis.program(reg, omega=10.0)  # 0.542 Ω at the drive: between the margins
    assert caught.value.codes == ("LIB_MARGIN",)
    assert "mis.program" in str(caught.value)
    assert "Ω = 10 rad/µs" in str(caught.value)
    slow, _ = graphs.kings(3, 3, omega=10.0)  # the same Ω for both: accepted
    amplitude = mis.program(slow, omega=10.0)().channels["amplitude"].values
    assert max(amplitude[0].tolist()) == pytest.approx(10.0, abs=1e-9)  # as the sweep test reads it


def test_sweep_arguments_are_checked() -> None:
    reg = cq.Register.chain(2, 6.0)
    with pytest.raises(ValueError, match="duration must be"):
        mis.program(reg, duration=0.0)
    with pytest.raises(ValueError, match="ramp must be"):
        mis.program(reg, ramp=True)
    with pytest.raises(ValueError, match="longer than two ramps"):
        mis.program(reg, duration=0.6, ramp=0.3)
    with pytest.raises(cq.ConstraintError):
        mis.program(reg, duration=6.0)  # above ref-1's 5 µs


def test_postprocess_repairs_then_fills() -> None:
    star = Graph(4, [(0, 1), (0, 2), (0, 3)])  # the centre has degree 3
    bits = np.array([[1, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0], [2, 1, 0, 0]])
    out = mis.postprocess(bits, star)
    assert out.dtype == np.uint8
    # all four: the centre has 3 conflicts, so it goes; one alone stays; none: fill from the
    # leaves (degree 1) first; a lost atom (2) counts as empty
    assert out.tolist() == [[0, 1, 1, 1], [1, 0, 0, 0], [0, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1]]
    path = Graph(3, [(0, 1), (1, 2)])
    assert mis.postprocess([1, 1, 0], path).tolist() == [[0, 1, 0]]  # a tie: the lower index
    assert star.maximal(out).all()


def test_l2_postprocess_gives_maximal_independent_sets() -> None:
    """Exit L2: 10⁴ uniform random bitstrings on each of 20 seeded graphs."""
    rng = np.random.default_rng(83002)
    rows: list[dict[str, Any]] = []
    for k in range(20):
        if k < 10:
            n = int(rng.integers(8, 17))
            mask = np.zeros(16, dtype=bool)
            mask[rng.choice(16, size=n, replace=False)] = True
            family = ("kings", "square", "triangular")[k % 3]
            _, g = getattr(graphs, family)(4, 4, filling=mask.reshape(4, 4))
        else:
            g = random_graph(rng, int(rng.integers(2, 25)), float(rng.uniform(0.05, 0.6)))
        bits = rng.integers(0, 2, size=(10_000, g.n))
        out = mis.postprocess(bits, g)
        rows.append(
            {
                "n": g.n,
                "edges": len(g.edges),
                "independent": int(g.independent(out).sum()),
                "maximal": int(g.maximal(out).sum()),
            }
        )
    write("L2", rows)
    assert all(row["independent"] == row["maximal"] == 10_000 for row in rows), rows


def test_exact_size_and_counts_on_small_graphs() -> None:
    assert mis.exact_size(Graph(5)) == 5
    assert mis.count_sets(Graph(5)) == mis.Counts(5, 1, 1)
    cycle = Graph(5, [(i, (i + 1) % 5) for i in range(5)])
    assert mis.exact_size(cycle) == 2
    counts = mis.count_sets(cycle)
    assert counts == mis.Counts(size=2, maximum=5, maximal=5)
    assert counts.p0 == 1.0
    path = Graph(4, [(0, 1), (1, 2), (2, 3)])  # maximal: {0,2}, {1,3}, {0,3}
    assert mis.count_sets(path) == mis.Counts(2, 3, 3)
    star = Graph(4, [(0, 1), (0, 2), (0, 3)])
    assert mis.count_sets(star) == mis.Counts(3, 1, 2)
    assert mis.count_sets(star).p0 == 0.5


def test_l4_exact_mis_against_networkx() -> None:
    """Exit L4: 50 seeded graphs, n = 1-24, against networkx on the complement (test only)."""
    rng = np.random.default_rng(83004)
    rows: list[dict[str, Any]] = []
    for k in range(50):
        n = 24 if k < 10 else int(rng.integers(1, 25))
        g = random_graph(rng, n, float(rng.uniform(0.05, 0.7)))
        complement = nx.Graph()
        complement.add_nodes_from(range(n))
        complement.add_edges_from(
            (i, j) for i in range(n) for j in range(i + 1, n) if not g.adjacency[i, j]
        )
        _, clique = nx.max_weight_clique(complement, weight=None)
        cliques = [len(c) for c in nx.find_cliques(complement)]
        counts = mis.count_sets(g)
        size = mis.exact_size(g)
        rows.append(
            {
                "n": n,
                "edges": len(g.edges),
                "exact_size": size,
                "networkx": int(clique),
                "maximal": counts.maximal,
                "networkx_maximal": len(cliques),
                "maximum": counts.maximum,
                "networkx_maximum": cliques.count(max(cliques)),
            }
        )
    write("L4", rows)
    agree = [
        row["exact_size"] == row["networkx"]
        and row["maximal"] == row["networkx_maximal"]
        and row["maximum"] == row["networkx_maximum"]
        for row in rows
    ]
    assert sum(agree) == 50, rows


def test_above_24_vertices_is_refused() -> None:
    big = Graph(25)
    for call in (mis.exact_size, mis.count_sets):
        with pytest.raises(CapabilityRefusal) as caught:
            call(big)
        assert caught.value.codes == ("LIB_SIZE",)
    with pytest.raises(CapabilityRefusal, match="report on 25 vertices"):
        mis.report(np.zeros((1, 25)), big)
    with pytest.raises(TypeError, match="graph must be"):
        mis.exact_size("not a graph")  # type: ignore[arg-type]


def test_report_counts_what_the_shots_reached() -> None:
    path = Graph(4, [(0, 1), (1, 2), (2, 3)])
    bits = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1], [1, 0, 0, 0], [1, 1, 0, 0]])
    rep = mis.report(bits, path)
    assert rep.shots == 5
    assert rep.mis_size == 2
    assert rep.best_size == 2
    assert rep.independent == 0.8
    assert rep.maximal == 0.6
    assert rep.maximum == 0.6
    assert dict(rep.sizes) == {1: 1, 2: 3}
    none = mis.report(np.array([[1, 1, 0, 0]]), path)
    assert (none.best_size, none.independent, dict(none.sizes)) == (0, 0.0, {})


@pytest.mark.parametrize(
    ("k", "n", "p"), [(0, 10, Fraction(1, 3)), (7, 10, Fraction(1, 3)), (300, 1000, Fraction(1, 5))]
)
def test_the_binomial_tail_is_exact(k: int, n: int, p: Fraction) -> None:
    by_hand = sum(
        math.comb(n, i) * float(p) ** i * float(1 - p) ** (n - i) for i in range(k, n + 1)
    )
    assert binomial_upper(k, n, p) == pytest.approx(by_hand, rel=1e-9, abs=1e-300)
    scipy_stats: Any = pytest.importorskip("scipy.stats")
    expected = scipy_stats.binomtest(k, n, float(p), alternative="greater").pvalue
    assert binomial_upper(k, n, p) == pytest.approx(expected, rel=1e-6, abs=1e-300)


@pytest.mark.parametrize(("k1", "k2"), [(500, 400), (400, 500), (1000, 1000), (37, 12)])
def test_fisher_matches_scipy(k1: int, k2: int) -> None:
    scipy_stats: Any = pytest.importorskip("scipy.stats")
    table = [[k1, 1000 - k1], [k2, 1000 - k2]]
    expected = scipy_stats.fisher_exact(table, alternative="greater").pvalue
    assert fisher_greater(k1, 1000, k2, 1000) == pytest.approx(expected, rel=1e-6, abs=1e-300)
