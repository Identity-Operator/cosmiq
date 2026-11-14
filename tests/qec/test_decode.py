"""Our matching decoder: its graph, its matching, and exits Q1 and Q3 in miniature (Stage 8.4;
the full exits run on the box, tests/qec/test_exits.py)."""

import itertools
import math
from typing import Any

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("networkx")
pytestmark = pytest.mark.qec

from cosmiq import qec  # noqa: E402
from cosmiq.qec import _decode  # noqa: E402
from cosmiq.qec._decode import DecodingGraph, _match  # noqa: E402
from cosmiq.qec._erasure import records  # noqa: E402
from qec import _exits  # noqa: E402
from qec._reference import RefGraph, close  # noqa: E402


def dem(text: str) -> Any:
    return stim.DetectorErrorModel(text)


# --- the graph -------------------------------------------------------------------------------


def test_parallel_components_merge_independently() -> None:
    graph = DecodingGraph(
        dem(
            """
            error(0.1) D0 D1
            error(0.2) D1 D0 ^ D2 L0
            error(0.05) L0
            detector D3
            """
        )
    )
    assert (graph.num_detectors, graph.num_observables, graph.boundary) == (4, 1, 4)
    assert graph.edges == ((0, 1), (2, 4))
    assert graph.probabilities == pytest.approx((0.1 + 0.2 - 2 * 0.02, 0.2))
    assert graph.weights[1] == pytest.approx(math.log(0.8 / 0.2))
    assert graph.observables == (0, 1)
    assert graph.index == {(0, 1): 0, (2,): 1}
    assert graph.keys([0, 1]) == frozenset({(0, 1), (2,)})
    assert graph.erasure_edges == ()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("error(0.1) D0 D1 D2", "isn't graphlike"),
        ("error(0.1) D0 L0\nerror(0.1) D0", "flips different observables"),
        ("error(0.6) D0", "above 1/2"),
    ],
)
def test_a_graph_it_cant_match_on_is_refused(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DecodingGraph(dem(text))


def test_erased_locations_give_their_edges() -> None:
    graph = DecodingGraph(dem("error(0.1) D0 D1\nerror(0.1) D1"), [(1, 0, 1), (1,), ()])
    assert graph.erasure_edges == ((0, 1), (1,), ())
    assert graph.erased_edges(np.array([False, True, True])) == (1,)
    assert graph.erased_edges(np.array([True, True, False])) == (0, 1)
    assert graph.erased_edges(np.array([False, False, False])) == ()


def test_the_matching_takes_the_boundary_or_a_pair() -> None:
    inf = math.inf
    # One event: the boundary.
    assert _match(np.array([[0.0, 2.5]]), np.array([[0, 1]])) == (2.5, 1)
    # Two near events pair up; two far ones each go to the boundary.
    near = np.array([[0.0, 1.0, 3.0], [1.0, 0.0, 3.0]])
    masks = np.array([[0, 0, 1], [0, 0, 0]])
    assert _match(near, masks) == (1.0, 0)
    far = np.array([[0.0, 7.0, 3.0], [7.0, 0.0, 3.0]])
    assert _match(far, masks) == (6.0, 1)
    # No path to the boundary: they must pair; no path at all: refused.
    assert _match(np.array([[0.0, 4.0, inf], [4.0, 0.0, inf]]), np.zeros((2, 3), int)) == (4.0, 0)
    with pytest.raises(ValueError, match="no matching"):
        _match(np.array([[0.0, inf]]), np.zeros((1, 2), int))


def test_a_detection_event_with_no_path_is_refused() -> None:
    graph = DecodingGraph(dem("error(0.1) D0 D1\ndetector D2"))
    decoder = qec.MatchingDecoder(False)
    with pytest.raises(ValueError, match="no matching"):
        decoder.decode(graph, np.array([[False, False, True]]), np.zeros((1, 0), bool))


def test_a_shot_with_an_unreachable_boundary_pairs_its_events() -> None:
    graph = DecodingGraph(dem("error(0.1) D0 D1"), [(0,)])
    events, erased = np.array([[True, True]]), np.array([[True]])
    predictions, weights = qec.MatchingDecoder(True).solve(graph, events, erased)
    assert weights.tolist() == [0.0]
    assert predictions.tolist() == [[]]
    lengths, _ = graph.shortest([0], (0,), [0, 1, 2])
    assert lengths.tolist() == [[0.0, 0.0, math.inf]]


def test_the_decoder_checks_its_shapes() -> None:
    graph = DecodingGraph(dem("error(0.1) D0 D1\nerror(0.1) D1"), [(0,)])
    decoder = qec.MatchingDecoder(True)
    with pytest.raises(ValueError, match="detectors must be shots x 2"):
        decoder.decode(graph, np.zeros((1, 3), bool), np.zeros((1, 1), bool))
    with pytest.raises(ValueError, match="detectors must be shots x 2"):
        decoder.decode(graph, np.zeros(2, bool), np.zeros((1, 1), bool))
    with pytest.raises(ValueError, match="erased must be shots x 1"):
        decoder.decode(graph, np.zeros((1, 2), bool), np.zeros((1, 2), bool))


def test_an_erased_edge_weighs_nothing_in_that_shot_only() -> None:
    # A chain D0 - D1 - boundary; erasure 0 lands on the D0-D1 edge.
    graph = DecodingGraph(dem("error(0.01) D0 D1\nerror(0.1) D1\nerror(0.1) D0 L0"), [(0,)])
    events = np.array([[True, True], [True, True]])
    erased = np.array([[True], [False]])
    blind = qec.MatchingDecoder(False).solve(graph, events, erased)
    aware = qec.MatchingDecoder(True).solve(graph, events, erased)
    w01 = math.log(0.99 / 0.01)
    w1 = w0 = math.log(0.9 / 0.1)
    assert blind[1] == pytest.approx([w0 + w1, w0 + w1])  # cheaper through the boundary
    assert blind[0][:, 0].tolist() == [True, True]
    assert aware[1] == pytest.approx([0.0, w0 + w1])
    assert aware[0][:, 0].tolist() == [False, True]
    assert w01 > w0 + w1
    # The graph's weights are back after the shot.
    assert graph.network()[0][1]["w"] == pytest.approx(w01)
    assert qec.MatchingDecoder(True).weight(graph, events, erased) == pytest.approx(aware[1])


def test_where_no_erasure_can_fire_no_location_has_edges() -> None:
    code = qec.code("repetition", 3)
    graph = qec.decoding_graph(code.circuit(qec.Noise(1e-3), 3), code.erasure_locations())
    assert len(graph.erasure_edges) == len(code.erasure_locations())
    assert all(edges == () for edges in graph.erasure_edges)
    lossy = qec.decoding_graph(code.circuit(qec.Noise(1e-3, 0.01), 3), code.erasure_locations())
    assert all(edges for edges in lossy.erasure_edges)


def test_an_erasure_off_the_graph_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    code = qec.code("repetition", 3)
    circuit = code.circuit(qec.Noise(1e-3, 0.02), 3)
    # A Pauli flipping D0 and D7: no single error of the code joins them.
    stray = stim.Circuit(
        "X_ERROR(0.1) 0\nM 0 1\nDETECTOR rec[-2]\n" + "DETECTOR rec[-1]\n" * 6 + "DETECTOR rec[-2]"
    )
    monkeypatch.setattr(_decode, "isolated", lambda c, e: [stray] * len(e))
    _decode._graph.cache_clear()
    try:
        with pytest.raises(ValueError, match="its Paulis land on"):
            qec.decoding_graph(circuit, code.erasure_locations())
    finally:
        _decode._graph.cache_clear()


def test_register_decoder_checks_its_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_decode, "_DECODERS", dict(_decode._DECODERS))
    with pytest.raises(TypeError, match="non-empty string"):
        qec.register_decoder(3, lambda: qec.MatchingDecoder(True))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="callable"):
        qec.register_decoder("mine", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'loss_aware' is already registered"):
        qec.register_decoder("loss_aware", lambda: qec.MatchingDecoder(True))
    with pytest.raises(ValueError, match="no decoder 'mine'"):
        qec.decoder("mine")
    qec.register_decoder("mine", lambda: qec.MatchingDecoder(False))
    assert isinstance(qec.decoder("mine"), qec.MatchingDecoder)
    assert qec.decoder("loss_aware").loss_aware  # type: ignore[attr-defined]


# --- the erasure map, at circuit level (audit M2) ----------------------------------------------


@pytest.mark.parametrize(
    ("name", "d"), [(name, d) for name in ("surface", "repetition") for d in (3, 5)]
)
def test_each_erasures_paulis_land_on_its_edges(name: str, d: int) -> None:
    """Each Pauli, injected through Stim at each erasure location (data and ancillas, every
    round), flips exactly a mod-2 sum of some of that location's edges (detectors and
    observable), and every edge of the location is used by some Pauli."""
    code = qec.code(name, d)
    erasures = code.erasure_locations()
    graph = qec.decoding_graph(code.circuit(qec.Noise(1e-3, 0.01), d), erasures)
    silent = list(code.circuit(qec.Noise(0.0), d).flattened())
    owner: dict[int, int] = {}  # herald record -> the instruction that writes it
    count = 0
    for position, inst in enumerate(silent):
        if inst.name == "HERALDED_ERASE":
            for _ in inst.targets_copy():
                owner[count] = position
                count += 1
        else:
            count += records(inst)
    for index, erasure in enumerate(erasures):
        edges = graph.erasure_edges[index]
        effect = {}
        for e in edges:
            u, v = graph.edges[e]
            effect[e] = (frozenset({u} if v == graph.boundary else {u, v}), graph.observables[e])
        reached: set[int] = set()
        for pauli in "XYZ":
            one = stim.Circuit()
            for position, inst in enumerate(silent):
                one.append(inst)
                if position == owner[erasure.record]:
                    one.append(f"{pauli}_ERROR", [erasure.qubit], 1.0)
            shot = qec.sample(one, erasures, 1, seed=0)
            flipped = (
                frozenset(np.flatnonzero(shot.detectors[0]).tolist()),
                int(shot.observables[0, 0]),
            )
            found = False
            for size in range(len(edges) + 1):
                for subset in itertools.combinations(edges, size):
                    detectors: frozenset[int] = frozenset()
                    mask = 0
                    for e in subset:
                        detectors ^= effect[e][0]
                        mask ^= effect[e][1]
                    if (detectors, mask) == flipped:
                        found = True
                        reached.update(subset)
            assert found, (name, d, erasure, pauli, flipped, [effect[e] for e in edges])
        assert reached == set(edges), (name, d, erasure)


def test_the_problem_holds_the_undecomposed_model_and_the_erasure_map() -> None:
    code = qec.code("surface", 3)
    circuit = code.circuit(qec.Noise(1e-3, 0.01), 3)
    problem = qec.Problem(circuit, code.erasure_locations())
    assert "^" not in str(problem.dem)
    assert (problem.num_detectors, problem.num_observables) == (circuit.num_detectors, 1)
    assert len(problem.erasure_map) == len(problem.erasures) == 51
    # A data erasure's Y flips the X and Z checks at once: a mechanism of up to 4 detectors.
    assert max(len(dets) for mechanisms in problem.erasure_map for dets, _ in mechanisms) > 2
    row = np.zeros(51, dtype=bool)
    assert problem.erased_mechanisms(row) == frozenset()
    row[[0, 50]] = True
    assert problem.erased_mechanisms(row) == problem.erasure_map[0] | problem.erasure_map[50]
    graph = qec.MatchingDecoder.graph(problem)
    assert graph is qec.decoding_graph(circuit, problem.erasures)  # built once, cached


# --- exit Q1 in miniature: the same harness as the box's ----------------------------------------


def test_the_reference_reads_the_same_graph() -> None:
    code = qec.code("surface", 3)
    graph = qec.decoding_graph(code.circuit(qec.Noise(2e-3, 0.01), 3), code.erasure_locations())
    ref = RefGraph(str(graph.dem.flattened()), graph.num_detectors)
    ours = {frozenset(k): w for k, w in zip(graph.index, graph.weights, strict=True)}
    theirs = dict(zip(ref.keys, ref.w, strict=True))
    assert ours.keys() == theirs.keys()
    assert all(close(ours[k], float(theirs[k])) for k in ours)


@pytest.mark.parametrize(
    ("code", "d", "shots"),
    [("surface", 3, 120), ("repetition", 3, 300), ("repetition", 5, 60), ("surface", 5, 6)],
)
def test_q1_in_miniature(code: str, d: int, shots: int) -> None:
    if d == 5:
        pytest.importorskip("scipy")
    cells = [_exits.Cell(code, d, 2e-3, loss, shots, 7 + i) for i, loss in enumerate((0.0, 0.02))]
    result = _exits.q1(cells, pool_size=1)
    for cell in result["cells"]:
        for name, entry in cell["decoders"].items():
            assert entry["weight_mismatches"] == 0, (cell["cell"], name, entry)
            assert entry["pass"], (cell["cell"], name, entry)
    assert result["pass"]
    if d == 3:
        graded = [e["unique_shots_graded"] for c in result["cells"] for e in c["decoders"].values()]
        assert min(graded) > 0


def test_q1_s_milp_agrees_with_the_exhaustive_reference() -> None:
    pytest.importorskip("scipy")
    code = qec.code("surface", 3)
    circuit = code.circuit(qec.Noise(2e-3, 0.02), 3)
    erasures = code.erasure_locations()
    graph = qec.decoding_graph(circuit, erasures)
    ref = RefGraph(str(graph.dem.flattened()), graph.num_detectors)
    samples = qec.sample(circuit, erasures, 80, seed=11)
    for shot in range(80):
        defects = [int(i) for i in np.flatnonzero(samples.detectors[shot])]
        zero = [frozenset(k) for k in graph.keys(graph.erased_edges(samples.erased[shot]))]
        weight, parity, unique = ref.exhaustive(defects, zero)
        assert close(weight, ref.milp(defects, zero)[0])
        if unique:
            assert parity == ref.milp(defects, zero)[1]


def test_mcnemar_is_the_exact_one_sided_binomial_tail() -> None:
    assert _exits.mcnemar(7, 0) == 0.5**7
    assert _exits.mcnemar(6, 0) == 0.5**6
    assert _exits.mcnemar(0, 0) == 1.0
    assert _exits.mcnemar(3, 1) == pytest.approx(5 / 16)


# --- exit Q3 in miniature (the full one on the box) ---------------------------------------------


@pytest.mark.parametrize(
    ("code", "d", "sampled", "count"),
    [
        ("surface", 3, None, 1 + 9 * 4 + 36 * 16),
        ("repetition", 3, None, 1 + 3 * 4 + 3 * 16),
        ("repetition", 5, None, 1 + 5 * 4 + 10 * 16 + 10 * 64 + 5 * 256),
        ("surface", 5, 150, 150),
    ],
)
def test_q3_erasures_below_the_distance_decode(
    code: str, d: int, sampled: int | None, count: int
) -> None:
    result = _exits.q3_case(code, d, sampled, pool_size=1)
    assert result["patterns"] == count
    assert result["wrong"] == 0, result
    assert result["max_weight"] == (4 if code == "surface" and d == 5 else d - 1)
