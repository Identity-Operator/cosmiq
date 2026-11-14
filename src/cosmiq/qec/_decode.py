"""Our minimum-weight perfect matching decoder (Stage 8.4; Dennis et al. 2002), in two forms:
loss-blind, with the error model's fixed weights, and loss-aware, where the edges of each
erased location weigh 0 in that shot (Delfosse & Zémor 2020; Wu et al. 2022).

Shortest paths are networkx's Dijkstra and the matching is networkx's blossom algorithm, both
pure Python (docs/qec.md has the measured mean throughput, not a per-shot bound). The matching
runs on integer weights (the path lengths times 2**40, rounded), where networkx's blossom
algorithm is exact; the reported weight is the float sum of the matched paths.

Decoders are given a `Problem` (D88's neutral seam): the circuit, its erasure locations, its
detector error model *without* decomposition and an erasure map keyed by error mechanism. The
matching decoder builds and caches its own matching graph from it (`decoding_graph`)."""

import functools
import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType

import networkx as nx
import numpy as np
import numpy.typing as npt
import stim

from cosmiq.qec._erasure import isolated
from cosmiq.qec._protocols import Decoder, Erasure

SCALE = 2.0**40
"""Path lengths are matched as round(length * SCALE): exact to about 1e-12 a path."""

MODEL = {"decompose_errors": True, "approximate_disjoint_errors": True}
"""The error model's options. Stim asks for `approximate_disjoint_errors` to analyse
`HERALDED_ERASE`, whose I, X, Y, Z (1/4 each) are disjoint cases: it enters the model averaged
over the herald, as independent mechanisms under which a measurement flips with probability p/2
(as on the box: HERALDED_ERASE(0.1) before M gives error(0.05)). That average sets the
loss-blind weights."""

Key = tuple[int, ...]
"""An edge's detectors, sorted: (u, v), or (u,) for an edge to the boundary."""
Mechanism = tuple[frozenset[int], frozenset[int]]
"""An error mechanism of an undecomposed error model: (its detectors, its observables)."""


class Problem:
    """What a decoder is given (D88's neutral seam, so qLDPC codes and decoders fit later):

    - `circuit` and `erasures`: the memory circuit and its erasure locations;
    - `dem`: its detector error model *without* decomposition (`approximate_disjoint_errors`,
      as Stim needs for `HERALDED_ERASE`), so hyperedges stay whole;
    - `erasure_map[i]`: the error mechanisms erasure location i's Paulis cause, each keyed by
      its (detectors, observables), from the error model of the circuit with only that erasure
      left. Computed on first use."""

    def __init__(self, circuit: stim.Circuit, erasures: Sequence[Erasure]) -> None:
        self.circuit = circuit
        self.erasures = tuple(erasures)
        self.dem = circuit.detector_error_model(approximate_disjoint_errors=True)
        self.num_detectors = int(self.dem.num_detectors)
        self.num_observables = int(self.dem.num_observables)

    @property
    def erasure_map(self) -> tuple[frozenset[Mechanism], ...]:
        """Per erasure location, the mechanisms its X, Y and Z cause."""
        return _mechanisms(str(self.circuit), self.erasures)

    def erased_mechanisms(self, erased: npt.NDArray[np.bool_]) -> frozenset[Mechanism]:
        """The mechanisms of the erased locations in one shot (one bool per location)."""
        found: set[Mechanism] = set()
        for location in np.flatnonzero(erased):
            found |= self.erasure_map[location]
        return frozenset(found)


@functools.lru_cache(maxsize=32)
def _mechanisms(text: str, erasures: tuple[Erasure, ...]) -> tuple[frozenset[Mechanism], ...]:
    out = []
    for alone in isolated(stim.Circuit(text), erasures):
        model = alone.detector_error_model(approximate_disjoint_errors=True)
        found = set()
        for inst in model.flattened():
            if inst.type == "error":
                targets = inst.targets_copy()
                detectors = frozenset(int(t.val) for t in targets if t.is_relative_detector_id())
                observables = frozenset(
                    int(t.val) for t in targets if t.is_logical_observable_id()
                )
                found.add((detectors, observables))
        out.append(frozenset(found))
    return tuple(out)


def _components(dem: stim.DetectorErrorModel) -> Iterable[tuple[float, list[int], int]]:
    """(probability, detectors, observable mask) of each component of each error, in order."""
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        probability = float(inst.args_copy()[0])
        detectors: list[int] = []
        mask = 0
        for target in [*inst.targets_copy(), None]:
            if target is None or target.is_separator():
                yield probability, detectors, mask
                detectors, mask = [], 0
            elif target.is_relative_detector_id():
                detectors.append(int(target.val))
            else:  # a logical observable
                mask ^= 1 << int(target.val)


class DecodingGraph:
    """The matching graph of a circuit's detector error model (`decompose_errors=True`): one
    edge per detector pair (or detector and boundary), its probability the independent
    combination of every error component on it, its weight log((1 - p) / p), and which
    observables it flips. `erasure_edges[i]` holds the edges erasure location i's Paulis land
    on. Built by `decoding_graph`; read it, don't change it."""

    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        erasure_edges: Sequence[Sequence[int]] = (),
    ) -> None:
        self.dem = dem
        self.num_detectors = int(dem.num_detectors)
        self.num_observables = int(dem.num_observables)
        probabilities: dict[Key, float] = {}
        masks: dict[Key, int] = {}
        for probability, detectors, mask in _components(dem):
            if not detectors:
                continue  # flips observables only: no matching can see it
            if len(detectors) > 2:
                raise ValueError(
                    f"the error model isn't graphlike: a component flips {len(detectors)} detectors"
                )
            key = tuple(sorted(detectors))
            if key not in probabilities:
                probabilities[key], masks[key] = probability, mask
                continue
            if masks[key] != mask:
                raise ValueError(f"edge {key} flips different observables in different errors")
            old = probabilities[key]
            probabilities[key] = old + probability - 2 * old * probability
        self.boundary = self.num_detectors
        keys = list(probabilities)
        self.index: Mapping[Key, int] = MappingProxyType({key: i for i, key in enumerate(keys)})
        self.edges = tuple((k[0], k[1] if len(k) == 2 else self.boundary) for k in keys)
        self.probabilities = tuple(probabilities[k] for k in keys)
        if any(p > 0.5 for p in self.probabilities):
            raise ValueError("an edge's probability is above 1/2: its weight would be negative")
        self.weights = tuple(math.log((1 - p) / p) for p in self.probabilities)
        self.observables = tuple(masks[k] for k in keys)
        self.erasure_edges = tuple(tuple(sorted(set(edges))) for edges in erasure_edges)
        self._nx: nx.Graph | None = None
        self._apsp: tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]] | None = None

    def erased_edges(self, erased: npt.NDArray[np.bool_]) -> tuple[int, ...]:
        """The edges of the erased locations in one shot (`erased`: one bool per location)."""
        hit: set[int] = set()
        for location in np.flatnonzero(erased):
            hit.update(self.erasure_edges[location])
        return tuple(sorted(hit))

    def keys(self, edges: Iterable[int]) -> frozenset[Key]:
        """The detector keys of these edges ((u, v), or (u,) for the boundary)."""
        pairs = [self.edges[e] for e in edges]
        return frozenset((u, v) if v != self.boundary else (u,) for u, v in pairs)

    def network(self) -> nx.Graph:
        """The networkx graph: nodes 0..num_detectors (the last is the boundary); each edge has
        `w` (its weight), `obs` (its observable mask) and `i` (its index)."""
        if self._nx is None:
            graph = nx.Graph()
            graph.add_nodes_from(range(self.num_detectors + 1))
            for i, (u, v) in enumerate(self.edges):
                graph.add_edge(u, v, w=self.weights[i], obs=self.observables[i], i=i)
            self._nx = graph
        return self._nx

    def shortest(
        self, sources: Sequence[int], zero: Sequence[int] = (), targets: Sequence[int] = ()
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """Dijkstra from each source, with the edges `zero` at weight 0: the lengths and the
        observable masks of the paths, len(sources) x (num_detectors + 1), filled for `targets`
        (every node when empty; unreachable ones stay inf). The shared graph is never changed:
        the zeroed weights come from a weight function, so decoding is safe across threads."""
        graph = self.network()
        zeroed = frozenset(zero)

        def weight(u: int, v: int, data: dict[str, float]) -> float:
            return 0.0 if data["i"] in zeroed else data["w"]

        lengths = np.full((len(sources), self.num_detectors + 1), math.inf)
        masks = np.zeros((len(sources), self.num_detectors + 1), dtype=np.int64)
        for row, source in enumerate(sources):
            dist, paths = nx.single_source_dijkstra(
                graph, int(source), weight=weight if zeroed else "w"
            )
            for node in targets or list(dist):
                if node not in dist:
                    continue
                lengths[row, node] = dist[node]
                mask = 0
                for a, b in itertools.pairwise(paths[node]):
                    mask ^= graph[a][b]["obs"]
                masks[row, node] = mask
        return lengths, masks

    def all_pairs(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """`shortest` from every detector, with the fixed weights, computed once."""
        if self._apsp is None:
            self._apsp = self.shortest(range(self.num_detectors))
        return self._apsp


def decoding_graph(circuit: stim.Circuit, erasures: Sequence[Erasure]) -> DecodingGraph:
    """The decoding graph of a circuit with heralded erasures at `erasures`, cached by the
    circuit's text. Where some erasure can fire, each location's edges come from the error
    model of the circuit with only that erasure left (`_erasure.isolated`)."""
    return _graph(str(circuit), tuple(erasures))


@functools.lru_cache(maxsize=32)
def _graph(text: str, erasures: tuple[Erasure, ...]) -> DecodingGraph:
    circuit = stim.Circuit(text)
    graph = DecodingGraph(circuit.detector_error_model(**MODEL))
    live = any(
        inst.name == "HERALDED_ERASE" and inst.gate_args_copy()[0] > 0
        for inst in circuit.flattened()
    )
    if not live:  # no herald can fire, so no shot has an erased edge
        graph.erasure_edges = ((),) * len(erasures)
        return graph
    edges = []
    for location, alone in zip(erasures, isolated(circuit, erasures), strict=True):
        found = []
        for _, detectors, _ in _components(alone.detector_error_model(**MODEL)):
            key = tuple(sorted(detectors))
            if key not in graph.index:
                raise ValueError(f"erasure {location}: its Paulis land on {key}, not an edge")
            found.append(graph.index[key])
        edges.append(tuple(sorted(set(found))))
    graph.erasure_edges = tuple(edges)
    return graph


def _match(lengths: npt.NDArray[np.float64], masks: npt.NDArray[np.int64]) -> tuple[float, int]:
    """The minimum-weight perfect matching of k detection events, each matched to another or
    to the boundary: `lengths` and `masks` are k x (k + 1), the last column the boundary's.
    Returns its weight and the observable mask of its paths."""
    k = lengths.shape[0]
    finite = np.isfinite(lengths)
    scaled = np.where(finite, np.rint(np.where(finite, lengths, 0.0) * SCALE), 0.0)
    w = [[int(x) for x in row] for row in scaled]
    edges: list[tuple[int, int, int]] = []
    for a in range(k):
        if finite[a, k]:
            edges.append((a, k + a, w[a][k]))
        for b in range(a + 1, k):
            edges.append((k + a, k + b, 0))
            # A pair no shorter than both boundary paths is never needed (exchange argument).
            longer = finite[a, k] and finite[b, k] and w[a][b] >= w[a][k] + w[b][k]
            if finite[a, b] and not longer:
                edges.append((a, b, w[a][b]))
    top = max((weight for _, _, weight in edges), default=0) + 1
    graph = nx.Graph()
    graph.add_weighted_edges_from((u, v, top - weight) for u, v, weight in edges)
    matching = nx.max_weight_matching(graph, maxcardinality=True)
    if len(matching) != k:
        raise ValueError(
            "no matching: a detection event has no path to the others or to the boundary"
        )
    total, mask = 0.0, 0
    for pair in matching:
        a, b = sorted(pair)
        if b < k:
            total += float(lengths[a, b])
            mask ^= int(masks[a, b])
        elif a < k:  # a and its boundary copy
            total += float(lengths[a, k])
            mask ^= int(masks[a, k])
    return total, mask


class MatchingDecoder:
    """Our matching decoder: `MatchingDecoder(loss_aware=True)` gives the erased locations'
    edges weight 0 in each shot; `loss_aware=False` ignores the heralds."""

    def __init__(self, loss_aware: bool) -> None:
        self.loss_aware = bool(loss_aware)

    def solve(
        self,
        problem: Problem | DecodingGraph,
        detectors: npt.NDArray[np.bool_],
        erased: npt.NDArray[np.bool_],
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
        """The predicted observable flips (shots x observables) and each shot's matching
        weight. Given a `Problem`, it builds (and caches) its matching graph from the circuit;
        a `DecodingGraph` is used as it is."""
        graph = problem if isinstance(problem, DecodingGraph) else self.graph(problem)
        detectors = np.asarray(detectors, dtype=bool)
        erased = np.asarray(erased, dtype=bool)
        shots = detectors.shape[0]
        if detectors.ndim != 2 or detectors.shape[1] != graph.num_detectors:
            raise ValueError(f"detectors must be shots x {graph.num_detectors}")
        if erased.shape != (shots, len(graph.erasure_edges)):
            raise ValueError(f"erased must be shots x {len(graph.erasure_edges)}")
        predictions = np.zeros((shots, graph.num_observables), dtype=bool)
        weights = np.zeros(shots)
        bits = np.arange(graph.num_observables)
        for shot in range(shots):
            defects = np.flatnonzero(detectors[shot])
            if not defects.size:
                continue
            zero = graph.erased_edges(erased[shot]) if self.loss_aware else ()
            columns = [*(int(d) for d in defects), graph.boundary]
            if zero:
                lengths, masks = graph.shortest(columns[:-1], zero, columns)
            else:
                lengths, masks = graph.all_pairs()
                lengths, masks = lengths[defects], masks[defects]
            weights[shot], mask = _match(lengths[:, columns], masks[:, columns])
            predictions[shot] = (mask >> bits) & 1
        return predictions, weights

    @staticmethod
    def graph(problem: Problem) -> DecodingGraph:
        """The matching graph of a problem's circuit (`decoding_graph`, cached)."""
        return decoding_graph(problem.circuit, problem.erasures)

    def decode(
        self,
        problem: Problem | DecodingGraph,
        detectors: npt.NDArray[np.bool_],
        erased: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.bool_]:
        """The predicted observable flips, shots x observables."""
        return self.solve(problem, detectors, erased)[0]

    def weight(
        self,
        problem: Problem | DecodingGraph,
        detectors: npt.NDArray[np.bool_],
        erased: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.float64]:
        """Each shot's matching weight: the sum of its matched shortest paths."""
        return self.solve(problem, detectors, erased)[1]


_DECODERS: dict[str, Callable[[], Decoder]] = {
    "loss_blind": functools.partial(MatchingDecoder, False),
    "loss_aware": functools.partial(MatchingDecoder, True),
}


def register_decoder(name: str, factory: Callable[[], Decoder]) -> None:
    """Adds a decoder: `memory_experiment(..., decoder=name)` then calls `factory()` for a
    `Decoder`. A name that's taken is refused (ValueError)."""
    if not isinstance(name, str) or not name:
        raise TypeError("a decoder's name is a non-empty string")
    if not callable(factory):
        raise TypeError("a decoder's factory must be callable")
    if name in _DECODERS:
        raise ValueError(f"decoder {name!r} is already registered")
    _DECODERS[name] = factory


def decoder(name: str) -> Decoder:
    """A new decoder by name: "loss_aware", "loss_blind" or a registered one."""
    if name not in _DECODERS:
        raise ValueError(f"no decoder {name!r} (decoders: {', '.join(sorted(_DECODERS))})")
    return _DECODERS[name]()
