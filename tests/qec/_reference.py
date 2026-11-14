"""The exact matching references of exit Q1 (Stage 8.4, D88): test only, clean (numpy, and
scipy's `milp`, BSD-3), and independent of the decoder's Dijkstra and blossom.

- **The graph.** Each reference parses the error model's `error(p) D... L...` lines with its own
  small parser, and merges an edge's components the way the decoder's definition of the problem
  does (the independent combination, in the model's order). The weights are log((1 - p) / p).
- **d = 3, exhaustive:** every pairing of the fired detectors, each to another or to the
  boundary, over Floyd-Warshall distances in numpy. The distances are resolved by observable
  parity, so a pairing's best correction class and the next one are both known: the minimum is
  *unique* when the second-best (pairing, class) is heavier by more than 1e-9 relative. Pair
  distances avoid the boundary node (a path through it is the pairing of both ends to it).
  More than 12 fired detectors go to the MILP, and are counted.
- **d = 5, `milp`:** the minimum-weight edge set whose boundary, mod 2, is the syndrome, and its
  observable parity from its own edges. It proves no uniqueness.
"""

import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from cosmiq.qec import DecodingGraph, Problem, decoding_graph

LINE = re.compile(r"^error\(([^)]*)\)\s+(.*)$")
RELATIVE = 1e-9
"""Q1's tolerance, relative, on weights and on uniqueness."""
MAX_EXHAUSTIVE = 12
"""More fired detectors than this go to the MILP (counted)."""
MILP_SCALE = 2.0**20
"""The objective is scaled so HiGHS's absolute gap (1e-6) is about 1e-12 of a weight."""


def close(a: float, b: float) -> bool:
    """Q1's rule: equal within 1e-9 relative."""
    return abs(a - b) <= RELATIVE * max(abs(a), abs(b))


class RefGraph:
    """The reference's own reading of an error model (its text, `str(dem.flattened())`)."""

    def __init__(self, text: str, num_detectors: int) -> None:
        probability: dict[frozenset[int], float] = {}
        masks: dict[frozenset[int], int] = {}
        for raw in text.splitlines():
            match = LINE.match(raw.strip())
            if match is None:
                continue
            p = float(match.group(1))
            for component in match.group(2).split("^"):
                tokens = component.split()
                detectors = frozenset(int(t[1:]) for t in tokens if t.startswith("D"))
                mask = 0
                for t in tokens:
                    if t.startswith("L"):
                        mask ^= 1 << int(t[1:])
                if not detectors:
                    continue
                if len(detectors) > 2:
                    raise ValueError("not graphlike")
                if detectors in probability:
                    if masks[detectors] != mask:
                        raise ValueError("parallel edges with different observables")
                    old = probability[detectors]
                    probability[detectors] = old + p - 2 * old * p
                else:
                    probability[detectors], masks[detectors] = p, mask
        if any(m > 1 for m in masks.values()):
            raise ValueError("the reference takes one observable")
        self.n = num_detectors
        self.keys = list(probability)
        self.p = [probability[k] for k in self.keys]
        self.w = np.array([math.log((1 - p) / p) for p in self.p])
        self.mask = np.array([masks[k] for k in self.keys], dtype=np.int64)
        self.position = {k: i for i, k in enumerate(self.keys)}
        self._blind: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None
        self._milp: tuple[Any, Any, npt.NDArray[np.int64]] | None = None

    def weights(self, zero: Iterable[frozenset[int]] = ()) -> npt.NDArray[np.float64]:
        """The edge weights, with the edges keyed in `zero` at 0 (the loss-aware shot)."""
        w = self.w.copy()
        for key in zero:
            w[self.position[key]] = 0.0
        return w

    # --- Floyd-Warshall, resolved by parity --------------------------------------------------

    def _floyd(self, w: npt.NDArray[np.float64], with_boundary: bool) -> npt.NDArray[np.float64]:
        nodes = self.n + 1 if with_boundary else self.n
        size = 2 * nodes
        dist = np.full((size, size), math.inf)
        np.fill_diagonal(dist, 0.0)
        for key, weight, mask in zip(self.keys, w, self.mask, strict=True):
            ends = sorted(key)
            if len(ends) == 1:
                if not with_boundary:
                    continue
                ends.append(self.n)
            a, b = ends
            for q in (0, 1):
                i, j = 2 * a + q, 2 * b + (q ^ int(mask))
                if weight < dist[i, j]:
                    dist[i, j] = dist[j, i] = weight
        for k in range(size):
            dist = np.minimum(dist, dist[:, k : k + 1] + dist[k : k + 1, :])
        return dist

    def distances(
        self, zero: Iterable[frozenset[int]] = ()
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """(pair, boundary): pair[i, j, q] is the shortest i-j path of observable parity q that
        avoids the boundary; boundary[i, q] the shortest i-boundary path of parity q."""
        zero = list(zero)
        if not zero and self._blind is not None:
            return self._blind
        w = self.weights(zero)
        inner = self._floyd(w, with_boundary=False)
        outer = self._floyd(w, with_boundary=True)
        n = self.n
        pair = np.stack([inner[0 : 2 * n : 2, q : 2 * n : 2] for q in (0, 1)], axis=-1)
        boundary = np.stack([outer[0 : 2 * n : 2, 2 * n + q] for q in (0, 1)], axis=-1)
        if not zero:
            self._blind = (pair, boundary)
        return pair, boundary

    # --- d = 3: every pairing ----------------------------------------------------------------

    def exhaustive(
        self, defects: Sequence[int], zero: Iterable[frozenset[int]] = ()
    ) -> tuple[float, int, bool]:
        """(weight, observable parity, unique) of the minimum over every pairing."""
        if not defects:
            return 0.0, 0, True
        pair, boundary = self.distances(zero)

        def group(d0: float, d1: float) -> tuple[float, int, float]:
            d0, d1 = float(d0), float(d1)
            gap = abs(d1 - d0) if math.isfinite(d0) and math.isfinite(d1) else math.inf
            return min(d0, d1), int(d1 < d0), gap

        to_b = {i: group(*boundary[i]) for i in defects}
        to_p = {(i, j): group(*pair[i, j]) for i in defects for j in defects if i < j}
        found = [math.inf, 0, math.inf]  # best weight, its parity, second-best weight

        def offer(value: float, parity: int | None) -> None:
            if value < found[0]:
                found[2] = found[0]
                found[0], found[1] = value, parity if parity is not None else found[1]
            elif value < found[2]:
                found[2] = value

        def walk(left: tuple[int, ...], weight: float, parity: int, gap: float) -> None:
            if not left:
                offer(weight, parity)
                offer(weight + gap, None)
                return
            i, rest = left[0], left[1:]
            best, q, g = to_b[i]
            if math.isfinite(best):
                walk(rest, weight + best, parity ^ q, min(gap, g))
            for index, j in enumerate(rest):
                best, q, g = to_p[(i, j)]
                if math.isfinite(best):
                    walk(rest[:index] + rest[index + 1 :], weight + best, parity ^ q, min(gap, g))

        walk(tuple(sorted(defects)), 0.0, 0, math.inf)
        best, parity, second = found
        unique = not math.isfinite(second) or (second - best) > RELATIVE * max(
            abs(best), abs(second)
        )
        return float(best), int(parity), bool(unique)

    # --- d = 5: scipy's milp -----------------------------------------------------------------

    def milp(
        self, defects: Sequence[int], zero: Iterable[frozenset[int]] = ()
    ) -> tuple[float, int]:
        """(weight, observable parity) of the minimum-weight edge set whose boundary, mod 2, is
        the syndrome: binary x per edge, an integer slack per detector, sum(x at v) - 2k = s."""
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_matrix, hstack

        if not defects:
            return 0.0, 0
        edges, n = len(self.keys), self.n
        if self._milp is None:
            rows, cols = [], []
            degree = np.zeros(n, dtype=np.int64)
            for e, key in enumerate(self.keys):
                for v in key:
                    rows.append(v)
                    cols.append(e)
                    degree[v] += 1
            incidence = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, edges))
            slack = csr_matrix((-2.0 * np.ones(n), (np.arange(n), np.arange(n))), shape=(n, n))
            self._milp = (incidence, hstack([incidence, slack]).tocsr(), degree)
        incidence, matrix, degree = self._milp
        syndrome = np.zeros(n)
        syndrome[list(defects)] = 1.0
        w = self.weights(zero)
        cost = np.concatenate([w * MILP_SCALE, np.zeros(n)])
        upper = np.concatenate([np.ones(edges), degree // 2])
        result = milp(
            cost,
            constraints=LinearConstraint(matrix, syndrome, syndrome),
            integrality=np.ones(edges + n),
            bounds=Bounds(np.zeros(edges + n), upper),
            options={"mip_rel_gap": 0.0},
        )
        if not result.success:
            raise RuntimeError(f"milp failed: {result.message}")
        chosen = np.rint(result.x[:edges]).astype(np.int64)
        if not np.array_equal((incidence @ chosen) % 2, syndrome.astype(np.int64)):
            raise RuntimeError("milp's edge set doesn't have the syndrome as its boundary")
        picked = np.flatnonzero(chosen)
        weight = float(sum(float(w[e]) for e in picked))
        parity = 0
        for edge in picked.tolist():
            parity ^= int(self.mask[edge])
        return weight, parity


class ExhaustiveDecoder:
    """The d = 3 reference as a `qec.Decoder` (exit Q7): exhaustive up to 12 fired detectors,
    the MILP above. Loss-aware: the erased locations' edges, per the graph's map, weigh 0."""

    def __init__(self, loss_aware: bool = True) -> None:
        self.loss_aware = loss_aware
        self._refs: dict[int, RefGraph] = {}

    def reference(self, graph: DecodingGraph) -> RefGraph:
        key = id(graph)
        if key not in self._refs:
            self._refs[key] = RefGraph(str(graph.dem.flattened()), graph.num_detectors)
        return self._refs[key]

    def zero(self, graph: DecodingGraph, erased_row: npt.NDArray[np.bool_]) -> list[frozenset[int]]:
        if not self.loss_aware:
            return []
        return [frozenset(k) for k in graph.keys(graph.erased_edges(erased_row))]

    def solve(
        self,
        problem: Problem | DecodingGraph,
        detectors: npt.NDArray[np.bool_],
        erased: npt.NDArray[np.bool_],
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64], npt.NDArray[np.bool_], int]:
        """Predictions (shots x 1), weights, unique flags, and how many shots went to the MILP.
        Given a `Problem`, it reads the decomposed error model of its circuit."""
        graph = problem
        if isinstance(problem, Problem):
            graph = decoding_graph(problem.circuit, problem.erasures)
        assert isinstance(graph, DecodingGraph)
        ref = self.reference(graph)
        shots = detectors.shape[0]
        predictions = np.zeros((shots, 1), dtype=bool)
        weights = np.zeros(shots)
        unique = np.zeros(shots, dtype=bool)
        to_milp = 0
        for shot in range(shots):
            defects = [int(i) for i in np.flatnonzero(detectors[shot])]
            zero = self.zero(graph, erased[shot])
            if len(defects) > MAX_EXHAUSTIVE:
                to_milp += 1
                weights[shot], parity = ref.milp(defects, zero)
            else:
                weights[shot], parity, unique[shot] = ref.exhaustive(defects, zero)
            predictions[shot, 0] = bool(parity)
        return predictions, weights, unique, to_milp

    def decode(
        self, problem: Problem, detectors: npt.NDArray[np.bool_], erased: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.bool_]:
        return self.solve(problem, detectors, erased)[0]

    def weight(
        self, problem: Problem, detectors: npt.NDArray[np.bool_], erased: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.float64]:
        return self.solve(problem, detectors, erased)[1]
