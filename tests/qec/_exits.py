"""Exits Q1-Q3 (Stage 8.4, notes/stage-8-contracts-a.md), run untraced on all cores on the box
(`COSMIQ_QEC_EXITS=1`, D80), and in miniature in the suite. Every number goes to JSON
unrounded.

- **Q1:** our matching weight against the exact reference's, on every shot, in each of 24 cells;
  predictions on the shots where the d = 3 reference proves the minimum unique, and the two
  LERs within 3 sigma at d = 5. At p_loss > 0, both of our decoders are graded, each against the
  reference with its own weights (the lead's ruling).
- **Q2:** a one-sided exact McNemar test at 99% on the discordant pairs of the two decoders, on
  the same samples, after the pre-registered pilot.
- **Q3:** code capacity, perfect measurement: every listed erasure pattern, with its Paulis,
  decoded right by the loss-aware decoder.
"""

import concurrent.futures
import itertools
import json
import math
import multiprocessing
import os
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import stim

from cosmiq import qec
from cosmiq.qec._codes import TASKS
from cosmiq.qec._erasure import with_erasure

from ._reference import MAX_EXHAUSTIVE, RefGraph, close

Array = npt.NDArray[Any]


@dataclass(frozen=True)
class Cell:
    code: str
    d: int
    p: float
    p_loss: float
    shots: int
    seed: int

    @property
    def key(self) -> tuple[str, int, float, float]:
        return (self.code, self.d, self.p, self.p_loss)

    @property
    def name(self) -> str:
        return f"{self.code} d={self.d} p={self.p!r} p_loss={self.p_loss!r}"


# --- the grids, fixed before running ---------------------------------------------------------

Q1_P = (5e-4, 1e-3, 2e-3)
Q1_LOSS = (0.0, 0.01)
Q1_SHOTS = {3: 5_000, 5: 2_000}


def q1_cells(shots: dict[int, int] | None = None) -> list[Cell]:
    shots = shots or Q1_SHOTS
    cells = []
    for index, (code, d, p, loss) in enumerate(
        itertools.product(("surface", "repetition"), (3, 5), Q1_P, Q1_LOSS)
    ):
        cells.append(Cell(code, d, p, loss, shots[d], 84_100 + index))
    return cells


Q2_P = 1e-3
Q2_GRADED = (
    ("surface", 3, (0.01, 0.02), 20_000),
    ("surface", 5, (0.01, 0.02), 20_000),
    ("repetition", 3, (0.01, 0.02), 100_000),
    ("repetition", 5, (0.04, 0.06), 200_000),
)
Q2_REPORTED = {("surface", 3): 20_000, ("surface", 5): 20_000}
Q2_REPORTED |= {("repetition", 3): 100_000, ("repetition", 5): 100_000}
"""p_loss = 0.005, reported only, at these shots (the lead's ruling)."""
PILOT_SHOTS = 10_000
PILOT_FLOOR = 20
ALPHA = 0.01


def q2_cells() -> tuple[list[Cell], list[Cell]]:
    graded = [
        Cell(code, d, Q2_P, loss, shots, 84_200 + 10 * i + j)
        for i, (code, d, losses, shots) in enumerate(Q2_GRADED)
        for j, loss in enumerate(losses)
    ]
    reported = [
        Cell(code, d, Q2_P, 0.005, shots, 84_300 + i)
        for i, ((code, d), shots) in enumerate(Q2_REPORTED.items())
    ]
    return graded, reported


def pilot_cells(graded: Sequence[Cell]) -> list[Cell]:
    return [
        Cell(c.code, c.d, c.p, c.p_loss, PILOT_SHOTS, c.seed + 50_000)
        for c in graded
        if c.code == "repetition"
    ]


# --- the workers -----------------------------------------------------------------------------

Key = tuple[str, int, float, float]
_STATE: dict[Key, tuple[Any, tuple[qec.Erasure, ...], qec.DecodingGraph, RefGraph]] = {}


def setup(key: Key) -> tuple[Any, tuple[qec.Erasure, ...], qec.DecodingGraph, RefGraph]:
    """The cell's circuit, erasures, decoding graph and reference graph, once per process."""
    if key not in _STATE:
        code, d, p, loss = key
        made = qec.code(code, d)
        circuit = made.circuit(qec.Noise(p, loss), d)
        erasures = made.erasure_locations()
        graph = qec.decoding_graph(circuit, erasures)
        ref = RefGraph(str(graph.dem.flattened()), graph.num_detectors)
        _STATE[key] = (circuit, erasures, graph, ref)
    return _STATE[key]


def reference(
    ref: RefGraph, graph: qec.DecodingGraph, d: int, detectors: Array, erased: Array, aware: bool
) -> dict[str, Array]:
    shots = detectors.shape[0]
    weights = np.zeros(shots)
    predictions = np.zeros(shots, dtype=bool)
    unique = np.zeros(shots, dtype=bool)
    to_milp = np.zeros(shots, dtype=bool)
    for shot in range(shots):
        defects = [int(i) for i in np.flatnonzero(detectors[shot])]
        zero = []
        if aware:
            zero = [frozenset(k) for k in graph.keys(graph.erased_edges(erased[shot]))]
        if d == 3 and len(defects) <= MAX_EXHAUSTIVE:
            weights[shot], parity, unique[shot] = ref.exhaustive(defects, zero)
        else:
            to_milp[shot] = d == 3
            weights[shot], parity = ref.milp(defects, zero)
        predictions[shot] = bool(parity)
    return {"weight": weights, "prediction": predictions, "unique": unique, "to_milp": to_milp}


def work(task: tuple[str, Key, Array, Array]) -> dict[str, Any]:
    """One chunk of shots: ours (and in Q1 the reference) on it."""
    kind, key, detectors, erased = task
    if kind == "q3":
        graph = capacity(key[0], key[1])[0]
        return {"loss_aware/prediction": qec.MatchingDecoder(True).decode(graph, detectors, erased)}
    _, _, graph, ref = setup(key)
    out: dict[str, Any] = {}
    names = ("loss_blind",) if kind == "pilot" else ("loss_blind", "loss_aware")
    for name in names:
        start = time.process_time()
        decoder = qec.MatchingDecoder(name == "loss_aware")
        predictions, weights = decoder.solve(graph, detectors, erased)
        out[f"{name}/cpu"] = time.process_time() - start
        out[f"{name}/prediction"] = predictions[:, 0]
        out[f"{name}/weight"] = weights
    if kind == "q1":
        d = key[1]
        for name in ("loss_blind", "loss_aware") if key[3] > 0 else ("loss_blind",):
            start = time.process_time()
            refs = reference(ref, graph, d, detectors, erased, name == "loss_aware")
            out[f"ref/{name}/cpu"] = time.process_time() - start
            for field, values in refs.items():
                out[f"ref/{name}/{field}"] = values
    return out


def chunk(kind: str, code: str, d: int) -> int:
    """Shots per task: about a few seconds of work each."""
    if kind == "q1":
        return 250 if d == 3 else 40
    if kind == "q3":
        return 500
    if code == "repetition":
        return 4_000
    return 1_000 if d == 3 else 200


def chunks(shots: int, size: int) -> Iterator[slice]:
    for start in range(0, shots, size):
        yield slice(start, min(start + size, shots))


def workers() -> int:
    return int(os.environ.get("COSMIQ_QEC_WORKERS", "0")) or (os.cpu_count() or 1)


def run(jobs: Sequence[tuple[str, Cell]], pool_size: int | None = None) -> list[dict[str, Any]]:
    """Samples each job's cell in this process (the frozen read), decodes it in chunks on
    `pool_size` processes (1: here), and returns each job's merged arrays with its samples."""
    pool_size = pool_size or workers()
    plans = []
    for kind, cell in jobs:
        made = qec.code(cell.code, cell.d)
        circuit = made.circuit(qec.Noise(cell.p, cell.p_loss), cell.d)
        samples = qec.sample(circuit, made.erasure_locations(), cell.shots, cell.seed)
        size = chunk(kind, cell.code, cell.d)
        tasks = [
            (kind, cell.key, samples.detectors[part], samples.erased[part])
            for part in chunks(cell.shots, size)
        ]
        plans.append((kind, cell, samples, tasks))
    results: list[list[Any]] = []
    started = time.time()
    if pool_size == 1:
        results = [[work(task) for task in tasks] for _, _, _, tasks in plans]
    else:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(pool_size, mp_context=context) as pool:
            futures = [[pool.submit(work, task) for task in tasks] for _, _, _, tasks in plans]
            results = [[future.result() for future in group] for group in futures]
    wall = time.time() - started
    merged = []
    for (kind, cell, samples, _), parts in zip(plans, results, strict=True):
        out: dict[str, Any] = {"kind": kind, "cell": cell, "samples": samples, "wall": wall}
        for field in parts[0]:
            values = [part[field] for part in parts]
            out[field] = sum(values) if field.endswith("/cpu") else np.concatenate(values)
        merged.append(out)
    return merged


# --- Q1 --------------------------------------------------------------------------------------


def grade_q1(job: dict[str, Any]) -> dict[str, Any]:
    cell: Cell = job["cell"]
    observed = job["samples"].observables[:, 0]
    report: dict[str, Any] = {"cell": asdict(cell), "decoders": {}}
    passed = True
    for name in ("loss_blind", "loss_aware"):
        ref_name = name if cell.p_loss > 0 else "loss_blind"
        ours_w, ref_w = job[f"{name}/weight"], job[f"ref/{ref_name}/weight"]
        ours_p, ref_p = job[f"{name}/prediction"], job[f"ref/{ref_name}/prediction"]
        bad = [i for i in range(cell.shots) if not close(float(ours_w[i]), float(ref_w[i]))]
        scale = np.maximum(np.abs(ours_w), np.abs(ref_w))
        relative = np.divide(
            np.abs(ours_w - ref_w), scale, out=np.zeros_like(scale), where=scale > 0
        )
        entry: dict[str, Any] = {
            "reference_weights": ref_name,
            "weight_mismatches": len(bad),
            "first_mismatches": [(i, float(ours_w[i]), float(ref_w[i])) for i in bad[:5]],
            "worst_relative_weight_difference": float(relative.max()),
            "nonzero_defect_shots": int(job["samples"].detectors.any(axis=1).sum()),
            "cpu_ours_s": job[f"{name}/cpu"],
        }
        ok = not bad
        if cell.d == 3:
            graded = job[f"ref/{ref_name}/unique"]
            wrong = int(np.sum(ours_p[graded] != ref_p[graded]))
            entry |= {
                "unique_shots_graded": int(graded.sum()),
                "prediction_mismatches_on_unique": wrong,
                "shots_to_milp": int(job[f"ref/{ref_name}/to_milp"].sum()),
            }
            ok = ok and wrong == 0
        else:
            n = cell.shots
            ler_ours = float(np.mean(ours_p != observed))
            ler_ref = float(np.mean(ref_p != observed))
            sigma = math.sqrt(ler_ours * (1 - ler_ours) / n + ler_ref * (1 - ler_ref) / n)
            entry |= {
                "ler_ours": ler_ours,
                "ler_milp": ler_ref,
                "combined_sigma": sigma,
                "ler_difference": abs(ler_ours - ler_ref),
                "prediction_disagreements": int(np.sum(ours_p != ref_p)),
            }
            ok = ok and abs(ler_ours - ler_ref) <= 3 * sigma
        entry["pass"] = bool(ok)
        report["decoders"][name] = entry
        passed = passed and ok
    report["cpu_reference_s"] = sum(
        v for k, v in job.items() if k.startswith("ref/") and k.endswith("/cpu")
    )
    report["pass"] = bool(passed)
    return report


def q1(cells: Sequence[Cell], pool_size: int | None = None) -> dict[str, Any]:
    reports = [grade_q1(job) for job in run([("q1", c) for c in cells], pool_size)]
    return {"exit": "Q1", "cells": reports, "pass": all(r["pass"] for r in reports)}


# --- Q2 --------------------------------------------------------------------------------------


def mcnemar(blind_wrong: int, aware_wrong: int) -> float:
    """The one-sided exact McNemar p-value: P(X >= blind_wrong), X ~ Binomial(n, 1/2), n the
    discordant pairs (blind wrong and aware right, or the reverse)."""
    n = blind_wrong + aware_wrong
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(blind_wrong, n + 1))
    return float(Fraction(tail, 2**n))


def pilot(
    cells: Sequence[Cell],
    graded_shots: dict[tuple[str, int, float], int],
    pool_size: int | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for job in run([("pilot", c) for c in cells], pool_size):
        cell: Cell = job["cell"]
        ler = float(np.mean(job["loss_blind/prediction"] != job["samples"].observables[:, 0]))
        shots = graded_shots[(cell.code, cell.d, cell.p_loss)]
        rows.append(
            {
                "cell": asdict(cell),
                "ler_blind": ler,
                "graded_shots": shots,
                "projected_discordant": ler * shots,
                "graded": ler * shots >= PILOT_FLOOR,
            }
        )
    withheld = any(not r["graded"] for r in rows if r["cell"]["d"] == 5)
    decision = {}
    for r in rows:
        c = r["cell"]
        graded = r["graded"] and not (c["d"] == 5 and withheld)
        decision[f"{c['code']} d={c['d']} p_loss={c['p_loss']!r}"] = (
            "graded" if graded else "reported"
        )
    return {
        "rows": rows,
        "repetition_d5_withheld": withheld,
        "decision": decision,
        "decided_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def grade_q2(job: dict[str, Any], graded: bool) -> dict[str, Any]:
    cell: Cell = job["cell"]
    observed = job["samples"].observables[:, 0]
    blind = job["loss_blind/prediction"] != observed
    aware = job["loss_aware/prediction"] != observed
    b, c = int(np.sum(blind & ~aware)), int(np.sum(aware & ~blind))
    p_value = mcnemar(b, c)
    return {
        "cell": asdict(cell),
        "graded": graded,
        "ler_blind": float(blind.mean()),
        "ler_aware": float(aware.mean()),
        "blind_wrong_aware_right": b,
        "aware_wrong_blind_right": c,
        "p_value": p_value,
        "pass": bool(p_value < ALPHA),
        "cpu_blind_s": job["loss_blind/cpu"],
        "cpu_aware_s": job["loss_aware/cpu"],
        "ms_per_shot_blind": 1e3 * job["loss_blind/cpu"] / cell.shots,
        "ms_per_shot_aware": 1e3 * job["loss_aware/cpu"] / cell.shots,
        "heralds_per_shot": float(job["samples"].erased.sum(axis=1).mean()),
    }


def q2(
    graded: Sequence[Cell],
    reported: Sequence[Cell],
    decision: dict[str, str],
    pool_size: int | None = None,
) -> dict[str, Any]:
    def is_graded(c: Cell) -> bool:
        return decision.get(f"{c.code} d={c.d} p_loss={c.p_loss!r}", "graded") == "graded"

    jobs = run([("q2", c) for c in [*graded, *reported]], pool_size)
    rows = [grade_q2(job, job["cell"] in graded and is_graded(job["cell"])) for job in jobs]
    counted = [r for r in rows if r["graded"]]
    return {
        "exit": "Q2",
        "cells": rows,
        "graded_cells": len(counted),
        "graded_passed": sum(r["pass"] for r in counted),
        "pass": all(r["pass"] for r in counted),
    }


# --- Q3 --------------------------------------------------------------------------------------

_Q3: dict[tuple[str, int], tuple[qec.DecodingGraph, tuple[qec.Erasure, ...], Array, Array]] = {}


def capacity(code: str, d: int) -> tuple[qec.DecodingGraph, tuple[qec.Erasure, ...], Array, Array]:
    """Code capacity: one round, perfect measurement, erasures on the data only. Returns the
    decoding graph, the locations, and each (location, X/Y/Z)'s detector and observable flips,
    from Stim, through the frozen read. Once per process."""
    if (code, d) in _Q3:
        return _Q3[(code, d)]
    base = stim.Circuit.generated(TASKS[code], distance=d, rounds=1)
    circuit, erasures = with_erasure(base, 0.1, 1, ancillas=False)
    graph = qec.decoding_graph(circuit, erasures)
    silent, _ = with_erasure(base, 0.0, 1, ancillas=False)
    flips_d = np.zeros((len(erasures), 3, graph.num_detectors), dtype=bool)
    flips_o = np.zeros((len(erasures), 3), dtype=bool)
    for i, erasure in enumerate(erasures):
        for j, pauli in enumerate("XYZ"):
            one = stim.Circuit()
            for inst in silent:
                one.append(inst)
                if inst.name == "HERALDED_ERASE":
                    one.append(f"{pauli}_ERROR", [erasure.qubit], 1.0)
            s = qec.sample(one, erasures, 1, seed=0)
            flips_d[i, j], flips_o[i, j] = s.detectors[0], s.observables[0, 0]
    _Q3[(code, d)] = (graph, erasures, flips_d, flips_o)
    return _Q3[(code, d)]


def patterns(
    code: str, d: int, sampled: int | None, seed: int = 8_430
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    """(locations, Paulis 0-3 for I/X/Y/Z): every pattern of weight <= the limit with every
    assignment, or `sampled` uniform draws (surface d = 5: weight <= 4)."""
    n = d * d if code == "surface" else d
    limit = 4 if (code, d) == ("surface", 5) else d - 1
    if sampled is None:
        for w in range(limit + 1):
            for where in itertools.combinations(range(n), w):
                for paulis in itertools.product(range(4), repeat=w):
                    yield where, paulis
        return
    everything = [where for w in range(limit + 1) for where in itertools.combinations(range(n), w)]
    rng = np.random.default_rng(seed)
    for _ in range(sampled):
        where = everything[int(rng.integers(len(everything)))]
        yield where, tuple(int(x) for x in rng.integers(4, size=len(where)))


def q3_case(code: str, d: int, sampled: int | None, pool_size: int | None = 1) -> dict[str, Any]:
    key = (code, d, 0.0, 0.1)
    graph, erasures, flips_d, flips_o = capacity(code, d)
    cases = list(patterns(code, d, sampled))
    detectors = np.zeros((len(cases), graph.num_detectors), dtype=bool)
    observables = np.zeros(len(cases), dtype=bool)
    erased = np.zeros((len(cases), len(erasures)), dtype=bool)
    for row, (where, paulis) in enumerate(cases):
        for loc, pauli in zip(where, paulis, strict=True):
            erased[row, loc] = True
            if pauli:
                detectors[row] ^= flips_d[loc, pauli - 1]
                observables[row] ^= flips_o[loc, pauli - 1]
    size = chunk("q3", code, d)
    tasks = [("q3", key, detectors[part], erased[part]) for part in chunks(len(cases), size)]
    if (pool_size or workers()) == 1:
        parts = [work(task) for task in tasks]
    else:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            pool_size or workers(), mp_context=context
        ) as pool:
            parts = list(pool.map(work, tasks))
    predicted = np.concatenate([p["loss_aware/prediction"][:, 0] for p in parts])
    wrong = int(np.sum(predicted != observables))
    return {
        "code": code,
        "d": d,
        "patterns": len(cases),
        "sampled": sampled is not None,
        "wrong": wrong,
        "max_weight": max(len(w) for w, _ in cases),
        "pass": wrong == 0,
    }


def write(name: str, payload: dict[str, Any]) -> None:
    out = os.environ.get("COSMIQ_QEC_EXITS_OUT")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        Path(out, f"{name}.json").write_text(json.dumps(payload, indent=1, default=str) + "\n")
