"""Exit L3, MIS on the emulator: noise off, the full-space state vector, 10 seeded connected
kings subgraphs with N = 8-12 in a 4 x 4 frame, the 4 µs sweep, 1,000 shots each.

- (a) Against a random-input control (M1): the same `postprocess` on 1,000 seeded uniform random
  bitstrings per graph. Pass: on >= 8/10 graphs, the post-processed fraction reaching the MIS
  beats the control's by a one-sided Fisher exact test at 99%. Best-of-1,000 reported.
- (b) Against an exact baseline (M2): p_emu, the fraction of raw shots that are maximum
  independent sets, against p0 = #maximum / #maximal from `count_sets`. Pass: a one-sided
  exact binomial test at 99% puts p_emu above p0 on >= 8/10.

With COSMIQ_LIBRARY_EXITS=1, the same runs with ref-1's noise ("device"): reported, not
graded, with the 1,000 shots spread over 20 noise trajectories (50 shots share each draw) for
cost: one trajectory per shot took over 20 minutes on the gate box. The shots aren't iid there,
so its binomial and Fisher p-values are labelled as not a valid test, and it has no pass flags."""

import os
from fractions import Fraction
from typing import Any

import networkx as nx  # type: ignore[import-untyped,unused-ignore]
import numpy as np
import pytest

import cosmiq as cq
from cosmiq.library import Graph, graphs, mis

from ._stats import binomial_upper, fisher_greater, write

SHOTS = 1000
SEED = 83003
ALPHA = 0.01
NOISY_TRAJECTORIES = 20
NOT_A_TEST = "not a valid test (shots correlated within trajectories)"


def l3_graphs() -> list[tuple[cq.Register, Graph]]:
    rng = np.random.default_rng(SEED)
    found: list[tuple[cq.Register, Graph]] = []
    while len(found) < 10:
        n = int(rng.integers(8, 13))
        mask = np.zeros(16, dtype=bool)
        mask[rng.choice(16, size=n, replace=False)] = True
        reg, g = graphs.kings(4, 4, filling=mask.reshape(4, 4))
        check = nx.Graph(list(g.edges))
        check.add_nodes_from(range(g.n))
        if nx.is_connected(check):
            found.append((reg, g))
    return found


def run_l3(noise: Any) -> list[dict[str, Any]]:
    emulator = cq.Emulator(gradient="none")
    control_rng = np.random.default_rng(SEED + 1)
    rows: list[dict[str, Any]] = []
    for k, (reg, g) in enumerate(l3_graphs()):
        trajectories = None if noise is None else NOISY_TRAJECTORIES
        result = emulator.run(
            mis.program(reg)(),
            shots=SHOTS,
            seed=SEED + 10 + k,
            noise=noise,
            trajectories=trajectories,
        )
        assert result.shots is not None
        raw = result.shots[0].labels
        control = control_rng.integers(0, 2, size=(SHOTS, g.n))
        counts = mis.count_sets(g)
        raw_report = mis.report(raw, g)
        post = mis.report(mis.postprocess(raw, g), g)
        ctrl = mis.report(mis.postprocess(control, g), g)
        k_raw = round(raw_report.maximum * SHOTS)
        k_post, k_ctrl = round(post.maximum * SHOTS), round(ctrl.maximum * SHOTS)
        binomial = binomial_upper(k_raw, SHOTS, Fraction(counts.maximum, counts.maximal))
        fisher = fisher_greater(k_post, SHOTS, k_ctrl, SHOTS)
        rows.append(
            {
                "graph": k,
                "n": g.n,
                "edges": len(g.edges),
                "mis_size": counts.size,
                "maximum_sets": counts.maximum,
                "maximal_sets": counts.maximal,
                "p0": counts.p0,
                "raw_maximum": k_raw,
                "p_emu": raw_report.maximum,
                "raw_independent": raw_report.independent,
                "binomial_p": binomial,
                "b_pass": binomial < ALPHA,
                "post_maximum": k_post,
                "control_maximum": k_ctrl,
                "fisher_p": fisher,
                "a_pass": fisher < ALPHA,
                "post_best": post.best_size,
                "control_best": ctrl.best_size,
                "seed": SEED + 10 + k,
                "wall_seconds": result.report.wall_seconds,
            }
        )
    return rows


def test_l3_mis_on_the_emulator_noise_off() -> None:
    rows = run_l3(None)
    write("L3-noise-off", rows)
    assert all(8 <= row["n"] <= 12 for row in rows)
    assert sum(row["a_pass"] for row in rows) >= 8, rows
    assert sum(row["b_pass"] for row in rows) >= 8, rows


@pytest.mark.skipif(
    os.environ.get("COSMIQ_LIBRARY_EXITS") != "1", reason="the noisy L3 report: the exits run"
)
def test_l3_with_ref_1_noise_is_reported() -> None:
    rows = run_l3("device")
    for row in rows:
        del row["a_pass"], row["b_pass"]
        row["p_values"] = NOT_A_TEST
    write("L3-noise-device", rows)
    assert len(rows) == 10  # reported, not graded
