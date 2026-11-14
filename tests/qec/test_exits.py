"""Exits Q1, Q2 and Q3 at full size (Stage 8.4), on the box only: `COSMIQ_QEC_EXITS=1`, outside
coverage, on all cores (`COSMIQ_QEC_WORKERS`, default every CPU; D80). Each writes
`$COSMIQ_QEC_EXITS_OUT/<exit>.json` with every number unrounded; Q2 writes `pilot.json`, its
pre-registered pilot's decision, before the graded run starts."""

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("stim")
pytest.importorskip("networkx")
pytest.importorskip("scipy")
pytestmark = [
    pytest.mark.qec,
    pytest.mark.skipif(
        os.environ.get("COSMIQ_QEC_EXITS") != "1",
        reason="full exits: on the box (COSMIQ_QEC_EXITS=1)",
    ),
]

from qec import _exits  # noqa: E402


@pytest.fixture(autouse=True)
def one_thread_per_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")


def test_q1_exit() -> None:
    result = _exits.q1(_exits.q1_cells())
    _exits.write("q1", result)
    assert len(result["cells"]) == 24
    failed = [c["cell"] for c in result["cells"] if not c["pass"]]
    assert result["pass"], failed


def test_q2_exit() -> None:
    graded, reported = _exits.q2_cells()
    shots = {(c.code, c.d, c.p_loss): c.shots for c in graded}
    decided = _exits.pilot(_exits.pilot_cells(graded), shots)
    _exits.write("pilot", decided)  # recorded before the graded run, never after it
    out = os.environ.get("COSMIQ_QEC_EXITS_OUT")
    if out:
        assert json.loads(Path(out, "pilot.json").read_text())["decision"] == decided["decision"]
    result = _exits.q2(graded, reported, decided["decision"])
    result["pilot"] = decided
    _exits.write("q2", result)
    assert result["pass"], [c for c in result["cells"] if c["graded"] and not c["pass"]]
    # The pre-registered outcomes: 8 graded cells, or 6 with the d = 5 repetition claim withheld.
    assert result["graded_cells"] == (6 if decided["repetition_d5_withheld"] else 8), decided


def test_q3_exit() -> None:
    cases = [
        _exits.q3_case("surface", 3, None),
        _exits.q3_case("surface", 5, 10_000, pool_size=None),
        _exits.q3_case("repetition", 3, None),
        _exits.q3_case("repetition", 5, None),
    ]
    result = {"exit": "Q3", "cases": cases, "pass": all(c["pass"] for c in cases)}
    _exits.write("q3", result)
    assert [c["patterns"] for c in cases] == [613, 10_000, 61, 2_101]
    assert result["pass"], cases
