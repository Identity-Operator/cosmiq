"""The exits E1b-L, E1c-L, E2-L and E1e (contracts R8, A1), through `_exits`.

- **Always** (`check_all`): the same driver on the toy (40 steps, saves every 5), whose continued
  runs must also end bitwise equal, as a test of the restore itself; and E1e on the exit model
  at 20 steps (R6).
- **On the box** (`COSMIQ_RUNTIME_EXITS=1`): the exit model at 2,000 steps, the record written to
  `COSMIQ_RUNTIME_EXITS_OUT`. The CPU claim is `EXIT_CLAIM` (D77)."""

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import pytest

from ._exits import Plan, _e1e, plain, run, run_exits
from .fixtures import exit_model, toy

EXIT_CLAIM = True
"""The CPU claim (D77): a resumed run continues bitwise identical to an uninterrupted run started
with the same seeds (Python, NumPy, torch), on the same machine, thread count and versions. So
E1b-L, E1c-L and E1e grade each continued run's final state, generators and result against the
uninterrupted reference (R8, per R6's claim)."""

TOY = Plan(
    name="toy",
    runtime=toy.train,
    module="runtime.fixtures.toy",
    build=toy.build,
    total=40,
    save_every=5,
    span=(10, 30),
    claim=True,  # the toy's own determinism: this tests the restore, not the emulator
)
EXIT = Plan(
    name="exit model (A1)",
    runtime=exit_model.train,
    module="runtime.fixtures.exit_model",
    build=lambda: exit_model.build()[0],
    total=2000,
    save_every=exit_model.SAVE_EVERY,
    span=(300, 1700),
    claim=EXIT_CLAIM,
)


def test_the_exit_mechanics_on_the_toy(tmp_path: Path) -> None:
    record = run_exits(TOY, tmp_path)
    assert record["E1b-L"]["pass"], json.dumps(record["E1b-L"], indent=1, default=str)
    assert record["E1c-L"]["pass"], json.dumps(record["E1c-L"], indent=1, default=str)
    assert record["E2-L"]["pass"], record["E2-L"]
    assert record["E1e"]["pass"], record["E1e"]
    assert record["pass"]


def test_e1e_on_the_exit_model_at_20_steps(tmp_path: Path) -> None:
    short = dataclasses.replace(EXIT, total=20)
    reference = run(short, tmp_path / "local")
    record = _e1e(short, reference, plain(short, tmp_path / "plain-digests.json"))
    assert record["pass"], record


@pytest.mark.skipif(
    os.environ.get("COSMIQ_RUNTIME_EXITS") != "1",
    reason="2,000-step exits: on the rented box (COSMIQ_RUNTIME_EXITS=1)",
)
def test_the_exits_at_2000_steps(tmp_path: Path) -> None:
    record: dict[str, Any] = run_exits(EXIT, tmp_path)
    out = os.environ.get("COSMIQ_RUNTIME_EXITS_OUT")
    if out:
        Path(out).write_text(json.dumps(record, indent=1, default=str))
    assert record["pass"], json.dumps(record, indent=1, default=str)
