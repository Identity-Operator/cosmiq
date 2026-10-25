"""Problem's own validation: each broken input names what's wrong."""

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch

from cosmiq._errors import FormatError
from cosmiq.emulator._contracts import Problem

F64 = torch.float64


def good(batch: int = 2, cells: int = 3, atoms: int = 2) -> Problem:
    return Problem(
        dt=0.004,
        omega=torch.ones(batch, cells, atoms, dtype=F64),
        phase=torch.zeros(batch, cells, dtype=F64),
        detuning=torch.zeros(batch, cells, atoms, dtype=F64),
        positions=torch.tensor([[[0.0, 0.0], [7.0, 0.0]]], dtype=F64),
        c6=5420158.53,
    )


def nan_at_start(tensor: torch.Tensor) -> torch.Tensor:
    out = tensor.clone()
    out.view(-1)[0] = math.nan
    return out


BROKEN: list[tuple[str, Callable[[Problem], dict[str, Any]], str]] = [
    ("dt zero", lambda p: {"dt": 0.0}, "dt must be"),
    ("dt int", lambda p: {"dt": 1}, "dt must be"),
    ("c6 negative", lambda p: {"c6": -1.0}, "c6 must be"),
    ("c6 inf", lambda p: {"c6": math.inf}, "c6 must be"),
    ("omega 2d", lambda p: {"omega": p.omega[0]}, "omega must have 3 dimensions"),
    ("phase not a tensor", lambda p: {"phase": [[0.0]]}, "phase must be a float64 tensor"),
    ("no cells", lambda p: {"omega": p.omega[:, :0]}, "every size >= 1"),
    ("detuning shape", lambda p: {"detuning": p.detuning[:, :, :1]}, "detuning must be"),
    ("positions atoms", lambda p: {"positions": p.positions[:, :1]}, "positions must be"),
    (
        "positions grad",
        lambda p: {"positions": p.positions.clone().requires_grad_(True)},
        "can't require grad",
    ),
    (
        "initial real",
        lambda p: {"initial": torch.ones(2, 4, dtype=F64)},
        "initial must be a complex tensor",
    ),
    (
        "initial shape",
        lambda p: {"initial": torch.ones(2, 3, dtype=torch.complex128)},
        "initial must be",
    ),
    (
        "two devices",
        lambda p: {"positions": torch.empty(1, 2, 2, dtype=F64, device="meta")},
        "one device",
    ),
    ("nan detuning", lambda p: {"detuning": nan_at_start(p.detuning)}, "detuning holds"),
    ("negative omega", lambda p: {"omega": -p.omega}, "omega must be >= 0"),
]


@pytest.mark.parametrize(("label", "change", "message"), BROKEN, ids=[b[0] for b in BROKEN])
def test_a_broken_problem_is_refused(
    label: str, change: Callable[[Problem], dict[str, Any]], message: str
) -> None:
    with pytest.raises(FormatError, match=message):
        replace(good(), **change(good()))


def test_a_good_problem_reports_its_sizes() -> None:
    p = good(batch=2, cells=3, atoms=2)
    assert (p.batch_size, p.n_cells, p.n_atoms) == (2, 3, 2)
    with_state = replace(p, initial=torch.ones(2, 4, dtype=torch.complex128) / 2)
    assert with_state.initial is not None
