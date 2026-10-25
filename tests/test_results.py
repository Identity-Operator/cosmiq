"""Shots (D10, D11): labels 0 ground, 1 Rydberg, 2 lost, with the raw images."""

import numpy as np
import pytest

from cosmiq import FormatError
from cosmiq.conventions import CONVENTIONS
from cosmiq.results import GROUND, LOST, RYDBERG, Shots


def test_the_label_values() -> None:
    assert (GROUND, RYDBERG, LOST) == (0, 1, 2)
    assert dict(CONVENTIONS.bit_meaning) == {0: "ground", 1: "rydberg", 2: "lost"}


def test_shots_hold_read_only_uint8_copies() -> None:
    source = np.array([[0, 1], [1, 2]])
    shots = Shots(source, pre=[[1, 1], [1, 1]], post=[[1, 0], [0, 0]], seed=7, device="d")  # type: ignore[arg-type]
    assert shots.labels.dtype == np.uint8
    assert shots.pre is not None
    assert shots.pre.dtype == np.uint8
    source[0, 0] = 2
    assert shots.labels[0, 0] == 0
    with pytest.raises(ValueError, match="read-only"):
        shots.labels[0, 0] = 1
    assert shots.conventions_version == CONVENTIONS.version
    assert (shots.seed, shots.device) == (7, "d")


@pytest.mark.parametrize(
    ("labels", "pre", "post", "message"),
    [
        (np.zeros(3, dtype=np.uint8), None, None, r"\[shots, atoms\]"),
        (np.array([[0, 3]]), None, None, "labels may only hold 0..2"),
        (np.array([[0, -1]]), None, None, "labels may only hold 0..2"),
        (np.array([[0.0, 1.0]]), None, None, "must hold integers"),
        (np.array([[True, False]]), None, None, "must hold integers"),
        (np.array([[0, 1]]), np.array([[1, 2]]), None, "pre may only hold 0..1"),
        (np.array([[0, 1]]), None, np.array([[1]]), "post has shape"),
        (np.array([[0, 2]]), np.array([[1, 0]]), None, "shot 0, atom 1: an empty site"),
    ],
)
def test_invalid_shots_raise(labels: object, pre: object, post: object, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        Shots(labels, pre=pre, post=post)  # type: ignore[arg-type]


def test_no_shots_is_fine() -> None:
    shots = Shots(np.zeros((0, 3), dtype=np.uint8))
    assert shots.labels.shape == (0, 3)
    assert np.isnan(shots.rydberg_density).all()


def test_rydberg_density_leaves_out_lost_atoms_and_empty_sites() -> None:
    labels = np.array([[1, 0, 2], [0, 0, 2], [1, 1, 2], [1, 0, 2]], dtype=np.uint8)
    assert Shots(labels).rydberg_density.tolist()[:2] == [0.75, 0.25]
    assert np.isnan(Shots(labels).rydberg_density[2])
    pre = np.array([[1, 1, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.uint8)
    density = Shots(labels, pre=pre).rydberg_density
    assert density.dtype == np.float64
    assert density[:2].tolist() == [2 / 3, 1 / 3]
