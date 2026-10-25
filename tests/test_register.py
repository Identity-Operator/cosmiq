import copy
import math
import pickle
from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import FormatError, Register


def test_positions_are_absolute_and_labelled_in_order() -> None:
    register = Register([(1.0, 2.0), (-3.0, 4.5)])
    np.testing.assert_array_equal(register.positions, [[1.0, 2.0], [-3.0, 4.5]])
    assert register.positions.dtype == np.float64
    assert register.labels == ("q0", "q1")
    assert len(register) == 2


def test_custom_labels() -> None:
    register = Register([(0.0, 0.0), (5.0, 0.0)], labels=["a", "b"])
    assert register.labels == ("a", "b")
    assert Register([(0.0, 0.0), (5.0, 0.0)], labels=["é", "\U0001f600"]).labels == ("é", "😀")


def test_positions_are_a_read_only_copy() -> None:
    register = Register([(0.0, 0.0), (5.0, 0.0)])
    positions = register.positions
    with pytest.raises(ValueError, match="read-only"):
        positions[0, 0] = 9.0
    assert register.positions is not positions
    np.testing.assert_array_equal(register.positions, [[0.0, 0.0], [5.0, 0.0]])


def test_a_register_is_immutable() -> None:
    register = Register([(0.0, 0.0)])
    with pytest.raises(AttributeError, match="immutable"):
        register._positions = np.zeros((1, 2))
    with pytest.raises(AttributeError, match="immutable"):
        del register._labels
    assert copy.copy(register) is register
    assert copy.deepcopy(register) is register


def test_it_pickles_through_its_constructor() -> None:
    register = Register([(0.0, 1.0), (5.0, 2.0)], labels=["a", "b"])
    restored = pickle.loads(pickle.dumps(register))  # noqa: S301 (our own object)
    assert restored == register


@pytest.mark.parametrize(
    ("positions", "message"),
    [
        ([], "at least one atom"),
        (np.zeros((0, 2)), "at least one atom"),
        ([(0.0, 0.0, 1.0)], r"\[RD\].*shape \[N, 2\]; got shape \(1, 3\)"),
        ([1.0, 2.0], r"\[RD\].*got shape \(2,\)"),
        ([(0.0, 0.0), (1.0,)], r"\[RD\] positions must be a list of \(x, y\) pairs"),
        ([("a", "b")], r"\[RD\]"),
        ([(0.0, math.nan)], r"\[RF\] atom q0 has a non-finite position \(0.0, nan\)"),
        ([(0.0, 0.0), (math.inf, 1.0)], r"\[RF\] atom q1"),
        ([(0.0, 0.0), (5.0, 1.0), (0.0, 0.0)], r"atoms q0 and q2 are both at \(0.0, 0.0\)"),
        ([(-0.0, 1.0), (0.0, 1.0)], "atoms q0 and q1 are both at"),
    ],
)
def test_structural_checks(positions: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        Register(positions)


def test_positions_with_gradients_are_refused() -> None:
    with pytest.raises(FormatError, match=r"\[RD\]"):
        Register(torch.zeros(1, 2, requires_grad=True))


def test_a_plain_tensor_of_positions_is_accepted() -> None:
    register = Register(torch.tensor([[0.0, 0.0], [6.0, 0.0]]))
    assert register.positions.tolist() == [[0.0, 0.0], [6.0, 0.0]]


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ("ab", "not one string"),
        (["a"], "1 labels for 2 atoms"),
        (["a", ""], "non-empty strings"),
        (["a", 3], "non-empty strings"),
        (["a", "a"], "'a' is used twice"),
        (["a", "\ud800"], "isn't valid text"),  # E-m3: dumps and digest need UTF-8
    ],
)
def test_bad_labels(labels: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        Register([(0.0, 0.0), (5.0, 0.0)], labels=labels)


def test_chain_is_centred_and_exactly_symmetric() -> None:
    register = Register.chain(6, spacing=6.1)
    x = register.positions[:, 0]
    np.testing.assert_array_equal(x, -x[::-1])
    np.testing.assert_allclose(np.diff(x), 6.1)
    np.testing.assert_array_equal(register.positions[:, 1], 0.0)
    assert x[0] == -2.5 * 6.1


def test_chain_without_centring_starts_at_the_origin() -> None:
    register = Register.chain(3, spacing=5.0, center=False)
    np.testing.assert_array_equal(register.positions, [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])


def test_a_single_atom_chain_sits_on_the_beam_axis() -> None:
    np.testing.assert_array_equal(Register.chain(1, spacing=5.0).positions, [[0.0, 0.0]])


def test_rectangular_goes_row_by_row() -> None:
    register = Register.rectangular(2, 3, spacing=5.0, center=False)
    np.testing.assert_array_equal(
        register.positions,
        [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [0.0, 5.0], [5.0, 5.0], [10.0, 5.0]],
    )
    centred = Register.rectangular(2, 3, spacing=5.0)
    np.testing.assert_array_equal(centred.positions[0], [-5.0, -2.5])
    np.testing.assert_array_equal(centred.positions.sum(axis=0), [0.0, 0.0])


def test_square() -> None:
    assert Register.square(3, spacing=5.0) == Register.rectangular(3, 3, spacing=5.0)
    assert len(Register.square(4, spacing=5.0, center=False)) == 16


def test_triangular_has_equal_nearest_neighbours_and_a_centred_bounding_box() -> None:
    register = Register.triangular(3, 3, spacing=5.0)
    distances = register.distances()
    nearest = np.where(np.eye(9, dtype=bool), np.inf, distances).min(axis=1)
    np.testing.assert_allclose(nearest, 5.0)
    positions = register.positions
    np.testing.assert_array_equal(positions.max(axis=0), -positions.min(axis=0))
    uncentred = Register.triangular(2, 2, spacing=4.0, center=False)
    np.testing.assert_allclose(
        uncentred.positions,
        [[0.0, 0.0], [4.0, 0.0], [2.0, 2 * math.sqrt(3)], [6.0, 2 * math.sqrt(3)]],
    )


@pytest.mark.parametrize("n", [0, -1, 2.0, True])
def test_bad_counts(n: Any) -> None:
    with pytest.raises(FormatError, match="whole number >= 1"):
        Register.chain(n, spacing=5.0)


@pytest.mark.parametrize("spacing", [0.0, -1.0, math.inf, math.nan])
def test_spacing_must_be_positive_and_finite(spacing: float) -> None:
    with pytest.raises(FormatError, match="positive, finite"):
        Register.chain(2, spacing=spacing)


@pytest.mark.parametrize("spacing", ["5", True, None])
def test_spacing_must_be_a_number(spacing: Any) -> None:
    with pytest.raises(FormatError, match="spacing must be a number"):
        Register.chain(2, spacing=spacing)


def test_from_coordinates_keeps_the_positions() -> None:
    register = Register.from_coordinates([(10.0, 0.0), (20.0, 0.0)], labels=["x", "y"])
    np.testing.assert_array_equal(register.positions, [[10.0, 0.0], [20.0, 0.0]])
    assert register.labels == ("x", "y")


def test_distances() -> None:
    register = Register([(0.0, 0.0), (3.0, 4.0)])
    np.testing.assert_array_equal(register.distances(), [[0.0, 5.0], [5.0, 0.0]])


def test_translated() -> None:
    register = Register([(0.0, 0.0), (3.0, 4.0)], labels=["a", "b"]).translated(1.0, -1.0)
    np.testing.assert_array_equal(register.positions, [[1.0, -1.0], [4.0, 3.0]])
    assert register.labels == ("a", "b")


def test_equality_and_hash() -> None:
    a = Register([(0.0, 0.0), (5.0, 0.0)])
    b = Register([(-0.0, 0.0), (5.0, 0.0)])
    assert a == b
    assert hash(a) == hash(b)
    assert a != Register([(0.0, 0.0), (5.0, 0.0)], labels=["a", "b"])
    assert a != Register([(0.0, 0.0), (6.0, 0.0)])
    assert a != "a register"


def test_repr_round_trips_and_omits_default_labels() -> None:
    plain = Register([(-1.5, 0.0), (2.0, 0.1)])
    assert repr(plain) == "Register([(-1.5, 0.0), (2.0, 0.1)])"
    named = Register([(0.0, 0.0)], labels=["a"])
    assert repr(named) == "Register([(0.0, 0.0)], labels=('a',))"


def test_dict_round_trip() -> None:
    register = Register([(0.25, -1.0), (5.0, 0.0)], labels=["a", "b"])
    data = register.to_dict()
    assert data == {"positions": [[0.25, -1.0], [5.0, 0.0]], "labels": ["a", "b"]}
    assert Register.from_dict(data) == register
    assert Register.from_dict({"positions": [[0.0, 0.0]]}).labels == ("q0",)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([[0.0, 0.0]], "must be a mapping"),
        ({"positions": [[0.0, 0.0]], "c6": 1.0}, "unknown register fields: c6"),
        ({"labels": ["a"]}, "needs 'positions'"),
    ],
)
def test_from_dict_refuses_bad_documents(data: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        Register.from_dict(data)
