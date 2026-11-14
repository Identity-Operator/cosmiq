"""The digital schedule (`_timing`): layers as soon as possible, barriers, global pulses, and the
durations that drive idle dephasing."""

import math

import numpy as np

from cosmiq.digital import profile
from cosmiq.digital._ir import Angle, Op, Program
from cosmiq.digital._timing import durations, layers, reduced

REF = profile("cosmiq-ref-1")


def fixed(value: float) -> Angle:
    return Angle((0.0,), value)


def r(q: int, theta: float, phi: float = 0.0) -> Op:
    return Op("r", (q,), (fixed(theta), fixed(phi)))


def test_layers_as_soon_as_possible() -> None:
    ops = (r(0, 1.0), r(1, 1.0), Op("cz", (0, 1)), r(2, 0.5), r(0, 0.2))
    out = layers(Program(3, ("t",), ops, {}))
    assert [[op.qubits for op in layer.ops] for layer in out] == [
        [(0,), (1,), (2,)],
        [(0, 1)],
        [(0,)],
    ]
    assert not any(layer.is_global for layer in out)


def test_a_barrier_holds_its_qubits_back() -> None:
    ops = (r(0, 1.0), Op("barrier", (0, 1)), r(1, 1.0), Op("barrier", ()))
    out = layers(Program(2, ("t",), ops, {}))
    assert [[op.qubits for op in layer.ops] for layer in out] == [[(0,)], [(1,)]]


def test_a_global_pulse_is_one_layer_of_equal_r_on_every_qubit() -> None:
    same = (r(0, 0.7, 0.1), r(1, 0.7, 0.1), r(2, 0.7, 0.1))
    assert layers(Program(3, ("t",), same, {}))[0].is_global
    assert not layers(Program(4, ("t",), same, {}))[0].is_global  # one qubit has none
    other = (r(0, 0.7, 0.1), r(1, 0.7, 0.2), r(2, 0.7, 0.1))
    assert not layers(Program(3, ("t",), other, {}))[0].is_global
    mixed = (r(0, 0.7), Op("rz", (1,), (fixed(0.7),)))
    assert not layers(Program(2, ("t",), mixed, {}))[0].is_global
    assert layers(Program(1, ("t",), (r(0, 0.3),), {}))[0].is_global  # one qubit: every r


def test_angles_are_reduced_by_the_ieee_remainder() -> None:
    angles = np.array([0.5, -0.5, 2 * math.pi + 0.25, 3 * math.pi, -7.0])
    assert reduced(angles).tolist() == [abs(math.remainder(a, 2 * math.pi)) for a in angles]


def test_durations_and_idle_times() -> None:
    theta = Angle((2.0,), 0.5)  # 2t + 0.5
    ops = (
        Op("r", (0,), (theta, fixed(0.0))),
        Op("rz", (1,), (fixed(-1.0),)),
        Op("cz", (0, 1)),
        r(0, 0.4),
        r(1, 0.4),
    )
    program = Program(3, ("t",), ops, {})
    points = np.array([[0.0], [1.0]])
    length, idle = durations(layers(program), REF, points, 3)
    r0 = np.array([0.5, 2.5]) / REF.rabi_local
    rz1 = 1.0 / REF.rz_rate
    first = np.maximum(r0, rz1)
    assert np.allclose(length[:, 0], first, rtol=0, atol=1e-15)
    assert np.allclose(idle[:, 0, 0], first - r0)
    assert np.allclose(idle[:, 0, 1], first - rz1)
    assert np.allclose(idle[:, 0, 2], first)  # no gate: idle all layer
    assert np.all(length[:, 1] == REF.t_cz)
    assert np.all(idle[:, 1, 2] == REF.t_cz)
    assert np.all(idle[:, 1, :2] == 0.0)
    # the last layer: r(0.4) on 0 and 1 but not 2, so local
    assert np.allclose(length[:, 2], 0.4 / REF.rabi_local)
    glob = Program(2, ("t",), (r(0, 0.4), r(1, 0.4)), {})
    length, idle = durations(layers(glob), REF, points, 2)
    assert np.allclose(length[:, 0], 0.4 / REF.rabi_global)
    assert np.all(idle == 0.0)
