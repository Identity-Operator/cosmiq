"""`cosmiq.library.reservoir`, and exits L5 (wiring: the features equal direct `Emulator.run`
expectations to 1e-12 on 20/20) and L6 (NARMA2, N = 8, window 4, 300 training and 100 test
samples: graded, the reservoir's test NMSE below ridge on the raw window; reported, ridge on
degree-2 and degree-3 polynomial features of the same window).

L6's first draw (seed 20261114, a uniform chain at 8 µm, Δ over ±2π·2 MHz) failed: reservoir
0.7663936873625421 against the raw window's 0.1668586442243447. Under principle 11 the lead
fixed one change before a second attempt (the inputs' Δ range wrapped the phase; the chain's
mirror symmetry duplicated features): Δ over ±2π·0.5 MHz, an asymmetric chain, and the new
held-out seed 20261115, with the same rule. One attempt only."""

import itertools
import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch

import cosmiq as cq
from cosmiq.emulator import correlation, density
from cosmiq.library import reservoir

from ._stats import write

WINDOW, SEGMENT = 4, 0.5
GAPS = [7.5, 8.0, 8.5, 9.0, 7.0, 8.5, 9.5]  # µm, not a palindrome: no mirror symmetry
ASYMMETRIC = cq.Register.from_coordinates(
    [(float(np.cumsum([0.0, *GAPS])[k]) - 29.0, 0.0) for k in range(8)]
)


def make(n: int = 4, **options: Any) -> reservoir.Reservoir:
    return reservoir.Reservoir(
        cq.Register.chain(n, 8.0), "cosmiq-ref-1", window=WINDOW, segment=SEGMENT, **options
    )


def by_hand(reg: cq.Register, windows: npt.NDArray[np.float64], omega: float) -> cq.Schedule:
    """The windows' program written out directly, one batch row each: Δ = -π + 2π·u (u in
    [0, 1]), held for each 0.5 µs segment and moved over its last 0.1 µs; Ω ramped over 0.1 µs
    at the ends. One batch, as the reservoir runs it, so the engine's error control sees the
    same rows."""
    delta = torch.as_tensor(-math.pi + 2 * math.pi * windows)  # [B, 4]
    times = [0.0, 0.4, 0.5, 0.9, 1.0, 1.4, 1.5, 2.0]
    columns = [0, 0, 1, 1, 2, 2, 3, 3]
    program = cq.program(
        reg,
        lambda p: cq.GlobalDrive(
            amplitude=cq.pwl([0.0, 0.1, 1.9, 2.0], [0.0, omega, omega, 0.0]),
            detuning=cq.pwl(times, delta[:, columns]),
        ),
    ).to_target("cosmiq-ref-1")
    schedule: cq.Schedule = program()
    return schedule


def test_l5_the_features_are_the_emulators_expectations() -> None:
    """Exit L5: 20 seeded windows on 8 atoms, against a direct run of a hand-written program."""
    res = make(8)
    rng = np.random.default_rng(83005)
    inputs = rng.uniform(0.0, 1.0, size=(20, WINDOW))
    features = res.features(inputs)
    assert features.shape == (20, 8 + 28)
    direct = (
        cq.Emulator(gradient="none")
        .run(
            by_hand(res.program.register, inputs, 2 * math.pi * 1.5),
            observables=[density(), correlation()],
        )
        .expectations
    )
    upper = torch.triu_indices(8, 8, 1)
    expected = torch.cat([direct["density"], direct["correlation"][:, upper[0], upper[1]]], dim=1)
    errors = (features - expected).abs().amax(dim=1).tolist()
    write("L5", {"max_abs_errors": errors})
    assert len(errors) == 20
    assert sum(error <= 1e-12 for error in errors) == 20, errors


def test_l6_narma2() -> None:
    """Exit L6. The NARMA2 series runs 50 washout steps first; window t (inputs t-3..t)
    predicts y(t+1)."""
    seed, washout, train, test = 20261115, 50, 300, 100
    u, y = reservoir.narma2(washout + train + test + WINDOW, seed=seed)
    windows = reservoir.windows(u, WINDOW)[washout : washout + train + test]
    targets = y[washout + WINDOW : washout + WINDOW + train + test]
    assert windows.shape == (400, WINDOW)
    res = reservoir.Reservoir(
        ASYMMETRIC,
        "cosmiq-ref-1",
        window=WINDOW,
        segment=SEGMENT,
        input_range=(0.0, 0.5),
    )
    sets = {
        "reservoir": res.features(windows),
        "raw_window": windows,
        "poly_degree_2": reservoir.poly_features(windows, 2),
        "poly_degree_3": reservoir.poly_features(windows, 3),
    }
    scores = {}
    for name, x in sets.items():
        model = reservoir.Ridge(1e-6).fit(x[:train], targets[:train])
        scores[name] = reservoir.nmse(model.predict(x[train:]), targets[train:])
    write(
        "L6",
        {
            "seed": seed,
            "alpha": 1e-6,
            "gaps_um": GAPS,
            "test_nmse": scores,
            "features": {name: int(x.shape[1]) for name, x in sets.items()},
        },
    )
    assert scores["reservoir"] < scores["raw_window"], scores


def test_sampled_features_are_the_shots_means() -> None:
    res = make(3)
    inputs = [[0.1, 0.9, 0.4, 0.6], [0.7, 0.2, 0.5, 0.3]]
    sampled = res.features(inputs, shots=50, seed=11)
    shots = res.emulator.run(res.program(res.windows(inputs)), shots=50, seed=11).shots
    assert shots is not None
    for row, shot in zip(sampled, shots, strict=True):
        x = (shot.labels == 1).astype(np.float64)
        pairs = [np.mean(x[:, i] * x[:, j]) for i, j in itertools.combinations(range(3), 2)]
        assert row.tolist() == pytest.approx([*x.mean(axis=0), *pairs], abs=1e-15)
    exact = res.features(inputs)
    assert (sampled - exact).abs().max() < 0.4


def test_a_series_becomes_its_sliding_windows() -> None:
    res = make()
    assert res.duration == 2.0
    series = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    windows = res.windows(series)
    assert windows.shape == (3, 4)
    flat = [0.0, 0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5]
    assert windows.flatten().tolist() == pytest.approx(flat)
    assert res.features(series).shape == (3, 4 + 6)
    with pytest.raises(ValueError, match=r"inputs must be a series or \[B, 4\]"):
        res.windows(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="at least 4 values"):
        reservoir.windows([1.0, 2.0], 4)
    with pytest.raises(ValueError, match="1-D"):
        reservoir.windows(np.zeros((5, 2)), 4)


def test_reservoir_arguments_are_checked() -> None:
    reg = cq.Register.chain(2, 8.0)
    with pytest.raises(ValueError, match="window must be"):
        reservoir.Reservoir(reg, window=0, segment=0.5)
    with pytest.raises(ValueError, match="segment must be"):
        reservoir.Reservoir(reg, window=2, segment=-0.5)
    with pytest.raises(ValueError, match="ramp must be"):
        reservoir.Reservoir(reg, window=2, segment=0.5, ramp=True)
    with pytest.raises(ValueError, match="longer than two ramps"):
        reservoir.Reservoir(reg, window=2, segment=0.2)
    with pytest.raises(ValueError, match="high > low"):
        reservoir.Reservoir(reg, window=2, segment=0.5, input_range=(1.0, 1.0))
    too_long = reservoir.Reservoir(reg, window=11, segment=0.5)  # 5.5 µs
    with pytest.raises(cq.ConstraintError):
        too_long.features(np.zeros((1, 11)))


def test_polynomial_features_are_every_monomial() -> None:
    x = torch.tensor([[2.0, 3.0]], dtype=torch.float64)
    assert reservoir.poly_features(x, 1).tolist() == [[2.0, 3.0]]
    assert reservoir.poly_features(x, 3).tolist() == [
        [2.0, 3.0, 4.0, 6.0, 9.0, 8.0, 12.0, 18.0, 27.0]
    ]
    assert reservoir.poly_features(np.zeros((5, 4)), 3).shape == (5, 4 + 10 + 20)
    with pytest.raises(ValueError, match="windows must be"):
        reservoir.poly_features(np.zeros(4), 2)
    with pytest.raises(ValueError, match="degree must be"):
        reservoir.poly_features(x, 0)


def test_ridge_solves_the_normal_equations() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 3))
    y = x @ np.array([1.0, -2.0, 0.5]) + 3.0
    model = reservoir.Ridge(0.0).fit(x, y)
    assert model.coef is not None
    assert model.intercept is not None
    assert model.coef.tolist() == pytest.approx([1.0, -2.0, 0.5], abs=1e-10)
    assert float(model.intercept) == pytest.approx(3.0, abs=1e-10)
    assert reservoir.nmse(model.predict(x), y) == pytest.approx(0.0, abs=1e-20)
    shrunk = reservoir.Ridge(10.0).fit(x, y)
    assert shrunk.coef is not None
    xc = x - x.mean(axis=0)
    expected = np.linalg.solve(xc.T @ xc + 10.0 * np.eye(3), xc.T @ (y - y.mean()))
    assert shrunk.coef.tolist() == pytest.approx(expected.tolist(), abs=1e-12)
    two = reservoir.Ridge().fit(x, np.stack([y, -y], axis=1))
    assert two.predict(x).shape == (50, 2)
    with pytest.raises(RuntimeError, match="isn't fitted"):
        reservoir.Ridge().predict(x)
    with pytest.raises(ValueError, match="alpha must be"):
        reservoir.Ridge(-1.0)
    with pytest.raises(ValueError, match="alpha must be"):
        reservoir.Ridge(True)
    with pytest.raises(ValueError, match="50 feature rows but 49"):
        reservoir.Ridge().fit(x, y[:49])
    with pytest.raises(ValueError, match=r"features must be \[M, F\]"):
        reservoir.Ridge().fit(y, y)


def test_narma2_follows_its_recurrence() -> None:
    u, y = reservoir.narma2(30, seed=5)
    assert u.dtype == y.dtype == torch.float64
    assert float(u.min()) >= 0.0
    assert float(u.max()) < 0.5
    assert y[0] == y[1] == 0.0
    for t in range(1, 29):
        # The expected value as a float: pytest 9.2's approx iterates a tensor it's given.
        assert float(y[t + 1]) == pytest.approx(
            float(0.4 * y[t] + 0.4 * y[t] * y[t - 1] + 0.6 * u[t] ** 3 + 0.1), abs=1e-15
        )
    assert torch.equal(reservoir.narma2(30, seed=5)[0], u)
    with pytest.raises(ValueError, match="length must be"):
        reservoir.narma2(1, seed=5)
