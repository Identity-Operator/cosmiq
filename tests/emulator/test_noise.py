"""The noise model (plan §3's table, exit criterion 8): the keys it reads and checks, its
seeds and draws, and each mechanism through the emulator against a closed form or an
independent check, within CLT bounds at fixed seeds."""

import math
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq._errors import STRICT, FormatError
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    NoiseModel,
    _engine,
    _noise,
    correlation,
    density,
    probabilities,
)
from cosmiq.emulator._contracts import Problem
from cosmiq.emulator._noise import CROSSTALK_REACH, child_seed, draw, normals, uniforms
from cosmiq.results import LOST

F64 = torch.float64
REF = get("cosmiq-ref-1")
DENSE = Emulator(method="dense")


def constant(
    atoms: list[tuple[float, float]],
    omega: float,
    duration: float,
    *,
    delta: float = 0.0,
    local: tuple[list[float], float] | None = None,
) -> cq.Schedule:
    """Constant drives, untargeted (run with spec=REF)."""
    drive = cq.GlobalDrive(cq.constant(duration, omega), cq.constant(duration, delta))
    detuning = None
    if local is not None:
        weights, depth = local
        detuning = cq.LocalDetuning(weights, cq.constant(duration, depth))
    return cq.Schedule.from_drive(cq.Register(atoms), cq.Drive(drive, detuning))


def run(schedule: cq.Schedule, noise: Any = None, **kwargs: Any) -> Any:
    return DENSE.run(schedule, spec=REF, noise=noise, dt=kwargs.pop("dt", 0.02), **kwargs)


# --- the model --------------------------------------------------------------------------------


def test_from_spec_reads_the_stage_2_keys_and_lists_the_rest() -> None:
    model = NoiseModel.from_spec(REF)
    assert set(model.values) == set(_noise.READS)
    assert model.calibration_id == REF.calibration.id
    assert model.values["spam.false_negative"] == 0.07
    assert set(model.unused) == {
        "coherence.t1_rydberg",
        "coherence.dephasing_rate",
        "ramp.rabi_correction_52ns",
        "ramp.rabi_correction_100ns",
        "ramp.rabi_correction_200ns",
    }
    assert model.unused["coherence.t1_rydberg"] == "opt-in: noise='hardware' (T2 by quantum jumps)"
    assert model.unused["ramp.rabi_correction_52ns"].startswith("opt-in: noise='hardware'")
    assert model.unused["coherence.t1_rydberg"].startswith("opt-in: noise='hardware'")
    assert not model.hardware
    assert not model.is_empty
    assert model.stochastic(has_local=False)
    ideal = NoiseModel.from_spec(get("cosmiq-ref-1-ideal"))
    assert ideal.values == {}
    assert ideal.unused == {}
    assert ideal.is_empty
    future = NoiseModel.from_spec(get("cosmiq-ref-1-future"))
    assert future.values["spam.false_negative"] == 0.035
    with pytest.raises(TypeError, match="needs a DeviceSpec"):
        NoiseModel.from_spec("cosmiq-ref-1")  # type: ignore[arg-type]


def test_every_calibration_key_is_read_or_left_for_later() -> None:
    later = {key for key in NoiseModel.KEYS if key.split(".")[0] in ("coherence", "ramp")}
    assert set(NoiseModel.KEYS) == set(_noise.READS) | later
    assert {key.split(".")[0] for key in _noise.READS} == set(_noise.GROUPS)


def test_include_and_without_take_groups_and_keys() -> None:
    spam = NoiseModel.from_spec(REF, include={"spam"})
    assert set(spam.values) == {
        "spam.preparation_error",
        "spam.false_positive",
        "spam.false_negative",
    }
    assert spam.unused["laser.waist"] == "left out by include="
    one = NoiseModel.from_spec(REF, include="laser.waist")
    assert set(one.values) == {"laser.waist"}
    full = NoiseModel.from_spec(REF)
    fewer = full.without("thermal", "spam.false_positive")
    assert "thermal.doppler_sigma" not in fewer.values
    assert "spam.false_positive" not in fewer.values
    assert "spam.false_negative" in fewer.values
    assert fewer.unused["thermal.position_sigma"] == "left out by without()"
    assert fewer.calibration_id == full.calibration_id
    with pytest.raises(FormatError, match="'lasers' is neither a group"):
        full.without("lasers")
    with pytest.raises(FormatError, match="include: 'nope' is neither"):
        NoiseModel.from_spec(REF, include=["nope"])


def test_scaled_scales_every_error_but_the_waist() -> None:
    model = NoiseModel.from_spec(REF)
    half = model.scaled(0.5)
    future = NoiseModel.from_spec(get("cosmiq-ref-1-future"))
    for key, value in half.values.items():
        assert value == pytest.approx(future.values[key]), key
    assert half.values["laser.waist"] == 150.0
    off = model.scaled(0)
    assert not off.is_empty  # the waist stays: it isn't an error
    assert set(k for k in off.values if off.active(k)) == {"laser.waist"}
    assert not off.stochastic(has_local=True)
    with pytest.raises(FormatError, match="outside"):
        NoiseModel({"spam.false_negative": 0.6}).scaled(2)
    for bad in (-1.0, math.inf, True, "2"):
        with pytest.raises(FormatError, match="scaled"):
            model.scaled(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"spam.false_postive": 0.1}, "unknown noise key 'spam.false_postive'; did you mean"),
        ({"x": 0.1}, "unknown noise key 'x'; see NoiseModel.KEYS"),
        ({3: 0.1}, "unknown noise key 3"),
        ({"laser.waist": 0.0}, r"laser.waist is 0.0, outside \(0, inf\) um"),
        ({"spam.false_negative": 1.5}, r"outside \[0, 1\] probability"),
        ({"laser.amplitude_sigma": -0.1}, r"outside \[0, inf\) relative"),
        ({"laser.amplitude_sigma": math.nan}, "is nan"),
        ({"laser.amplitude_sigma": "0.1"}, "must be a number, not str"),
        ({"laser.amplitude_sigma": True}, "must be a number, not bool"),
        ({"laser.amplitude_sigma": torch.ones(2)}, "0-d float tensor"),
        ({"laser.amplitude_sigma": torch.tensor(1)}, "0-d float tensor"),
    ],
)
def test_values_are_checked_when_the_model_is_built(values: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        NoiseModel(values)


def test_a_model_by_hand() -> None:
    sigma = torch.tensor(0.02, dtype=torch.float32, requires_grad=True)
    with pytest.raises(
        FormatError, match=r"coherence\.t1_rydberg: T2 and the ramp filter are opt-in"
    ):
        NoiseModel({"coherence.t1_rydberg": 80})
    model = NoiseModel({"laser.amplitude_sigma": sigma, "spam.false_positive": 0})
    assert model.values["laser.amplitude_sigma"].dtype == F64  # type: ignore[union-attr]
    assert model.unused == {}
    assert model.value("laser.waist") == 0.0
    assert model.active("laser.amplitude_sigma")
    assert not model.active("spam.false_positive")
    assert not model.active("laser.waist")
    assert repr(model) == (
        "NoiseModel(laser.amplitude_sigma=0.02, spam.false_positive=0, calibration_id=None)"
    )
    assert repr(NoiseModel.none()) == "NoiseModel(none, calibration_id=None)"
    assert NoiseModel.none().is_empty
    assert NoiseModel.KEYS["laser.waist"].unit == "um"
    with pytest.raises(FormatError, match="calibration_id must be a string"):
        NoiseModel(calibration_id=3)  # type: ignore[arg-type]


def test_only_some_noise_values_take_a_gradient() -> None:
    # A gradient would miss them silently: positions aren't differentiated in Stage 2, and
    # the probabilities pick discrete outcomes.
    for key, value in (
        ("thermal.position_sigma", 0.2),
        ("filling.vacancy_probability", 0.1),
        ("spam.preparation_error", 0.1),
        ("loss.sequence_probability", 0.1),
    ):
        trainable = torch.tensor(value, dtype=F64, requires_grad=True)
        with pytest.raises(FormatError, match=f"{key} can't require grad"):
            NoiseModel({key: trainable})
        assert NoiseModel({key: torch.tensor(value, dtype=F64)}).active(key)  # a constant
    with pytest.raises(FormatError, match="positions aren't differentiated; fix: pass a float"):
        NoiseModel({"thermal.position_sigma": torch.tensor(0.2, requires_grad=True)})
    for key in _noise.DIFFERENTIABLE:
        value = 30.0 if key == "laser.waist" else 0.1
        NoiseModel({key: torch.tensor(value, requires_grad=True)}, calibration_id="lab/1")
    assert set(_noise.READS) >= _noise.DIFFERENTIABLE


def test_a_model_takes_a_mapping_and_any_real_number() -> None:
    for wrong in (["laser.waist"], "laser.waist"):
        with pytest.raises(TypeError, match="takes a mapping of calibration key to value"):
            NoiseModel(wrong)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="include takes group or key names, not int"):
        NoiseModel.from_spec(REF, include=5)  # type: ignore[arg-type]
    model = NoiseModel({"laser.amplitude_sigma": np.float32(0.25)})  # type: ignore[dict-item]
    assert model.values["laser.amplitude_sigma"] == 0.25
    assert model.scaled(np.float32(2.0)).values["laser.amplitude_sigma"] == 0.5  # type: ignore[arg-type]


def test_a_calibration_offset_needs_a_calibration_id() -> None:
    with pytest.raises(FormatError, match=r"drawn once per calibration snapshot.*calibration_id="):
        NoiseModel({"laser.detuning_offset_sigma": 0.5})
    off = NoiseModel({"laser.detuning_offset_sigma": 0.0})  # no offset drawn: no id needed
    assert not off.active("laser.detuning_offset_sigma")
    assert NoiseModel.from_spec(REF).without("spam").calibration_id == REF.calibration.id


def test_local_weight_errors_only_count_with_a_local_detuning() -> None:
    model = NoiseModel({"local.weight_sigma": 0.1})
    assert model.stochastic(has_local=True)
    assert not model.stochastic(has_local=False)


# --- seeds and draws ------------------------------------------------------------------------


def test_child_seeds_and_streams() -> None:
    assert child_seed(7, 0, 1, "noise") == child_seed(7, 0, 1, "noise")
    seeds = {child_seed(7, b, k, s) for b in range(3) for k in range(3) for s in ("noise", "x")}
    assert len(seeds) == 18
    assert all(0 <= s < 2**63 for s in seeds)
    assert torch.equal(uniforms(5, 10), uniforms(5, 10))
    assert torch.equal(uniforms(5, 10)[:4], uniforms(5, 4))  # a fixed layout: prefixes agree
    z = normals(uniforms(11, 200_000))
    assert z.dtype == F64
    assert z.shape == (200_000,)
    assert float(z.mean()) == pytest.approx(0.0, abs=4 / math.sqrt(2e5))
    assert float(z.var()) == pytest.approx(1.0, abs=4 * math.sqrt(2 / 2e5))


CHAIN = np.array([[-7.0, 0.0], [0.0, 0.0], [7.0, 0.0]])


def draws(model: NoiseModel, batch: int = 2, k: int = 3, root: int = 1, **kw: Any) -> Any:
    return draw(
        model, positions=CHAIN, weights=kw.get("weights"), batch=batch, trajectories=k, root=root
    )


def test_a_rows_draws_depend_only_on_the_root_the_row_and_the_trajectory() -> None:
    model = NoiseModel.from_spec(REF)
    big, small = draws(model, batch=3, k=4), draws(model, batch=1, k=2)
    assert big.rows.tolist() == [0] * 4 + [1] * 4 + [2] * 4
    assert big.seeds[:2] == small.seeds
    for name in ("present", "driven", "amplitude", "detuning", "positions"):
        torch.testing.assert_close(getattr(big, name)[:2], getattr(small, name), rtol=0, atol=0)
    other = draws(model, root=2)
    assert not torch.equal(other.amplitude, draws(model).amplitude)


def test_switching_a_mechanism_off_changes_no_other_draw() -> None:
    full = NoiseModel.from_spec(REF)
    a = draws(full, k=50)
    b = draws(full.without("laser.amplitude_sigma", "filling"), k=50)
    torch.testing.assert_close(a.detuning, b.detuning, rtol=0, atol=0)
    torch.testing.assert_close(a.positions, b.positions, rtol=0, atol=0)
    assert b.present is not None
    assert bool((b.present == 1).all())


def test_a_noiseless_model_draws_nothing() -> None:
    d = draws(NoiseModel.none())
    assert (d.present, d.driven, d.amplitude, d.detuning, d.weights, d.positions) == (None,) * 6
    assert len(d.seeds) == 6


def test_the_draws_have_their_statistics() -> None:
    model = NoiseModel(
        {
            "filling.vacancy_probability": 0.2,
            "spam.preparation_error": 0.1,
            "laser.amplitude_sigma": 0.05,
            "laser.detuning_sigma": 0.3,
            "thermal.doppler_sigma": 0.4,
            "thermal.position_sigma": 0.25,
        }
    )
    k = 4000
    d = draws(model, batch=1, k=k)
    sites = k * 3
    assert d.present is not None
    assert d.driven is not None
    empty = float(1 - d.present.mean())
    assert empty == pytest.approx(0.2, abs=4 * math.sqrt(0.2 * 0.8 / sites))
    bad = float(((d.present == 1) & (d.driven == 0)).sum() / d.present.sum())
    assert bad == pytest.approx(0.1, abs=4 * math.sqrt(0.1 * 0.9 / (0.8 * sites)))
    assert bool((d.driven <= d.present).all())
    assert d.amplitude is not None
    assert d.detuning is not None
    assert d.positions is not None
    scale = d.amplitude[:, 0]
    assert float(scale.std()) == pytest.approx(0.05, rel=4 / math.sqrt(2 * k))
    shifts = d.detuning  # global jitter (shared by the atoms) plus Doppler (per atom)
    common = shifts.mean(1)
    assert float(common.std()) == pytest.approx(math.hypot(0.3, 0.4 / math.sqrt(3)), rel=0.1)
    per_atom = shifts - shifts[:, :1]
    assert float(per_atom[:, 1].std()) == pytest.approx(0.4 * math.sqrt(2), rel=0.1)
    moved = d.positions - torch.tensor(CHAIN)
    assert float(moved.std()) == pytest.approx(0.25, rel=4 / math.sqrt(2 * 6 * k))


def test_the_amplitude_factor_never_goes_negative() -> None:
    d = draws(NoiseModel({"laser.amplitude_sigma": 5.0}), k=200)
    assert d.amplitude is not None
    assert float(d.amplitude.min()) == 0.0


def test_the_calibration_offset_is_one_draw_per_snapshot() -> None:
    a = NoiseModel({"laser.detuning_offset_sigma": 1.0}, calibration_id="snap-1")
    b = NoiseModel({"laser.detuning_offset_sigma": 1.0}, calibration_id="snap-2")
    assert not a.stochastic(has_local=False)  # the same in every trajectory and every run
    one, again = draws(a, root=1), draws(a, root=99)
    assert one.detuning is not None
    assert again.detuning is not None
    assert torch.equal(one.detuning, again.detuning)
    assert len(set(one.detuning.flatten().tolist())) == 1
    other = draws(b)
    assert other.detuning is not None
    assert float(other.detuning[0, 0]) != float(one.detuning[0, 0])


def test_crosstalk_reaches_the_neighbours_of_an_addressed_atom() -> None:
    model = NoiseModel({"local.crosstalk": 0.1})
    d = draws(model, k=1, batch=1, weights=np.array([1.0, 0.0, 0.0]))
    assert d.weights is not None
    # Atom 1 is 7 µm from atom 0 (within 1.5 x 7 µm); atom 2 is 14 µm away.
    torch.testing.assert_close(d.weights[0], torch.tensor([1.0, 0.1, 0.0], dtype=F64))
    square = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0], [5.0, 5.0]])
    reach = _noise._neighbours(square, np.array([0.0, 0.0, 0.0, 0.5]))
    # Atom 3 reaches 1 and 2 (5 µm) and 0 (7.07 µm < 7.5 µm), never itself.
    assert reach[3].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert float(reach[:3].sum()) == 0.0
    assert CROSSTALK_REACH == 1.5
    assert _noise._neighbours(np.array([[0.0, 0.0]]), np.array([1.0])).shape == (1, 1)


def test_local_weight_errors_are_relative() -> None:
    model = NoiseModel({"local.weight_sigma": 0.1})
    d = draws(model, k=3000, batch=1, weights=np.array([1.0, 0.5, 0.0]))
    assert d.weights is not None
    assert float(d.weights[:, 0].std()) == pytest.approx(0.1, rel=0.1)
    assert float(d.weights[:, 1].std()) == pytest.approx(0.05, rel=0.1)
    assert float(d.weights[:, 2].abs().max()) == 0.0


# --- each mechanism through the emulator (exit criterion 8) -------------------------------------


def test_the_ideal_device_gives_exactly_the_noiseless_answer() -> None:
    program = cq.program(
        cq.Register.chain(2, 6.0),
        lambda p: cq.GlobalDrive(
            cq.pwl([0.0, 0.1, 0.3, 0.4], [0.0, p["omega"], p["omega"], 0.0]),
            cq.constant(0.4, 3.0),
        ),
        {"omega": 9.0},
    )
    ideal = program.to_target("cosmiq-ref-1-ideal")()
    observables = [density(), correlation(), probabilities()]
    noisy = DENSE.run(ideal, observables=observables, noise="device", seed=3)
    clean = DENSE.run(ideal, observables=observables)
    for name in ("density", "correlation", "probabilities"):
        assert torch.equal(noisy.expectations[name], clean.expectations[name])
    assert noisy.report.trajectories == 1
    assert noisy.report.noise_used == ()
    assert noisy.report.calibration_id == "cosmiq-ref-1-ideal/2026-10-31T00:00Z"
    shots = DENSE.run(ideal, shots=20, noise="device", seed=3).shots
    same = DENSE.run(ideal, shots=20, seed=3).shots
    assert shots is not None
    assert same is not None
    assert np.array_equal(shots[0].labels, same[0].labels)


def test_the_readout_map_through_the_emulator() -> None:
    eps, eps2 = 0.05, 0.12
    model = NoiseModel({"spam.false_positive": eps, "spam.false_negative": eps2})
    pair = constant([(-3.0, 0.0), (3.5, 0.0)], 6.0, 0.4, delta=2.0)
    observables = [density(), correlation(), probabilities()]
    ideal = run(pair, None, observables=observables).expectations
    read = run(pair, model, observables=observables)
    assert read.report.trajectories == 1  # nothing per trajectory: exact
    keep = 1 - eps - eps2
    n, c = ideal["density"], ideal["correlation"]
    torch.testing.assert_close(read.expectations["density"], eps + keep * n)
    cross = eps**2 + eps * keep * (n[0, 0] + n[0, 1]) + keep**2 * c[0, 0, 1]
    assert float(read.expectations["correlation"][0, 0, 1]) == pytest.approx(float(cross))
    m = torch.tensor([[1 - eps, eps2], [eps, 1 - eps2]], dtype=F64)
    expected = torch.kron(m, m) @ ideal["probabilities"][0]
    torch.testing.assert_close(read.expectations["probabilities"][0], expected)
    # Shots read through the same map: their frequencies within CLT bounds.
    shots = run(pair, model, shots=4000, seed=5).shots
    assert shots is not None
    labels = shots[0].labels
    index = labels[:, 0].astype(int) * 2 + labels[:, 1]
    frequencies = np.bincount(index, minlength=4) / len(index)
    bound = 4 * np.sqrt(expected.numpy() * (1 - expected.numpy()) / len(index)) + 1e-3
    assert np.all(np.abs(frequencies - expected.numpy()) <= bound)


def test_gaussian_amplitude_noise_averages_rabi_oscillations() -> None:
    # Resonant Rabi with Ω·(1 + sigma·ξ): E[P_r] = (1 - cos(Ωt)·exp(-(sigma·Ωt)²/2)) / 2.
    sigma, omega, t = 0.2, 4 * math.pi, 1.0  # two full cycles: P_r = 0 without noise
    atom = constant([(0.0, 0.0)], omega, t)
    k = 400
    result = run(
        atom,
        NoiseModel({"laser.amplitude_sigma": sigma}),
        observables=[density()],
        trajectories=k,
        seed=11,
    )
    mean = float(result.expectations["density"][0, 0])
    error = float(result.report.standard_error["density"][0, 0])
    exact = (1 - math.cos(omega * t) * math.exp(-((sigma * omega * t) ** 2) / 2)) / 2
    assert exact == pytest.approx(0.479, abs=1e-3)
    assert 0.005 < error < 0.05
    assert abs(mean - exact) < 4 * error
    assert result.report.trajectories == k
    assert result.report.noise_used == ("laser.amplitude_sigma",)


def test_the_beam_profile_follows_the_x_distance_to_the_axis() -> None:
    # Our model: the beam propagates along y, so an atom at x = w sees Ω/e; y doesn't matter.
    w, omega, t = 30.0, 4.0, 0.5
    model = NoiseModel({"laser.waist": w})
    atoms = constant([(w, 0.0), (0.0, 30.0)], omega, t)  # far apart: no interaction to speak of
    n = run(atoms, model, observables=[density()]).expectations["density"][0]
    assert float(n[0]) == pytest.approx(math.sin(omega / math.e * t / 2) ** 2, abs=1e-6)
    assert float(n[1]) == pytest.approx(math.sin(omega * t / 2) ** 2, abs=1e-6)


def test_vacancies_leave_empty_sites_out() -> None:
    p_empty = 0.3
    model = NoiseModel({"filling.vacancy_probability": p_empty})
    # Far apart, a missing neighbour changes nothing: E[n·pre]/E[pre] is the ideal density.
    apart = constant([(-30.0, 0.0), (30.0, 0.0)], 5.0, 0.3)
    ideal = run(apart, None, observables=[density()]).expectations["density"]
    noisy = run(apart, model, observables=[density()], trajectories=40, seed=2)
    torch.testing.assert_close(noisy.expectations["density"], ideal)
    # Blockaded, the neighbour matters: each trajectory is the pair or the lone atom.
    close = constant([(-2.5, 0.0), (2.5, 0.0)], 5.0, 0.3)
    pair = run(close, None, observables=[density()]).expectations["density"][0, 0]
    alone = run(constant([(-2.5, 0.0)], 5.0, 0.3), None, observables=[density()])
    single = alone.expectations["density"][0, 0]
    k = 60
    result = run(close, model, observables=[density()], trajectories=k, seed=4)
    pattern = draw(
        model,
        positions=np.array([[-2.5, 0.0], [2.5, 0.0]]),
        weights=None,
        batch=1,
        trajectories=k,
        root=4,
    )
    assert pattern.present is not None
    with_atom0 = pattern.present[:, 0] == 1
    expected = torch.where(pattern.present[:, 1] == 1, pair, single)[with_atom0].mean()
    assert float(result.expectations["density"][0, 0]) == pytest.approx(float(expected))
    # Shots: pre images empty at the vacancy rate (CLT bound), empty sites read 0.
    shots = run(apart, model, shots=1000, seed=6).shots
    assert shots is not None
    assert shots[0].pre is not None
    empty = 1 - shots[0].pre.mean()
    assert empty == pytest.approx(p_empty, abs=4 * math.sqrt(p_empty * (1 - p_empty) / 2000))
    assert int(shots[0].labels[shots[0].pre == 0].max()) == 0


def test_badly_prepared_atoms_are_not_driven_and_read_ground() -> None:
    model = NoiseModel({"spam.preparation_error": 1.0})
    atoms = constant([(0.0, 0.0), (8.0, 0.0)], 8.0, 0.2)
    result = run(atoms, model, observables=[density()], trajectories=3, seed=1)
    assert result.expectations["density"].tolist() == [[0.0, 0.0]]
    shots = run(atoms, model, shots=10, seed=1).shots
    assert shots is not None
    assert shots[0].pre is not None
    assert shots[0].post is not None
    assert shots[0].labels.max() == 0
    assert shots[0].pre.min() == 1
    assert shots[0].post.min() == 1


def test_loss_at_readout() -> None:
    p_loss = 0.25
    model = NoiseModel({"loss.sequence_probability": p_loss})
    atoms = constant([(0.0, 0.0), (8.0, 0.0)], 8.0, 0.2)
    ideal = run(atoms, None, observables=[density()]).expectations["density"]
    result = run(atoms, model, observables=[density()])
    torch.testing.assert_close(result.expectations["density"], ideal)  # a no-op there
    assert any("no effect on expectation values" in note for note in result.report.notes)
    shots = run(atoms, model, shots=2000, seed=8).shots
    assert shots is not None
    assert shots[0].post is not None
    lost = shots[0].labels == LOST
    assert lost.mean() == pytest.approx(p_loss, abs=4 * math.sqrt(p_loss * (1 - p_loss) / 4000))
    assert shots[0].post[lost].max() == 0
    # The Rydberg fraction among the atoms not lost is the ideal density (CLT bound).
    n = ideal[0].numpy()
    assert np.all(np.abs(shots[0].rydberg_density - n) <= 4 * np.sqrt(n * (1 - n) / 1400))


def test_detuning_noise_and_crosstalk_reach_the_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Problem] = []
    real = _engine.evolve

    def spy(problem: Problem, options: Any = None, gate: Any = STRICT) -> Any:
        seen.append(problem)
        return real(problem, options, gate)

    monkeypatch.setattr(_engine, "evolve", spy)
    model = NoiseModel(
        {"local.crosstalk": 0.1, "laser.detuning_offset_sigma": 0.5}, calibration_id="lab/1"
    )
    chain = constant(
        [(-7.0, 0.0), (0.0, 0.0), (7.0, 0.0)], 0.0, 0.04, delta=1.0, local=([1.0, 0.0, 0.0], -2.0)
    )
    run(chain, model, observables=[density()], dt=0.004)
    (problem,) = seen
    offset = 0.5 * _noise._snapshot_normal(model)
    expected = 1.0 + offset + torch.tensor([1.0, 0.1, 0.0], dtype=F64) * -2.0
    torch.testing.assert_close(problem.detuning[0, 0], expected)
    assert problem.positions.shape == (1, 3, 2)
    jitter = NoiseModel({"thermal.position_sigma": 0.2})
    run(chain, jitter, observables=[density()], trajectories=4, seed=1, dt=0.004)
    assert seen[-1].positions.shape == (4, 3, 2)  # V per trajectory
    assert not seen[-1].positions.requires_grad


def test_seeds_reproduce_and_differ() -> None:
    atoms = constant([(0.0, 0.0), (6.0, 0.0)], 6.0, 0.3)
    model = NoiseModel.from_spec(REF)
    a = run(atoms, model, observables=[density()], trajectories=20, seed=9)
    b = run(atoms, model, observables=[density()], trajectories=20, seed=9)
    c = run(atoms, model, observables=[density()], trajectories=20, seed=10)
    assert torch.equal(a.expectations["density"], b.expectations["density"])
    assert not torch.equal(a.expectations["density"], c.expectations["density"])
    assert a.report.seed == 9
    torch.manual_seed(0)
    drawn = run(atoms, model, observables=[density()], trajectories=2)
    torch.manual_seed(0)
    again = run(atoms, model, observables=[density()], trajectories=2)
    assert drawn.report.seed == again.report.seed is not None
    assert torch.equal(drawn.expectations["density"], again.expectations["density"])
    assert run(atoms, None, observables=[density()]).report.seed is None


def test_noise_gradients_flow_to_the_pulse_and_to_the_sigmas() -> None:
    omega = torch.tensor(5.0, dtype=F64, requires_grad=True)
    sigma = torch.tensor(0.1, dtype=F64, requires_grad=True)
    drive = cq.GlobalDrive(cq.constant(0.3, omega), cq.constant(0.3, 0.0))
    atom = cq.Schedule.from_drive(cq.Register([(0.0, 0.0)]), cq.Drive(drive))
    model = NoiseModel({"laser.amplitude_sigma": sigma, "spam.false_negative": 0.1})
    result = run(atom, model, observables=[density()], trajectories=8, seed=3)
    value = result.expectations["density"].sum()
    grads = torch.autograd.grad(value, [omega, sigma])
    # Against a finite difference at the same draws (reparameterised: ξ fixed).
    h = 1e-6
    for i, (name, base) in enumerate((("omega", 5.0), ("sigma", 0.1))):
        values = []
        for step in (h, -h):
            o = torch.tensor(base + step if name == "omega" else 5.0, dtype=F64)
            s = torch.tensor(base + step if name == "sigma" else 0.1, dtype=F64)
            d = cq.GlobalDrive(cq.constant(0.3, o), cq.constant(0.3, 0.0))
            sch = cq.Schedule.from_drive(cq.Register([(0.0, 0.0)]), cq.Drive(d))
            m = NoiseModel({"laser.amplitude_sigma": s, "spam.false_negative": 0.1})
            r = run(sch, m, observables=[density()], trajectories=8, seed=3)
            values.append(float(r.expectations["density"].sum()))
        assert float(grads[i]) == pytest.approx((values[0] - values[1]) / (2 * h), rel=1e-5)


def test_seeds_reproduce_per_dtype() -> None:
    atoms = constant([(0.0, 0.0), (6.0, 0.0)], 6.0, 0.2)
    model = NoiseModel.from_spec(REF)
    single = Emulator(method="split", precision="single")
    runs = [
        single.run(atoms, spec=REF, noise=model, observables=[density()], trajectories=5, seed=4)
        for _ in range(2)
    ]
    assert runs[0].report.dtype == "complex64"
    assert torch.equal(runs[0].expectations["density"], runs[1].expectations["density"])
    double = run(atoms, model, observables=[density()], trajectories=5, seed=4, dt=0.004)
    # The same draws in either dtype: only the arithmetic differs.
    torch.testing.assert_close(
        runs[0].expectations["density"], double.expectations["density"], atol=1e-4, rtol=0
    )
