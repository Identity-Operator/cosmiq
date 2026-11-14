"""The memory experiment, exit Q6 (reproducibility) and exit Q7 (the plug-ins) (Stage 8.4)."""

import math
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("networkx")
pytestmark = pytest.mark.qec

import cosmiq as cq  # noqa: E402
from cosmiq import qec  # noqa: E402
from cosmiq.qec import _codes, _decode  # noqa: E402
from cosmiq.qec._erasure import with_erasure  # noqa: E402
from qec._hand import HandRepetition  # noqa: E402
from qec._reference import ExhaustiveDecoder  # noqa: E402


def test_qec_is_a_lazy_subpackage() -> None:
    assert "qec" in cq._LAZY
    assert cq.__getattr__("qec") is cq.qec is qec


def test_a_memory_experiment_reports_its_rate_and_heralds() -> None:
    noise = qec.Noise(2e-3, 0.02)
    r = qec.memory_experiment("surface", d=3, noise=noise, shots=300, seed=1)
    assert (r.code, r.distance, r.noise, r.decoder, r.shots, r.seed) == (
        "surface",
        3,
        noise,
        "loss_aware",
        300,
        1,
    )
    assert r.logical_error_rate == pytest.approx(float(r.failures.mean()))
    rate = r.logical_error_rate
    assert r.sigma == pytest.approx(math.sqrt(rate * (1 - rate) / 300))
    assert r.heralds_per_shot == pytest.approx(float(r.samples.erased.sum(axis=1).mean()))
    assert r.heralds_per_shot > 0
    assert r.predictions.shape == r.samples.observables.shape == (300, 1)
    blind = qec.memory_experiment("surface", 3, noise, 300, decoder="loss_blind", seed=1)
    assert np.array_equal(blind.samples.detectors, r.samples.detectors)


def test_a_memory_experiment_checks_its_arguments() -> None:
    with pytest.raises(TypeError, match=r"noise must be a qec\.Noise"):
        qec.memory_experiment("surface", 3, 1e-3, 10)  # type: ignore[arg-type]
    for shots in (0, True, 1.5):
        with pytest.raises(ValueError, match="shots must be a positive integer"):
            qec.memory_experiment("surface", 3, qec.Noise(1e-3), shots)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no decoder 'pymatching'"):
        qec.memory_experiment("surface", 3, qec.Noise(1e-3), 10, decoder="pymatching")


# --- exit Q6: the same seed, the same events and decisions --------------------------------------


@pytest.mark.parametrize(("code", "d"), [("surface", 3), ("repetition", 5)])
def test_q6_the_same_seed_gives_the_same_events_and_decisions(code: str, d: int) -> None:
    noise = qec.Noise(2e-3, 0.02)
    a = qec.memory_experiment(code, d, noise, 200, seed=84_600)
    b = qec.memory_experiment(code, d, noise, 200, seed=84_600)
    for name in ("detectors", "observables", "erased"):
        assert np.array_equal(getattr(a.samples, name), getattr(b.samples, name)), name
    assert np.array_equal(a.predictions, b.predictions)
    assert a.logical_error_rate == b.logical_error_rate
    other = qec.memory_experiment(code, d, noise, 200, seed=84_601)
    assert not np.array_equal(a.samples.detectors, other.samples.detectors)


# --- exit Q7: the plug-ins --------------------------------------------------------------------


@pytest.fixture
def registries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_codes, "_CODES", dict(_codes._CODES))
    monkeypatch.setattr(_decode, "_DECODERS", dict(_decode._DECODERS))
    qec.register_code("hand-repetition", HandRepetition)
    qec.register_decoder("exhaustive", ExhaustiveDecoder)


@pytest.mark.usefixtures("registries")
@pytest.mark.parametrize(
    ("code", "decoder"),
    [
        ("hand-repetition", "exhaustive"),
        ("hand-repetition", "loss_aware"),
        ("surface", "exhaustive"),
    ],
)
def test_q7_plug_ins_run_as_when_called_directly(code: str, decoder: str) -> None:
    noise = qec.Noise(2e-3, 0.02)
    r = qec.memory_experiment(code, 3, noise, 400, decoder=decoder, seed=84_700)
    made = HandRepetition(3) if code == "hand-repetition" else qec.code(code, 3)
    circuit = made.circuit(noise, 3)
    erasures = made.erasure_locations()
    samples = qec.sample(circuit, erasures, 400, seed=84_700)
    direct = ExhaustiveDecoder() if decoder == "exhaustive" else qec.MatchingDecoder(True)
    predictions = direct.decode(qec.Problem(circuit, erasures), samples.detectors, samples.erased)
    assert np.array_equal(r.samples.detectors, samples.detectors)
    assert np.array_equal(r.samples.erased, samples.erased)
    assert np.array_equal(r.predictions, predictions)
    failures = np.any(predictions != samples.observables, axis=1)
    assert r.logical_error_rate == float(failures.mean())
    assert r.samples.erased.any()


@pytest.mark.usefixtures("registries")
def test_q7_the_hand_built_code_matches_stims_repetition_code() -> None:
    """The hand-built circuit has Stim's repetition code's detectors and error mechanisms (its
    noise sits in other places, so only the shape is compared)."""
    hand = HandRepetition(3).circuit(qec.Noise(1e-3, 0.01), 3)
    stims = qec.code("repetition", 3).circuit(qec.Noise(1e-3, 0.01), 3)
    assert hand.num_detectors == stims.num_detectors
    assert hand.num_measurements == stims.num_measurements
    assert len(HandRepetition(3).erasure_locations()) == len(
        qec.code("repetition", 3).erasure_locations()
    )
    hand_graph = qec.decoding_graph(hand, HandRepetition(3).erasure_locations())
    assert all(edges for edges in hand_graph.erasure_edges)
    r = qec.memory_experiment("hand-repetition", 3, qec.Noise(1e-3, 0.01), 200, seed=1)
    assert r.distance == 3


class ColorCode:
    """Stim's `color_code:memory_xyz` at d = 3, with our erasures: an error model that isn't
    graphlike (audit M1), so no matching graph can be built for it."""

    distance = 3

    def circuit(self, noise: qec.Noise, rounds: int) -> Any:
        base = stim.Circuit.generated(
            "color_code:memory_xyz",
            distance=3,
            rounds=rounds,
            after_clifford_depolarization=noise.p,
            before_measure_flip_probability=noise.p_measure or 0.0,
        )
        return with_erasure(base, noise.p_loss, rounds)[0]

    def erasure_locations(self) -> tuple[qec.Erasure, ...]:
        base = stim.Circuit.generated("color_code:memory_xyz", distance=3, rounds=3)
        return with_erasure(base, 0.0, 3)[1]


class Zero:
    """A trivial decoder: it predicts no flip, after reading the problem's undecomposed model
    and its erasure map (the neutral seam)."""

    seen: ClassVar[list[int]] = []

    def decode(
        self, problem: qec.Problem, detectors: npt.NDArray[np.bool_], erased: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.bool_]:
        assert problem.dem.num_detectors == detectors.shape[1]
        assert len(problem.erasure_map) == erased.shape[1]
        Zero.seen.append(sum(len(problem.erased_mechanisms(row)) for row in erased))
        return np.zeros((detectors.shape[0], problem.num_observables), dtype=bool)

    def weight(
        self, problem: qec.Problem, detectors: npt.NDArray[np.bool_], erased: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.float64]:
        return np.zeros(detectors.shape[0])


@pytest.mark.usefixtures("registries")
def test_q7_a_code_that_isnt_graphlike_runs_through_the_seam() -> None:
    qec.register_code("color", lambda d: ColorCode())
    qec.register_decoder("zero", Zero)
    Zero.seen.clear()
    noise = qec.Noise(1e-3, 0.02)
    r = qec.memory_experiment("color", 3, noise, 300, decoder="zero", seed=84_701)
    code = ColorCode()
    circuit = code.circuit(noise, 3)
    erasures = code.erasure_locations()
    samples = qec.sample(circuit, erasures, 300, seed=84_701)
    problem = qec.Problem(circuit, erasures)
    predictions = Zero().decode(problem, samples.detectors, samples.erased)
    assert np.array_equal(r.samples.detectors, samples.detectors)
    assert np.array_equal(r.predictions, predictions)
    assert r.logical_error_rate == float(np.any(samples.observables, axis=1).mean())
    assert erasures
    assert Zero.seen[0] == Zero.seen[1] > 0
    # Every erasure location's mechanisms are known; some flip three or more detectors.
    assert all(problem.erasure_map)
    assert any(len(dets) > 2 for mechanisms in problem.erasure_map for dets, _ in mechanisms)
