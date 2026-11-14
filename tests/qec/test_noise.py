"""The QEC noise model and exit Q5: `noise_from_device`'s mapping, key by key (Stage 8.4)."""

import math

import pytest

pytest.importorskip("stim")
pytest.importorskip("networkx")

import cosmiq as cq  # noqa: E402
from cosmiq import qec  # noqa: E402
from cosmiq._errors import Refused  # noqa: E402

pytestmark = pytest.mark.qec


def test_the_rates_default_to_p() -> None:
    noise = qec.Noise(1e-3)
    assert (noise.p, noise.p_loss, noise.p_measure, noise.p_reset, noise.p_idle) == (
        1e-3,
        0.0,
        1e-3,
        1e-3,
        1e-3,
    )
    assert qec.Noise(1e-3, 0.01, p_measure=0.02).p_measure == 0.02
    assert qec.Noise(0, 0).p_loss == 0.0 and isinstance(qec.Noise(0, 0).p, float)


@pytest.mark.parametrize("bad", [True, "0.1", None])
def test_a_rate_must_be_a_number(bad: object) -> None:
    with pytest.raises(TypeError, match="Noise.p must be a number"):
        qec.Noise(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [-1e-3, 0.5, 1.0, math.nan, math.inf])
def test_a_rate_must_be_a_probability_below_one_half(bad: float) -> None:
    with pytest.raises(ValueError, match=r"Noise.p_loss must be a probability in \[0, 0.5\)"):
        qec.Noise(1e-3, bad)


# --- exit Q5: the device map, key by key -----------------------------------------------------


def expected(device: str) -> dict[str, float]:
    """Each mapped key's value, read from its source by hand."""
    profile = cq.digital.profile(device)
    values = cq.devices.get(device).calibration.values

    def cal(key: str) -> float:
        return float(values[key].value) if key in values else 0.0

    return {
        "p": profile.depol_cz,
        "p_idle": profile.depol_1q_local,
        "p_measure": (cal("spam.false_positive") + cal("spam.false_negative")) / 2,
        "p_reset": cal("spam.preparation_error"),
        "p_loss": cal("loss.sequence_probability"),
    }


@pytest.mark.parametrize("device", ["cosmiq-ref-1", "cosmiq-ref-1-ideal"])
def test_q5_every_mapped_key_is_its_source(device: str) -> None:
    noise = qec.noise_from_device(device)
    want = expected(device)
    assert {name for name, _, _ in qec.DEVICE_MAPPING} == set(want)
    for name, source, how in qec.DEVICE_MAPPING:
        assert getattr(noise, name) == want[name], name
        assert source and how
    assert noise.sources == tuple((name, source) for name, source, _ in qec.DEVICE_MAPPING)


def test_q5_cosmiq_ref_1s_numbers() -> None:
    noise = qec.noise_from_device("cosmiq-ref-1")
    assert (noise.p, noise.p_idle, noise.p_reset, noise.p_loss) == (0.005, 0.001, 0.005, 0.005)
    assert noise.p_measure == pytest.approx(0.04, abs=1e-15)
    ideal = qec.noise_from_device("cosmiq-ref-1-ideal")
    assert (ideal.p, ideal.p_loss, ideal.p_measure, ideal.p_reset, ideal.p_idle) == (0,) * 5


def test_the_loss_mapping_is_named_a_modelling_choice() -> None:
    how = dict((name, how) for name, _, how in qec.DEVICE_MAPPING)
    assert "modelling choice, not the device's QEC performance" in how["p_loss"]


def test_a_device_without_a_digital_profile_is_refused() -> None:
    with pytest.raises(Refused) as caught:
        qec.noise_from_device("cosmiq-ref-1-future")
    assert caught.value.codes == ("DIGITAL_DEVICE",)
