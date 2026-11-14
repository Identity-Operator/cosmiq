"""The QEC noise model and exit Q5: `noise_from_device`'s mapping, key by key (Stage 8.4)."""

import math

import pytest

pytest.importorskip("stim")
pytest.importorskip("networkx")

import cosmiq as cq
from cosmiq import qec
from cosmiq._errors import Refused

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
    assert qec.Noise(0, 0).p_loss == 0.0
    assert isinstance(qec.Noise(0, 0).p, float)


@pytest.mark.parametrize("bad", [True, "0.1", None])
def test_a_rate_must_be_a_number(bad: object) -> None:
    with pytest.raises(TypeError, match=r"Noise\.p must be a number"):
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

    return {
        "p": profile.depol_cz,
        "p_idle": profile.depol_1q_local,
        "p_measure": (profile.spam_false_01 + profile.spam_false_10) / 2,
        "p_reset": float(values["spam.preparation_error"].value),
        "p_loss": float(values["loss.sequence_probability"].value),
    }


def test_q5_every_mapped_key_is_its_source() -> None:
    noise = qec.noise_from_device("cosmiq-ref-1")
    want = expected("cosmiq-ref-1")
    assert {name for name, _, _ in qec.DEVICE_MAPPING} == set(want)
    for name, source, how in qec.DEVICE_MAPPING:
        assert getattr(noise, name) == want[name], name
        assert source
        assert how
    assert noise.sources == tuple((name, source) for name, source, _ in qec.DEVICE_MAPPING)


def test_q5_cosmiq_ref_1s_numbers() -> None:
    noise = qec.noise_from_device("cosmiq-ref-1")
    assert (noise.p, noise.p_idle, noise.p_reset, noise.p_loss) == (0.005, 0.001, 0.005, 0.005)
    # The readout is the digital profile's (a QEC circuit is digital), not the analog SPAM.
    assert noise.p_measure == pytest.approx(0.0075, abs=1e-15)
    how = dict((name, how) for name, _, how in qec.DEVICE_MAPPING)
    assert "digital profile's" in how["p_measure"]


def test_a_missing_calibration_key_is_refused_by_name() -> None:
    with pytest.raises(Refused) as caught:
        qec.noise_from_device("cosmiq-ref-1-ideal")  # it carries no calibration at all
    assert caught.value.codes == ("QEC_CALIBRATION",)
    assert "no calibration value spam.preparation_error" in str(caught.value)
    assert "never taken as 0" in str(caught.value)


def test_the_loss_mapping_is_named_a_modelling_choice() -> None:
    how = dict((name, how) for name, _, how in qec.DEVICE_MAPPING)
    assert "modelling choice, not the device's QEC performance" in how["p_loss"]


def test_a_device_without_a_digital_profile_is_refused() -> None:
    with pytest.raises(Refused) as caught:
        qec.noise_from_device("cosmiq-ref-1-future")
    assert caught.value.codes == ("DIGITAL_DEVICE",)
