"""The digital profiles (contracts 8.1a Scope): their contents, their checks, and the
`DIGITAL_DEVICE` refusal (A8)."""

import copy
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import pytest

import cosmiq as cq
from cosmiq._errors import CapabilityRefusal
from cosmiq.digital import DigitalProfile, profile
from cosmiq.digital._profile import RATES, load, parse

DATA = Path(cq.__file__).resolve().parent / "digital" / "data"


def document(name: str = "cosmiq-ref-1") -> dict[str, Any]:
    data: dict[str, Any] = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    return data


def test_the_bundled_profiles() -> None:
    ref = profile("cosmiq-ref-1")
    assert isinstance(ref, DigitalProfile)
    assert (ref.device, ref.profile_version) == ("cosmiq-ref-1", "1.0.0")
    assert ref.cz_range_um == 6.0
    assert ref.spectator_range_um == 8.0
    assert ref.rabi_global == 2 * math.pi
    assert ref.rabi_local == math.pi
    assert ref.rz_rate == 2 * math.pi
    assert (ref.t_cz, ref.t_readout) == (0.25, 500.0)
    assert ref.depol_cz == 0.005
    assert ref.loss_sequence == 0.005
    # the loss is the device's D44 snapshot value, as its source says
    device = cq.devices.get("cosmiq-ref-1").calibration.values["loss.sequence_probability"]
    assert device.value == ref.loss_sequence
    assert "loss.sequence_probability" in ref.sources["rates.loss_sequence"]
    ideal = profile("cosmiq-ref-1-ideal")
    assert all(getattr(ideal, name) == 0.0 for name in RATES)
    assert all(getattr(ref, name) > 0.0 for name in RATES)
    assert ideal.cz_range_um == ref.cz_range_um
    assert ideal.t_cz == ref.t_cz


def test_every_number_cites_a_source_or_says_it_is_a_design_choice() -> None:
    for name in ("cosmiq-ref-1", "cosmiq-ref-1-ideal"):
        sources = profile(name).sources
        assert len(sources) == 16
        for key, text in sources.items():
            assert "a design choice" in text or "every rate is 0" in text, key
    assert "Evered et al." in profile("cosmiq-ref-1").sources["rates.depol_cz"]


def test_the_profile_is_frozen_and_shared() -> None:
    ref = profile("cosmiq-ref-1")
    assert load("cosmiq-ref-1") is ref
    with pytest.raises(dataclasses.FrozenInstanceError):
        ref.depol_cz = 1.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        ref.sources["rates.depol_cz"] = "x"  # type: ignore[index]


@pytest.mark.parametrize("device", ["cosmiq-ref-1-future", "nope", 3, None])
def test_a_device_with_no_profile_is_refused(device: Any) -> None:
    with pytest.raises(CapabilityRefusal) as caught:
        load(device)
    assert caught.value.codes == ("DIGITAL_DEVICE",)
    assert "cosmiq-ref-1, cosmiq-ref-1-ideal" in str(caught.value)
    assert "fix: device='cosmiq-ref-1'" in str(caught.value)


def test_the_digital_path_is_a_lazy_subpackage() -> None:
    assert "digital" in cq._LAZY
    assert "qiskit" in cq._LAZY
    assert cq.__getattr__("digital") is cq.digital


def test_the_files_parse_back_to_the_profile() -> None:
    assert parse(document()) == profile("cosmiq-ref-1")


def broken(path: tuple[str, ...], value: Any) -> dict[str, Any]:
    data = copy.deepcopy(document())
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


@pytest.mark.parametrize(
    ("path", "value", "words"),
    [
        (("extra",), 1, "exactly the keys"),
        (("gates",), KeyError, "exactly the keys"),
        (("gates",), [], "exactly the keys"),
        (("profile_format",), "x", "profile_format must be"),
        (("device",), "", "device must be a non-empty string"),
        (("profile_version",), 1, "profile_version must be"),
        (("gates", "cz_range_um"), 0.0, "must be positive"),
        (("gates", "cz_range_um"), True, "finite number"),
        (("gates", "cz_range_um"), "6", "finite number"),
        (("timing", "t_cz"), float("inf"), "finite number"),
        (("rates", "depol_cz"), -0.1, "must be >= 0"),
        (("rates", "depol_cz"), 1.5, "a probability, at most 1"),
        (("rates", "idle_dephasing"), KeyError, "exactly the keys"),
        (("sources", "rates.depol_cz"), KeyError, "exactly the keys"),
        (("sources", "rates.depol_cz"), "", "non-empty string"),
    ],
)
def test_a_broken_profile_is_named(path: tuple[str, ...], value: Any, words: str) -> None:
    with pytest.raises(ValueError, match=words):
        parse(broken(path, value))


def test_rates_that_may_be_zero_or_large() -> None:
    data = broken(("rates", "idle_dephasing"), 5.0)  # 1/T2 isn't a probability
    data["gates"]["spectator_range_um"] = 0.0
    assert parse(data).idle_dephasing == 5.0
