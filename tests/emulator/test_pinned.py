"""`noise="device"` and noiseless runs are bitwise what they were before Stage 5a (D58, exit 2):
the values of `_pinned.runs()` (densities, correlations, standard errors, shots, a gradient
through the device noise) were computed on main at cfea9ec, before any change, on each pinned
environment. Elsewhere (another torch, another machine, another CPU vendor) the shots must
still match exactly and the floats within 1e-12."""

import math

import pytest

from emulator import _pinned

PINNED = {
    "darwin-x86_64-torch2.2.2": {
        "noiseless.density": "7f49e5e6e23c765dc737df66",
        "noiseless.correlation": "16112ecc9d1f4764bd8a3600",
        "noiseless.density[0]": "0x1.790616b7c5ab3p-3",
        "noiseless.shots": "c86b5913fc6b6d3d9b733e44",
        "device.density": "f82bbf688ec27c7c1c236ef5",
        "device.correlation": "f932aa89f5fe38daf02203ee",
        "device.stderr": "c7221b973298af0b8f88cfa3",
        "device.density[1]": "0x1.5076973d82a9ep-3",
        "device.labels": "7a4b3aa5f4982bd8880bf52d",
        "device.pre": "5bf90435cd45d0475cbb0ace",
        "device.post": "9429cf80198342e1db90853b",
        "samples_only.labels": "8edd0b8ab76596a9eea0bea2",
        "device.gradient": "43a0a80490c4060bcd64112a",
        "device.gradient[0]": "0x1.3a5613c5e9dacp-6",
    },
    "linux-x86_64-AuthenticAMD-torch2.14.1": {
        "noiseless.density": "9bc4842b1ecdeba498436e99",
        "noiseless.correlation": "0702270265a15c80ccd6d32f",
        "noiseless.density[0]": "0x1.790616b7c5ab1p-3",
        "noiseless.shots": "c86b5913fc6b6d3d9b733e44",
        "device.density": "07c3a3b157b4c38312afa7ef",
        "device.correlation": "34748273f2479f20af3520cc",
        "device.stderr": "6bfa7cfda0433700c750f432",
        "device.density[1]": "0x1.5076973d82ab6p-3",
        "device.labels": "7a4b3aa5f4982bd8880bf52d",
        "device.pre": "5bf90435cd45d0475cbb0ace",
        "device.post": "9429cf80198342e1db90853b",
        "samples_only.labels": "8edd0b8ab76596a9eea0bea2",
        "device.gradient": "87cf860c52227e0a6d2ac8e3",
        "device.gradient[0]": "0x1.3a5613c5e9dd4p-6",
    },
}
SHOTS = ("noiseless.shots", "device.labels", "device.pre", "device.post", "samples_only.labels")
FLOATS = ("noiseless.density[0]", "device.density[1]", "device.gradient[0]")


@pytest.fixture(scope="module")
def found() -> dict[str, str]:
    return _pinned.runs()


def test_device_and_noiseless_runs_are_bitwise_unchanged(found: dict[str, str]) -> None:
    pinned = PINNED.get(_pinned.environment())
    if pinned is not None:
        assert found == pinned
        return
    reference = PINNED["linux-x86_64-AuthenticAMD-torch2.14.1"]
    for key in SHOTS:  # discrete: the same on any machine
        assert found[key] == reference[key], key
    for key in FLOATS:
        assert math.isclose(
            float.fromhex(found[key]), float.fromhex(reference[key]), rel_tol=1e-12
        ), key


def test_every_environment_pins_the_same_shots() -> None:
    first, second = PINNED.values()
    assert all(first[key] == second[key] for key in SHOTS)
