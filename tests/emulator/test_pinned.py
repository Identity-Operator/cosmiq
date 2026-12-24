"""`noise="device"` and noiseless runs are bitwise what they were before Stage 5a (D58, exit 2):
the values of `_pinned.runs()` (densities, correlations, standard errors, shots, a gradient
through the device noise) were computed on main at cfea9ec, before any change, on each pinned
environment. Elsewhere (another torch, another machine, another CPU vendor) the shots must
still match exactly and the floats within 1e-12. The Linux AMD block was re-pinned for the Rust
engine (rust-core); `V020` keeps 0.2.0's, which every environment is compared with."""

import math

import pytest

from emulator import _pinned

NOT_REPINNED = {
    "darwin-x86_64-torch2.2.2": "not re-pinned for 0.2.0: method='auto' now runs dense at N <= 4 "
    "(B2), which moves these floats, and there is no macOS box to regenerate them (no compute "
    "on the Macs); 0.2.0 is pinned bitwise on Linux (torch 2.14.1, AMD) only",
}
"""Pinned environments whose block predates 0.2.0: the bitwise test skips there; the
same-shots test still compares their shots."""
PINNED = {
    # Not re-pinned for 0.2.0 (NOT_REPINNED): cosmiq 0.1's values.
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
    # Re-pinned for the Rust engine (rust-core): method="auto" runs these N <= 4 runs on dense,
    # which the engine now runs with its own eigensolver; the shots are unchanged and the floats
    # within 1e-12 of 0.2.0's pins (V020, checked below).
    "linux-x86_64-AuthenticAMD-torch2.14.1": {
        "noiseless.density": "a821c7ecb6562c106bcbf77a",
        "noiseless.correlation": "52dec429efbe29c1870bd1f0",
        "noiseless.density[0]": "0x1.790617e79dc9ap-3",
        "noiseless.shots": "c86b5913fc6b6d3d9b733e44",
        "device.density": "4412bd5bb19420a375c3922a",
        "device.correlation": "152fcd61e573c13f8b7cd252",
        "device.stderr": "8470da3687e005efe969a56a",
        "device.density[1]": "0x1.507697e2abdebp-3",
        "device.labels": "7a4b3aa5f4982bd8880bf52d",
        "device.pre": "5bf90435cd45d0475cbb0ace",
        "device.post": "9429cf80198342e1db90853b",
        "samples_only.labels": "8edd0b8ab76596a9eea0bea2",
        "device.gradient": "967b6cc30ae15925ae2a5ab0",
        "device.gradient[0]": "0x1.3a5613dc00070p-6",
    },
}
V020: dict[str, str] = {
    "noiseless.density": "a6181325a0cba9f039cb3153",
    "noiseless.correlation": "301b2ea3ff19e54ebd3147cd",
    "noiseless.density[0]": "0x1.790617e79dc51p-3",
    "noiseless.shots": "c86b5913fc6b6d3d9b733e44",
    "device.density": "4e49f119ffa12e25aec22f95",
    "device.correlation": "120fbf5afa78a577695bc6f3",
    "device.stderr": "468b83ba85e7282e9a226e60",
    "device.density[1]": "0x1.507697e2abdcdp-3",
    "device.labels": "7a4b3aa5f4982bd8880bf52d",
    "device.pre": "5bf90435cd45d0475cbb0ace",
    "device.post": "9429cf80198342e1db90853b",
    "samples_only.labels": "8edd0b8ab76596a9eea0bea2",
    "device.gradient": "0571aa4e53097035fbbb4fae",
    "device.gradient[0]": "0x1.3a5613dc00098p-6",
}
"""0.2.0's values on linux-x86_64-AuthenticAMD-torch2.14.1, before the engine ran dense: every
environment's shots equal them, and its floats are within 1e-12 of them."""
SHOTS = ("noiseless.shots", "device.labels", "device.pre", "device.post", "samples_only.labels")
FLOATS = ("noiseless.density[0]", "device.density[1]", "device.gradient[0]")


@pytest.fixture(scope="module")
def found() -> dict[str, str]:
    return _pinned.runs()


@pytest.mark.skipif(
    _pinned.environment() in NOT_REPINNED,
    reason=NOT_REPINNED.get(_pinned.environment(), ""),
)
def test_device_and_noiseless_runs_are_bitwise_unchanged(found: dict[str, str]) -> None:
    pinned = PINNED.get(_pinned.environment())
    if pinned is not None:
        assert found == pinned
    reference = V020
    for key in SHOTS:  # discrete: the same on any machine
        assert found[key] == reference[key], key
    for key in FLOATS:
        assert math.isclose(
            float.fromhex(found[key]), float.fromhex(reference[key]), rel_tol=1e-12
        ), key


def test_every_environment_pins_the_same_shots() -> None:
    first, second = PINNED.values()
    assert all(first[key] == second[key] for key in SHOTS)
