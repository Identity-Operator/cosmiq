"""Exit A12, cross-version (contracts 8.1a, M5): the digital path leaves cosmiq-ref-1 at
capabilities 2.0.0. The device file and its schema are byte for byte a930bf6's, and an analog job
built by this branch passes the box's version check against a spec stamped 2.0.0."""

import hashlib
from pathlib import Path

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.remote._execute import device_for, schedule_data, validated
from remote._helpers import job

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = {
    "src/cosmiq/devices/data/cosmiq-ref-1.json": (
        "c581342aae572abc90933259b9276520156c7c9f21e435d7831c6b7b7ec9c633"
    ),
    "schemas/device-1.json": "2a95b79b6e58ba0252834769ba6723614bb44a303733e6c1e758978e1ecd8f2e",
}
"""sha256 at a930bf6 (`git show a930bf6:<path> | shasum -a 256`)."""


def test_a12_the_device_file_and_schema_are_99acc36s() -> None:
    for path, digest in GOLDEN.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    installed = Path(cq.__file__).resolve().parent / "devices" / "data" / "cosmiq-ref-1.json"
    digest = GOLDEN["src/cosmiq/devices/data/cosmiq-ref-1.json"]
    assert hashlib.sha256(installed.read_bytes()).hexdigest() == digest


def test_a12_an_analog_job_from_this_branch_passes_the_version_check() -> None:
    spec = get("cosmiq-ref-1")
    assert spec.device.capabilities_version == "2.0.0"
    for document in (job(), job(spec=spec)):  # the bundled spec, and the spec sent with it
        checked = validated(document)
        assert checked.payload.schedule is not None
        data = schedule_data(checked.payload.schedule)
        assert (data.device, data.capabilities_version) == ("cosmiq-ref-1", "2.0.0")
        assert device_for(checked, data).device.capabilities_version == "2.0.0"
