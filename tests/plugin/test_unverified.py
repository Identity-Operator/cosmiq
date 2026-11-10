"""The PennyLane devices refuse an unverified emulator (Stage 6c-1, contracts C6, exit 5):
PennyLane results carry no report, so the local device refuses it by name (PL_UNVERIFIED), and
the remote device, whose jobs carry no flag, as every session path does
(`unverified_local_only`)."""

import pytest

qml = pytest.importorskip("pennylane")
pytestmark = pytest.mark.pennylane

import cosmiq as cq  # noqa: E402
from cosmiq._errors import FormatRefusal  # noqa: E402
from cosmiq.pennylane import EmulatorDevice, RemoteDevice  # noqa: E402
from cosmiq.remote import RemoteError, local  # noqa: E402


def test_the_local_device_refuses_it_by_name() -> None:
    for make in (
        lambda e: EmulatorDevice(2, emulator=e),
        lambda e: qml.device("cosmiq.emulator", wires=2, emulator=e),
    ):
        with pytest.raises(cq.FormatError) as info:
            make(cq.Emulator(unverified="a study"))
        assert isinstance(info.value, FormatRefusal)
        assert info.value.codes == ("PL_UNVERIFIED",)
        assert str(info.value) == (
            "[PL_UNVERIFIED] an unverified Emulator isn't taken here: PennyLane results carry "
            "no report; use Emulator.run"
        )
    assert EmulatorDevice(2, emulator=cq.Emulator()).emulator.unverified is None


def test_the_remote_device_refuses_it_as_a_session_would() -> None:
    with pytest.raises(RemoteError) as info:
        RemoteDevice(2, session=local(), emulator=cq.Emulator(unverified="a study"))
    assert info.value.code == "unverified_local_only"
    with pytest.raises(TypeError, match=r"emulator must be a cq\.Emulator"):
        RemoteDevice(2, session=local(), emulator="not one")  # type: ignore[arg-type]
