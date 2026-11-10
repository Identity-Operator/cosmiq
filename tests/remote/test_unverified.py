"""Device paths refuse an unverified emulator (Stage 6c-1, contracts C6, exit 5): a job carries
no `unverified=` and its results no provenance, so every session path refuses it by name
(`RemoteError`, code `unverified_local_only`) instead of running it strict without a word; a
vQPU session takes no `emulator=` at all; and the job paths can't even spell the flag."""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.emulator import Emulator, density
from cosmiq.remote import RemoteError, _build, _http, local, session

from ._fake import KEY, FakeSite
from ._helpers import request
from ._problems import make

SRC = Path(cq.__file__).resolve().parent
UNVERIFIED = "unverified_local_only"


def small() -> cq.Schedule:
    with torch.no_grad():
        built: cq.Schedule = make(2)()
    return built


def test_every_session_path_refuses_an_unverified_emulator() -> None:
    hatch = Emulator(unverified="a study")
    blockade = Emulator(space="blockade", unverified="a study")
    box = local()

    def assign() -> None:
        box.emulator = hatch

    attempts: list[Callable[[], object]] = [
        lambda: local(emulator=hatch),
        assign,
        lambda: box.run(small(), emulator=hatch),
        lambda: box.submit(small(), emulator=hatch),
        lambda: request(emulator=hatch),
        lambda: request(target="emu:gpu", emulator=hatch),
        lambda: _build.emulator_options(hatch, "emu:cpu"),
    ]
    for attempt in attempts:
        with pytest.raises(
            RemoteError, match=r"^an Emulator with unverified='a study' runs only"
        ) as info:
            attempt()
        assert info.value.code == UNVERIFIED
        assert "fix: run that Emulator here" in str(info.value)
    with pytest.raises(RemoteError) as both:  # unverified= is named first (audit m7)
        local(emulator=blockade)
    assert both.value.code == UNVERIFIED
    with pytest.raises(RemoteError) as strict:  # a strict blockade emulator: its own refusal
        local(emulator=Emulator(space="blockade"))
    assert strict.value.code == "blockade_local_only"
    assert box.emulator.unverified is None  # the refused emulator wasn't kept
    assert box.run(small(), observables=[density()]).expectations["density"].shape == (1, 2)


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeSite]:
    monkeypatch.setattr(_http, "_sleep", lambda seconds: None)
    monkeypatch.setenv("COSMIQ_INSECURE_HTTP_FOR_TESTS", "1")
    monkeypatch.delenv("COSMIQ_API_KEY", raising=False)
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    with FakeSite() as fake:
        yield fake


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_remote_and_a_vqpu_session_refuse_it(site: FakeSite) -> None:
    """A remote session's emulator (the vQPU's handle is a `RemoteSession` like an emu:*
    one), and a vQPU run's `emulator=` (refused as before, whatever the emulator)."""
    handle = session("vqpu:cosmiq-ref-1", api_key=KEY, url=site.url)
    with pytest.raises(RemoteError) as info:
        handle.emulator = Emulator(unverified="a study")
    assert info.value.code == UNVERIFIED
    with pytest.raises(FormatError, match="emulator= isn't taken by a vQPU run"):
        handle.run(small(), shots=5, emulator=Emulator(unverified="a study"))
    assert site.requests == []


def test_the_job_paths_cant_carry_the_flag() -> None:
    """execute() and the internal emulators build their own from job options: strict by
    construction, and the job format has no field for the flag (contracts C6)."""
    paths = [SRC / "formats" / "_jobs.py", SRC / "remote" / "_execute.py"]
    paths += sorted((SRC.parent.parent / "schemas").rglob("*"))
    checked = 0
    for path in paths:
        if path.is_file():
            assert "unverified" not in path.read_text(encoding="utf-8"), path
            checked += 1
    assert checked >= 3
