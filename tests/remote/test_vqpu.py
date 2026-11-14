"""The virtual QPU (Stage 5a exit 4, contracts §A5-A7): a vQPU job at `execute` with a fixed
lease seed (samples only, D35's readout, every refusal, a change inside one grid cell giving
bitwise the same shots, no seed or internal field in the result, the reports' whitelist);
the job process's `--once` and `--prespawn`; and the client's vQPU session, `/v1/targets`,
receipts and `verify` against the fake site."""

import base64
import copy
import dataclasses
import io
import json
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.devices import discretize, get
from cosmiq.emulator import Emulator, density
from cosmiq.emulator._noise import child_seed
from cosmiq.formats import _canonical, _jobs, _ndarray
from cosmiq.gradients import estimate
from cosmiq.remote import (
    RemoteError,
    RemoteSession,
    TargetStatus,
    _http,
    _vqpu,
    _worker,
    execute,
    local,
    session,
    verify,
)
from cosmiq.remote._build import Request
from cosmiq.remote._decode import decode
from cosmiq.results import GROUND, RYDBERG

from ._fake import KEY, KEY_ID, FakeSite, target
from ._problems import F64, affine, make

LEASE = {"seed": "4242", "max_atoms": 20}
WHITELIST = {"device", "dt", "n_cells", "shots", "calibration_id", "wall_seconds"}


def schedule(atoms: int = 2, *rows: float) -> cq.Schedule:
    with torch.no_grad():
        built: cq.Schedule = make(atoms)(torch.tensor(rows or (1.0,), dtype=F64))
    return built


def vjob(data: Any = None, *, shots: int = 20, **options: Any) -> dict[str, Any]:
    """A valid vQPU job (a fresh copy each time)."""
    data = schedule().to_data() if data is None else data
    spans = options.pop("groups", [(0, data.batch_size)])
    return copy.deepcopy(
        _vqpu.vqpu_job(
            data,
            target=options.pop("target", "vqpu:cosmiq-ref-1"),
            shots=shots,
            clock=options.pop("clock", "fast"),
            groups=spans,
        )
    )


def failed(answer: dict[str, Any], code: str) -> str:
    assert "error" in answer, answer
    assert answer["error"]["code"] == code, answer["error"]
    return str(answer["error"]["message"])


def labels(answer: dict[str, Any], row: int = 0) -> np.ndarray[Any, Any]:
    decoded: np.ndarray[Any, Any] = _ndarray.decode(answer["outputs"]["shots"][row]["labels"])
    return decoded


# --- execute ---------------------------------------------------------------------------------


def _leaves(node: Any) -> Iterator[tuple[str, Any]]:
    """Every key and every leaf value of a JSON document, as ("key", k) and ("value", v)."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield "key", key
            yield from _leaves(value)
    elif isinstance(node, list):
        for value in node:
            yield from _leaves(value)
    else:
        yield "value", node


def test_a_vqpu_job_returns_shots_only_with_the_whitelist() -> None:
    answer = execute(vjob(shots=30), lease=LEASE)
    assert "error" not in answer, answer
    assert answer["outputs"]["expectations"] == {}
    assert answer["outputs"]["standard_error"] == {}
    row = answer["outputs"]["shots"][0]
    assert set(row) == {"labels", "pre", "post", "device", "conventions_version"}  # no seed
    assert row["device"] == "cosmiq-ref-1"
    assert set(np.unique(labels(answer))) <= {GROUND, RYDBERG}  # samples-only: D35
    assert answer["derivatives"] is None
    assert [set(r) for r in answer["reports"]] == [WHITELIST]
    report = answer["reports"][0]
    assert report["shots"] == 30
    assert report["calibration_id"] == get("cosmiq-ref-1").calibration.id
    assert answer["warnings"] == []
    block = answer["vqpu"]
    assert block == {
        "device_id": "cosmiq-ref-1",
        "capabilities_version": "2.0.0",
        "calibration_id": get("cosmiq-ref-1").calibration.id,
        "emulator": f"cosmiq {cq.__version__}",
        "shots_total": 30,
        "run_seconds": answer["run_seconds"],
    }
    # Structurally, not as a substring: a float such as run_seconds may hold the digits 4242.
    found = list(_leaves(answer))
    keys = {item for kind, item in found if kind == "key"}
    assert not keys & {"seed", "notes", "engines", "noise_used", "backend", "n_sub"}, keys
    values = [item for kind, item in found if kind == "value" and not isinstance(item, float)]
    assert not [v for v in values if v == 4242 or (isinstance(v, str) and "4242" in v)], "seed"
    parsed = _jobs.result(answer)  # a valid cosmiq.result/1
    assert parsed.vqpu is not None
    assert parsed.vqpu.shots_total == 30
    assert parsed.outputs.shots is not None
    assert parsed.outputs.shots[0].seed is None


def test_the_lease_seed_fixes_the_shots_and_each_group_is_seeded_from_it() -> None:
    data = schedule(2, 1.0, 0.7).to_data()
    doc = vjob(data, groups=[(0, 1), (1, 2)], shots=40)
    first = execute(copy.deepcopy(doc), lease=LEASE)
    again = execute(copy.deepcopy(doc), lease=LEASE)
    other = execute(copy.deepcopy(doc), lease={"seed": "4243", "max_atoms": 20})
    assert np.array_equal(labels(first, 1), labels(again, 1))
    assert not np.array_equal(labels(first, 1), labels(other, 1))
    # Group k runs as Emulator.run would on the rounded rows, seeded child_seed(lease, "group", k).
    rounded, _ = discretize(cq.Schedule.from_data(data), get("cosmiq-ref-1"))
    emulator = Emulator(
        precision="double", method="split", backend="torch-kron", gradient="none", samples_only=True
    )
    for k in (0, 1):
        part = _execute_rows(rounded.to_data(), k, k + 1)
        local_run = emulator.run(
            part, shots=40, noise="hardware", trajectories=40, seed=child_seed(4242, "group", k)
        )
        assert local_run.shots is not None
        assert np.array_equal(local_run.shots[0].labels, labels(first, k))
    assert first["vqpu"]["shots_total"] == 80
    assert len(first["reports"]) == 2


def _execute_rows(data: cq.ScheduleData, start: int, stop: int) -> cq.ScheduleData:
    from cosmiq.remote._execute import rows

    return rows(data, start, stop)


def test_a_change_inside_one_grid_cell_gives_bitwise_the_same_shots() -> None:
    """The box rounds the schedule onto the device's grid before it runs (discretize): an
    amplitude moved by less than half its resolution (0.001 rad/µs) changes nothing."""
    doc = vjob(shots=200)
    moved = copy.deepcopy(doc)
    moved["payload"]["schedule"]["rows"][0][0] += 0.0004
    far = copy.deepcopy(doc)
    far["payload"]["schedule"]["rows"][0][0] -= 1.0
    base = execute(doc, lease=LEASE)
    assert np.array_equal(labels(base), labels(execute(moved, lease=LEASE)))
    assert not np.array_equal(labels(base), labels(execute(far, lease=LEASE)))


def _set(doc: dict[str, Any], path: str, value: Any) -> None:
    *parents, last = path.split(".")
    for key in parents:
        doc = doc[key]
    doc[last] = value


@pytest.mark.parametrize(
    ("path", "value", "named"),
    [
        ("session_id", "6f1c0000-0000-4000-8000-000000000000", "session_id"),
        ("spec", get("cosmiq-ref-1").model_dump(mode="json"), "spec"),
        ("observables", [{"kind": "density"}], "observables"),
        ("gradient", {"kind": "jacobian"}, "gradient"),
        ("shots", 1001, "shots"),
        ("shots", None, "shots"),
        ("groups", [{"start": 0, "stop": 1, "seed": "5"}], "groups[0].seed"),
        ("emulator.precision", "single", "emulator.precision"),
        ("emulator.method", "auto", "emulator.method"),
        ("emulator.backend", "auto", "emulator.backend"),
        ("emulator.gradient", "auto", "emulator.gradient"),
        ("emulator.tol", 1e-6, "emulator.tol"),
        ("emulator.n_sub", 4, "emulator.n_sub"),
        ("emulator.samples_only", False, "emulator.samples_only"),
        ("emulator.max_memory", 2**30, "emulator.max_memory"),
        ("run.noise", "device", "run.noise"),
        ("run.trajectories", 10, "run.trajectories"),
        ("run.dt", 0.002, "run.dt"),
        ("target", "vqpu:cosmiq-ref-1-ideal", "payload.schedule"),
    ],
)
def test_every_rule_of_a_vqpu_job_is_refused(path: str, value: Any, named: str) -> None:
    doc = vjob()
    _set(doc, path, value)
    if path == "emulator.n_sub":
        doc["emulator"]["order"] = 2
    message = failed(execute(doc, lease=LEASE), "invalid_job")
    assert named in message


def test_the_payload_and_the_vqpu_field() -> None:
    doc = vjob()
    doc["payload"] = {
        "circuits": [{"wires": 1, "ops": [], "measurements": [{"kind": "probs", "wires": [0]}]}]
    }
    assert "payload: a vqpu job carries a schedule" in failed(
        execute(doc, lease=LEASE), "invalid_job"
    )
    emu = vjob()
    emu.update(target="emu:cpu", session_id=None, groups=[{"start": 0, "stop": 1, "seed": None}])
    assert "vqpu: only a vqpu:* target takes it" in failed(execute(emu), "invalid_job")
    clock = vjob(clock="realistic")
    assert clock["vqpu"] == {"clock": "realistic"}
    assert "error" not in execute(clock, lease=LEASE)
    clock["vqpu"] = {"clock": "slow"}
    failed(execute(clock, lease=LEASE), "invalid_job")
    unlabelled = vjob()
    unlabelled["payload"]["schedule"]["skeleton"]["device"] = None
    assert "its device is None" in failed(execute(unlabelled, lease=LEASE), "invalid_job")


@pytest.mark.parametrize(
    ("lease", "message"),
    [
        (None, "a vqpu job runs only with the site's lease"),
        ("4242", "the lease is an object"),
        ({"seed": 4242, "max_atoms": 20}, "lease.seed is a decimal string"),
        ({"seed": "-1", "max_atoms": 20}, "lease.seed is a decimal string"),
        ({"seed": "01", "max_atoms": 20}, "lease.seed is a decimal string"),
        ({"seed": str(2**63), "max_atoms": 20}, "lease.seed is a decimal string"),
        ({"seed": "1", "max_atoms": 0}, "lease.max_atoms is a whole number"),
        ({"seed": "1", "max_atoms": True}, "lease.max_atoms is a whole number"),
        ({"seed": "1"}, "lease.max_atoms is a whole number"),
    ],
)
def test_a_vqpu_job_needs_the_sites_lease(lease: Any, message: str) -> None:
    assert message in failed(execute(vjob(), lease=lease), "invalid_job")


def test_more_atoms_than_the_lease_allows_are_refused() -> None:
    answer = execute(vjob(schedule(3).to_data()), lease={"seed": "1", "max_atoms": 2})
    assert "the schedule has 3 atoms, above the virtual QPU's 2" in failed(answer, "invalid_job")
    assert answer["error"]["details"] == {"atoms": 3, "max_atoms": 2}


def test_the_box_rounds_then_checks_and_refuses_with_constraint() -> None:
    drive = cq.GlobalDrive(
        cq.pwl([0.0, 0.052, 0.148, 0.2], [0.0, 30.0, 30.0, 0.0]), cq.constant(0.2, 0.0)
    )
    loud = cq.Schedule.from_drive(cq.Register.chain(2, 7.0), drive, device="cosmiq-ref-1")
    answer = execute(vjob(loud.to_data()), lease=LEASE)
    assert "[R6] Ω = 30.000 rad/µs" in failed(answer, "constraint")
    assert answer["error"]["details"]["rules"]
    other = dataclasses.replace(schedule().to_data(), capabilities_version="1.0.0")
    failed(execute(vjob(other), lease=LEASE), "unsupported_capabilities")


def test_any_other_failure_to_discretize_is_invalid_job(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmiq.remote import _execute

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise FormatError("not on this grid")

    monkeypatch.setattr(_execute, "discretize", refuse)
    assert "not on this grid" in failed(execute(vjob(), lease=LEASE), "invalid_job")


def test_the_ideal_device_runs_one_evolution_for_every_shot() -> None:
    data = cq.program(
        cq.Register.chain(2, 7.0), affine, {"omega": 9.0, "delta": 4.0, "phi": 0.7}
    ).to_target("cosmiq-ref-1-ideal")
    with torch.no_grad():
        ideal = data().to_data()
    answer = execute(vjob(ideal, target="vqpu:cosmiq-ref-1-ideal", shots=50), lease=LEASE)
    assert "error" not in answer, answer
    assert answer["vqpu"]["device_id"] == "cosmiq-ref-1-ideal"
    assert answer["reports"][0]["calibration_id"] == get("cosmiq-ref-1-ideal").calibration.id


def test_an_emulator_job_ignores_a_lease() -> None:
    from ._helpers import job

    plain = execute(job(shots=5, seed=3))
    leased = execute(job(shots=5, seed=3), lease=LEASE)
    assert np.array_equal(labels(plain), labels(leased))
    assert "vqpu" not in leased


def test_noise_hardware_on_an_emulator_job_is_forward_only() -> None:
    from ._helpers import job

    doc = job(noise="hardware", shots=4, seed=2)
    assert doc["run"]["noise"] == "hardware"
    answer = execute(doc)
    assert "error" not in answer, answer
    assert "coherence.t1_rydberg" in answer["reports"][0]["noise_used"]
    gradient = job(noise="hardware")
    gradient["gradient"] = {"kind": "jacobian"}
    assert "forward-only until Stage 6" in failed(execute(gradient), "invalid_job")


# --- the job process -------------------------------------------------------------------------


def serve(lines: list[bytes], *argv: str) -> tuple[int, list[dict[str, Any]]]:
    out = io.StringIO()
    code = _worker.main(list(argv), io.BytesIO(b"".join(lines)), out)
    return code, [json.loads(line) for line in out.getvalue().splitlines()]


def line(message: Any) -> bytes:
    return (json.dumps(message) + "\n").encode()


@pytest.mark.parametrize("flag", ["--once", "--prespawn"])
def test_once_answers_one_job_with_its_lease_and_exits(flag: str) -> None:
    job_line = line({"type": "job", "job_id": "v1", "job": vjob(), "lease": LEASE})
    code, answers = serve([job_line, line({"type": "job", "job_id": "v2", "job": vjob()})], flag)
    assert code == 0
    ready, answer = answers  # the second job isn't read
    assert ready["type"] == "ready"
    assert answer["type"] == "result"
    assert answer["job_id"] == "v1"
    assert answer["result"]["vqpu"]["device_id"] == "cosmiq-ref-1"
    code, answers = serve([], flag)  # EOF before a job
    assert code == 0
    assert [a["type"] for a in answers] == ["ready"]
    code, answers = serve([b"not json\n", job_line], flag)  # one line, one answer
    assert code == 0
    assert [a["type"] for a in answers] == ["ready", "error"]
    without = line({"type": "job", "job_id": "v3", "job": vjob()})
    code, answers = serve([without], flag)
    assert answers[1]["code"] == "invalid_job"
    assert "lease" in answers[1]["message"]


def test_once_refuses_a_long_line_and_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_worker, "MAX_LINE", 100)
    code, answers = serve([b"x" * 300 + b"\n", line({"type": "job"})], "--once")
    assert code == 0
    assert [a["type"] for a in answers] == ["ready", "error"]


def test_once_and_prespawn_exclude_each_other() -> None:
    with pytest.raises(SystemExit):
        _worker.main(["--once", "--prespawn"], io.BytesIO(b""), io.StringIO())


def test_the_long_lived_mode_passes_each_jobs_lease() -> None:
    lines = [
        line({"type": "job", "job_id": "a", "job": vjob(), "lease": LEASE}),
        line({"type": "job", "job_id": "b", "job": vjob(), "lease": {"seed": "9"}}),
    ]
    code, answers = serve(lines)
    assert code == 0
    assert [a["type"] for a in answers] == ["ready", "result", "error"]


# --- the client ------------------------------------------------------------------------------


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeSite]:
    monkeypatch.setattr(_http, "_sleep", lambda seconds: None)
    monkeypatch.setenv("COSMIQ_INSECURE_HTTP_FOR_TESTS", "1")
    monkeypatch.delenv("COSMIQ_API_KEY", raising=False)
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    with FakeSite() as fake:
        yield fake


def qpu(site: FakeSite, device: str = "cosmiq-ref-1") -> RemoteSession:
    return session(f"vqpu:{device}", api_key=KEY, url=site.url)  # type: ignore[arg-type]


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_vqpu_session_starts_nothing_and_runs_shots(site: FakeSite) -> None:
    with qpu(site) as handle:
        assert site.requests == []
        assert handle.target == "vqpu:cosmiq-ref-1"
        assert handle.id == ""
        assert repr(handle) == "RemoteSession(target='vqpu:cosmiq-ref-1')"
        result = handle.run(schedule(2, 1.0, 0.8), shots=25)
        assert result.shots is not None
        assert [shots.seed for shots in result.shots] == [None, None]
        assert result.shots[0].labels.shape == (25, 2)
        assert dict(result.expectations) == {}
        with pytest.raises(FormatError, match="samples-only"):
            result.probabilities()
        report = result.report
        assert report.batch_size == 2
        assert report.shots == 25
        assert report.trajectories == 25
        assert report.calibration_id == get("cosmiq-ref-1").calibration.id
        assert report.notes == ()
        body = next(iter(site.jobs.values()))["_body"]
        assert body["session_id"] is None
        assert body["vqpu"] == {"clock": "fast"}
        assert [g["seed"] for g in body["groups"]] == [None]
        assert body["emulator"] == _jobs.VQPU_EMULATOR
        handle.submit(schedule(), shots=3, clock="realistic").result()
        assert list(site.jobs.values())[-1]["_body"]["vqpu"] == {"clock": "realistic"}
    assert site.count("DELETE", "/v1/sessions") == 0  # nothing to stop
    handle.close()
    with pytest.raises(RemoteError, match="vqpu:cosmiq-ref-1 is closed"):
        handle.run(schedule(), shots=3)


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_vqpu_session_refuses_what_the_box_owns(site: FakeSite) -> None:
    for name, value in (("max_minutes", 5), ("idle_minutes", 3), ("tier", "rtx")):
        with pytest.raises(TypeError, match=f"takes no {name}"):
            session("vqpu:cosmiq-ref-1", **{name: value}, api_key=KEY, url=site.url)  # type: ignore[arg-type]
    with pytest.raises(FormatError, match="keep must be True or False"):
        session("vqpu:cosmiq-ref-1", keep=1, api_key=KEY, url=site.url)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="needs max_minutes"):
        session("emu:cpu", api_key=KEY, url=site.url)
    handle = qpu(site)
    one = schedule()
    refused: list[dict[str, Any]] = [
        {"observables": [density()]},
        {"observables": density()},
        {"seed": 3},
        {"noise": "device"},
        {"trajectories": 4},
        {"dt": 0.002},
        {"spec": get("cosmiq-ref-1")},
        {"emulator": Emulator()},
        {"initial": torch.ones(4, dtype=torch.complex128)},
        {"keep_state": True},
        {"gradient": "jacobian"},
    ]
    for arguments in refused:
        with pytest.raises(FormatError, match="owns its physics"):
            handle.run(one, shots=5, **arguments)
    for shots in (None, 0, 1001, True):
        with pytest.raises(FormatError, match="needs shots=, a whole number from 1 to 1000"):
            handle.run(one, shots=shots)
    with pytest.raises(FormatError, match="clock is 'fast' or 'realistic'"):
        handle.run(one, shots=5, clock="slow")  # type: ignore[arg-type]
    elsewhere = cq.program(
        cq.Register.chain(2, 7.0), affine, {"omega": 9.0, "delta": 4.0, "phi": 0.7}
    ).to_target("cosmiq-ref-1-future")
    with torch.no_grad(), pytest.raises(FormatError, match="targets 'cosmiq-ref-1-future'"):
        handle.run(elsewhere(), shots=5)
    with pytest.raises(TypeError, match="needs a Schedule"):
        handle.run("schedule", shots=5)  # type: ignore[arg-type]
    handle.run(one, shots=2, observables=[], gradient="none")  # their defaults: allowed
    assert site.count("POST", "/v1/jobs") == 1  # only the last one was sent
    with pytest.raises(FormatError, match="clock= is the virtual QPU's"):
        local().run(one, shots=2, clock="fast")


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_status_is_the_targets_entry(site: FakeSite) -> None:
    handle = qpu(site)
    status = handle.status()
    assert isinstance(status, TargetStatus)
    assert status.id == "vqpu:cosmiq-ref-1"
    assert status.status == "online"
    assert status.queue_depth == 0
    assert status.next_window == ("2026-11-02T00:00:00Z", "2026-11-02T01:00:00Z")
    assert status.shot_rate_hz == 2.0
    assert status.job_overhead_s == 2.0
    assert status.max_atoms == 20
    assert [key["key_id"] for key in status.keys] == ["old-key", KEY_ID]
    site.targets[0] = {**target(), "next_window": None, "calibration_id": None, "keys": None}
    calm = handle.status()
    assert isinstance(calm, TargetStatus)
    assert (calm.next_window, calm.calibration_id, calm.keys) == (None, None, ())
    good = target()
    cases: list[tuple[str, Any]] = [
        ("queue_depth", "7"),
        ("queue_depth", 3.9),
        ("queue_depth", True),
        ("queue_depth", -1),
        ("queue_depth", 2**60),
        ("shot_rate_hz", "nan"),
        ("shot_rate_hz", float("nan")),
        ("shot_rate_hz", float("inf")),
        ("shot_rate_hz", -1.0),
        ("shot_rate_hz", True),
        ("job_overhead_s", None),
        ("max_atoms", 0),
        ("max_atoms", 1e300),
        ("status", 123),
        ("status", "busy"),
        ("id", 5),
        ("calibration_id", 7),
        ("next_window", "x"),
        ("next_window", {"start": 1, "end": "2026"}),
        ("keys", "abc"),
        ("keys", [1]),
        ("keys", [[["key_id", "x"]]]),
        ("keys", [{"key_id": "k", "public_key": "p", "valid_from": "t", "valid_until": 5}]),
    ]
    for field, value in cases:
        with pytest.raises(RemoteError, match=f"malformed {field}") as caught:
            TargetStatus._from_view({**good, field: value})
        assert caught.value.code == "bad_response"
    site.targets[0] = {**good, "status": "busy"}  # and through the site
    with pytest.raises(RemoteError, match="malformed status"):
        handle.status()
    site.targets[0] = good
    assert handle.status() is not None
    with pytest.raises(RemoteError, match="doesn't list vqpu:cosmiq-ref-1-future"):
        qpu(site, "cosmiq-ref-1-future").status()
    site.targets = None  # type: ignore[assignment]
    with pytest.raises(RemoteError, match="has no target list"):
        handle.status()
    answers: list[object] = [[], "x", {"targets": "x"}]
    for answer in answers:
        with pytest.raises(RemoteError, match="has no target list"):
            _vqpu.target_entry(answer, "vqpu:cosmiq-ref-1")


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_receipt_verifies_and_the_keys_are_fetched_once(site: FakeSite) -> None:
    handle = qpu(site)
    first = handle.submit(schedule(), shots=4)
    receipt = first.receipt()
    assert receipt["domain"] == "cosmiq.vqpu-receipt/1"
    assert receipt["key_id"] == KEY_ID
    assert receipt["target"] == "vqpu:cosmiq-ref-1"
    assert receipt["job_id"] == first.id
    second = handle.submit(schedule(), shots=4, clock="realistic")
    assert second.receipt()["clock"] == "realistic"
    assert site.count("GET", "/v1/targets") == 1
    assert first.receipt(verify=False) == receipt
    emulator_job = local().submit(schedule(), shots=2)
    with pytest.raises(FormatError, match="only a vQPU job"):
        emulator_job.receipt()
    assert emulator_job._ticket.view() == {}  # nothing from a site in this process


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_tampered_receipt_result_or_target_fails(site: FakeSite) -> None:
    handle = qpu(site)
    job = handle.submit(schedule(), shots=4)
    job.result()
    view = dict(job._ticket.view())
    status = handle.status()
    assert isinstance(status, TargetStatus)
    keys = status.keys
    sent = job._request.job
    assert verify(view, keys, job=sent)["job_id"] == job.id
    assert verify(view, list(keys))["job_id"] == job.id
    assert verify(view, status)["key_id"] == KEY_ID
    assert verify(view, keys, job=_canonical.encode(sent))["job_id"] == job.id

    def broken(change: Any) -> dict[str, Any]:
        copied: dict[str, Any] = json.loads(json.dumps(view))
        change(copied)
        return copied

    cases: list[tuple[Any, str]] = [
        (lambda v: v.update(receipt=None), "has no receipt"),
        (lambda v: v["receipt"].update(domain="cosmiq.other/1"), "domain"),
        (lambda v: v["receipt"].pop("clock"), "has no clock"),
        (lambda v: v["receipt"].update(key_id="nobody"), "isn't among the site's keys"),
        (lambda v: v["receipt"].update(key_id="old-key"), "wasn't valid when"),
        (lambda v: v["receipt"].update(released_at="not a time"), "isn't an ISO 8601 time"),
        (lambda v: v["receipt"].update(released_at="2026-11-01T00:00:10"), "no time zone"),
        (lambda v: v["receipt"].update(target="vqpu:cosmiq-ref-1-ideal"), "doesn't verify"),
        (lambda v: v.update(signature="***"), "isn't base64 ed25519"),
        (lambda v: v["result"]["vqpu"].update(shots_total=5), "result_digest"),
        (lambda v: v.update(result=None), "result_digest"),
    ]
    for change, message in cases:
        with pytest.raises(RemoteError, match=message) as caught:
            verify(broken(change), keys)
        assert caught.value.code == "bad_receipt"
    with pytest.raises(RemoteError, match="job_digest"):
        verify(view, keys, job={**sent, "shots": 5})
    early = [{**k, "valid_from": "2026-12-01T00:00:00Z"} for k in keys]
    with pytest.raises(RemoteError, match="wasn't valid when"):
        verify(view, early)
    short = [{**k, "public_key": base64.b64encode(b"x").decode()} for k in keys]
    with pytest.raises(RemoteError, match="isn't base64 ed25519"):
        verify(view, short)
    site.tamper = lambda v: (
        {**v, "result": {**v["result"], "warnings": ["x"]}} if v.get("result") else v
    )
    tampered = handle.submit(schedule(), shots=4)
    with pytest.raises(RemoteError, match="result_digest") as caught:
        tampered.receipt()
    assert caught.value.code == "bad_receipt"
    site.tamper = lambda v: {k: x for k, x in v.items() if k != "receipt"}
    with pytest.raises(RemoteError, match="has no receipt"):
        handle.submit(schedule(), shots=4).receipt(verify=False)


def test_verify_without_cryptography_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    real = importlib.import_module

    def missing(name: str, *args: Any) -> Any:
        if name.startswith("cryptography"):
            raise ImportError(name)
        return real(name, *args)

    monkeypatch.setattr(importlib, "import_module", missing)
    view = {
        "id": "j",
        "receipt": {name: "2026-11-01T00:00:10Z" for name in _vqpu.RECEIPT_FIELDS}
        | {"domain": _vqpu.DOMAIN, "key_id": "k", "job_id": "j"},
        "signature": "",
    }
    keys = [{"key_id": "k", "public_key": "", "valid_from": "2026-01-01T00:00:00Z"}]
    with pytest.raises(ImportError, match=r"cosmiq\[verify\]"):
        verify(view, keys)


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_estimate_on_the_vqpu_sends_one_job_with_null_seeds(site: FakeSite) -> None:
    model = make(2)

    def loss(result: Any) -> float:
        return float((result.shots[0].labels == RYDBERG).mean())

    found = estimate(model, loss, emulator=qpu(site), shots=10, samples=2, seed=5)
    assert found.method == "spsa"
    assert found.shots == 2 * 2 * 10
    assert site.count("POST", "/v1/jobs") == 1
    body = next(iter(site.jobs.values()))["_body"]
    assert [g["seed"] for g in body["groups"]] == [None] * 4
    assert body["target"] == "vqpu:cosmiq-ref-1"
    with pytest.raises(FormatError, match="owns its physics"):
        estimate(model, loss, emulator=qpu(site), shots=10, noise="device")
    with pytest.raises(FormatError, match="samples-only mode returns shots only"):
        estimate(model, loss, emulator=qpu(site))


def test_several_whitelisted_reports_read_back_as_one() -> None:
    data = schedule(2, 1.0, 0.8, 0.6).to_data()
    doc = vjob(data, groups=[(0, 1), (1, 3)], shots=6)
    answer = execute(copy.deepcopy(doc), lease=LEASE)
    request = Request(doc, 3, (), {}, True)
    result = decode(json.loads(_canonical.encode(answer)), request).result
    assert result.report.batch_size == 3
    assert result.report.trajectories == 6
    assert result.report.torch_device == ""
    assert result.shots is not None
    assert len(result.shots) == 3


# --- receipts bound to their job (vQPU audit F1, contracts §A9) -------------------------------


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_receipt_doesnt_replay_onto_another_job(site: FakeSite) -> None:
    """Two submissions of one document have one job_digest: job A's receipt, signature and
    result, served in job B's view, must fail, through verify and through B.receipt()."""
    handle = qpu(site)
    first = handle.submit(schedule(), shots=8)
    first.result()
    a = dict(first._ticket.view())
    status = handle.status()
    assert isinstance(status, TargetStatus)

    def swap(view: dict[str, Any]) -> dict[str, Any]:  # job A's receipt in every other view
        if view.get("id") != first.id and "receipt" in view:
            return {
                **view,
                "receipt": a["receipt"],
                "signature": a["signature"],
                "result": a["result"],
            }
        return view

    site.tamper = swap
    second = handle.submit(schedule(), shots=8)  # the same document: the same job_digest
    assert a["receipt"]["job_digest"] == _canonical.sha256(second._request.job)
    with pytest.raises(RemoteError, match="names another job") as caught:
        second.receipt()
    assert caught.value.code == "bad_receipt"
    b = dict(second._ticket.view())
    assert b["receipt"] == a["receipt"]
    with pytest.raises(RemoteError, match="names another job"):
        verify(b, status, job=second._request.job)
    with pytest.raises(RemoteError, match="names another job"):
        verify(a, status, job_id=second.id)  # a view of A, presented as B's
    assert verify(a, status, job_id=first.id)["job_id"] == first.id
    other = {**first._request.job, "target": "vqpu:cosmiq-ref-1-ideal"}
    with pytest.raises(RemoteError, match="another target"):
        verify(a, status, job=other)
    with pytest.raises(RemoteError, match="another target"):
        verify(a, status, job=_canonical.encode(other))


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_receipt_signed_with_a_new_key_fetches_the_keys_again(site: FakeSite) -> None:
    from ._fake import ROTATED, listed

    handle = qpu(site)
    handle.submit(schedule(), shots=4).receipt()
    assert site.count("GET", "/v1/targets") == 1
    site.targets[0]["keys"].append(listed("rotated-2", ROTATED, "2026-10-15T00:00:00Z"))
    site.signer = ("rotated-2", ROTATED)
    assert handle.submit(schedule(), shots=4).receipt()["key_id"] == "rotated-2"
    assert site.count("GET", "/v1/targets") == 2  # once more, for the key not yet seen
    handle.submit(schedule(), shots=4).receipt()
    assert site.count("GET", "/v1/targets") == 2


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_verify_turns_every_hostile_input_into_bad_receipt(site: FakeSite) -> None:
    handle = qpu(site)
    job = handle.submit(schedule(), shots=4)
    job.result()
    view = json.loads(json.dumps(job._ticket.view()))
    status = handle.status()
    assert isinstance(status, TargetStatus)
    keys = list(status.keys)
    hostile: list[tuple[Any, Any]] = [
        ([1, 2], keys),  # not a view
        (view, None),  # no keys
        (view, [None, 3, "k"]),  # no key a mapping
        ({**view, "result": {**view["result"], "run_seconds": float("inf")}}, keys),
        ({**view, "receipt": {**view["receipt"], "clock": "\udc00"}}, keys),  # lone surrogate
        ({**view, "receipt": {**view["receipt"], "projected_seconds": 2**60}}, keys),
        ({**view, "receipt": {**view["receipt"], "released_at": 5}}, keys),
        ({**view, "receipt": {**view["receipt"], "key_id": ["x"]}}, keys),
        ({**view, "signature": 5}, keys),
        (view, [{"key_id": KEY_ID, "public_key": 7, "valid_from": "2026-01-01T00:00:00Z"}]),
        (view, [{"key_id": KEY_ID, "valid_from": None}]),
    ]
    for bad_view, bad_keys in hostile:
        with pytest.raises(RemoteError) as caught:
            verify(bad_view, bad_keys)
        assert caught.value.code == "bad_receipt", (bad_view, bad_keys)
    loose: list[Any] = [None, *keys]
    assert verify(view, loose)["job_id"] == job.id  # entries that aren't keys are skipped
    until = [{**k, "valid_until": "2026-11-01T00:00:10Z"} for k in keys]
    with pytest.raises(RemoteError, match="wasn't valid when"):
        verify(view, until)  # valid_until is exclusive


# --- an exact vQPU job (vQPU audit F2, contracts §A9) -----------------------------------------


def test_a_vqpu_job_is_exact() -> None:
    extra = vjob()
    extra["payload"]["schedule"]["extra"] = 1
    message = failed(execute(extra, lease=LEASE), "invalid_job")
    assert "payload.schedule.extra" in message
    jacobian = vjob()
    jacobian["payload"]["schedule"]["jacobian"] = {"parameters": [], "affine": True}
    assert "payload.schedule.jacobian" in failed(execute(jacobian, lease=LEASE), "invalid_job")
    long = vjob()
    long["limits"] = {"max_seconds": 3601}
    assert "limits.max_seconds" in failed(execute(long, lease=LEASE), "invalid_job")
    order = vjob()
    order["emulator"]["order"] = 2
    failed(execute(order, lease=LEASE), "invalid_job")
    allowed = vjob()  # metadata and client never reach the physics
    allowed["metadata"] = {"note": "a training step"}
    allowed["client"] = {"cosmiq": "0.1.0.dev5", "frontend": "my-tool"}
    allowed["payload"]["schedule"]["metadata"] = {"name": "x"}
    allowed["limits"] = {"max_seconds": 3600}
    answer = execute(allowed, lease=LEASE)
    assert "error" not in answer, answer
    assert answer["box"] == {"cosmiq": cq.__version__, "capabilities_version": "2.0.0"}


def test_stage_4_results_still_need_their_report_fields() -> None:
    from ._helpers import result

    full = result()
    _jobs.result(full)
    for field in _jobs.REPORT_FIELDS:
        partial = copy.deepcopy(full)
        del partial["reports"][0][field]
        with pytest.raises(FormatError, match=f"has no {field}"):
            _jobs.result(partial)
    for field in ("torch", "torch_device"):
        boxless = copy.deepcopy(full)
        del boxless["box"][field]
        with pytest.raises(FormatError, match="names its torch"):
            _jobs.result(boxless)


# --- the job process's first seconds (vQPU audit F6) -------------------------------------------


@pytest.mark.parametrize("flag", [[], ["--once"], ["--prespawn"]])
def test_a_sigint_before_the_ready_line_exits_130(flag: list[str]) -> None:
    import signal
    import subprocess
    import sys
    import time

    process = subprocess.Popen(  # noqa: S603 (this Python, this module)
        [sys.executable, "-m", "cosmiq.remote._worker", *flag],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(0.5)  # importing torch: well before the ready line
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=120)
    assert process.returncode == 130
    assert out == b""
    assert b"Traceback" not in err


def test_the_guard_is_for_the_job_process_only() -> None:
    import signal

    from cosmiq import _entry

    assert not _entry.guard(["python", "-c", "x"])
    assert not _entry.guard(["python", "-m", "cosmiq.remote._session"])
    before = signal.getsignal(signal.SIGINT)
    try:
        assert _entry.guard(["python", "-u", "-m", "cosmiq.remote._worker", "--once"])
        assert signal.getsignal(signal.SIGINT) is _entry._exit
    finally:
        signal.signal(signal.SIGINT, before)
