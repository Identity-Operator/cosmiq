"""A vQPU session's caps and the site's request caps (Stage 8.5, notes/stage-8-contracts-b.md
§8.5 S2), against the in-process fake site:

- C1: `_budget.projected_seconds` and `_budget.shots_total` on the site's 400 golden vectors
  (tests/remote/data/vqpu-projection-golden.json, from 8.1b's site test:db at cdfbfe1:
  `sdk_vqpu_fixes_2.sql:520`'s projection, and validateDigital.ts's rows and shots_total);
- C2: 500 random job sequences, analog and digital mixed, on 1-8 threads of one process;
- C3: the shot clock changed between the status read and the submit (analog, digital);
- C4: `cq.gradients.estimate` (SPSA) and a digital `SamplerV2` on a capped session;
- the site's request caps (7a-2's code audit C-M1): refused by name, with the rehearsal's own
  code and text, or, for `estimate`, split into jobs within them.

The caps hold within one process, across its threads; nothing here runs on real boxes."""

import contextlib
import copy
import json
import math
import random
import re
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.formats import _digital
from cosmiq.formats import dumps as dump_document
from cosmiq.gradients import estimate
from cosmiq.remote import (
    Budget,
    RemoteError,
    RemoteSession,
    TargetStatus,
    _budget,
    _http,
    _session,
    _vqpu,
    session,
)
from cosmiq.results import RYDBERG
from cosmiq.runtime import RefusedError, _env, _rehearse

from ._fake import KEY, Failure, FakeSite
from ._problems import F64, make

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]

REF: Final = "vqpu:cosmiq-ref-1"
GOLDEN = Path(__file__).parent / "data" / "vqpu-projection-golden.json"
ROWS_TEXT = "A job has at most 256 rows; this one has 257."
DIGITAL_ROWS_TEXT = "A digital job has at most 256 rows; this one has 257."
SHOTS_TEXT = "A vQPU job takes at most 100,000 shots in all (shots \u00d7 rows)."


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeSite]:
    monkeypatch.setattr(_http, "_sleep", lambda seconds: None)
    monkeypatch.setenv("COSMIQ_INSECURE_HTTP_FOR_TESTS", "1")
    for name in ("COSMIQ_API_KEY", "COSMIQ_URL", _env.RUNTIME, _env.REHEARSE, _env.RESUME):
        monkeypatch.delenv(name, raising=False)
    with FakeSite() as fake:
        yield fake


def qpu(site: FakeSite, **caps: Any) -> RemoteSession:
    return session(REF, api_key=KEY, url=site.url, **caps)


def golden() -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = json.loads(GOLDEN.read_text(encoding="utf-8"))["vectors"]
    return vectors


def digital(k: int = 0, shots: int | None = None) -> dict[str, Any]:
    """The site's k-th golden digital job (its own document, a fresh copy)."""
    job: dict[str, Any] = json.loads([v for v in golden() if v["kind"] == "digital"][k]["job"])
    if shots is not None:
        job["shots"] = shots
    return job


def schedule(count: int = 1) -> cq.Schedule:
    with torch.no_grad():
        built: cq.Schedule = make(2)(torch.linspace(0.5, 1.0, count, dtype=F64))
    return built


def cancels(site: FakeSite) -> int:
    return sum(1 for m, p in site.requests if m == "POST" and p.endswith("/cancel"))


# --- C1: the projection and the counts, on the site's golden values ----------------------------


def test_c1_the_projection_and_counts_are_the_sites_on_its_golden_vectors() -> None:
    vectors = golden()
    assert len(vectors) == 400
    assert sum(v["kind"] == "digital" for v in vectors) == 200
    differ = []
    for v in vectors:
        if v["kind"] == "digital":
            job = json.loads(v["job"])
            assert _digital.rows(job) == v["validator_rows"]
            assert _budget.shots_total(job) == v["validator_shots_total"]  # (ii): exactly
        else:
            job = {"shots": v["shots"], "payload": {"schedule": {"rows": [[0.0]] * v["rows"]}}}
        total = _budget.shots_total(job)
        assert total == v["shots_total"]
        found = _budget.projected_seconds(total, v["shot_rate_hz"], v["job_overhead_s"])
        if found != v["projected_seconds"]:
            differ.append((found, v["projected_seconds"]))
    # (i): bit for bit over all 400 (8.5 audit m4): the same float64 operations in the same
    # order give the same float, so a tolerance would only hide an op-order change.
    assert differ == []
    for name in ("projected_seconds", "check_request", "shots_total"):  # one copy (m2)
        assert _rehearse.__dict__[name] is getattr(_budget, name)
    data = schedule(3).to_data()
    job = _vqpu.vqpu_job(data, target=REF, shots=7, clock="fast", groups=[(0, 3)])
    assert _budget.shots_total(json.loads(dump_document(job))) == 21  # the client's own job


def test_the_request_caps_take_every_golden_job_and_refuse_past_them() -> None:
    for v in golden():
        if v["kind"] == "digital":
            _budget.check_request(json.loads(v["job"]))
    edges = {(v["rows"], v["shots"]) for v in golden()}
    assert {(256, 1), (100, 1000), (200, 500), (256, 390)} <= edges  # the caps, as the site took
    for count, shots in edges:
        _budget.check_request({"shots": shots, "payload": {"schedule": {"rows": [[]] * count}}})
    with pytest.raises(RemoteError, match=re.escape(ROWS_TEXT)) as raised:
        _budget.check_request({"shots": 1, "payload": {"schedule": {"rows": [[]] * 257}}})
    assert raised.value.code == "invalid_job"
    with pytest.raises(RemoteError, match=re.escape(SHOTS_TEXT)):
        _budget.check_request({"shots": 391, "payload": {"schedule": {"rows": [[]] * 256}}})
    digital = json.loads(next(v["job"] for v in golden() if v["kind"] == "digital"))
    digital["payload"]["digital"]["rows"] = [[]] * 257  # the site's digital text (m3)
    with pytest.raises(RemoteError, match=re.escape(DIGITAL_ROWS_TEXT)) as raised:
        _budget.check_request(digital)
    assert raised.value.code == "invalid_job"
    digital["shots"], digital["payload"]["digital"]["rows"] = 1000, [[]] * 101
    with pytest.raises(RemoteError, match=re.escape(SHOTS_TEXT)):
        _budget.check_request(digital)


# --- the site's request caps: refused by name, as a rehearsal refuses them (Q2) ----------------


def over_the_caps(handle: RemoteSession) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for count, shots in ((257, 1), (201, 500)):
        for send in (handle.run, handle.submit):
            with pytest.raises(RemoteError) as raised:
                send(schedule(count), shots=shots)
            found.append((raised.value.code, str(raised.value)))
    return found


@contextlib.contextmanager
def rehearsing(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """This process as a rehearsal's child (7a-2), under a supplied snapshot."""
    status = TargetStatus(REF, "online", 0, None, "c", 2.0, 2.0, 20, ())
    found = _rehearse.snapshot_of(status, REF)
    (run_dir / _env.SNAPSHOT_FILE).write_bytes(_rehearse._json(found.document()))
    monkeypatch.setenv(_env.RUNTIME, "local")
    monkeypatch.setenv(_env.RUNTIME_DIR, str(run_dir))
    monkeypatch.setenv(_env.REHEARSE, REF)
    monkeypatch.setenv(_env.REHEARSE_SEED, "11")
    monkeypatch.setattr(_env, "bypass_count", lambda: 0)
    _rehearse.reset()
    try:
        yield
    finally:
        _rehearse.reset()


def test_a_real_session_and_a_rehearsed_one_refuse_alike(
    site: FakeSite, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = over_the_caps(qpu(site))
    capped = over_the_caps(qpu(site, max_jobs=10))
    assert site.jobs == {}  # nothing was sent
    with rehearsing(tmp_path, monkeypatch):
        rehearsed = over_the_caps(session(REF))
        with pytest.raises(RefusedError, match=r"NOT_IN_V1.*caps .* aren't rehearsed"):
            session(REF, max_shots=10)  # Q3
    assert real == capped == rehearsed
    rows_error = ("invalid_job", f"{ROWS_TEXT} (invalid_job)")
    shots_error = ("invalid_job", f"{SHOTS_TEXT} (invalid_job)")
    assert real == [rows_error, rows_error, shots_error, shots_error]
    assert _rehearse.read_log(tmp_path / _rehearse.JOBS_FILE) == []  # unbooked there too


# --- estimate's jobs, split at the site's request caps (C-M1) ----------------------------------


def loss(result: Any) -> float:
    return float(sum(float((s.labels == RYDBERG).mean()) for s in result.shots))


def test_estimate_splits_its_jobs_at_the_sites_request_caps(
    site: FakeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = make(2)
    x = torch.linspace(0.5, 1.0, 129, dtype=F64)
    found = estimate(model, loss, inputs=(x,), emulator=qpu(site), shots=1, samples=1, seed=3)
    assert found.method == "spsa"
    sizes = [len(job["_body"]["payload"]["schedule"]["rows"]) for job in site.jobs.values()]
    assert sizes == [129, 129]  # 258 rows: one job each, within 256 (it was one job before 8.5)

    class CapturedError(Exception):
        pass

    held: list[list[int]] = []

    def capture(jobs: list[tuple[Any, dict[str, Any]]]) -> Any:
        held.append([len(job["payload"]["schedule"]["rows"]) * job["shots"] for _, job in jobs])
        raise CapturedError

    handle = qpu(site)
    monkeypatch.setattr(handle, "_evaluate", capture)
    x = torch.linspace(0.5, 1.0, 60, dtype=F64)
    with pytest.raises(CapturedError):
        estimate(model, loss, inputs=(x,), emulator=handle, shots=1000, samples=1, seed=3)
    assert held == [[60_000, 60_000]]  # 120,000 shots: two jobs within the 100,000
    before = len(site.jobs)
    x = torch.linspace(0.5, 1.0, 257, dtype=F64)
    with pytest.raises(RemoteError, match=re.escape(ROWS_TEXT)):  # a point isn't split
        estimate(model, loss, inputs=(x,), emulator=qpu(site), shots=1, samples=1, seed=3)
    assert len(site.jobs) == before


# --- the caps' arguments, `budget()` ------------------------------------------------------------


def test_the_cap_arguments_are_checked_before_anything_is_sent(site: FakeSite) -> None:
    bad: object
    for bad in (0, -1.0, math.nan, math.inf, True, "60", 10**400):
        with pytest.raises(FormatError, match="max_vqpu_seconds is a finite number"):
            qpu(site, max_vqpu_seconds=bad)
    for name in ("max_shots", "max_jobs"):
        for bad in (0, 1.5, True, "3"):
            with pytest.raises(FormatError, match=f"{name} is a whole number >= 1"):
                qpu(site, **{name: bad})
    with pytest.raises(TypeError, match="takes no max_shots: caps are a vqpu"):
        session("emu:cpu", max_minutes=5, max_shots=10, api_key=KEY, url=site.url)
    assert site.requests == []


def test_budget_is_a_capped_sessions_and_reads_the_clock_once(site: FakeSite) -> None:
    with pytest.raises(FormatError, match=r"budget\(\) is a capped vQPU session's"):
        qpu(site).budget()
    assert site.requests == []  # an uncapped session reads nothing at open
    capped = qpu(site, max_jobs=3)
    assert capped.budget() == Budget(None, 0.0, None, 0, 3, 0)
    assert site.count("GET", "/v1/targets") == 1
    site.targets[0]["shot_rate_hz"] = 0
    with pytest.raises(RemoteError, match="malformed shot_rate_hz") as raised:
        qpu(site, max_shots=5)
    assert raised.value.code == "bad_response"


@pytest.mark.parametrize(
    ("caps", "text"),
    [
        ({"max_jobs": 1}, "1 job(s), and 0 of max_jobs=1 are left"),
        ({"max_shots": 15}, "10 shots (shots x rows), and 5 of max_shots=15 are left"),
        (
            {"max_vqpu_seconds": 12},
            "7.0 vQPU seconds projected (job_overhead_s + shots_total / shot_rate_hz = 2.0 + "
            "shots_total / 2.0), and 5.0 of max_vqpu_seconds=12.0 are left",
        ),
    ],
)
def test_each_cap_refuses_a_job_before_it_is_sent(
    site: FakeSite, caps: dict[str, Any], text: str
) -> None:
    site.run_jobs = False
    handle = qpu(site, **caps)
    handle.submit(schedule(), shots=10)  # 2 + 10 / 2 = 7 s, 10 shots, 1 job
    with pytest.raises(RemoteError) as raised:
        handle.submit(schedule(), shots=10)
    assert raised.value.code == "vqpu_budget"
    assert text in str(raised.value)
    assert "nothing was sent" in str(raised.value)
    assert len(site.jobs) == 1
    found = handle.budget()
    assert (found.spent_vqpu_seconds, found.spent_shots, found.jobs) == (7.0, 10, 1)
    assert site.vqpu_spent() == (7.0, 10, 1)


# --- C2: random sequences on threads ------------------------------------------------------------


def trial(
    site: FakeSite, rng: random.Random, analog: dict[int, cq.Schedule], digitals: list[Any]
) -> tuple[bool, bool]:
    """One random sequence: caps, a shot clock, 1-8 threads each sending 1-3 analog jobs or
    digital batches. Whether a job was refused, and whether one was sent."""
    site.targets[0]["shot_rate_hz"] = rng.choice([0.5, 2.0, 37.5, 913.283])
    site.targets[0]["job_overhead_s"] = rng.choice([0.0, 2.0, 24.999])
    caps = {
        "max_vqpu_seconds": rng.choice([None, rng.uniform(5.0, 3000.0)]),
        "max_shots": rng.choice([None, rng.randint(1, 60_000)]),
        "max_jobs": rng.choice([None, rng.randint(1, 10)]),
    }
    if all(value is None for value in caps.values()):
        caps["max_jobs"] = rng.randint(1, 10)
    with site.condition:
        site.jobs.clear()
    handle = qpu(site, **caps)
    sent: list[str] = []
    refused: list[str] = []
    lock = threading.Lock()

    def send(items: list[tuple[str, Any, int]]) -> None:
        for kind, what, shots in items:
            try:
                if kind == "analog":
                    digests = [handle.submit(what, shots=shots)._ticket.digest]
                else:
                    digests = [ticket.digest for ticket in handle._start_all(what)]
            except RemoteError as error:
                with lock:
                    refused.append(error.code)
                continue
            with lock:
                sent.extend(digests)

    threads = []
    for _ in range(rng.randint(1, 8)):
        items: list[tuple[str, Any, int]] = []
        for _ in range(rng.randint(1, 3)):
            if rng.random() < 0.5:
                count = rng.choice(list(analog))
                items.append(("analog", analog[count], rng.randint(1, 1000)))
            else:
                batch = [copy.deepcopy(rng.choice(digitals)) for _ in range(rng.randint(1, 3))]
                items.append(("digital", batch, 0))
        threads.append(threading.Thread(target=send, args=(items,)))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert set(refused) <= {"vqpu_budget"}
    seconds, shots, jobs = site.vqpu_spent()
    for name, spent in (("max_vqpu_seconds", seconds), ("max_shots", shots), ("max_jobs", jobs)):
        cap = caps[name]
        assert cap is None or spent <= cap, (name, spent, cap)
    with site.condition:
        received = sorted(job["_digest"] for job in site.jobs.values())
    assert received == sorted(sent)  # a refused job never reached the fake
    found = handle.budget()
    assert (found.spent_vqpu_seconds, found.spent_shots, found.jobs) == (seconds, shots, jobs)
    return bool(refused), bool(sent)


def test_c2_random_sequences_on_threads_never_pass_a_cap(site: FakeSite) -> None:
    site.run_jobs = False  # counted at acceptance: nothing needs to run
    rng = random.Random(20261114)  # noqa: S311 (seeded test draws)
    analog = {n: schedule(n) for n in (1, 2, 5, 16)}
    digitals = [json.loads(v["job"]) for v in golden() if v["kind"] == "digital"]
    outcomes = [trial(site, rng, analog, digitals) for _ in range(500)]
    assert sum(r for r, _ in outcomes) >= 100  # refusals happened
    assert sum(s for _, s in outcomes) >= 100  # and sends


# --- C3: the shot clock changed after the status read -------------------------------------------


def test_c3_a_job_booked_past_the_cap_is_cancelled_while_queued(site: FakeSite) -> None:
    site.run_jobs = False
    handle = qpu(site, max_vqpu_seconds=10.0)  # read at 2 Hz and 2 s
    site.targets[0]["shot_rate_hz"] = 0.5  # then changed
    with pytest.raises(RemoteError) as analog:
        handle.run(schedule(), shots=7)  # projected 2 + 7 / 2 = 5.5; booked 2 + 7 / 0.5 = 16
    with pytest.raises(RemoteError) as digital_job:
        handle._send_all([digital(0, shots=8)])  # projected 6; booked 18
    for raised, booked in ((analog, 16.0), (digital_job, 18.0)):
        assert raised.value.code == "vqpu_budget"
        assert f"at {booked!r} vQPU seconds" in str(raised.value)
        assert "max_vqpu_seconds=10.0, with 10.0 left: it was cancelled while queued" in str(
            raised.value
        )
    assert [job["status"] for job in site.jobs.values()] == ["cancelled", "cancelled"]
    assert cancels(site) == 2  # the fake records both cancels
    assert handle.budget() == Budget(10.0, 0.0, None, 0, None, 0)


def test_a_view_without_projected_seconds_is_cancelled(site: FakeSite) -> None:
    site.run_jobs = False
    handle = qpu(site, max_jobs=5)
    site.tamper = lambda view: {k: v for k, v in view.items() if k != "projected_seconds"}
    with pytest.raises(RemoteError, match="has no projected_seconds") as raised:
        handle.submit(schedule(), shots=2)
    assert raised.value.code == "bad_response"
    assert "it was cancelled while queued" in str(raised.value)
    site.tamper = lambda view: {**view, "projected_seconds": 10**400}
    with pytest.raises(RemoteError, match="has no projected_seconds"):
        handle.submit(schedule(), shots=2)
    assert handle.budget().jobs == 0
    assert cancels(site) == 2
    for value in (True, "1", -1.0, math.nan, math.inf, 10**400, None):
        assert _budget.booked(value) is None
    assert _budget.booked(3) == 3.0


def test_a_cancel_that_finds_the_job_running_counts_it(
    site: FakeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.run_jobs = False
    handle = qpu(site, max_vqpu_seconds=10.0)
    site.targets[0]["shot_rate_hz"] = 0.5
    monkeypatch.setattr(_session._RemoteTicket, "cancel", lambda self: "running")
    with pytest.raises(RemoteError, match="the cancel found it running, so it's counted"):
        handle.submit(schedule(), shots=7)
    found = handle.budget()
    assert (found.spent_vqpu_seconds, found.jobs) == (16.0, 1)  # what the site booked


def test_a_refused_send_is_released_and_a_lost_one_counted(
    site: FakeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.run_jobs = False
    handle = qpu(site, max_jobs=4)
    refusal = {"error": {"code": "INVALID_JOB", "message": "no such thing"}}
    site.failures.append(Failure("POST", "/v1/jobs", 400, refusal))
    with pytest.raises(RemoteError, match="no such thing") as raised:
        handle.submit(schedule(), shots=2)
    assert raised.value.status == 400
    assert handle.budget().jobs == 0  # the site refused it: released

    def lost(text: str, *, wait: bool) -> Any:
        raise RemoteError("no answer", code="network")

    monkeypatch.setattr(handle, "_post", lost)
    with pytest.raises(RemoteError, match="no answer"):
        handle.submit(schedule(), shots=2)
    assert handle.budget() == Budget(None, 3.0, None, 2, 4, 1)  # counted at its projection


def test_a_batch_is_reserved_whole_and_its_unsent_rest_released(
    site: FakeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.run_jobs = False
    handle = qpu(site, max_jobs=3)
    with pytest.raises(RemoteError, match=r"4 job\(s\), and 3 of max_jobs=3 are left"):
        handle._start_all([digital(k) for k in range(4)])
    assert site.jobs == {}  # nothing of the batch was sent
    real = handle._post
    posted: list[str] = []

    def second_refused(text: str, *, wait: bool) -> Any:
        posted.append(text)
        if len(posted) == 2:
            raise RemoteError("refused", code="INVALID_JOB", status=400)
        return real(text, wait=wait)

    monkeypatch.setattr(handle, "_post", second_refused)
    with pytest.raises(RemoteError, match="refused"):
        handle._start_all([digital(k) for k in range(3)])
    assert len(posted) == 2  # the third was never sent
    assert handle.budget().jobs == 1
    monkeypatch.setattr(handle, "_post", real)
    assert len(handle._start_all([digital(0), digital(1)])) == 2  # the rest were released
    assert handle.budget().jobs == 3
    handle.close()
    with pytest.raises(RemoteError, match="is closed"):
        handle._start_all([digital(0)])


# --- C4: estimate and a digital SamplerV2 on a capped session ---------------------------------


def test_c4_spsa_on_a_capped_session(site: FakeSite) -> None:
    model = make(2)
    capped = qpu(site, max_vqpu_seconds=21)
    with pytest.raises(RemoteError, match="nothing was sent") as raised:
        estimate(model, loss, emulator=capped, shots=10, samples=2, seed=5)
    assert raised.value.code == "vqpu_budget"
    assert site.jobs == {}  # refused before sending: 4 rows x 10 shots project 2 + 40 / 2 = 22
    handle = qpu(site, max_vqpu_seconds=22, max_shots=40, max_jobs=1)
    found = estimate(model, loss, emulator=handle, shots=10, samples=2, seed=5)
    assert found.shots == 40
    assert handle.budget() == Budget(22.0, 22.0, 40, 40, 1, 1)
    assert site.vqpu_spent() == (22.0, 40, 1)  # budget() is the fake's sum, exactly


@pytest.mark.qiskit
def test_c4_a_digital_sampler_on_a_capped_session(site: FakeSite) -> None:
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit

    from cosmiq.qiskit import SamplerV2
    from qiskit_tests._circuits import chain, h

    qc = QuantumCircuit(2)
    h(qc, 0)
    qc.cz(0, 1)
    qc.measure_all()
    capped = qpu(site, max_vqpu_seconds=51)  # 1 row x 100 shots: 2 + 100 / 2 = 52
    with pytest.raises(RemoteError, match="nothing was sent") as raised:
        SamplerV2(session=capped, register=chain(2)).run([qc], shots=100).result()
    assert raised.value.code == "vqpu_budget"
    assert site.jobs == {}
    handle = qpu(site, max_vqpu_seconds=52, max_shots=100)
    result = SamplerV2(session=handle, register=chain(2)).run([qc], shots=100).result()
    assert result[0].metadata["jobs"] == 1
    assert handle.budget() == Budget(52.0, 52.0, 100, 100, None, 1)
    assert site.vqpu_spent() == (52.0, 100, 1)
