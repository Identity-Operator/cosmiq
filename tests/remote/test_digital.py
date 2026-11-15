"""The digital path, remote (Stage 8.1b, notes/stage-8-contracts-a.md): the `digital` payload,
the box's branch, `SamplerV2(session=...)` and `EstimatorV2(session=...)`.

- B1: a 1,000x8 binding is sent unbound, the circuit once per job, in chunks of
  min(256, ⌊100,000 / shots⌋) rows (the lead's ruling on the 100,000-shot cap).
- B2: `execute(job)`, the vQPU session, `local()` and 8.1a's local `SamplerV2` give bitwise
  equal counts on 10 pubs for the same seed.
- B5: `verify` on the site's signed goldens (tests/remote/data/vqpu-receipt-golden.json, made
  by the site's test:db, tests/db/vqpuDigital.test.ts).
- B6: `REHEARSAL_DIGITAL`; B7: `DIGITAL_TARGET`. B3 and B4 are the site's (vitest)."""

import base64
import copy
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
pytestmark = pytest.mark.qiskit

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import ClassicalRegister, Parameter, QuantumRegister  # noqa: E402
from qiskit.quantum_info import SparsePauliOp  # noqa: E402

import cosmiq as cq  # noqa: E402
import cosmiq.remote._digital as box  # noqa: E402
from cosmiq._errors import CapabilityRefusal, FormatError  # noqa: E402
from cosmiq.digital._ir import Angle  # noqa: E402
from cosmiq.emulator._noise import child_seed  # noqa: E402
from cosmiq.formats import _canonical, _digital, _jobs, _ndarray  # noqa: E402
from cosmiq.qiskit import EstimatorV2, SamplerV2, _remote  # noqa: E402
from cosmiq.qiskit._convert import prepare  # noqa: E402
from cosmiq.remote import RemoteError, _http, execute, local, session, verify  # noqa: E402
from cosmiq.runtime import RefusedError, _env, _rehearse  # noqa: E402
from qiskit_tests._circuits import PI, chain, h, random_native  # noqa: E402

from ._fake import KEY, PUBLIC, SIGNING  # noqa: E402
from ._fake_digital import DigitalSite  # noqa: E402

REF: Final = "vqpu:cosmiq-ref-1"
LEASE = {"seed": "4242", "max_atoms": 20}
GOLDEN = Path(__file__).parent / "data" / "vqpu-receipt-golden.json"


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[DigitalSite]:
    monkeypatch.setattr(_http, "_sleep", lambda seconds: None)
    monkeypatch.setenv("COSMIQ_INSECURE_HTTP_FOR_TESTS", "1")
    monkeypatch.delenv("COSMIQ_API_KEY", raising=False)
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    fake = DigitalSite()
    with fake:
        yield fake


def qpu(site: DigitalSite, target: str = REF) -> Any:
    return session(target, api_key=KEY, url=site.url)  # type: ignore[arg-type]


def circuit_8() -> tuple[QuantumCircuit, list[Parameter]]:
    """Two qubits, eight parameters, measured."""
    theta = [Parameter(f"t{k}") for k in range(8)]
    qc = QuantumCircuit(2)
    for k in range(4):
        qc.r(theta[2 * k], theta[2 * k + 1], k % 2)
        qc.rz(theta[(3 * k + 1) % 8], (k + 1) % 2)
    qc.cz(0, 1)
    qc.measure_all()
    return qc, theta


def digital_job(**changes: Any) -> dict[str, Any]:
    """A valid digital vQPU job, built by the client (a fresh copy each time)."""
    reg = chain(2)
    qc, _ = circuit_8()
    r = _remote.remote(local(), reg, "cosmiq-ref-1", None, {})
    program = prepare(qc, r.profile, r.positions, False).program
    points = np.linspace(-1.0, 1.0, 16).reshape(2, 8)
    built = _remote.jobs(program, [0, 1], r, points, 10, None, 0)[0]
    for key, value in changes.items():
        built[key] = value
    return built


def counts(result: Any) -> dict[str, Any]:
    """Every register's bits, as arrays."""
    names = list(result.data.keys())  # DataBin is mapping-like, not a dict
    return {name: np.asarray(result.data[name].array) for name in names}


# --- the wire format -----------------------------------------------------------------------


def test_the_payload_round_trips_and_its_rules_name_the_field() -> None:
    job = digital_job()
    text = cq.formats.dumps(job)
    assert json.loads(text) == job
    assert _digital.rows(job) == 2
    assert _digital.shots_total(job) == 20
    payload = job["payload"]["digital"]
    assert payload["seed"] is None
    assert payload["parameters"] == 8
    angles = [a for op in payload["ops"] for a in op["angles"]]
    assert all(isinstance(a, dict) for a in angles)  # unbound: affine in the rows

    def refused(doc: dict[str, Any], words: str) -> None:
        with pytest.raises(FormatError, match=words):
            _jobs.job(doc)

    def change(**fields: Any) -> dict[str, Any]:
        doc = copy.deepcopy(job)
        doc["payload"]["digital"].update(fields)
        return doc

    refused(change(register=[[0.0, 0.0, 1.0], [5.0, 0.0]]), r"each atom is \[x, y\]")
    refused(change(qubits=3), "atoms of the register")
    refused(change(measured=[0, 0]), "distinct qubits")
    refused(change(measured=[2]), "distinct qubits")
    refused(change(rows=[[0.0] * 8, [0.0] * 7]), r"rows\[1\] has 7 values")
    refused(change(parameters=2), "names a parameter outside")
    op = {"gate": "cz", "qubits": [0, 2], "angles": []}
    refused(change(ops=[op]), r"ops\[0\]: a qubit is outside")
    refused(change(ops=[{"gate": "rz", "qubits": [0], "angles": []}]), "takes 1 qubit")
    refused(change(ops=[{"gate": "cz", "qubits": [0, 1], "angles": [1.0]}]), "takes 2 qubit")
    angle = {"const": 0.0, "index": [1, 0], "coeff": [1.0, 2.0]}
    refused(change(ops=[{"gate": "rz", "qubits": [0], "angles": [angle]}]), "increasing order")
    angle = {"const": 0.0, "index": [1], "coeff": [1.0, 2.0]}
    refused(change(ops=[{"gate": "rz", "qubits": [0], "angles": [angle]}]), "one entry each")
    angle = {"const": 0.0, "index": [1], "coeff": [0.0]}
    refused(change(ops=[{"gate": "rz", "qubits": [0], "angles": [angle]}]), "non-zero")
    barrier = {"gate": "barrier", "qubits": [0, 1], "angles": []}
    assert _jobs.job(change(ops=[barrier])).payload.digital is not None
    refused({**job, "target": "emu:cpu", "session_id": None}, "emu:\\* digital jobs")
    refused({**job, "session_id": "6f1c0000-0000-4000-8000-000000000000"}, "session_id")
    refused({**job, "spec": cq.devices.get("cosmiq-ref-1").model_dump(mode="json")}, "spec")
    refused({**job, "groups": [{"start": 0, "stop": 2, "seed": None}]}, "groups")
    refused({**job, "observables": [{"kind": "density"}]}, "observables")
    refused({**job, "gradient": {"kind": "jacobian"}}, "gradient")
    refused({**job, "shots": 1001}, "1 to 1000 shots")
    refused({**job, "shots": None}, "1 to 1000 shots")
    many = change(rows=[[0.0] * 8] * 101)
    refused({**many, "shots": 1000}, "100000 shots")
    refused({**job, "emulator": {**job["emulator"], "method": "krylov"}}, "emulator")
    refused({**job, "run": {**job["run"], "noise": "device"}}, "run")
    refused({**job, "limits": {"max_seconds": 3601}}, "max_seconds")
    both = {**job, "payload": {**job["payload"], "schedule": None}}
    refused(both, "one of the three")


def test_the_helpers_count_either_payload_and_chunk_by_the_cap() -> None:
    analog = {"shots": 7, "payload": {"schedule": {"rows": [[1.0]] * 3}}}
    assert _digital.rows(analog) == 3
    assert _digital.shots_total(analog) == 21
    assert _digital.chunk_rows(100) == 256
    assert _digital.chunk_rows(390) == 256
    assert _digital.chunk_rows(391) == 255
    assert _digital.chunk_rows(1000) == 100
    assert _digital.chunks(5, 1000) == [(0, 5)]
    assert _digital.chunks(250, 1000) == [(0, 100), (100, 200), (200, 250)]


def test_a_digital_result_is_a_result_document() -> None:
    answer = execute(digital_job(), lease=LEASE)
    model = _jobs.result(answer)
    assert model.outputs.digital is not None
    assert model.reports == []
    assert model.vqpu is not None
    assert model.vqpu.profile_version == "1.0.0"
    assert model.outputs.digital.bits.shape == [2, 10, 2]
    assert answer["vqpu"]["shots_total"] == 20
    assert answer["warnings"] == []
    assert answer["box"] == {"cosmiq": cq.__version__, "capabilities_version": "2.0.0"}
    assert "seed" not in json.dumps(answer["outputs"])
    broken = copy.deepcopy(answer)
    broken["outputs"]["digital"]["bits"]["shape"] = [2, 10, 3]
    with pytest.raises(FormatError, match="needs"):
        _jobs.result(broken)
    empty = {**answer, "outputs": {"expectations": {}, "standard_error": {}}}
    with pytest.raises(FormatError, match="a report per row group"):
        _jobs.result(empty)


# --- the box -------------------------------------------------------------------------------


def failed(answer: dict[str, Any], code: str) -> str:
    assert "error" in answer, answer
    assert answer["error"]["code"] == code, answer["error"]
    return str(answer["error"]["message"])


def test_the_box_takes_one_seed_the_leases_or_locals() -> None:
    job = digital_job()
    leased = execute(job, lease=LEASE)
    seeded = copy.deepcopy(job)
    seeded["payload"]["digital"]["seed"] = "4242"
    assert execute(seeded)["outputs"] == leased["outputs"]  # the same root
    other = execute(job, lease={**LEASE, "seed": "4243"})
    assert other["outputs"] != leased["outputs"]
    assert "lease" in failed(execute(job), "invalid_job")
    assert "is null" in failed(execute(seeded, lease=LEASE), "invalid_job")
    assert "lease.seed" in failed(execute(job, lease={"seed": "x", "max_atoms": 2}), "invalid_job")


def test_the_box_refuses_what_its_profile_and_lease_dont_allow() -> None:
    future = digital_job(target="vqpu:cosmiq-ref-1-future")
    assert "no digital profile" in failed(execute(future, lease=LEASE), "invalid_job")
    old = digital_job()
    old["payload"]["digital"]["profile_version"] = "0.9.0"
    answer = execute(old, lease=LEASE)
    assert "0.9.0" in failed(answer, "unsupported_capabilities")
    assert answer["error"]["details"] == {"device": "cosmiq-ref-1", "job": "0.9.0", "box": "1.0.0"}
    small = {"seed": "1", "max_atoms": 1}
    assert "2 atoms, above" in failed(execute(digital_job(), lease=small), "invalid_job")
    far = digital_job()
    far["payload"]["digital"]["register"] = [[0.0, 0.0], [20.0, 0.0]]
    assert "cz_range_um" in failed(execute(far, lease=LEASE), "invalid_job")
    blank = digital_job()
    blank["payload"]["digital"].update(parameters=0, rows=[[], []], ops=[])
    blank_answer = execute(blank, lease=LEASE)
    bits = _ndarray.decode(blank_answer["outputs"]["digital"]["bits"])
    assert bits.shape == (2, 10, 2)


def test_the_programs_angles_are_the_clients_dense_affine_ones() -> None:
    affine = {"const": 0.5, "index": [2], "coeff": [2.0]}
    payload = _digital.DigitalPayload.model_validate(
        {
            "profile_version": "1.0.0",
            "register": [[0.0, 0.0]],
            "qubits": 1,
            "parameters": 3,
            "ops": [
                {"gate": "rz", "qubits": [0], "angles": [affine]},
                {"gate": "r", "qubits": [0], "angles": [1, 0.25]},
            ],
            "measured": [0],
            "rows": [[0.0, 0.0, 0.0]],
        }
    )
    program = box.program(payload)
    assert program.ops[0].angles[0] == Angle((0.0, 0.0, 2.0), 0.5)
    zero = (0.0,) * 3
    assert program.ops[1].angles == (Angle(zero, 1.0), Angle(zero, 0.25))
    assert program.measures == {0: 0}
    assert program.parameters == ("p0", "p1", "p2")


# --- B1: unbound on the wire -----------------------------------------------------------------


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_b1_a_binding_is_sent_unbound_the_circuit_once_per_job(
    site: DigitalSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unbound(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("assign_parameters was called: the binding left the client bound")

    monkeypatch.setattr(QuantumCircuit, "assign_parameters", unbound)
    qc, _ = circuit_8()
    values = np.random.default_rng(81).uniform(-PI, PI, size=(1000, 8))
    reg = chain(2)
    with qpu(site) as handle:
        result = SamplerV2(session=handle, register=reg).run([(qc, values)], shots=100).result()
    sent = site.posted()
    assert [len(job["payload"]["digital"]["rows"]) for job in sent] == [256, 256, 256, 232]
    first = sent[0]["payload"]["digital"]
    for k, job in enumerate(sent):
        text = _canonical.encode(job)
        assert text.count('"ops":') == 1  # the circuit, once
        assert job["payload"]["digital"]["ops"] == first["ops"]
        start = 256 * k
        rows = np.asarray(job["payload"]["digital"]["rows"])
        assert np.array_equal(rows, values[start : start + rows.shape[0]])  # as bound, exactly
        assert job["payload"]["digital"]["seed"] is None
        assert job["shots"] == 100
    pub = result[0]
    assert pub.data.meas.shape == (1000,)
    assert pub.data.meas.num_shots == 100
    assert pub.metadata["jobs"] == 4
    assert pub.metadata["seed"] is None
    assert pub.metadata["profile_version"] == "1.0.0"
    assert pub.metadata["target"] == REF


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_b1_at_1000_shots_1000_rows_are_10_jobs_of_100(
    site: DigitalSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    def zeros(compiled: Any, points: Any, shots: int, seed: int) -> Any:  # the jobs, not the run
        return np.zeros((points.shape[0], shots, compiled.program.num_qubits), dtype=bool)

    monkeypatch.setattr(box, "sample", zeros)
    monkeypatch.setattr(QuantumCircuit, "assign_parameters", lambda *a, **k: 1 / 0)
    qc, _ = circuit_8()
    values = np.zeros((1000, 8))
    with qpu(site) as handle:
        result = SamplerV2(session=handle, register=chain(2)).run([(qc, values)], shots=1000)
        assert result.result()[0].metadata["jobs"] == 10
    assert [len(job["payload"]["digital"]["rows"]) for job in site.posted()] == [100] * 10


# --- B2: the box equals local ------------------------------------------------------------------


def b2_pubs() -> list[tuple[str, str, cq.Register, Any, int, int]]:
    """10 pubs: (name, device, register, pub, shots, seed); each fits one job."""
    rng = np.random.default_rng(8102)
    out: list[tuple[str, str, cq.Register, Any, int, int]] = []
    t = Parameter("t")
    one = QuantumCircuit(1)
    one.r(t, 0.3, 0)
    one.measure_all()
    angles = np.linspace(0, PI, 5).reshape(5, 1)
    out.append(("1q rows", "cosmiq-ref-1", chain(1), (one, angles), 200, 11))
    bell = QuantumCircuit(2)
    h(bell, 0)
    h(bell, 1)
    bell.cz(0, 1)
    h(bell, 1)
    bell.rz(t, 1)
    bell.measure_all()
    out.append(("bell", "cosmiq-ref-1", chain(2), (bell, [[0.1], [1.2], [2.0]]), 150, 12))
    rand3 = random_native(3, 6, rng, chain(3))
    rand3.add_register(ClassicalRegister(3, "c"))
    for c, q in enumerate([2, 0, 1]):
        rand3.measure(q, c)
    out.append(("random 3, permuted", "cosmiq-ref-1", chain(3), rand3, 120, 13))
    rand4 = random_native(4, 8, rng, chain(4))
    rand4.add_register(ClassicalRegister(2, "a"))
    rand4.add_register(ClassicalRegister(2, "b"))
    for c, q in enumerate([3, 1, 0, 2]):
        rand4.measure(q, c)
    out.append(("random 4, two registers", "cosmiq-ref-1", chain(4), rand4, 100, 14))
    tri = cq.Register.triangular(2, 3, 5.0)
    rand5 = random_native(5, 5, rng, tri)
    rand5.add_register(ClassicalRegister(4, "part"))  # clbit 3 is never written
    for c, q in enumerate([4, 0, 2]):
        rand5.measure(q, c)
    out.append(("random 5, partial", "cosmiq-ref-1", tri, rand5, 80, 15))
    a, b = Parameter("a"), Parameter("b")
    grid = QuantumCircuit(3)
    grid.r(a, b, 0)
    grid.cz(0, 1)
    grid.r(b, 0.2, 1)
    grid.cz(1, 2)
    grid.rz(a, 2)
    grid.measure_all()
    values = rng.uniform(-PI, PI, size=(4, 3, 2))
    out.append(("2-D bindings", "cosmiq-ref-1", chain(3), (grid, values), 60, 16))
    out.append(("ideal device", "cosmiq-ref-1-ideal", chain(2), (bell, [[0.4], [2.5]]), 150, 17))
    rand6 = random_native(6, 5, rng, chain(6))
    rand6.barrier()
    rand6.r(PI / 3, 0.1, range(6))  # a global pulse
    rand6.measure_all()
    out.append(("random 6, global pulse", "cosmiq-ref-1", chain(6), rand6, 60, 18))
    affine = QuantumCircuit(4)
    affine.r(2 * t + 1, 0.5, 0)
    affine.cz(0, 1)
    affine.rz(-t / 2, 1)
    affine.r(PI / 2, t - 0.25, 3)
    affine.measure_all()
    out.append(("affine angles", "cosmiq-ref-1", chain(4), (affine, [[0.0], [0.7], [1.9]]), 90, 19))
    wide = QuantumCircuit(3)
    wide.r(t, PI / 2, range(3))
    wide.cz(0, 1)
    wide.measure_all()
    rows = np.linspace(-PI, PI, 40).reshape(40, 1)
    out.append(("40 rows", "cosmiq-ref-1", chain(3), (wide, rows), 50, 20))
    return out


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_b2_the_box_the_vqpu_local_and_the_local_sampler_agree_bitwise(site: DigitalSite) -> None:
    passed = 0
    pubs = b2_pubs()
    for name, device, reg, pub, shots, seed in pubs:
        mine = SamplerV2(device=device, register=reg, noise=True, seed=seed)
        expected = counts(mine.run([pub], shots=shots).result()[0])
        here = SamplerV2(session=local(), device=device, register=reg, seed=seed)
        in_process = here.run([pub], shots=shots).result()[0]
        assert in_process.metadata["jobs"] == 1
        assert in_process.metadata["seed"] == seed
        site.lease_seed = seed  # the site's lease for the next job
        with qpu(site, f"vqpu:{device}") as handle:
            remote = SamplerV2(session=handle, register=reg).run([pub], shots=shots).result()[0]
        sent = site.posted()[-1]
        direct = execute(sent, lease={"seed": str(seed), "max_atoms": 20})
        fetched = next(j for j in site.jobs.values() if j["_body"] is sent)["result"]
        same = (
            all(np.array_equal(v, counts(in_process)[k]) for k, v in expected.items())
            and all(np.array_equal(v, counts(remote)[k]) for k, v in expected.items())
            and direct["outputs"] == fetched["outputs"]
        )
        assert same, name
        passed += same
    assert passed == len(pubs) == 10


def test_a_pub_of_several_jobs_seeds_job_k_from_its_root() -> None:
    qc, _ = circuit_8()
    values = np.random.default_rng(3).uniform(-1, 1, size=(5, 8))
    reg = chain(2)
    sampler = SamplerV2(session=local(), device="cosmiq-ref-1", register=reg, seed=99)
    whole = sampler.run([(qc, values)], shots=500).result()[0]  # 200 rows a job: 1 job
    assert whole.metadata["jobs"] == 1
    r = _remote.remote(local(), reg, "cosmiq-ref-1", 99, {})
    program = prepare(qc, r.profile, r.positions, False).program
    built = _remote.jobs(program, [0, 1], r, np.repeat(values, 50, axis=0), 1000, 99, 0)
    seeds = [job["payload"]["digital"]["seed"] for job in built]
    assert seeds[0] == "99"
    assert len(set(seeds)) == len(seeds) == 3
    assert seeds[1] == str(child_seed(99, "digital-job", 1))
    fresh = SamplerV2(session=local(), device="cosmiq-ref-1", register=reg)
    assert isinstance(fresh.run([(qc, values)], shots=10).result()[0].metadata["seed"], int)


# --- the client's checks -----------------------------------------------------------------------


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_b7_an_emu_session_is_refused_as_digital_target(site: DigitalSite) -> None:
    for target in ("emu:cpu", "emu:gpu"):
        with session(target, max_minutes=5, api_key=KEY, url=site.url) as box_session:
            for kind in (SamplerV2, EstimatorV2):
                with pytest.raises(CapabilityRefusal, match="DIGITAL_TARGET") as caught:
                    kind(session=box_session, register=chain(2))
                assert target in str(caught.value)
    assert site.posted() == []


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_remote_primitives_check_their_arguments(site: DigitalSite) -> None:
    reg = chain(2)
    with pytest.raises(TypeError, match=r"cq\.remote session"):
        SamplerV2(session=object(), register=reg)
    with pytest.raises(FormatError, match="noise= isn't taken"):
        SamplerV2(session=local(), device="cosmiq-ref-1", register=reg, noise=False)
    with pytest.raises(FormatError, match="max_memory= isn't taken"):
        EstimatorV2(session=local(), device="cosmiq-ref-1", register=reg, max_memory=10)
    with pytest.raises(TypeError, match="need device="):
        SamplerV2(session=local(), register=reg)
    with pytest.raises(ValueError, match="seed must be"):
        SamplerV2(session=local(), device="cosmiq-ref-1", register=reg, seed=-1)
    with pytest.raises(ValueError, match="below 2\\*\\*63"):
        SamplerV2(session=local(), device="cosmiq-ref-1", register=reg, seed=2**63)
    with pytest.raises(CapabilityRefusal, match="DIGITAL_DEVICE"):
        SamplerV2(session=local(), device="cosmiq-ref-1-future", register=reg)
    with pytest.raises(TypeError, match="cosmiq Register"):
        SamplerV2(session=local(), device="cosmiq-ref-1", register=[1, 2])  # type: ignore[arg-type]
    with pytest.raises(CapabilityRefusal, match="DIGITAL_SIZE"):
        SamplerV2(session=local(), device="cosmiq-ref-1", register=chain(17))
    with pytest.raises(ValueError, match="default_shots"):
        SamplerV2(session=local(), device="cosmiq-ref-1", register=reg, default_shots=0)
    with qpu(site) as handle:
        with pytest.raises(FormatError, match="seed= isn't taken"):
            SamplerV2(session=handle, register=reg, seed=1)
        with pytest.raises(FormatError, match="leave device out"):
            SamplerV2(session=handle, register=reg, device="cosmiq-ref-1-ideal")
        assert isinstance(SamplerV2(session=handle, register=reg, device="cosmiq-ref-1"), SamplerV2)
        sampler = SamplerV2(session=handle, register=reg)
        qc, _ = circuit_8()
        with pytest.raises(FormatError, match="1 to 1000 shots"):
            sampler.run([(qc, np.zeros(8))], shots=1001)
        far = QuantumCircuit(2)
        far.cz(0, 1)
        with pytest.raises(CapabilityRefusal, match="DIGITAL_RANGE"):
            SamplerV2(session=handle, register=cq.Register.chain(2, 9.0)).run([far], shots=10)
        bad = QuantumCircuit(1)
        bad.h(0)
        with pytest.raises(CapabilityRefusal, match="DIGITAL_GATE"):
            sampler.run([bad], shots=10)
    future = qpu(site, "vqpu:cosmiq-ref-1-future")  # a vqpu:* session sends nothing yet
    with pytest.raises(CapabilityRefusal, match="DIGITAL_DEVICE"):
        SamplerV2(session=future, register=reg)
    direct = _remote.RemoteSamplerV2(session=local(), device="cosmiq-ref-1", register=reg)
    assert isinstance(direct, SamplerV2)
    assert site.posted() == []


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_vqpu_samplers_default_shots_are_the_targets_maximum(site: DigitalSite) -> None:
    qc, _ = circuit_8()
    with qpu(site) as handle:
        sampler = SamplerV2(session=handle, register=chain(2))
        pub = sampler.run([(qc, np.zeros(8))]).result()[0]  # no shots=: accepted
        with pytest.raises(FormatError, match="1 to 1000 shots"):
            sampler.run([(qc, np.zeros(8))], shots=1001)
        with pytest.raises(FormatError, match="1 to 1000 shots"):
            SamplerV2(session=handle, register=chain(2), default_shots=1001)
    assert pub.metadata["shots"] == 1000  # the target's maximum, not Qiskit's 1,024
    assert pub.data.meas.num_shots == 1000
    assert [job["shots"] for job in site.posted()] == [1000]


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_site_with_digital_jobs_off_answers_vqpu_digital_disabled(site: DigitalSite) -> None:
    site.digital_enabled = False
    qc, _ = circuit_8()
    with qpu(site) as handle:
        job = SamplerV2(session=handle, register=chain(2)).run([(qc, np.zeros(8))], shots=10)
        with pytest.raises(RemoteError, match="switched off") as caught:
            job.result()
    assert caught.value.code == "VQPU_DIGITAL_DISABLED"
    assert site.posted() == []


def test_a_result_that_isnt_a_digital_ones_is_refused() -> None:
    answer = execute(digital_job(), lease=LEASE)
    assert _remote.bits([answer], 10, 2).shape == (2, 10, 2)
    with pytest.raises(FormatError, match="not \\[rows, 11, 2\\]"):
        _remote.bits([answer], 11, 2)
    analog = copy.deepcopy(answer)
    del analog["outputs"]["digital"]
    analog["reports"] = [{"device": "cosmiq-ref-1", "dt": 0.004, "n_cells": 1, "wall_seconds": 0.0}]
    with pytest.raises(FormatError, match=r"no outputs\.digital"):
        _remote.bits([analog], 10, 2)


def test_a_circuit_without_measurements_returns_no_registers() -> None:
    qc = QuantumCircuit(QuantumRegister(2))
    qc.cz(0, 1)
    sampler = SamplerV2(session=local(), device="cosmiq-ref-1", register=chain(2), seed=1)
    pub = sampler.run([qc], shots=4).result()[0]
    assert list(pub.data.keys()) == []
    assert pub.metadata["shots"] == 4


# --- the remote estimator ------------------------------------------------------------------


def ghz() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    h(qc, 0)
    for a in range(2):
        h(qc, a + 1)
        qc.cz(a, a + 1)
        h(qc, a + 1)
    return qc


def test_the_remote_estimator_measures_qubit_wise_commuting_groups() -> None:
    reg = chain(3)
    observables = [
        SparsePauliOp.from_list([("ZZI", 1.0), ("IZZ", 0.5)]),
        SparsePauliOp.from_list([("XXX", 2.0), ("III", -1.0)]),
        SparsePauliOp.from_list([("ZII", 1.0)]),
        SparsePauliOp.from_list([("YYX", 1.0)]),
    ]
    estimator = EstimatorV2(session=local(), device="cosmiq-ref-1-ideal", register=reg, seed=5)
    pub = estimator.run([(ghz(), observables)], precision=0.05).result()[0]
    exact = EstimatorV2(device="cosmiq-ref-1-ideal", register=reg)
    want = exact.run([(ghz(), observables)]).result()[0].data.evs
    evs, stds = pub.data.evs, pub.data.stds
    assert pub.metadata["shots"] == 400
    assert pub.metadata["profile_version"] == "1.0.0"
    assert evs[0] == 1.5
    assert stds[0] == 0.0  # eigenvalues: every shot agrees
    assert evs[1] == 1.0
    assert stds[1] == 0.0
    assert abs(evs[2] - want[2]) <= 5 * 0.05
    assert stds[2] > 0
    assert abs(evs[3] - want[3]) <= 5 * 0.05
    assert pub.metadata["jobs"] == len(_remote.groups(["ZZI", "IZZ", "XXX", "ZII", "YYX"])) == 3


def test_the_remote_estimator_runs_only_the_rows_a_group_needs() -> None:
    t = Parameter("t")
    qc = QuantumCircuit(1)
    qc.r(t, PI / 2, 0)  # RY(t)
    obs = [SparsePauliOp("Z"), SparsePauliOp("X")]
    estimator = EstimatorV2(session=local(), device="cosmiq-ref-1-ideal", register=chain(1))
    pub = estimator.run([(qc, obs, [[0.0], [PI / 2]])], precision=0.1).result()[0]
    assert pub.data.evs.tolist() == [1.0, 1.0]
    assert pub.data.stds.tolist() == [0.0, 0.0]
    assert pub.metadata["jobs"] == 2
    assert pub.metadata["shots"] == 100
    ident = estimator.run([(qc, SparsePauliOp.from_list([("I", 3.0)]), [0.0])]).result()[0]
    assert ident.data.evs == 3.0
    assert ident.metadata["jobs"] == 0
    assert ident.metadata["profile_version"] is None
    assert ident.metadata["shots"] == 400


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_remote_estimators_precision_sets_its_shots(site: DigitalSite) -> None:
    with qpu(site) as handle:
        estimator = EstimatorV2(session=handle, register=chain(1))
        with pytest.raises(FormatError, match="at most 1000"):
            estimator.run([(QuantumCircuit(1), SparsePauliOp("Z"))], precision=0.03)
        with pytest.raises(FormatError, match="above 0"):
            estimator.run([(QuantumCircuit(1), SparsePauliOp("Z"))], precision=0.0)
        pub = estimator.run([(QuantumCircuit(1), SparsePauliOp("Z"))]).result()[0]
    assert pub.metadata["shots"] == 400
    assert pub.metadata["seed"] is None
    assert site.posted()[0]["shots"] == 400
    assert abs(pub.data.evs - 1.0) <= 5 * math.sqrt(0.01 / 400) + 0.05  # readout errors enter


def test_qubit_wise_groups_are_greedy_in_order() -> None:
    assert _remote.groups(["ZI", "IZ", "XI", "ZZ", "XX"]) == [
        ({1: "Z", 0: "Z"}, ["ZI", "IZ", "ZZ"]),
        ({1: "X", 0: "X"}, ["XI", "XX"]),
    ]
    ops = _remote.basis_ops({0: "X", 1: "Y", 2: "Z"}, 1)
    assert [(op.qubits, op.angles[0].const, op.angles[1].const) for op in ops] == [
        ((0,), -PI / 2, PI / 2),
        ((1,), PI / 2, 0.0),
    ]


# --- B5: receipts ------------------------------------------------------------------------------


def golden() -> dict[str, Any]:
    found: dict[str, Any] = json.loads(GOLDEN.read_text(encoding="utf-8"))
    return found


def test_b5_verify_takes_the_sites_signed_goldens() -> None:
    data = golden()
    keys = data["keys"]
    assert keys[0]["public_key"] == PUBLIC  # the fake site's fixed test key, never a real one
    digital, analog = data["digital"], data["analog"]
    passed = 0
    receipt = verify(digital["view"], keys, job=digital["job"], job_id=digital["view"]["id"])
    passed += receipt["profile_version"] == "1.0.0"
    tampered = copy.deepcopy(digital["view"])
    tampered["receipt"]["calibration_id"] = "cosmiq-ref-1/2026-12-01T00:00Z"
    with pytest.raises(RemoteError, match="signature") as caught:
        verify(tampered, keys, job=digital["job"])
    passed += caught.value.code == "bad_receipt"
    changed = copy.deepcopy(digital["view"])
    changed["receipt"]["profile_version"] = "1.0.1"
    with pytest.raises(RemoteError, match="signature") as caught:
        verify(changed, keys, job=digital["job"])
    passed += caught.value.code == "bad_receipt"
    old = verify(analog["view"], keys, job=analog["job"], job_id=analog["view"]["id"])
    passed += "profile_version" not in old
    assert passed == 4


def resigned(view: dict[str, Any]) -> dict[str, Any]:
    """The view with its receipt signed again by the test key (the goldens' and the fake's)."""
    data = _canonical.encode(view["receipt"], signed=True).encode("utf-8")
    view["signature"] = base64.b64encode(SIGNING.sign(data)).decode()
    return view


def test_verify_wants_a_digital_receipt_to_name_its_results_profile() -> None:
    data = golden()
    keys, digital = data["keys"], data["digital"]
    assert verify(resigned(copy.deepcopy(digital["view"])), keys, job=digital["job"])
    unnamed = copy.deepcopy(digital["view"])
    del unnamed["receipt"]["profile_version"]
    with pytest.raises(RemoteError, match="profile_version its result ran"):
        verify(resigned(unnamed), keys, job=digital["job"])
    with pytest.raises(RemoteError, match="profile_version its result ran"):
        verify(resigned(copy.deepcopy(unnamed)), keys)  # no job: the result names a profile
    other = copy.deepcopy(digital["view"])
    other["result"]["vqpu"]["profile_version"] = "1.0.1"
    other["receipt"]["result_digest"] = _canonical.sha256(other["result"], signed=True)
    with pytest.raises(RemoteError, match="profile_version its result ran"):
        verify(resigned(other), keys, job=digital["job"])
    analog = copy.deepcopy(data["analog"]["view"])
    analog["receipt"]["profile_version"] = "1.0.0"  # on an analog result: nothing ran a profile
    with pytest.raises(RemoteError, match="profile_version its result ran"):
        verify(resigned(analog), keys)


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_fake_sites_digital_receipt_verifies(site: DigitalSite) -> None:
    qc, _ = circuit_8()
    with qpu(site) as handle:
        SamplerV2(session=handle, register=chain(2)).run([(qc, np.zeros(8))], shots=5).result()
        handle.status()
        job = next(iter(site.jobs.values()))
        view = site.view(job)
        receipt = verify(view, handle.status().keys, job=job["_body"], job_id=job["id"])
    assert receipt["profile_version"] == "1.0.0"


# --- B6: rehearsal -----------------------------------------------------------------------------


def test_b6_a_digital_job_in_a_rehearsal_is_refused_before_booking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calibration = "cosmiq-ref-1/2026-11-14T00:00Z"
    status = cq.remote.TargetStatus(REF, "online", 0, None, calibration, 2.0, 2.0, 20, ())
    found = _rehearse.snapshot_of(status, REF)
    (tmp_path / _env.SNAPSHOT_FILE).write_bytes(_rehearse._json(found.document()))
    monkeypatch.setenv(_env.RUNTIME, "local")
    monkeypatch.setenv(_env.RUNTIME_DIR, str(tmp_path))
    monkeypatch.setenv(_env.REHEARSE, REF)
    monkeypatch.setenv(_env.REHEARSE_SEED, "11")
    monkeypatch.delenv(_env.RESUME, raising=False)
    monkeypatch.setattr(_env, "bypass_count", lambda: 0)
    _rehearse.reset()
    try:
        qc, _ = circuit_8()
        rehearsed = cq.remote.session(REF)
        assert isinstance(rehearsed, _rehearse.RehearsalSession)
        job = SamplerV2(session=rehearsed, register=chain(2)).run([(qc, np.zeros(8))], shots=10)
        with pytest.raises(RefusedError, match="REHEARSAL_DIGITAL") as caught:
            job.result()
        assert caught.value.code == "REHEARSAL_DIGITAL"
        child = _rehearse.active()
        assert child is not None
        assert child.jobs == 0  # k unchanged
        log = tmp_path / _rehearse.JOBS_FILE
        assert not log.exists() or _rehearse.read_log(log) == []  # no booking, no log line
    finally:
        _rehearse.reset()
