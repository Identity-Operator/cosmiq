"""A remote run's process as the box's executor starts it (7b R1, R2, R21, R22, L7, L8), against
the fake site: the generated two-line entry file, in a fresh interpreter, with R2's environment
and a 0600 access file outside the workdir. The test plays the worker: it downloads the package
the laptop uploaded, checks it, unpacks it (with `code/.cosmiq/package.json`), and starts the run.

The worker's own side (PDEATHSIG, the SIGKILL at + 110 s, the status mapping) is the site half's;
here: a whole submitted run (with R4's gate item: a bypass labels everything), an early SIGINT at
0, 5, 50 and 500 ms after spawn, a deadline stop and a deadline exit, and a refused access file."""

import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cosmiq.remote import _http
from cosmiq.runtime import _box, _env, attach

from ._fake_site import KEY, FakeRuntimeSite
from .fixtures import toy
from .test_box import write_package

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]

ENTRY_NAME = "__cosmiq_runtime__.py"
WAIT = 180.0


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeRuntimeSite]:
    monkeypatch.setenv(_http.INSECURE, "1")
    for name in ("COSMIQ_API_KEY", "COSMIQ_URL", _env.RUNTIME, _env.ON_BOX, _env.RESUME):
        monkeypatch.delenv(name, raising=False)
    with FakeRuntimeSite(wait_cap=0.5) as fake:
        yield fake


def _as_the_executor() -> None:
    """The run's SIGINT as B's executor starts it in runtime mode (L23): at its default, and
    blocked in the signal mask, so a SIGINT sent while the interpreter starts stays pending
    until cosmiq's guard has its hold in place (the 11 Nov re-gate: at 5 ms one landed during
    `site`'s import and was a fatal error, exit 1). The default matters too: a pytest started in
    the background (as on the gate box: `nohup ... &`) ignores SIGINT, and an ignored signal
    stays ignored across exec (the first box run's 0 and 5 ms cases ended `completed`)."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})


class Worker:
    """The worker's part, for one run: its workdir, access file and process."""

    def __init__(self, base: Path, site: FakeRuntimeSite, rid: str, token: str) -> None:
        self.site = site
        self.rid = rid
        self.token = token
        self.work = base / f"work-{rid[:8]}"
        self.access = base / f"access-{rid[:8]}" / "runtime.json"
        self.access.parent.mkdir(parents=True)
        self.process: subprocess.Popen[bytes] | None = None

    def unpack(self, package: bytes, cfg: object) -> None:
        """What B's R5.5 does: unpack every member (package.json too) under `code/`."""
        with tarfile.open(fileobj=io.BytesIO(package), mode="r:gz") as tar:
            tar.extractall(self.work / "code", filter="data")
        (self.work / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")

    def start(
        self,
        entry: str,
        *,
        deadline_in: float = 3600.0,
        mode: int = 0o600,
        resume_from: str | None = None,
        resume: list[dict[str, Any]] | None = None,
    ) -> float:
        """Write the access file and the entry file, and start the run; its deadline D."""
        deadline = time.monotonic() + deadline_in
        doc = {
            "format": "cosmiq.runtime-access/1",
            "runtime_id": self.rid,
            "site_url": self.site.url,
            "token": self.token,
            "image_id": None,  # L12: a box off the pinned image, as 7c's dev boxes
            "deadline_monotonic": deadline,
            "resume_from": resume_from,
            "resume": resume or [],
        }
        self.access.write_text(json.dumps(doc), encoding="utf-8")
        os.chmod(self.access, mode)
        (self.work / ENTRY_NAME).write_text(_box.ENTRY_FILE, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", "/root"),
            "LANG": "C.UTF-8",
            "OMP_NUM_THREADS": "1",  # the executor's default
            **_box.environment(str(self.work), entry, str(self.access), local_stack=True),
        }
        self.process = subprocess.Popen(  # noqa: S603 (this interpreter, the entry file)
            [sys.executable, "-u", ENTRY_NAME],
            cwd=self.work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=_as_the_executor,
        )
        return deadline

    def wait(self) -> tuple[int, list[dict[str, Any]], str]:
        assert self.process is not None
        out, err = self.process.communicate(timeout=WAIT)
        lines = [json.loads(line) for line in out.decode().splitlines() if line.startswith("{")]
        return self.process.returncode, lines, err.decode(errors="replace")


def lease(base: Path, site: FakeRuntimeSite, rid: str) -> Worker:
    """The worker's lease of a submitted run: its code downloaded and checked (B R5.5)."""
    token = site.lease(rid, "running")
    run = site.runtimes[rid]
    upload = site.uploads[run["_upload"]]
    done = _http.get_signed(site.get_url(upload["path"]), 16 << 20)
    assert done.ok
    assert hashlib.sha256(done.body).hexdigest() == run["_sha256"]
    worker = Worker(base, site, rid, token)
    worker.unpack(done.body, run["_cfg"])
    return worker


def test_a_submitted_run_end_to_end_with_r4s_gate_item(
    tmp_path: Path, site: FakeRuntimeSite
) -> None:
    """The laptop submits; the box runs it; the laptop reads its events, result, checkpoint and
    log. The run bypasses an emulator refusal in step 0 (R4's gate item, E8): every label says
    so: each checkpoint's header and object create, the `unverified` event, the `status` event,
    `RemoteRun.unverified` and `RemoteCheckpoint.unverified`."""
    run = toy.train.submit({"steps": 6, "save_every": 2, "bypass": True}, api_key=KEY, url=site.url)
    worker = lease(tmp_path, site, run.id)
    worker.start("runtime.fixtures.toy:train")
    code, stdout, err = worker.wait()
    assert code == 0, err
    site.finish(run.id, "completed")
    events = list(run.events())
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert events[0]["type"] == "start"
    assert events[-1]["type"] == "status"
    assert events[0]["image_id"] is None
    assert events[0]["threads"] == 1
    assert [e["seq"] for e in stdout] == [e["seq"] for e in events]
    assert run.result()["steps"] == 6
    creates = site.objects_of(run.id)
    committed = site.committed(run.id)
    skipped = [e["step"] for e in events if e["type"] == "upload_skipped"]
    # Each save is committed or replaced by a newer one (a save still waiting may be), never
    # both. A save replaced while its create was in flight has an object at the site that is
    # never committed (RemoteUploader: "a newer save replaces one still waiting for its
    # create"): on CI's slower runners step 3's create answered after step 5 was saved.
    assert sorted(committed + skipped) == [1, 3, 5], (creates, skipped)
    assert {o["step"] for o in creates} - set(committed) <= set(skipped), (creates, skipped)
    assert committed[-1] == 5
    assert all(o["count"] >= 1 for o in creates)
    assert len([e for e in events if e["type"] == "unverified"]) == 1
    assert events[-1]["unverified"] is True
    assert events[-1]["unverified_bypass_count"] >= 1
    run.refresh()
    assert run.unverified
    checkpoint = run.checkpoint()
    assert checkpoint is not None
    assert checkpoint.unverified
    assert checkpoint.load().header["unverified"] is True
    text = run.logs()
    assert text is not None
    assert "cosmiq.uploads {" in text
    assert worker.token not in text
    assert "token=" not in text


@pytest.mark.parametrize("delay_ms", [0, 5, 50, 500])
def test_an_early_sigint_is_a_stop(tmp_path: Path, site: FakeRuntimeSite, delay_ms: int) -> None:
    """R1: SIGINT at 0, 5, 50 and 500 ms after spawn. Before the interpreter-start guard the
    process dies by SIGINT (returncode -2); after it, the SIGINT is held and the run stops at
    its first boundary (exit 130). The worker maps both to `stopped`."""
    rid, token = site.runtime(entry="runtime.fixtures.toy:train")
    worker = Worker(tmp_path, site, rid, token)
    package = toy_package()
    worker.unpack(package, {"steps": 3, "save_every": 1})
    worker.start("runtime.fixtures.toy:train")
    assert worker.process is not None
    time.sleep(delay_ms / 1000)
    worker.process.send_signal(signal.SIGINT)
    code, stdout, err = worker.wait()
    assert code in (130, -signal.SIGINT), (delay_ms, code, err)
    if code == 130:
        assert stdout[-1]["status"] == "stopped"
        assert stdout[-1]["final_commit"] is True
        assert stdout[-1]["code"] is None  # a stop, not the deadline's: STOPPED (L21)
    if delay_ms == 500:
        assert code == 130, err  # the guard holds by then


def toy_package() -> bytes:
    from cosmiq.runtime import _pack
    from cosmiq.runtime._manifest import ImageManifest

    return _pack.pack(toy.train.function, toy.train.include, ImageManifest.local()).data


STUCK = """
import os
import time
from cosmiq.runtime import steps

def stuck(cfg):
    time.sleep(60)  # outside the steps window: only the deadline guard ends it

def exits(cfg):
    os._exit(124)  # a user's own 124: no marker

def square(x):
    return x * x

def pooled(cfg):  # a spawn pool, as DataLoader's or torch.multiprocessing's on CUDA
    import multiprocessing
    print("pooled")  # so log.txt isn't empty: an empty log isn't uploaded
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.map(square, [2, 3])

def masks(cfg):  # L23: is SIGINT blocked in the run's own process, and in a child it starts?
    import signal
    import subprocess
    import sys
    probe = "import signal; print(signal.SIGINT in signal.pthread_sigmask(signal.SIG_BLOCK, []))"
    child = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    print("masks")
    own = signal.SIGINT in signal.pthread_sigmask(signal.SIG_BLOCK, [])
    return {"own": own, "child": child.stdout.strip(), "rc": child.returncode}

def loop(cfg):
    state = {"n": [0]}
    for step in steps(100000, state=state, save_every=100000):
        state["n"][0] += 1
        time.sleep(0.02)
    return state["n"][0]
"""


def own_package(worker: Worker, function: str) -> str:
    module = f"own_{uuid.uuid4().hex[:8]}"
    entry = f"{module}:{function}"
    write_package(worker.work / "code", {f"{module}.py": STUCK.encode()}, entry)
    (worker.work / "cfg.json").write_text("{}", encoding="utf-8")
    return entry


def test_the_deadline_guard_exits_124_with_its_marker(
    tmp_path: Path, site: FakeRuntimeSite
) -> None:
    """R22: at D - 5 s the run writes `.deadline_exit` and exits 124, even when its function
    ignores the stop the guard asked for at D - 120 s; a user's own exit 124 leaves no marker."""
    rid, token = site.runtime()
    worker = Worker(tmp_path, site, rid, token)
    entry = own_package(worker, "stuck")
    began = time.monotonic()
    deadline = worker.start(entry, deadline_in=8.0)
    code, _, err = worker.wait()
    assert code == 124, err
    assert time.monotonic() - began < 30.0
    assert time.monotonic() >= deadline - 5.0 - 0.5
    marker = json.loads((worker.work / ".deadline_exit").read_text(encoding="ascii"))
    assert marker == {"final_commit": False}
    other, other_token = site.runtime()
    own = Worker(tmp_path, site, other, other_token)
    own_entry = own_package(own, "exits")
    own.start(own_entry)
    assert own.wait()[0] == 124
    assert not (own.work / ".deadline_exit").exists()


def test_a_deadline_stop_and_the_workers_sigint_together_still_save(
    tmp_path: Path, site: FakeRuntimeSite
) -> None:
    """R22 (final check B2): the guard's stop at D - 120 s and the worker's SIGINT within 10 ms
    of it: no SIGINT raises on the box, so the boundary saves and commits, and the run stops."""
    rid, token = site.runtime()
    worker = Worker(tmp_path, site, rid, token)
    entry = own_package(worker, "loop")
    deadline = worker.start(entry, deadline_in=_box.GUARD_STOP + 6.0)
    assert worker.process is not None
    time.sleep(max(0.0, deadline - _box.GUARD_STOP - time.monotonic()))
    worker.process.send_signal(signal.SIGINT)
    worker.process.send_signal(signal.SIGINT)
    code, stdout, err = worker.wait()
    assert code == 130, err
    end = stdout[-1]
    assert (end["status"], end["final_commit"]) == ("stopped", True)
    assert end["code"] == "DEADLINE"  # L21: the site's stopped / DEADLINE
    assert site.committed(rid) == [end["last_save"]]


def test_a_spawn_child_never_runs_the_run_again(tmp_path: Path, site: FakeRuntimeSite) -> None:
    """cM4: a spawn (or forkserver) child runs the main script again as `__mp_main__`; under the
    real two-line entry file, `boot()` does nothing there. The run completes with the pool's
    answer, one `start` event and one log object."""
    rid, token = site.runtime()
    worker = Worker(tmp_path, site, rid, token)
    entry = own_package(worker, "pooled")
    worker.start(entry)
    code, stdout, err = worker.wait()
    assert code == 0, err
    assert stdout[-1]["status"] == "completed"
    stored = site.stored_events(rid)
    assert [e["type"] for e in stored].count("start") == 1
    assert [e["seq"] for e in stored] == list(range(1, len(stored) + 1))
    assert site.runtimes[rid]["result"] == [4, 9]
    assert len(site.objects_of(rid, "log")) == 1
    log = site.storage[site.objects_of(rid, "log")[0]["path"]].decode()
    assert "bootstrapping phase" not in log


def test_the_worker_starts_a_run_as_the_executor_does() -> None:
    """L23: as B's executor in runtime mode, the test's Worker starts the run with SIGINT at its
    default (so CPython installs its own handler; an ignored SIGINT would stay ignored) and
    blocked in the signal mask."""
    probe = (
        "import signal; print(signal.getsignal(signal.SIGINT) is signal.default_int_handler, "
        "signal.SIGINT in signal.pthread_sigmask(signal.SIG_BLOCK, []))"
    )
    done = subprocess.run(  # noqa: S603 (this interpreter, a fixed probe)
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
        preexec_fn=_as_the_executor,
    )
    assert done.stdout.split() == ["True", "True"]


def test_the_run_and_the_children_it_starts_have_sigint_unblocked(
    tmp_path: Path, site: FakeRuntimeSite
) -> None:
    """L23: the run starts with SIGINT blocked, and the guard unblocks it in the run's process
    before any of the user's code, so the run and a child process it starts get SIGINT as usual."""
    rid, token = site.runtime()
    worker = Worker(tmp_path, site, rid, token)
    entry = own_package(worker, "masks")
    worker.start(entry)
    code, stdout, err = worker.wait()
    assert code == 0, err
    assert stdout[-1]["status"] == "completed"
    assert site.runtimes[rid]["result"] == {"own": False, "child": "False", "rc": 0}


def test_an_access_file_others_can_read_ends_the_run_before_any_request(
    tmp_path: Path, site: FakeRuntimeSite
) -> None:
    rid, token = site.runtime()
    worker = Worker(tmp_path, site, rid, token)
    entry = own_package(worker, "exits")
    worker.start(entry, mode=0o644)
    code, stdout, _ = worker.wait()
    assert code == 2
    assert (stdout[-1]["type"], stdout[-1]["code"]) == ("status", "RUNTIME_ACCESS")
    assert site.requests == []
    assert attach(rid, api_key=KEY, url=site.url).status == "running"
