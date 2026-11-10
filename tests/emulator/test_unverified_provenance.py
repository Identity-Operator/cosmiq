"""`unverified=` lives on the emulator object, and every bypass leaves a trace (Stage 6c-1,
contracts C5, exit 6): the reason's rules, read-only, the log line at construction and at
unpickling, the warning at the user's line, `last_report`, and the process-wide count, by
exactly one per call that bypassed and passed its pre-run checks (4 threads, 1,000 calls),
inherited by a forked child and 0 in a spawned one. Lint rules 4 and 5 (no global switch) are
test_refusal_lint.py's."""

import copy
import dataclasses
import io
import logging
import os
import pickle
import select
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError, UnverifiedWarning
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    _blockade_memory,
    _provenance,
    density,
    probabilities,
    projector,
    unverified_bypass_count,
)
from cosmiq.emulator import _blockade as engine
from cosmiq.emulator import _blockade_envelope as env
from reference._schedules import spec_with

REF = get("cosmiq-ref-1")
OM, DM = env.OMEGA_MAX, env.DELTA_MAX
SRC = Path(cq.__file__).resolve().parent


def sweep() -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [0.0, OM, OM, 0.0]), cq.pwl([0.0, 4.0], [-40.0, DM])
    )


def chain(n: int) -> cq.Schedule:
    return cq.Schedule.from_drive(cq.Register.chain(n, 4.8), cq.Drive(sweep()))


# --- the reason, on the object only ----------------------------------------------------------


@pytest.mark.parametrize("bad", ["", "   ", "x" * 501, 3, b"why", ["a"]])
def test_a_blank_or_odd_reason_is_refused(bad: Any) -> None:
    with pytest.raises(FormatError, match="unverified= is the reason to run past refusals"):
        Emulator(unverified=bad)


def test_the_reason_is_read_only_and_shown() -> None:
    emulator = Emulator(space="blockade", unverified="  a scaling study  ")
    assert emulator.unverified == "a scaling study"
    assert Emulator(unverified="x" * 500).unverified == "x" * 500
    assert Emulator().unverified is None
    with pytest.raises(AttributeError):
        emulator.unverified = "something else"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        emulator.last_report = None  # type: ignore[misc]
    assert "unverified='a scaling study'" in repr(emulator)
    assert "unverified" not in repr(Emulator())
    assert not any("unverified" in key for key in emulator.state_dict())
    site = emulator._unverified_site
    assert site is not None
    assert site.startswith(__file__ + ":")


def test_building_and_unpickling_log_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="cosmiq.emulator")
    emulator = Emulator(space="blockade", unverified="a study")
    built = [r for r in caplog.records if r.name == "cosmiq.emulator"]
    assert len(built) == 1
    assert "built with unverified='a study'" in built[0].getMessage()
    assert built[0].levelno == logging.WARNING
    caplog.clear()
    Emulator(space="blockade")
    assert caplog.records == []
    copies = [
        pickle.loads(pickle.dumps(emulator)),  # noqa: S301 (our own bytes)
        copy.deepcopy(emulator),
    ]
    buffer = io.BytesIO()
    torch.save(emulator, buffer)
    buffer.seek(0)
    copies.append(torch.load(buffer, weights_only=False))
    unpickled = [r for r in caplog.records if r.name == "cosmiq.emulator"]
    assert len(unpickled) == 3
    assert all("unpickled with unverified='a study'" in r.getMessage() for r in unpickled)
    for copied in copies:
        assert copied.unverified == "a study"
        assert copied.last_report is None


def test_an_old_pickle_without_the_flag_is_strict() -> None:
    emulator = Emulator(space="blockade")
    state = emulator.__getstate__()
    del state["_unverified"], state["_unverified_site"]
    fresh = Emulator.__new__(Emulator)
    fresh.__setstate__(state)
    assert fresh.unverified is None


# --- the report and last_report --------------------------------------------------------------


def small() -> cq.AnalogProgram:
    """Two atoms in the full space, targeted at cosmiq-ref-1 (test_api's program)."""
    from emulator.test_api import program

    return program()


def test_last_report_follows_the_last_successful_call() -> None:
    emulator = Emulator(space="blockade", unverified="a study")
    assert emulator.last_report is None
    with pytest.warns(UnverifiedWarning):
        result = emulator.run(chain(10), spec=REF, observables=[density()])
    assert emulator.last_report is result.report
    assert "UNVERIFIED (a study): bypassed BLK_SIZE; no accuracy claim applies" in str(
        result.report
    )
    with pytest.raises(cq.CapabilityError):
        emulator.run(chain(10), spec=REF, observables=[density()], keep_state=True)
    assert emulator.last_report is None  # a refused call leaves none (m15)
    tested = emulator.run(chain(8), spec=REF, observables=[density()])
    assert emulator.last_report is tested.report
    assert (tested.report.verified, tested.report.bypassed, tested.report.reason) == (
        True,
        (),
        None,
    )
    assert "UNVERIFIED" not in str(tested.report)


def test_forward_and_vjp_set_it() -> None:
    emulator = Emulator(observable=density())
    with torch.no_grad():
        value = emulator(small()())
    assert value.shape == (1, 2)
    first = emulator.last_report
    assert first is not None
    assert first.verified
    emulator.vjp(small()().to_data(), [density()], {"density": [[1.0, 0.0]]})
    assert emulator.last_report is not None
    assert emulator.last_report is not first
    with pytest.raises(FormatError):
        emulator.vjp(small()().to_data(), [density()], {"wrong": [[1.0, 0.0]]})
    assert emulator.last_report is None
    emulator(small()())
    with pytest.raises(FormatError, match="has shape"):  # after its run: no report either
        emulator.vjp(small()().to_data(), [density()], {"density": [[1.0, 0.0, 0.0]]})
    assert emulator.last_report is None


# --- the warning, at the user's line ---------------------------------------------------------


def test_the_warning_points_at_the_callers_line() -> None:
    emulator = Emulator(space="blockade", observable=density(), unverified="a study")
    with pytest.warns(UnverifiedWarning) as caught:
        emulator.run(chain(10), spec=REF, observables=[density()])
    targeted = dataclasses.replace(chain(10), device="cosmiq-ref-1")  # forward takes no spec=
    with pytest.warns(UnverifiedWarning) as forward:
        emulator(targeted)
    for record in (caught[0], forward[0]):
        assert record.filename == __file__
        warning = record.message
        assert isinstance(warning, UnverifiedWarning)
        assert warning.reason == "a study"
        assert warning.site.startswith(__file__ + ":")
        assert warning.codes == ("BLK_SIZE",)
        text = str(warning)
        assert text.startswith(f"unverified run (a study; emulator built at {warning.site}): ")
        assert text.splitlines()[-1] == "no accuracy claim applies to this result"


def test_the_stack_walk_stops_at_the_top() -> None:
    assert _provenance.site().startswith(__file__ + ":")
    assert all(prefix.endswith(os.sep) for prefix in _provenance._INSIDE)
    assert any(Path(prefix).resolve() == SRC for prefix in _provenance._INSIDE)


# --- the count -------------------------------------------------------------------------------


class Stop(Exception):  # noqa: N818 (a test's signal)
    pass


def test_the_count_rises_by_one_per_call_that_bypassed(monkeypatch: pytest.MonkeyPatch) -> None:
    """4 threads, 1,000 calls past the point of record; each stops at the subspace (the count
    stands for a call refused after it). Tested calls and calls refused before it don't count."""

    def stop(*args: Any, **kwargs: Any) -> None:
        raise Stop

    monkeypatch.setattr(engine.Subspace, "__init__", stop)
    emulator = Emulator(space="blockade", unverified="a study")
    before = unverified_bypass_count()
    errors: list[BaseException] = []

    def calls(count: int) -> None:
        for _ in range(count):
            try:
                emulator.run(chain(10), spec=REF, observables=[density()])
            except Stop:
                pass
            except BaseException as error:  # reported below
                errors.append(error)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnverifiedWarning)
        threads = [threading.Thread(target=calls, args=(250,)) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert errors == []
    assert unverified_bypass_count() == before + 1000
    with pytest.raises(Stop):
        emulator.run(chain(8), spec=REF, observables=[density()])  # tested: no bypass
    with pytest.raises(cq.CapabilityError):
        emulator.run(chain(10), spec=REF, observables=[density()], keep_state=True)
    with pytest.raises(MemoryError):
        Emulator(space="blockade", unverified="x", max_memory=10).run(chain(10), spec=REF)
    weak = spec_with({"species.c6": 862690.0})  # BLK_C6 bypassed, then the regime check fails
    with pytest.raises(cq.CapabilityError) as regime:
        emulator.run(chain(8), spec=weak, observables=[density()])
    assert regime.value.codes == ("BLK_REGIME",)  # type: ignore[attr-defined]
    assert unverified_bypass_count() == before + 1000  # the point of record is after it (m8)


def test_the_readouts_refusals_come_before_the_point_of_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit m1: a projector of the wrong length, and probabilities() above 2 GiB, are refused
    before the memory guard, the count and the warning."""

    def never(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the guard ran")

    monkeypatch.setattr(_blockade_memory, "check", never)
    emulator = Emulator(space="blockade", unverified="a study")
    before = unverified_bypass_count()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnverifiedWarning)
        with pytest.raises(FormatError, match=r"has 9 bits for 10 atoms"):
            emulator.run(chain(10), spec=REF, observables=[projector("101010101")])
        with pytest.raises(MemoryError, match=r"^\[PROBS_LARGE\] probabilities for 1 row"):
            emulator.run(chain(29), spec=REF, observables=[probabilities()])
    assert unverified_bypass_count() == before
    assert emulator.last_report is None


def test_a_forked_child_inherits_the_count_and_a_fresh_lock() -> None:
    _provenance.record_bypass()
    parent = unverified_bypass_count()
    read, write = os.pipe()
    with warnings.catch_warnings():  # Python 3.12 warns about forking a threaded process
        warnings.simplefilter("ignore", DeprecationWarning)
        _provenance._LOCK.acquire()  # held at the fork: the child must not wait for it
        try:
            pid = os.fork()
            if pid == 0:  # pragma: no cover (the child, which coverage doesn't follow)
                os.write(write, str(unverified_bypass_count()).encode())
                os._exit(0)
        finally:
            _provenance._LOCK.release()
    os.close(write)
    ready, _, _ = select.select([read], [], [], 30)
    assert ready, "the forked child didn't answer: its lock wasn't fresh"
    assert int(os.read(read, 64).decode()) == parent
    os.close(read)
    os.waitpid(pid, 0)


def test_a_spawned_child_starts_at_zero() -> None:
    _provenance.record_bypass()
    assert unverified_bypass_count() >= 1
    code = "import cosmiq.emulator as e; print(e.unverified_bypass_count())"
    out = subprocess.run(  # noqa: S603 (this interpreter, a fixed line)
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=300
    )
    assert out.stdout.strip() == "0"


def test_the_lock_is_made_again_after_a_fork() -> None:
    old = _provenance._LOCK
    _provenance._relock()
    assert _provenance._LOCK is not old
    assert unverified_bypass_count() >= 0


def test_the_count_is_read_only_and_only_its_module_keeps_it() -> None:
    """m10: `_BYPASSES` appears in `_provenance.py` only, and no decision reads the count."""
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name != "_provenance.py":
            assert "_BYPASSES" not in text, path
        if path.parent.name == "emulator" and path.name not in ("_provenance.py", "__init__.py"):
            assert "unverified_bypass_count" not in text, path
    assert not hasattr(cq.emulator, "_BYPASSES")
    started = time.perf_counter()
    assert isinstance(unverified_bypass_count(), int)
    assert time.perf_counter() - started < 1.0
