"""C1-e (contracts §2.6, §5): the CPU thread count chosen per call. `threads="auto"` lowers
torch's count by `_threads.TABLE` only while nobody set one (no ENV, no `set_num_threads` after
`import cosmiq`, no `threads=k`), restores it after success and after an exception, leaves CUDA
alone, and changes no result beyond 1e-14."""

import json
import os
import threading
from collections.abc import Iterator
from typing import Any, Literal

import pytest
import torch

from cosmiq import _threads_seen
from cosmiq._errors import FormatError
from cosmiq.emulator import _engine, _threads
from cosmiq.emulator._contracts import EngineOptions, Problem
from cosmiq.emulator._engine import evolve
from emulator.test_trajectory import recorded

F64 = torch.float64
C6 = 5420158.53
CPU, CUDA = torch.device("cpu"), torch.device("cuda")


def chain(atoms: int, cells: int = 4, batch: int = 1, *, seed: int = 0) -> Problem:
    g = torch.Generator().manual_seed(seed)
    grid = torch.stack([7.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
    return Problem(
        dt=0.004,
        omega=4.0 + 8.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64),
        phase=torch.rand(batch, cells, generator=g, dtype=F64),
        detuning=10.0 * torch.rand(batch, cells, atoms, generator=g, dtype=F64) - 5.0,
        positions=grid[None],
        c6=C6,
    )


def at(count: int, monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    """torch at `count` threads, recorded as the count at import, none of ENV set: "auto"
    chooses. torch's own count comes back afterwards. The usable CPUs are held above any count
    here (their cap is test_threads_usable.py's), so the table alone decides."""
    before = torch.get_num_threads()
    for name in _threads.ENV:
        monkeypatch.delenv(name, raising=False)
    torch.set_num_threads(count)
    monkeypatch.setattr(_threads_seen, "AT_IMPORT", count)
    monkeypatch.setattr(_threads, "_usable", lambda: 1024)
    try:
        yield count
    finally:
        torch.set_num_threads(before)


@pytest.fixture
def three(monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    yield from at(3, monkeypatch)


@pytest.fixture
def eight(monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    yield from at(8, monkeypatch)


# --- choose -----------------------------------------------------------------------------------


def test_auto_takes_the_first_entry_whose_bound_covers_two_to_the_n_times_b(three: int) -> None:
    assert _threads.TABLE == ((10, 1), (11, 2), (12, 1))
    for atoms, batch, expected in (
        (2, 1, 1),
        (10, 1, 1),
        (2, 256, 1),  # S = 2^10
        (8, 4, 1),
        (11, 1, 2),
        (10, 2, 2),  # 2^11
        (9, 3, 2),  # S = 1536: the 2^11 entry
        (10, 3, 1),  # S = 3072: the 2^12 entry
        (12, 1, 1),
        (13, 1, None),  # past the table: torch's count is left
        (10, 5, None),  # S = 5120 > 2^12
        (16, 64, None),
    ):
        assert _threads.choose(atoms, batch, "auto", CPU) == expected, (atoms, batch)


def test_auto_only_lowers_the_count(monkeypatch: pytest.MonkeyPatch, three: int) -> None:
    monkeypatch.setattr(_threads, "TABLE", ((4, 2), (6, 16)))
    assert _threads.choose(4, 1, "auto", CPU) == 2
    assert _threads.choose(3, 2, "auto", CPU) == 2  # S = 16 = 2^4
    assert _threads.choose(3, 3, "auto", CPU) == 3  # the 2^6 entry, 16, held to torch's 3
    assert _threads.choose(7, 1, "auto", CPU) is None


@pytest.mark.parametrize("name", _threads.ENV)
def test_a_count_in_the_environment_turns_auto_off(
    monkeypatch: pytest.MonkeyPatch, three: int, name: str
) -> None:
    monkeypatch.setenv(name, "4")
    assert _threads.choose(2, 1, "auto", CPU) is None
    assert _threads.choose(2, 1, 2, CPU) == 2  # threads=k still forces k
    monkeypatch.setenv(name, "")  # set to nothing: no count
    assert _threads.choose(2, 1, "auto", CPU) == 1


def test_a_set_num_threads_after_import_turns_auto_off(three: int) -> None:
    torch.set_num_threads(2)
    assert _threads.choose(2, 1, "auto", CPU) is None
    assert _threads.choose(2, 1, 5, CPU) == 5
    torch.set_num_threads(three)
    assert _threads.choose(2, 1, "auto", CPU) == 1


def test_an_int_forces_its_count_even_above_torchs(three: int) -> None:
    assert _threads.choose(16, 64, 5, CPU) == 5
    assert _threads.choose(2, 1, 1, CPU) == 1


def test_torch_and_cuda_leave_the_count_alone(three: int) -> None:
    assert _threads.choose(2, 1, "torch", CPU) is None
    settings: list[int | Literal["auto", "torch"]] = ["auto", "torch", 2]
    for setting in settings:
        assert _threads.choose(2, 1, setting, CUDA) is None
        with _threads.applied(2, 1, setting, CUDA) as note:
            assert torch.get_num_threads() == three
        assert note is None
    with _threads.applied(2, 1, "torch", CPU) as note:
        assert torch.get_num_threads() == three
    assert note is None


# --- applied ----------------------------------------------------------------------------------


def test_applied_sets_the_count_and_restores_it(three: int) -> None:
    with _threads.applied(2, 1, "auto", CPU) as note:
        assert torch.get_num_threads() == 1
    assert note == "threads: 1 (cosmiq's choice for 2^N·B = 4; torch had 3)"
    assert torch.get_num_threads() == three
    with _threads.applied(11, 1, "auto", CPU) as note:
        assert torch.get_num_threads() == 2
    assert note == "threads: 2 (cosmiq's choice for 2^N·B = 2048; torch had 3)"
    with _threads.applied(2, 1, 5, CPU) as note:
        assert torch.get_num_threads() == 5
    assert note == "threads: 5 (threads=5)"
    assert torch.get_num_threads() == three


@pytest.mark.parametrize(("setting", "inside"), [("auto", 1), (2, 2)])
def test_applied_restores_the_count_after_an_exception(
    three: int, setting: Any, inside: int
) -> None:
    seen: list[int] = []

    def failing() -> None:
        with _threads.applied(4, 1, setting, CPU):
            seen.append(torch.get_num_threads())
            raise RuntimeError("inside")

    with pytest.raises(RuntimeError, match="inside"):
        failing()
    assert seen == [inside]
    assert torch.get_num_threads() == three


def test_auto_at_torchs_own_count_sets_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    for _ in at(1, monkeypatch):
        assert _threads.choose(2, 1, "auto", CPU) == 1
        with _threads.applied(2, 1, "auto", CPU) as note:
            assert torch.get_num_threads() == 1
        assert note is None  # nothing lowered, nothing said
        with _threads.applied(2, 1, 1, CPU) as forced:
            pass
        assert forced == "threads: 1 (threads=1)"  # the user's count is always said


class _PerThread:
    """torch's count as its OpenMP builds keep it, standing in for torch's own: one count per
    thread, and a thread's first read takes the count last set in any thread (torch's lazy
    start), or the count at the start when none was."""

    def __init__(self, count: int) -> None:
        self.last = count
        self.mine = threading.local()

    def get(self) -> int:
        if not hasattr(self.mine, "count"):
            self.mine.count = self.last
        count: int = self.mine.count
        return count

    def set(self, count: int) -> None:
        self.mine.count = count
        self.last = count


class _Pool:
    """torch's count as one value for the whole process (a build without per-thread counts)."""

    def __init__(self, count: int) -> None:
        self.count = count

    def get(self) -> int:
        return self.count

    def set(self, count: int) -> None:
        self.count = count


def _stand_in(monkeypatch: pytest.MonkeyPatch, counts: _PerThread | _Pool) -> None:
    """torch's get/set replaced by `counts`, 23 at import, none of ENV set, the usable CPUs
    above any count (as in `at`)."""
    for name in _threads.ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch, "get_num_threads", counts.get)
    monkeypatch.setattr(torch, "set_num_threads", counts.set)
    monkeypatch.setattr(_threads_seen, "AT_IMPORT", 23)
    monkeypatch.setattr(_threads, "_usable", lambda: 1024)


@pytest.fixture
def per_thread(monkeypatch: pytest.MonkeyPatch) -> _PerThread:
    counts = _PerThread(23)
    _stand_in(monkeypatch, counts)
    assert torch.get_num_threads() == 23  # this thread starts at 23
    return counts


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> _Pool:
    shared = _Pool(23)
    _stand_in(monkeypatch, shared)
    return shared


def overlapped(
    first: Any,
    second: Any,
    *,
    a_leaves_first: bool = True,
    b_starts_late: bool = False,
    b_atoms: int = 2,
) -> dict[str, Any]:
    """Thread A enters `applied` (2 atoms) with `first`; thread B then enters (`b_atoms`) with
    `second` while A is inside; A leaves first, or B does. Each records its own thread's count
    before, inside, while the other is inside, alone and after, ordered by events.
    `b_starts_late`: B reads no count until A is inside (a thread that starts during A's call)."""
    a_in, b_in, a_seen, first_out = (threading.Event() for _ in range(4))
    ready = threading.Barrier(2, timeout=10)
    seen: dict[str, Any] = {}

    def a() -> None:
        seen["a before"] = torch.get_num_threads()
        ready.wait()
        with _threads.applied(2, 1, first, CPU) as note:
            seen["a in"] = (note, torch.get_num_threads())
            a_in.set()
            assert b_in.wait(10)
            seen["a with b"] = torch.get_num_threads()
            a_seen.set()
            if not a_leaves_first:
                assert first_out.wait(10)
                seen["a alone"] = torch.get_num_threads()
        seen["a after"] = torch.get_num_threads()
        seen["a chooses"] = _threads.choose(2, 1, "auto", CPU)
        if a_leaves_first:
            first_out.set()

    def b() -> None:
        if not b_starts_late:
            seen["b before"] = torch.get_num_threads()
        ready.wait()
        assert a_in.wait(10)
        if b_starts_late:
            seen["b before"] = torch.get_num_threads()
        with _threads.applied(b_atoms, 1, second, CPU) as note:
            seen["b in"] = (note, torch.get_num_threads())
            b_in.set()
            assert a_seen.wait(10)
            if a_leaves_first:
                assert first_out.wait(10)
                seen["b alone"] = torch.get_num_threads()
        seen["b after"] = torch.get_num_threads()
        seen["b chooses"] = _threads.choose(2, 1, "auto", CPU)
        if not a_leaves_first:
            first_out.set()

    workers = [threading.Thread(target=a), threading.Thread(target=b)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(20)
    assert not any(worker.is_alive() for worker in workers)
    assert {"a after", "b after"} <= seen.keys(), seen  # neither thread failed
    return seen


AUTO_4 = "threads: 1 (cosmiq's choice for 2^N·B = 4; torch had 23)"


@pytest.mark.parametrize("a_leaves_first", [True, False])
def test_overlapping_calls_each_run_at_their_own_count_and_get_their_own_back(
    per_thread: _PerThread, a_leaves_first: bool
) -> None:
    # A "auto" sets 1 on its thread (torch had 23); B threads=4 starts while A is inside and
    # sets 4 on its own. Neither sees the other's, and each gets 23 back whoever leaves first.
    seen = overlapped("auto", 4, a_leaves_first=a_leaves_first)
    assert (seen["a before"], seen["b before"]) == (23, 23)
    assert seen["a in"] == (AUTO_4, 1)
    assert seen["b in"] == ("threads: 4 (threads=4)", 4)
    assert seen["a with b"] == 1
    assert seen.get("b alone", seen.get("a alone")) == (4 if a_leaves_first else 1)
    assert (seen["a after"], seen["b after"]) == (23, 23)
    # So "auto" still chooses afterwards, in both threads and in this one.
    assert (seen["a chooses"], seen["b chooses"]) == (1, 1)
    assert _threads.choose(2, 1, "auto", CPU) == 1
    assert _threads._HOLDS == {}
    # Two int callers, likewise.
    seen = overlapped(3, 5, a_leaves_first=a_leaves_first)
    assert (seen["a in"], seen["b in"]) == (
        ("threads: 3 (threads=3)", 3),
        ("threads: 5 (threads=5)", 5),
    )
    assert seen["a with b"] == 3
    assert (seen["a after"], seen["b after"]) == (23, 23)
    assert _threads._HOLDS == {}


@pytest.mark.parametrize(
    ("second", "b_atoms", "inside"),
    [
        ("auto", 13, (None, 23)),  # past the table: run at 23, not at A's 1
        ("auto", 2, (AUTO_4, 1)),  # decided from 23: the table's 1, said as usual
        (4, 2, ("threads: 4 (threads=4)", 4)),
    ],
)
def test_a_thread_that_starts_during_a_call_isnt_left_at_its_count(
    per_thread: _PerThread, second: Any, b_atoms: int, inside: tuple[str | None, int]
) -> None:
    """B starts while A holds 1, so torch hands B A's 1 (the stand-in's lazy start): B is
    taken to be at the 23 beneath it, "auto" stays on, and B gets 23 back, not 1."""
    seen = overlapped("auto", second, b_starts_late=True, b_atoms=b_atoms)
    assert seen["a in"] == (AUTO_4, 1)
    assert seen["b before"] == 1  # borrowed from A's call
    assert seen["b in"] == inside
    assert seen["a with b"] == 1
    assert (seen["a after"], seen["b after"]) == (23, 23)
    assert (seen["a chooses"], seen["b chooses"]) == (1, 1)
    assert _threads._HOLDS == {}


def test_a_count_set_in_one_thread_turns_auto_off_there_only(per_thread: _PerThread) -> None:
    seen: list[tuple[str | None, int]] = []

    def worker() -> None:
        torch.set_num_threads(5)  # the user's, after import, in this thread
        with _threads.applied(2, 1, "auto", CPU) as note:
            seen.append((note, torch.get_num_threads()))
        seen.append((None, torch.get_num_threads()))

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(20)
    assert seen == [(None, 5), (None, 5)]  # left alone, and kept
    with _threads.applied(2, 1, "auto", CPU) as note:
        assert torch.get_num_threads() == 1
    assert note == AUTO_4  # this thread still at 23: "auto" chooses here
    assert torch.get_num_threads() == 23


@pytest.mark.parametrize("a_leaves_first", [True, False])
def test_overlapping_calls_leave_no_count_set_where_it_is_process_wide(
    pool: _Pool, a_leaves_first: bool
) -> None:
    # One count for the process: B reads A's 1, is taken to be at the 23 beneath it, and
    # whoever leaves last puts 23 back.
    seen = overlapped("auto", 4, a_leaves_first=a_leaves_first)
    assert seen["a in"] == (AUTO_4, 1)
    assert seen["b in"] == ("threads: 4 (threads=4)", 4)
    assert (seen["a after"], seen["b after"], pool.count) == (23, 23, 23)
    assert _threads._HOLDS == {}
    assert _threads.choose(2, 1, "auto", CPU) == 1


def _process_wide() -> bool:
    """Whether torch's count is one for the process on this build (a count set in another
    thread shows in this one), rather than one per OS thread (its OpenMP builds)."""
    mine = torch.get_num_threads()
    worker = threading.Thread(target=torch.set_num_threads, args=(mine + 1,))
    worker.start()
    worker.join(20)
    shared = torch.get_num_threads() == mine + 1
    torch.set_num_threads(mine)  # this thread's count, and the one a new thread starts from
    return shared


@pytest.mark.parametrize("a_leaves_first", [True, False])
def test_overlapping_calls_on_torch_each_keep_their_own_count(
    three: int, a_leaves_first: bool
) -> None:
    """Real torch, no stand-in: two threads, each inside `applied` with its own int, read their
    own count inside and their own original count after, whoever leaves first."""
    process_wide = _process_wide()
    seen = overlapped(4, 5, a_leaves_first=a_leaves_first)
    assert seen["a in"] == ("threads: 4 (threads=4)", 4)
    assert seen["b in"][0] == "threads: 5 (threads=5)"
    assert torch.get_num_threads() == three  # this thread's count, untouched or put back
    assert _threads._HOLDS == {}
    assert _threads._HELD.depth == 0
    if process_wide:
        assert (seen["a after"], seen["b after"]) == (three, three)  # nothing left set
        pytest.skip(
            "torch's thread count is process-wide on this build, so each thread can't keep "
            "its own; checked only that no count is left set"
        )
    assert seen["b in"][1] == 5
    assert seen["a with b"] == 4  # B's 5 didn't reach A
    assert seen.get("b alone", seen.get("a alone")) == (5 if a_leaves_first else 4)
    assert seen["a after"] == seen["a before"]
    assert seen["b after"] == seen["b before"]


def test_a_thread_started_during_a_call_on_torch_isnt_left_at_its_count() -> None:
    """Real torch, no stand-in: thread A holds an int count; thread B starts while it does,
    records the count it picked up, and runs "auto" past the table (which leaves the count
    alone). B mustn't be left at A's count, and this thread's count must come back as it was,
    whatever torch keeps per thread on this build."""
    before = torch.get_num_threads()
    torch.set_num_threads(before)  # the count a new thread starts from, on lazy-start builds
    held = 2 if before != 2 else 3
    a_in, release = threading.Event(), threading.Event()
    seen: dict[str, Any] = {}

    def a() -> None:
        with _threads.applied(2, 1, held, CPU) as note:
            seen["a in"] = (note, torch.get_num_threads())
            a_in.set()
            assert release.wait(10)

    def b() -> None:
        seen["b picked up"] = torch.get_num_threads()
        with _threads.applied(13, 1, "auto", CPU):  # 2^13 rows: past the table
            seen["b in"] = torch.get_num_threads()
        seen["b after"] = torch.get_num_threads()

    first = threading.Thread(target=a)
    first.start()
    try:
        assert a_in.wait(10)
        second = threading.Thread(target=b)
        second.start()
        second.join(20)
        assert not second.is_alive()
    finally:
        release.set()
        first.join(20)
    assert not first.is_alive()
    found = (
        f"B picked up {seen.get('b picked up')}, ran at {seen.get('b in')} and was left at "
        f"{seen.get('b after')}; A held {held}; this thread had {before}; the count at import "
        f"is {_threads_seen.AT_IMPORT}"
    )
    assert seen.get("a in") == (f"threads: {held} (threads={held})", held), found
    assert "b after" in seen, found  # B finished
    assert torch.get_num_threads() == before, found
    assert _threads._HOLDS == {}, found
    if held == _threads_seen.AT_IMPORT:
        pytest.skip(
            f"torch's count at import is {held}, A's held count, so B may rightly be at it "
            f"({found})"
        )
    assert seen["b after"] != held, found


def test_a_torch_or_cuda_call_inside_a_held_count_doesnt_join(per_thread: _PerThread) -> None:
    with _threads.applied(2, 1, "auto", CPU):
        cases: tuple[tuple[Literal["auto", "torch"] | int, torch.device], ...] = (
            ("torch", CPU),
            ("auto", CUDA),
            (4, CUDA),
        )
        for setting, device in cases:
            with _threads.applied(2, 1, setting, device) as note:
                assert (note, torch.get_num_threads(), _threads._HELD.depth) == (None, 1, 1)
        assert torch.get_num_threads() == 1
    assert (torch.get_num_threads(), _threads._HELD.depth, _threads._HOLDS) == (23, 0, {})


def test_nested_calls_restore_after_an_exception(per_thread: _PerThread) -> None:
    seen: list[tuple[str | None, int, int]] = []

    def inner() -> None:
        with _threads.applied(2, 1, "auto", CPU), _threads.applied(2, 1, 6, CPU) as note:
            seen.append((note, torch.get_num_threads(), _threads._HELD.depth))
            raise RuntimeError("inner")

    with pytest.raises(RuntimeError, match="inner"):
        inner()
    assert seen == [(None, 1, 2)]
    assert (torch.get_num_threads(), _threads._HELD.depth, _threads._HOLDS) == (23, 0, {})


# --- evolve -----------------------------------------------------------------------------------


def spied(monkeypatch: pytest.MonkeyPatch, name: str, fail: bool = False) -> list[int]:
    """The thread count each call of `_engine.<name>` ran at."""
    counts: list[int] = []
    real = getattr(_engine, name)

    def spy(*args: Any, **kwargs: Any) -> Any:
        counts.append(torch.get_num_threads())
        if fail:
            raise RuntimeError("inside evolve")
        return real(*args, **kwargs)

    monkeypatch.setattr(_engine, name, spy)
    return counts


def test_evolve_runs_at_the_chosen_count_and_notes_it(
    monkeypatch: pytest.MonkeyPatch, three: int
) -> None:
    counts = spied(monkeypatch, "_split_or_krylov")
    p = chain(6)  # above N_DENSE: split
    auto = evolve(p, EngineOptions())
    assert auto.info.notes[-1] == "threads: 1 (cosmiq's choice for 2^N·B = 64; torch had 3)"
    assert sum("threads:" in n for n in auto.info.notes) == 1
    own = evolve(p, EngineOptions(threads="torch"))
    assert not any(n.startswith("threads:") for n in own.info.notes)
    forced = evolve(p, EngineOptions(threads=2))
    assert forced.info.notes[-1] == "threads: 2 (threads=2)"
    assert counts == [1, three, 2]
    assert torch.get_num_threads() == three
    assert auto.info.notes[:-1] == own.info.notes
    dense = spied(monkeypatch, "evolve_dense")
    routed = evolve(chain(2), EngineOptions())  # N <= N_DENSE: dense
    assert dense == [1]
    assert routed.info.notes[-1] == "threads: 1 (cosmiq's choice for 2^N·B = 4; torch had 3)"


def test_evolve_restores_the_count_when_it_raises(
    monkeypatch: pytest.MonkeyPatch, three: int
) -> None:
    grad = chain(6)
    grad.omega.requires_grad_(True)
    with pytest.raises(FormatError, match="gradient='none'"):  # refused inside the block
        evolve(grad, EngineOptions(gradient="none", threads=2))
    assert torch.get_num_threads() == three
    counts = spied(monkeypatch, "_split_or_krylov", fail=True)
    with pytest.raises(RuntimeError, match="inside evolve"):
        evolve(chain(6), EngineOptions())
    assert counts == [1]
    assert torch.get_num_threads() == three


def test_the_record_pass_runs_at_the_calls_count_without_a_note_of_its_own(three: int) -> None:
    problem, _ = recorded()  # 64 rows of 2 atoms: S = 256, one thread
    evolution = evolve(problem, EngineOptions(gradient="trajectory"))
    threads = [n for n in evolution.info.notes if n.startswith("threads:")]
    assert threads == ["threads: 1 (cosmiq's choice for 2^N·B = 256; torch had 3)"]
    assert torch.get_num_threads() == three


# --- results (contracts §5: bitwise, else <= 1e-14 with the cause recorded) ---------------------

RESULTS = [(2, 1), (4, 1), (6, 1), (8, 1), (8, 8), (9, 2), (10, 1), (11, 1), (12, 1)]


@pytest.mark.parametrize(("atoms", "batch"), RESULTS)
def test_the_chosen_count_changes_no_result(eight: int, atoms: int, batch: int) -> None:
    """At the table's counts (1 thread up to 2^10, 2 at 2^11, 1 at 2^12) against torch's 8:
    the same choices, and the state within 1e-14 (bitwise or not, recorded with
    COSMIQ_THREADS_OUT)."""
    p = chain(atoms, batch=batch, seed=atoms)
    auto = evolve(p, EngineOptions(tol=1e-8))
    own = evolve(p, EngineOptions(tol=1e-8, threads="torch"))
    chosen = _threads.choose(atoms, batch, "auto", CPU)
    if chosen is not None and chosen < eight:
        assert auto.info.notes[-1].startswith(f"threads: {chosen} ")
        assert auto.info.notes[:-1] == own.info.notes  # the same method, order and n_sub
    else:
        assert auto.info.notes == own.info.notes
    gap = float((auto.state - own.state).abs().max())
    path = os.environ.get("COSMIQ_THREADS_OUT")
    if path:  # the box run's evidence
        with open(path, "a", encoding="utf-8") as sink:
            row: dict[str, Any] = {"atoms": atoms, "batch": batch, "threads": chosen}
            row["torch"] = eight
            row |= {"bitwise": bool(torch.equal(auto.state, own.state)), "gap": gap}
            row["method"] = auto.info.method
            sink.write(json.dumps(row) + "\n")
    assert gap <= 1e-14
