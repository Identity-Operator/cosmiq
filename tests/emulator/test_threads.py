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
    chooses. torch's own count comes back afterwards."""
    before = torch.get_num_threads()
    for name in _threads.ENV:
        monkeypatch.delenv(name, raising=False)
    torch.set_num_threads(count)
    monkeypatch.setattr(_threads_seen, "AT_IMPORT", count)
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
    assert _threads.TABLE == ((10, 1), (11, 2), (12, 8))
    for atoms, batch, expected in (
        (2, 1, 1),
        (10, 1, 1),
        (2, 256, 1),  # S = 2^10
        (8, 4, 1),
        (11, 1, 2),
        (10, 2, 2),  # 2^11
        (9, 3, 2),  # S = 1536: the 2^11 entry
        (10, 3, 3),  # S = 3072: the 2^12 entry, 8, but only lowered: torch has 3
        (12, 1, 3),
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


class _Pool:
    """A process-wide count standing in for torch's, so that the two-thread tests below see
    one count whatever torch's threading backend keeps per thread."""

    def __init__(self, count: int) -> None:
        self.count = count

    def get(self) -> int:
        return self.count

    def set(self, count: int) -> None:
        self.count = count


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> _Pool:
    """torch's count as one shared value, 23 at import, none of ENV set."""
    shared = _Pool(23)
    for name in _threads.ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch, "get_num_threads", shared.get)
    monkeypatch.setattr(torch, "set_num_threads", shared.set)
    monkeypatch.setattr(_threads_seen, "AT_IMPORT", 23)
    return shared


def overlapped(first: Any, second: Any, pool: _Pool) -> dict[str, Any]:
    """Thread A enters `applied` with `first`; thread B then enters with `second` while A is
    inside; A leaves first, then B (the audit's interleaving, ordered by events)."""
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen: dict[str, Any] = {}

    def a() -> None:
        with _threads.applied(2, 1, first, CPU) as note:
            seen["a"] = (note, pool.count)
            a_in.set()
            assert b_in.wait(10)
        seen["after a"] = pool.count
        a_out.set()

    def b() -> None:
        assert a_in.wait(10)
        with _threads.applied(2, 1, second, CPU) as note:
            seen["b"] = (note, pool.count)
            b_in.set()
            assert a_out.wait(10)
        seen["after b"] = pool.count

    workers = [threading.Thread(target=a), threading.Thread(target=b)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(20)
    assert not any(worker.is_alive() for worker in workers)
    return seen


def test_overlapping_calls_from_two_threads_leave_no_count_set(pool: _Pool) -> None:
    # The audit's case: A "auto" sets 1 (torch had 23); B threads=4 starts while A is inside.
    # B joins A's count (no note), A's exit leaves it, B's exit restores torch's 23.
    seen = overlapped("auto", 4, pool)
    assert seen["a"] == ("threads: 1 (cosmiq's choice for 2^N·B = 4; torch had 23)", 1)
    assert seen["b"] == (None, 1)
    assert (seen["after a"], seen["after b"]) == (1, 23)
    assert _threads._Held.depth == 0
    # So "auto" still chooses afterwards: torch's count is back at AT_IMPORT.
    assert _threads.choose(2, 1, "auto", CPU) == 1
    # Two int callers, likewise.
    seen = overlapped(3, 5, pool)
    assert seen["a"] == ("threads: 3 (threads=3)", 3)
    assert seen["b"] == (None, 3)
    assert (seen["after a"], seen["after b"]) == (3, 23)
    assert _threads._Held.depth == 0


def test_a_torch_or_cuda_call_during_a_held_count_doesnt_join(pool: _Pool) -> None:
    with _threads.applied(2, 1, "auto", CPU):
        cases: tuple[tuple[Literal["auto", "torch"] | int, torch.device], ...] = (
            ("torch", CPU),
            ("auto", CUDA),
            (4, CUDA),
        )
        for setting, device in cases:
            with _threads.applied(2, 1, setting, device) as note:
                assert (note, pool.count, _threads._Held.depth) == (None, 1, 1)
        assert pool.count == 1
    assert (pool.count, _threads._Held.depth) == (23, 0)


def test_overlapping_calls_restore_after_an_exception(pool: _Pool) -> None:
    seen: list[tuple[str | None, int, int]] = []

    def inner() -> None:
        with _threads.applied(2, 1, "auto", CPU), _threads.applied(2, 1, 6, CPU) as note:
            seen.append((note, pool.count, _threads._Held.depth))
            raise RuntimeError("inner")

    with pytest.raises(RuntimeError, match="inner"):
        inner()
    assert seen == [(None, 1, 2)]
    assert (pool.count, _threads._Held.depth) == (23, 0)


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
    """At the table's counts (1 thread up to 2^10, 2 at 2^11, 8 at 2^12) against torch's 8:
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
