"""The memory model and the default budget, with the CUDA probe injected."""

import os
import sys

import pytest
import torch

from cosmiq.emulator import _memory
from cosmiq.emulator._memory import checkpoint_states, default_max_memory, estimate

C64, C128 = torch.complex64, torch.complex128


def test_the_default_budget_is_half_the_ram_on_the_cpu() -> None:
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    assert default_max_memory(torch.device("cpu")) == ram // 2


def test_without_sysconf_there_is_no_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> int:
        raise ValueError(name)

    monkeypatch.setattr(os, "sysconf", broken)
    assert default_max_memory(torch.device("cpu")) == sys.maxsize


def test_on_cuda_the_budget_is_80_percent_of_the_free_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[torch.device] = []

    def mem_get_info(device: torch.device) -> tuple[int, int]:
        seen.append(device)
        return 10_000, 24_000

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    assert default_max_memory(torch.device("cuda", 1)) == 8_000
    assert seen == [torch.device("cuda", 1)]


def split(atoms: int, batch: int, **kw: object) -> int:
    base: dict[str, object] = {
        "shared_positions": True,
        "requires_grad": False,
        "method": "split",
        "backend": "torch-kron",
        "dtype": C128,
    }
    base.update(kw)
    return estimate(atoms, batch, **base)  # type: ignore[arg-type]


def test_split_counts_states_phases_and_v() -> None:
    state = 16 << 20  # N = 20, B = 1, complex128
    v = 8 << 20
    assert split(20, 1) == _memory.OVERHEAD + v + v // 2 + 2 * 2 * state + 5 * state
    assert split(20, 1, backend="torch-ref") == split(20, 1) + state
    assert split(20, 1, requires_grad=True) == _memory.OVERHEAD + v + v // 2 + 4 * state + 6 * state
    assert split(20, 1, dtype=C64) < split(20, 1)
    assert split(20, 4, shared_positions=False) > 4 * split(20, 1) - 4 * _memory.OVERHEAD


def test_checkpointing_adds_its_states() -> None:
    assert checkpoint_states(None) == checkpoint_states(1024) == 64
    assert checkpoint_states(15) == 4 + 4
    grad = split(16, 2, requires_grad=True)
    with_marks = split(16, 2, requires_grad=True, checkpoint=True, n_steps=100)
    assert with_marks - grad == 20 * 2 * (1 << 16) * 16


def test_dense_and_krylov() -> None:
    dense = estimate(
        8, 2, shared_positions=True, requires_grad=False, method="dense", backend="", dtype=C128
    )
    graph = estimate(
        8,
        2,
        shared_positions=True,
        requires_grad=True,
        method="dense",
        backend="",
        dtype=C128,
        n_cells=10,
    )
    assert graph - dense == 2 * 2 * 256 * 256 * 16 * 10
    krylov = estimate(
        20, 1, shared_positions=True, requires_grad=False, method="krylov", backend="", dtype=C128
    )
    assert krylov > (_memory.KRYLOV_M_MAX + 3) * (16 << 20)


def test_each_phase_array_counts_twice_with_a_gradient() -> None:
    plain = split(20, 1, requires_grad=True)
    five = split(20, 1, requires_grad=True, phase_arrays=5)
    assert five - plain == 2 * 3 * (16 << 20)  # three more arrays, and their conjugates
