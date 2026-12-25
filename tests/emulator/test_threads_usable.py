"""The usable CPUs (`_threads.usable`: the affinity mask and the cgroup quota, v2 and v1) and
threads="auto"'s cap at them, for the engine's calls inside a run and outside one (a gradient's
backward pass), and blockade's native cells going through the same choice. Fake cgroup trees
stand in for the machine's; the cap never changes a result's bits."""

import dataclasses
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

from cosmiq import _rs, _threads_seen
from cosmiq.emulator import _adjoint, _blockade, _engine, _rust, _rust_blockade, _split, _threads
from cosmiq.emulator._contracts import EngineOptions
from cosmiq.emulator._hamiltonian import interaction_diagonal
from emulator.test_rust_density import problem as dm_problem

CPU = torch.device("cpu")
C128 = torch.complex128


def tree(root: Path, files: dict[str, str | bytes]) -> Path:
    """A fake /sys/fs/cgroup at `root`, with `files` (path: content) in it."""
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text)
    root.mkdir(parents=True, exist_ok=True)
    return root


def proc(tmp: Path, text: str) -> Path:
    path = tmp / "cgroup"
    path.write_text(text)
    return path


# --- the quota ---------------------------------------------------------------------------------


def test_v2_takes_the_tightest_quota_up_the_tree(tmp_path: Path) -> None:
    root = tree(
        tmp_path / "fs",
        {"a/b/cpu.max": "350000 100000\n", "a/cpu.max": "150000 100000\n", "cpu.max": "max"},
    )
    assert _threads.quota(proc(tmp_path, "0::/a/b\n"), root) == 1.5
    (root / "a/cpu.max").write_text("max 100000\n")
    assert _threads.quota(proc(tmp_path, "0::/a/b\n"), root) == 3.5
    (root / "a/b/cpu.max").write_text("max 100000\n")
    assert _threads.quota(proc(tmp_path, "0::/a/b\n"), root) is None


def test_v2_reads_a_quota_without_a_period_and_refuses_nonsense(tmp_path: Path) -> None:
    root = tree(tmp_path / "fs", {"s/cpu.max": "200000"})
    assert _threads.quota(proc(tmp_path, "0::/s"), root) == 2.0  # the default 100 ms period
    for bad in ("abc 100000", "200000 0", "-1 100000", "", "200000 x"):
        (root / "s/cpu.max").write_text(bad)
        assert _threads.quota(proc(tmp_path, "0::/s"), root) is None, bad
    (root / "s/cpu.max").write_bytes(b"\xff\xfe")
    assert _threads.quota(proc(tmp_path, "0::/s"), root) is None


def test_a_path_not_under_the_mount_reads_the_mount_itself(tmp_path: Path) -> None:
    """A container that sees its own cgroup at the mount, named by the host's path."""
    root = tree(tmp_path / "fs", {"cpu.max": "250000 100000"})
    assert _threads.quota(proc(tmp_path, "0::/docker/0123abc\n"), root) == 2.5
    assert _threads.quota(proc(tmp_path, "0::/\n"), root) == 2.5
    assert _threads.quota(proc(tmp_path, "0::/../..\n"), root) == 2.5


def test_v1_reads_cfs_quota_and_period(tmp_path: Path) -> None:
    root = tree(
        tmp_path / "fs",
        {
            "cpu,cpuacct/x/cpu.cfs_quota_us": "300000\n",
            "cpu,cpuacct/x/cpu.cfs_period_us": "100000\n",
            "cpu,cpuacct/cpu.cfs_quota_us": "-1\n",
            "cpu,cpuacct/cpu.cfs_period_us": "100000\n",
        },
    )
    lines = "12:memory:/x\n4:cpu,cpuacct:/x\n0::/x\n"
    assert _threads.quota(proc(tmp_path, lines), root) == 3.0
    (root / "cpu,cpuacct/x/cpu.cfs_quota_us").write_text("-1\n")
    assert _threads.quota(proc(tmp_path, lines), root) is None
    (root / "cpu,cpuacct/x/cpu.cfs_quota_us").write_text("many\n")
    assert _threads.quota(proc(tmp_path, lines), root) is None
    (root / "cpu,cpuacct/x/cpu.cfs_quota_us").write_text("300000\n")
    (root / "cpu,cpuacct/x/cpu.cfs_period_us").unlink()
    (root / "cpu,cpuacct/cpu.cfs_period_us").unlink()
    assert _threads.quota(proc(tmp_path, lines), root) is None  # no period: no quota
    (root / "cpu,cpuacct/x/cpu.cfs_quota_us").unlink()
    assert _threads.quota(proc(tmp_path, lines), root) is None


def test_v1_falls_back_to_the_cpu_mount_and_skips_a_missing_one(tmp_path: Path) -> None:
    root = tree(
        tmp_path / "fs",
        {"cpu/cpu.cfs_quota_us": "50000", "cpu/cpu.cfs_period_us": "100000"},
    )
    assert _threads.quota(proc(tmp_path, "3:cpuacct,cpu:/y\n"), root) == 0.5
    empty = tree(tmp_path / "none", {})
    assert _threads.quota(proc(tmp_path, "3:cpu,cpuacct:/y\n"), empty) is None


def test_no_cgroup_file_or_a_garbled_one_means_no_quota(tmp_path: Path) -> None:
    root = tree(tmp_path / "fs", {"cpu.max": "100000 100000"})
    assert _threads.quota(tmp_path / "missing", root) is None
    assert _threads.quota(proc(tmp_path, "garbage\n\n1:2\n"), root) is None


# --- the usable CPUs -----------------------------------------------------------------------------


@pytest.fixture
def eight_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)


@pytest.mark.usefixtures("eight_cpus")
@pytest.mark.parametrize(
    ("cpu_max", "want"),
    [("max", 8), ("250000 100000", 2), ("50000 100000", 1), ("1600000 100000", 8)],
)
def test_usable_is_the_mask_held_to_the_quota_rounded_down_at_least_one(
    tmp_path: Path, cpu_max: str, want: int
) -> None:
    root = tree(tmp_path / "fs", {"cpu.max": cpu_max})
    assert _threads.usable(proc(tmp_path, "0::/"), root) == want


def test_usable_without_an_affinity_mask_is_the_cpu_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert _threads.usable(tmp_path / "missing", tmp_path) == 6
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert _threads.usable(tmp_path / "missing", tmp_path) == 1


def test_usable_on_this_machine_is_between_one_and_the_cpu_count() -> None:
    assert 1 <= _threads.usable() <= (os.cpu_count() or 1)
    assert _threads._usable() == _threads.usable()


# --- the cap ----------------------------------------------------------------------------------


@pytest.fixture
def capped(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """torch at 8 threads as at import, none of ENV set, 2 usable CPUs."""
    before = torch.get_num_threads()
    for name in _threads.ENV:
        monkeypatch.delenv(name, raising=False)
    torch.set_num_threads(8)
    monkeypatch.setattr(_threads_seen, "AT_IMPORT", 8)
    monkeypatch.setattr(_threads, "_usable", lambda: 2)
    try:
        yield
    finally:
        torch.set_num_threads(before)


@pytest.mark.usefixtures("capped")
def test_auto_is_held_to_the_usable_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _threads.choose(16, 1, "auto", CPU) == 2  # beyond the table
    assert _threads.choose(2, 1, "auto", CPU) == 1  # the table's own, already below
    monkeypatch.setattr(_threads, "TABLE", ((12, 4),))
    assert _threads.choose(2, 1, "auto", CPU) == 2  # the table's 4, held to 2
    monkeypatch.setattr(_threads, "_usable", lambda: 8)
    assert _threads.choose(16, 1, "auto", CPU) is None  # not above torch's own: left alone
    monkeypatch.setattr(_threads, "_usable", lambda: 16)
    assert _threads.choose(16, 1, "auto", CPU) is None


@pytest.mark.usefixtures("capped")
def test_the_cap_keeps_the_rules_of_a_count_set_by_the_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _threads.choose(16, 1, 6, CPU) == 6  # threads=k: exactly k
    assert _threads.choose(16, 1, "torch", CPU) is None
    assert _threads.choose(16, 1, "auto", torch.device("cuda")) is None
    torch.set_num_threads(5)  # after import: auto is off
    assert _threads.choose(16, 1, "auto", CPU) is None
    torch.set_num_threads(8)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    assert _threads.choose(16, 1, "auto", CPU) is None


@pytest.mark.usefixtures("capped")
def test_applied_lowers_to_the_usable_cpus_and_restores() -> None:
    with _threads.applied(16, 1, "auto", CPU) as note:
        assert torch.get_num_threads() == 2
        assert _threads.engine(torch.get_num_threads()) == 2
    assert note == "threads: 2 (cosmiq's choice for 2^N·B = 65536; torch had 8)"
    assert torch.get_num_threads() == 8
    with _threads.applied(2, 1, "auto", CPU, rows=300) as note:
        assert torch.get_num_threads() == 1
    assert note == "threads: 1 (cosmiq's choice for 300 amplitude-rows; torch had 8)"


@pytest.mark.usefixtures("capped")
def test_the_engine_outside_a_run_is_held_to_the_usable_cpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _threads.engine(8) == 2  # a backward pass at torch's count, nobody's choice
    assert _threads.engine(5) == 5  # not the count at import: someone set it
    with _threads.applied(16, 1, "torch", CPU):
        assert _threads.engine(8) == 8  # inside a call: its setting decided
    with _threads.applied(16, 1, 6, CPU):
        assert _threads.engine(torch.get_num_threads()) == 6
    with _threads.applied(16, 1, "auto", torch.device("cuda")):
        assert _threads.engine(8) == 2  # a CUDA call doesn't count as a CPU run
    assert _threads.engine(8) == 2
    monkeypatch.setenv("MKL_NUM_THREADS", "8")
    assert _threads.engine(8) == 8


@pytest.mark.usefixtures("capped")
def test_rust_threads_passes_the_engine_count(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    monkeypatch.setattr(_rs, "set_threads", seen.append)
    _rust.threads()
    with _threads.applied(16, 1, "torch", CPU):
        _rust.threads()
    assert seen == [2, 8]


@pytest.mark.usefixtures("capped")
def test_density_matrix_skips_the_table() -> None:
    """Under "auto" a density_matrix run takes torch's count held to the usable CPUs at a size
    where a split run takes the table's entry."""
    p = dm_problem(3, 2, "both")
    dm = _engine.evolve(p, EngineOptions(method="density_matrix", n_sub=2, order=2))
    assert dm.info.notes[-1] == "threads: 2 (cosmiq's choice for density_matrix; torch had 8)"
    closed = dataclasses.replace(p, channels=None)
    split = _engine.evolve(closed, EngineOptions(method="split", gradient="none"))
    assert split.info.notes[-1] == "threads: 1 (cosmiq's choice for 2^N·B = 16; torch had 8)"
    assert torch.get_num_threads() == 8
    assert _threads.choose(3, 2, "auto", CPU, table=False) == 2
    with _threads.applied(3, 2, "auto", CPU, table=False):
        assert torch.get_num_threads() == 2


# --- blockade through the choice --------------------------------------------------------------


def _chain(atoms: int) -> "_blockade.Subspace":
    pos = np.array([(4.8 * i, 0.0) for i in range(atoms)], dtype=np.float64)
    return _blockade.Subspace(_blockade.Geometry(pos, pos, 4.8, 4.8, 5420158.53))


def _blockade_run(sub: "_blockade.Subspace", cells: int = 6) -> list[torch.Tensor]:
    torch.manual_seed(9)
    om = (torch.rand(cells, dtype=torch.float64) * 8).requires_grad_()
    de = (torch.randn(cells, dtype=torch.float64) * 20).requires_grad_()
    g = torch.randn(sub.d1, dtype=C128)
    chi = _rust_blockade.evolve(sub, om, de, 0.02, kicks={1: 0.2})
    (chi * g.conj()).real.sum().backward()  # type: ignore[no-untyped-call]
    assert om.grad is not None
    assert de.grad is not None
    return [chi.detach(), om.grad, de.grad]


@pytest.mark.usefixtures("capped")
def test_blockade_calls_run_at_the_choice_for_the_subspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward and backward each run at threads="auto"'s count for the subspace's dimension
    (TABLE, then the cap), with torch's count back at 8 after each."""
    sub = _chain(6)
    counts: list[tuple[int, int]] = []
    real = _rs.set_threads

    def seen(k: int) -> None:
        counts.append((k, torch.get_num_threads()))
        real(k)

    monkeypatch.setattr(_rs, "set_threads", seen)
    monkeypatch.setattr(_threads, "TABLE", ((sub.d1.bit_length(), 2),))
    _blockade_run(sub)
    assert counts == [(2, 2), (2, 2)]
    assert torch.get_num_threads() == 8
    counts.clear()
    monkeypatch.setattr(_threads, "TABLE", ((1, 1),))  # beyond the table: the usable CPUs
    _blockade_run(sub)
    assert counts == [(2, 2), (2, 2)]
    counts.clear()
    monkeypatch.setenv("OMP_NUM_THREADS", "8")  # a count of the user's: torch's own
    _blockade_run(sub)
    assert counts == [(8, 8), (8, 8)]
    assert torch.get_num_threads() == 8


def test_blockade_bits_are_the_same_at_every_count() -> None:
    """A subspace above blk.rs's parallel threshold (2^12 rows), forward and gradient at 1, 2,
    3 and 4 engine threads: bitwise equal."""
    sub = _chain(18)
    assert sub.d1 >= 1 << 12
    saved = torch.get_num_threads()
    out = []
    try:
        for k in (1, 2, 3, 4):
            torch.set_num_threads(k)
            out.append(_blockade_run(sub, cells=4))
    finally:
        torch.set_num_threads(saved)
    for other in out[1:]:
        for a, b in zip(out[0], other, strict=True):
            assert torch.equal(a, b)


@pytest.mark.parametrize("atoms", [14, 16])
def test_split_bits_are_the_same_at_every_count(atoms: int) -> None:
    """The split engine's forward run and reverse sweep where a row's layers split across
    threads (from 2^14 amplitudes), at 1, 2, 3 and 4 threads: bitwise equal."""
    scheme = _split.STRANG
    torch.manual_seed(atoms)
    h = torch.randn(len(scheme.rotation_weights), 1, 2, atoms, 2, 2, dtype=C128)
    u = torch.linalg.matrix_exp(-1j * (h + h.mH) / 2)
    v = interaction_diagonal(torch.rand(1, atoms, 2, dtype=torch.float64) * 40, 5.4e6) * 1e-2
    psi0 = torch.randn(1, 1 << atoms, dtype=C128)
    lam = torch.randn(1, 1 << atoms, dtype=C128)
    saved = torch.get_num_threads()
    out = []
    try:
        for k in (1, 2, 3, 4):
            torch.set_num_threads(k)
            phases = _split.Phases.build(v, 0.01, C128, scheme)
            steps = _split.Steps(_rust.RustBackend(atoms), u.clone(), phases, 1, C128, scheme)
            x = steps.forward(psi0.clone(), 0, steps.count)
            grad_u, pair = _adjoint.adjoint_backward(steps, x.clone(), lam.clone(), True)
            assert grad_u is not None
            out.append((x, grad_u, pair))
    finally:
        torch.set_num_threads(saved)
    for other in out[1:]:
        for a, b in zip(out[0], other, strict=True):
            assert torch.equal(a, b)
