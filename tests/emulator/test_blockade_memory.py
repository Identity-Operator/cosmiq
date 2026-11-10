"""N1, the blockade memory guard (Stage 6c-1, contracts C7; exits 7a, 7b and 7d): the subspace
counted without building it, every size the build makes counted exactly or bounded, a request
above the budget refused before anything of the subspace's size is allocated, and every
allowed 6b CPU cell within a 24 GiB budget. Exit 7c (the estimate against the measured peak
RSS) runs on the gate box: bench/stage6c/memory_peaks.py."""

import math
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq._errors import CapabilityRefusal, MemoryRefusal
from cosmiq.devices import get
from cosmiq.emulator import Emulator, _provenance, correlation, density, probabilities, projector
from cosmiq.emulator import _blockade as engine
from cosmiq.emulator import _blockade_envelope as env
from cosmiq.emulator import _blockade_memory as memory

REF = get("cosmiq-ref-1")
OM, DM = env.OMEGA_MAX, env.DELTA_MAX
BUDGET = 25769803776
"""24 GiB: exit 7d's budget (contracts m8)."""


def shape(family: str, rows: int, cols: int, spacing: float = 4.8) -> env.Shape:
    return env.Shape(family, rows, cols, spacing, env.canonical(family, rows, cols, spacing))


def geometry(s: env.Shape, weights: Any = None) -> engine.Geometry:
    return engine.Geometry(s.nominal, s.nominal, s.spacing, s.radius, env.C6, weights=weights)


def shapes_tested() -> list[env.Shape]:
    out = [shape("chain", 1, n) for n in env.CHAIN_SIZES]
    out += [shape("tri", r, c) for r, c in env.TRI_SHAPES.values()]
    out += [shape("square", r, c) for r, c in env.SQUARE_SHAPES.values()]
    out += [
        shape("kings", r, c, a) for r, c in env.KINGS_SHAPES.values() for a, _ in env.KINGS_PAIRS
    ]
    return out


def families(most: int) -> list[env.Shape]:
    """Every shape of the tested families up to `most` atoms (rows, columns >= 2 in 2D)."""
    out = [shape("chain", 1, n) for n in range(2, most + 1)]
    grids = [(r, c) for r in range(2, most // 2 + 1) for c in range(2, most // r + 1)]
    for family in ("tri", "square", "kings"):
        out += [shape(family, r, c) for r, c in grids]
    return out


def fibonacci(k: int) -> int:
    a, b = 0, 1
    for _ in range(k):
        a, b = b, a + b
    return a


# --- exit 7a: the count -----------------------------------------------------------------------


@pytest.mark.parametrize("s", shapes_tested() + families(30), ids=lambda s: s.name)
def test_the_count_is_the_subspaces(s: env.Shape) -> None:
    g = geometry(s)
    assert memory.count_subspace(s, g) == len(engine.independent_sets(g, torch.device("cpu")))


def test_a_chain_of_n_counts_fibonacci() -> None:
    for n in range(1, 64):
        assert memory.count_subspace(shape("chain", 1, n), geometry(shape("chain", 1, n))) == (
            fibonacci(n + 2)
        )


def test_the_narrower_order_is_taken() -> None:
    """A 2 x 31 ladder is counted in the columns-first order (two atoms wide), m6."""
    ladder = shape("square", 31, 2)
    graph = memory._Graph(ladder, geometry(ladder))
    assert graph.width == 2
    wide = shape("square", 2, 31)
    assert memory._Graph(wide, geometry(wide)).width == 2
    assert memory.count_subspace(ladder, geometry(ladder)) == memory.count_subspace(
        wide, geometry(wide)
    )


SMALL = [
    shape("chain", 1, 8),
    shape("chain", 1, 12),
    shape("tri", 3, 3),
    shape("tri", 3, 4),
    shape("square", 3, 4),
    shape("kings", 3, 3),
    shape("kings", 3, 4, 5.2),
    shape("square", 2, 5),
]


@pytest.mark.parametrize("s", SMALL, ids=lambda s: s.name)
def test_every_size_the_build_makes_is_counted(s: env.Shape) -> None:
    g = geometry(s)
    sub = engine.Subspace(g)
    c = memory.counts(s, g)
    assert (c.n, c.dp, c.dq, c.ns1) == (g.n, sub.dp, sub.dq, sub.ns1)
    assert c.h2 == len(sub.h2_e1)
    assert c.ns2 == sub.ns2
    assert c.triples == len(sub.t_s2)
    assert sub.nnz_m <= c.nnz_m <= c.triples
    assert sub.nnz <= c.nnz
    assert c.pairs == int(np.triu(g.allowed, 1).sum())


def test_the_persistent_bound_holds_on_a_built_subspace() -> None:
    """S bounds the tensors `Subspace` keeps (with weights, its weighted arrays too)."""
    for s in (shape("tri", 3, 4), shape("chain", 1, 12)):
        for weights in (None, np.linspace(0.5, 1.0, s.n)):
            g = geometry(s, weights)
            sub = engine.Subspace(g)
            storages: dict[int, int] = {}  # the frames share their CSR arrays
            for value in vars(sub).values():
                tensors = [value] if isinstance(value, torch.Tensor) else []
                if isinstance(value, engine._Sparse):
                    tensors = [v for v in vars(value).values() if isinstance(v, torch.Tensor)]
                for t in tensors:
                    storages[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
            kept = sum(storages.values())
            parts = memory.categories(
                s,
                g,
                sub.dp,
                batch=1,
                n_cells=200,
                grad=False,
                itemsize=16,
                dt=0.02,
                omega=OM,
                detuning=DM,
            )
            assert parts["S"] >= kept


def test_the_estimate_grows_with_what_is_asked() -> None:
    s = shape("tri", 3, 4)
    g = geometry(s)
    d = memory.count_subspace(s, g)
    base: dict[str, Any] = {
        "batch": 1,
        "n_cells": 200,
        "grad": False,
        "itemsize": 16,
        "dt": 0.02,
        "omega": OM,
        "detuning": DM,
    }
    plain = memory.estimate_bytes(s, g, d, **base)
    assert plain > memory.RUNTIME
    parts = memory.categories(s, g, d, **base)
    assert parts["F"] == parts["G"] == parts["B"] == 0
    assert sum(parts.values()) == plain
    every = ["density", "correlation", "projector", "projector", "probabilities", "diagonal"]
    asked = memory.estimate_bytes(s, g, d, **base, kinds=every, shots=100)
    assert asked > plain
    dense = memory.estimate_bytes(s, g, d, **base, kinds=["probabilities"])
    assert memory.estimate_bytes(s, g, d, **base, kinds=["probabilities"], maps=False) < dense
    gradient = {**base, "grad": True}
    with_grad = memory.categories(s, g, d, **gradient, kinds=every)
    assert min(with_grad["F"], with_grad["G"], with_grad["B"]) > 0
    assert memory.estimate_bytes(s, g, d, **{**gradient, "batch": 4}) > memory.estimate_bytes(
        s, g, d, **gradient
    )
    single = memory.categories(s, g, d, **{**base, "itemsize": 8})
    assert single["L"] > parts["L"]  # complex64's cast to complex128 for the frame
    weighted = geometry(s, np.linspace(0.5, 1.0, s.n))
    assert memory.estimate_bytes(s, weighted, d, **base) > plain
    assert memory._readout(4, 0, 0, ["density"], 1, None, True) == 2 * (4 + 16) * 8


def test_the_chebyshev_count_bounds_the_engines() -> None:
    """K from the drives' bound: at least the terms `chebyshev` takes on a tested cell."""
    s = shape("chain", 1, 8)
    g = geometry(s)
    sub = engine.Subspace(g)
    taken = 0
    for om, de in ((OM, -40.0), (OM, DM), (OM / 2, 50.0)):
        d, w = sub.coefficients(om, de)
        lo, hi = sub.bounds(om, d, w)
        z = (0.5 * (hi - lo) + 1e-9) * env.DT
        taken = max(taken, int(z + 12 * max(z, 1) ** (1 / 3) + 30))
    assert memory.chebyshev_terms(g, OM, DM, env.DT) >= taken
    lone = engine.Geometry([[0.0, 0.0]], [[0.0, 0.0]], 4.8, 4.8, env.C6)
    assert memory.chebyshev_terms(lone, 0.0, 0.0, env.DT) == 30 + 12
    assert memory.counts(shape("chain", 1, 1), lone).dp == 2


# --- exit 7b: refused before anything is allocated -------------------------------------------


def sweep() -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [0.0, OM, OM, 0.0]), cq.pwl([0.0, 4.0], [-40.0, DM])
    )


def chain(n: int) -> cq.Schedule:
    return cq.Schedule.from_drive(cq.Register.chain(n, 4.8), cq.Drive(sweep()))


@pytest.fixture
def untouched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records any call of what would allocate the subspace."""
    called: list[str] = []

    def stop(name: str) -> Any:
        def stub(*args: Any, **kwargs: Any) -> Any:
            called.append(name)
            raise AssertionError(f"{name} was called")

        return stub

    monkeypatch.setattr(engine, "independent_sets", stop("independent_sets"))
    monkeypatch.setattr(engine, "_energies", stop("_energies"))
    monkeypatch.setattr(engine.Subspace, "__init__", stop("Subspace.__init__"))
    return called


def test_over_the_budget_is_refused_before_any_allocation(untouched: list[str]) -> None:
    before = _provenance.unverified_bypass_count()
    strict = Emulator(space="blockade", max_memory=10**6)
    with pytest.raises(
        MemoryRefusal, match=r"^\[BLK_MEMORY\] chain 8: the blockade run needs about"
    ):
        strict.run(chain(8), spec=REF, observables=[density()])
    unverified = Emulator(space="blockade", max_memory=10**6, unverified="a scaling study")
    with pytest.raises(MemoryError) as info:
        unverified.run(chain(32), spec=REF, observables=[density()])
    text = str(info.value)
    assert "(D_P = 5702887)" in text
    assert "above the 1000000-byte memory budget; fix: max_memory=" in text
    assert text.splitlines()[-1] == "not bypassable by unverified=: BLK_MEMORY"
    assert untouched == []
    assert _provenance.unverified_bypass_count() == before  # refused before the point of record
    assert unverified.last_report is None


def test_more_than_63_atoms_is_refused(untouched: list[str]) -> None:
    emulator = Emulator(space="blockade", unverified="a 64-atom chain")
    with pytest.raises(CapabilityRefusal) as info:
        emulator.run(chain(64), spec=REF, observables=[density()])
    assert info.value.codes == ("BLK_ATOMS_63",)
    assert str(info.value).startswith("[BLK_ATOMS_63] chain 64 has 64 atoms")
    small = Emulator(space="blockade", unverified="63 atoms", max_memory=10**6)
    with pytest.raises(MemoryRefusal):
        small.run(chain(63), spec=REF, observables=[density()])
    assert untouched == []


# --- exit 7d: no over-refusal of a tested cell at 24 GiB -------------------------------------


def allowed_cells() -> list[tuple[env.Shape, str, str]]:
    """Every allowed 6b CPU cell in complex128: (shape, class, observables level)."""
    out = []
    for (family, cell), sizes in env.CELLS.items():
        if cell == "c":
            continue  # refused through the API (BLK_FEATURES)
        rows = {
            "chain": {n: (1, n) for n in env.CHAIN_SIZES},
            "tri": env.TRI_SHAPES,
            "square": env.SQUARE_SHAPES,
            "kings": env.KINGS_SHAPES,
        }[family]
        spacings = [a for a, _ in env.KINGS_PAIRS] if family == "kings" else [4.8]
        if family == "kings" and cell in env.KINGS_ONLY_FIRST_PAIR:
            spacings = [4.8]
        for n, level in sizes.items():
            if (family, cell, n) in env.REFUSED:
                continue
            for a in spacings:
                out.append((shape(family, *rows[n], a), cell, level))
    return out


CELLS = allowed_cells()


def test_every_allowed_cpu_cell_passes_the_guard_at_24_gib() -> None:
    """Noiseless, batch 1, every observable the cell allows (probabilities() where its 2 GiB
    refusal lets it run, N <= 28) and 1,000 shots, or class f's density gradient."""
    assert len(CELLS) == 77
    for s, cell, level in CELLS:
        g = geometry(s)
        grad = cell == "f"
        kinds: list[str] = ["density"]
        shots = None
        if level == env.ALL and not grad:
            kinds = ["density", "correlation", "projector"] + (["probabilities"] * (s.n <= 28))
            shots = 1000
        memory.check(
            s,
            g,
            budget=BUDGET,
            batch=1,
            n_cells=200,
            grad=grad,
            itemsize=16,
            dt=env.DT,
            omega=OM,
            detuning=DM,
            kinds=kinds,
            shots=shots,
            maps=False,
        )


def test_the_guard_passes_a_tested_run_and_notes_it() -> None:
    result = Emulator(space="blockade").run(
        chain(8),
        spec=REF,
        observables=[density(), correlation(), probabilities(), projector("10101010")],
        shots=10,
    )
    notes = " ".join(result.report.notes)
    assert "memory guard (N1): about " in notes
    assert "bytes estimated for this call, within the " in notes
    assert math.isfinite(float(result.expectations["density"].sum()))
