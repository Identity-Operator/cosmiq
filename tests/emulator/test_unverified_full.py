"""`Emulator(..., unverified=...)` in the full space (Stage 6c-2,
exits 2a-2f): DM_SIZE, DM_GRAD_SIZE, TRAJ_SIZE, TRAJ_C64 and ENG_CPU warn, run to a result and
are reported (DM_GRAD_SIZE and TRAJ_SIZE since their memory estimates, which exit M found too
low, were fixed); strictly each raises exactly as at a930bf6 (the type and text pinned below,
which a strict-diff script checks against a a930bf6 checkout); two codes in one call give one
warning; a front-end hit patched out at its `_api.py` call site still refuses in the engine;
tested calls are bitwise the same through an unverified emulator; and a hard refusal
after a bypass says what the call had bypassed.

ENG_CPU is checked with the device mocked (W1): CUDA execution under the hatch was not run."""

import copy
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError, UnverifiedWarning
from cosmiq._errors import STRICT, Accepted, Checks, FormatRefusal, Hit, Refused
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    _api,
    _engine,
    _provenance,
    correlation,
    density,
    probabilities,
)
from cosmiq.emulator._contracts import EngineOptions
from cosmiq.emulator._report import UNVERIFIED_NOTE
from emulator.test_density import EXIT_M_HEAVY

REF = get("cosmiq-ref-1")
F64 = torch.float64
CPU = torch.device("cpu")
REASON = "a study past the tested sizes"

STRICT_TEXT: dict[str, tuple[str, str]] = {
    "DM_SIZE": (
        "FormatRefusal",
        "[DM_SIZE] method='density_matrix' takes at most 12 atoms (rho is 256 MiB a row "
        "there); this problem has 13",
    ),
    "DM_GRAD_SIZE run": (
        "FormatRefusal",
        "[DM_GRAD_SIZE] method='density_matrix' takes gradients for at most 10 atoms; this "
        "problem has 11, with inputs that require grad; fix: run it forward (torch.no_grad()), "
        "or with fewer atoms",
    ),
    "DM_GRAD_SIZE vjp": (
        "FormatRefusal",
        "[DM_GRAD_SIZE] method='density_matrix' takes gradients for at most 10 atoms, so no vjp "
        "for this document's 11",
    ),
    "TRAJ_SIZE": (
        "FormatRefusal",
        "[TRAJ_SIZE] gradient='trajectory' takes at most 6 atoms; this schedule has 7",
    ),
    "TRAJ_C64": (
        "FormatRefusal",
        "[TRAJ_C64] gradient='trajectory' is tested on CPU only, in complex128: "
        "precision='single' is refused; fix: precision='auto' or 'double'",
    ),
    "ENG_CPU": (
        "FormatRefusal",
        "[ENG_CPU] method='density_matrix' is tested on CPU only, not on cuda; fix: run it on "
        "the CPU (device='cpu')",
    ),
}
"""a930bf6's strict error per cell, type and `str()` (exit 2b). strict_diff.py reads this dict
from this file, so it stays a literal."""


def short(n: int, omega: Any = 3.0) -> cq.Schedule:
    """test_unverified_hard's 0.2 µs constant drive on n atoms at 8 µm (Ω = 3 rad/µs, Δ = 1)."""
    drive = cq.GlobalDrive(cq.pwl([0.0, 0.2], [omega, omega]), cq.constant(0.2, 1.0))
    return cq.Schedule.from_drive(cq.Register.chain(n, 8.0), cq.Drive(drive, None))


def brief(n: int) -> cq.Schedule:
    """Exit M's N = 13 forward cell as an emulator program (the lead's amendment to 2a's DM_SIZE
    row, 14 Nov): n atoms at 8 µm, Ω = 3 rad/µs and Δ = 1 for 2 cells of the device's 4 ns
    clock (`short`'s 0.2 µs at dt = 0.1 ran past twice its estimate at 13 atoms)."""
    drive = cq.GlobalDrive(cq.pwl([0.0, 0.008], [3.0, 3.0]), cq.constant(0.008, 1.0))
    return cq.Schedule.from_drive(cq.Register.chain(n, 8.0), cq.Drive(drive, None))


def brief_with_grad(n: int) -> tuple[cq.Schedule, torch.Tensor]:
    """`brief(n)` with Ω a leaf that requires grad, and that leaf: exit M's N = 11 gradient cell
    as an emulator program (6c-2's follow-up, by the 2a amendment's rule: at dt = 0.1 the engine's
    own estimate, about 66 GiB, is over any gate box's budget, so ENG_MEMORY refuses it)."""
    omega = torch.tensor(3.0, dtype=F64, requires_grad=True)
    drive = cq.GlobalDrive(cq.pwl([0.0, 0.008], [omega, omega]), cq.constant(0.008, 1.0))
    return cq.Schedule.from_drive(cq.Register.chain(n, 8.0), cq.Drive(drive, None)), omega


def with_grad(n: int) -> tuple[cq.Schedule, torch.Tensor]:
    """`short(n)` with Ω a leaf that requires grad, and that leaf."""
    omega = torch.tensor(3.0, dtype=F64, requires_grad=True)
    return short(n, omega), omega


def document(n: int, duration: float = 0.2) -> Any:
    """A loaded document of n atoms whose Ω and Δ are slots (test_trajectory's program)."""
    from emulator.test_trajectory import program

    return program(n, duration)().to_data()


def count() -> int:
    return _provenance.unverified_bypass_count()


def bypassed(call: Callable[[], Any], *codes: str) -> tuple[Any, UnverifiedWarning]:
    """Exit 2a's warning and count: one `UnverifiedWarning`, naming `codes`, at this file's
    line; the count up by one. Returns the call's value and the warning."""
    before = count()
    with pytest.warns(UnverifiedWarning) as caught:
        value = call()
    records = [r for r in caught if isinstance(r.message, UnverifiedWarning)]
    assert len(records) == 1
    warning = records[0].message
    assert isinstance(warning, UnverifiedWarning)
    assert set(codes) <= set(warning.codes)
    assert records[0].filename == __file__
    assert (warning.reason, warning.site.startswith(__file__ + ":")) == (REASON, True)
    assert count() == before + 1
    return value, warning


def reported(emulator: Emulator, result: Any, *codes: str) -> None:
    """Exit 2a's report: verified False, the codes, the reason and the note; last_report."""
    report = result.report
    assert report.verified is False
    assert set(codes) <= set(report.bypassed)
    assert report.reason == REASON
    assert UNVERIFIED_NOTE in report.notes
    assert emulator.last_report is report


def strict(call: Callable[[], Any], cell: str) -> Refused:
    """Exit 2b: the call raises a930bf6's error, its type and text, one code."""
    kind, text = STRICT_TEXT[cell]
    with pytest.raises(FormatRefusal) as info:
        call()
    error = info.value
    assert (type(error).__name__, str(error)) == (kind, text)
    assert len(error.codes) == 1
    assert cell.startswith(error.codes[0])
    return error


def finite(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and bool(torch.isfinite(tensor).all())


# --- exit 2a: each code bypassed, and strict as at a930bf6 ----------------------------------


@EXIT_M_HEAVY
def test_dm_size_runs_every_observable_and_shots() -> None:
    """N = 13 under density_matrix, one rho row (trajectories=1, audit M3), on exit M's 2-cell
    program (the lead's amendment): density, correlation, probabilities and 100 shots. Seeded:
    unseeded, the device's 1% vacancy left one of the 13 sites empty in about 12% of runs, and
    an empty site's density in its only trajectory is NaN by design (the 0.1.1 gate hit one);
    seed 1 fills every site."""
    emulator = Emulator(method="density_matrix", unverified=REASON)
    observables = [density(), correlation(), probabilities()]

    def call(e: Emulator) -> Any:
        return e.run(
            brief(13),
            spec=REF,
            noise="device",
            trajectories=1,
            shots=100,
            observables=observables,
            seed=1,
        )

    result, warning = bypassed(lambda: call(emulator), "DM_SIZE")
    assert warning.codes == ("DM_SIZE",)
    reported(emulator, result, "DM_SIZE")
    assert result.report.bypassed == ("DM_SIZE",)
    assert (result.report.trajectories, result.report.n_cells) == (1, 2)
    assert result.expectations["density"].shape == (1, 13)
    assert result.expectations["correlation"].shape == (1, 13, 13)
    assert result.expectations["probabilities"].shape == (1, 1 << 13)
    assert all(finite(value) for value in result.expectations.values())
    assert result.shots is not None
    assert result.shots[0].labels.shape == (100, 13)
    strict(lambda: call(Emulator(method="density_matrix")), "DM_SIZE")


def test_dm_grad_size_runs_and_differentiates_and_vjp_runs() -> None:
    """N = 11 with a gradient, on exit M's 2-cell program (`brief_with_grad`): a finite Ω
    gradient after backward; vjp too. Strictly, the contract's dt = 0.1 calls raise as at
    a930bf6."""
    emulator = Emulator(method="density_matrix", unverified=REASON)
    schedule, omega = brief_with_grad(11)
    result, _ = bypassed(
        lambda: emulator.run(schedule, spec=REF, observables=[density()]), "DM_GRAD_SIZE"
    )
    reported(emulator, result, "DM_GRAD_SIZE")
    assert result.report.n_cells == 2
    torch.autograd.backward(result.expectations["density"].sum())
    assert finite(omega.grad)
    cotangents = {"density": np.ones((1, 11))}
    slots, warning = bypassed(
        lambda: emulator.vjp(document(11, 0.008), [density()], cotangents, spec=REF),
        "DM_GRAD_SIZE",
    )
    assert finite(slots)
    # vjp's own hit and the run's: the code once, both lines (contracts §1.2).
    assert warning.codes == ("DM_GRAD_SIZE",)
    assert len(warning.hits) == 2
    lines = str(warning).splitlines()
    assert STRICT_TEXT["DM_GRAD_SIZE vjp"][1] in lines
    assert STRICT_TEXT["DM_GRAD_SIZE run"][1] in lines
    last = emulator.last_report
    assert last is not None
    assert (last.verified, last.bypassed, last.reason) == (False, ("DM_GRAD_SIZE",), REASON)
    schedule, _ = with_grad(11)
    plain = Emulator(method="density_matrix")
    strict(
        lambda: plain.run(schedule, spec=REF, dt=0.1, observables=[density()]), "DM_GRAD_SIZE run"
    )
    data = document(11)
    strict(lambda: plain.vjp(data, [density()], cotangents, spec=REF, dt=0.1), "DM_GRAD_SIZE vjp")


def test_traj_size_differentiates_and_labels_a_forward_call() -> None:
    emulator = Emulator(gradient="trajectory", unverified=REASON)
    schedule, omega = with_grad(7)

    def call(e: Emulator, s: cq.Schedule) -> Any:
        return e.run(
            s, spec=REF, noise="hardware", trajectories=512, observables=[density()], seed=1
        )

    result, _ = bypassed(lambda: call(emulator, schedule), "TRAJ_SIZE")
    reported(emulator, result, "TRAJ_SIZE")
    assert result.report.trajectories == 512
    torch.autograd.backward(result.expectations["density"].sum())
    assert finite(omega.grad)
    with torch.no_grad():  # the forward call reports it too (ruling 2)
        forward, _ = bypassed(lambda: call(emulator, short(7)), "TRAJ_SIZE")
    reported(emulator, forward, "TRAJ_SIZE")
    schedule, _ = with_grad(7)
    strict(lambda: call(Emulator(gradient="trajectory"), schedule), "TRAJ_SIZE")
    with torch.no_grad():
        strict(lambda: call(Emulator(gradient="trajectory"), short(7)), "TRAJ_SIZE")


def test_a_gradient_at_13_atoms_bypasses_both_size_codes_then_meets_memory() -> None:
    """DM_SIZE and DM_GRAD_SIZE bypassed, then ENG_MEMORY sizing the chunks (hard, before the
    point of record: not counted), naming both. max_memory= is set: the default is half the
    machine's RAM, which a container may not have."""
    schedule, _ = with_grad(13)
    emulator = Emulator(method="density_matrix", max_memory=1 << 30, unverified=REASON)
    before = count()
    with pytest.raises(MemoryError) as info:
        emulator.run(schedule, spec=REF, dt=0.1, observables=[density()])
    assert count() == before
    lines = str(info.value).splitlines()
    assert lines[0].startswith("[ENG_MEMORY] one trajectory of 13 atoms needs about ")
    assert lines[1:] == [
        "not bypassable by unverified=: ENG_MEMORY",
        "this call had bypassed: DM_SIZE, DM_GRAD_SIZE",
    ]


def test_traj_c64_is_stored_at_construction_and_replayed_into_each_call() -> None:
    emulator = Emulator(gradient="trajectory", precision="single", unverified=REASON)  # no warning
    assert emulator._built_hits == (Hit("TRAJ_C64", {}),)
    schedule, omega = with_grad(4)

    def call(e: Emulator, s: cq.Schedule) -> Any:
        return e.run(
            s, spec=REF, noise="hardware", trajectories=512, observables=[density()], seed=1
        )

    result, warning = bypassed(lambda: call(emulator, schedule), "TRAJ_C64")
    assert warning.codes == ("TRAJ_C64",)
    reported(emulator, result, "TRAJ_C64")
    assert {info.dtype for info in result.report.engines} == {"complex64"}
    torch.autograd.backward(result.expectations["density"].sum())
    assert finite(omega.grad)
    with torch.no_grad():
        forward, _ = bypassed(lambda: call(emulator, short(4)), "TRAJ_C64")
    reported(emulator, forward, "TRAJ_C64")
    for copied in (pickle.loads(pickle.dumps(emulator)), copy.deepcopy(emulator)):  # noqa: S301
        assert copied._built_hits == emulator._built_hits
    strict(lambda: Emulator(gradient="trajectory", precision="single"), "TRAJ_C64")
    assert Emulator(gradient="trajectory")._built_hits == ()


def test_an_old_pickle_has_no_stored_hits() -> None:
    emulator = Emulator(gradient="trajectory", precision="single", unverified=REASON)
    state = emulator.__getstate__()
    del state["_built_hits"]
    fresh = Emulator.__new__(Emulator)
    fresh.__setstate__(state)
    assert fresh._built_hits == ()


def test_stored_hits_set_by_hand_dont_open_a_strict_emulator() -> None:
    """`Checks.allow` comes from `_unverified` alone (contracts §1.4)."""
    emulator = Emulator(gradient="trajectory")
    emulator._built_hits = (Hit("TRAJ_C64", {}),)
    with torch.no_grad():
        strict(
            lambda: emulator.run(
                short(4), spec=REF, noise="hardware", trajectories=8, observables=[density()]
            ),
            "TRAJ_C64",
        )


def test_eng_cpu_decision_with_the_device_mocked() -> None:
    """The front end's gate records ENG_CPU and the engine's `Accepted` passes it; strict
    raises at the hit; a trajectory gradient off the CPU under "auto" takes complex128."""
    cuda = torch.device("cuda")
    checks = Checks(allow_unverified=True, eager=True)
    _engine.check_cpu(cuda, "method='density_matrix'", checks)
    _engine.check_cpu(cuda, "gradient='trajectory'", checks)
    assert [hit.code for hit in checks.recorded()] == ["ENG_CPU", "ENG_CPU"]
    accepted = Accepted.of(checks.close())
    assert accepted.codes == {"ENG_CPU"}
    _engine.check_cpu(cuda, "method='density_matrix'", accepted)
    _engine.check_cpu(CPU, "method='density_matrix'", STRICT)

    def on_cuda(gate: Checks | Accepted = STRICT) -> None:
        _engine.check_cpu(cuda, "method='density_matrix'", gate)

    strict(lambda: on_cuda(Checks(allow_unverified=False, eager=True)), "ENG_CPU")
    strict(lambda: on_cuda(Accepted(frozenset({"DM_SIZE"}))), "ENG_CPU")
    strict(lambda: on_cuda(STRICT), "ENG_CPU")
    strict(lambda: _engine.check_cpu(cuda, "method='density_matrix'"), "ENG_CPU")
    options = EngineOptions(gradient="trajectory")
    notes: list[str] = []
    assert _api._tested_precision(options, CPU, notes) is options
    assert notes == []
    for precision in ("double", "single"):
        given = EngineOptions(gradient="trajectory", precision=precision)
        assert _api._tested_precision(given, cuda, notes) is given
    assert notes == []
    resolved = _api._tested_precision(options, cuda, notes)
    assert resolved == EngineOptions(gradient="trajectory", precision="double")
    assert notes == [_api.TRAJECTORY_DOUBLE]


def test_off_the_cpu_the_run_and_its_chunks_take_double(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_run`'s trajectory options, with the device mocked at the decision: `_chunk` and every
    engine call get precision "double", and the report says so (ruling 1)."""
    original = _api._tested_precision
    monkeypatch.setattr(
        _api,
        "_tested_precision",
        lambda options, device, notes: original(options, torch.device("cuda"), notes),
    )
    chunked: list[str] = []
    evolved: list[str] = []
    chunk, evolve = Emulator._chunk, _engine.evolve

    def spy_chunk(self: Emulator, *args: Any) -> int:
        chunked.append(args[8].precision)
        return chunk(self, *args)

    def spy_evolve(problem: Any, options: Any = None, gate: Accepted = STRICT) -> Any:
        evolved.append(options.precision)
        return evolve(problem, options, gate)

    monkeypatch.setattr(Emulator, "_chunk", spy_chunk)
    monkeypatch.setattr(_engine, "evolve", spy_evolve)
    schedule, omega = with_grad(4)
    result = Emulator(gradient="trajectory").run(
        schedule, spec=REF, noise="hardware", trajectories=64, observables=[density()], seed=1
    )
    assert chunked == ["double"]
    assert evolved  # the run and its record pass
    assert set(evolved) == {"double"}
    assert _api.TRAJECTORY_DOUBLE in result.report.notes
    assert {info.dtype for info in result.report.engines} == {"complex128"}
    torch.autograd.backward(result.expectations["density"].sum())
    assert finite(omega.grad)


# --- exit 2b: strict is a930bf6's, with two codes or a later refusal in reach ----------------


def test_strict_trajectory_keep_state_names_traj_size_alone() -> None:
    """(a): not API_STATE_NOISE, which comes later in the pre-run phase."""
    strict(
        lambda: Emulator(gradient="trajectory").run(
            short(7), spec=REF, noise="hardware", keep_state=True
        ),
        "TRAJ_SIZE",
    )


def test_strict_vjp_without_observables_names_dm_grad_size() -> None:
    """(b): not the "at least one observable" FormatError."""
    strict(
        lambda: Emulator(method="density_matrix").vjp(document(11), [], {}, spec=REF, dt=0.1),
        "DM_GRAD_SIZE vjp",
    )


def test_strict_dm_size_with_grad_is_one_line() -> None:
    """(c): DM_SIZE alone, not DM_GRAD_SIZE after it."""
    schedule, _ = with_grad(13)
    strict(
        lambda: Emulator(method="density_matrix").run(
            schedule, spec=REF, dt=0.1, observables=[density()]
        ),
        "DM_SIZE",
    )


def test_strict_dm_size_on_cuda_never_reaches_the_device_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(d): with a CUDA device mocked (the cells built on the CPU) and `check_cpu` recording
    its calls, DM_SIZE alone, and `check_cpu` is never called."""
    calls: list[Any] = []
    monkeypatch.setattr(_engine, "check_cpu", lambda *args, **kwargs: calls.append(args))
    build = _api._Cells.build

    def on_the_cpu(cls: Any, samples: Any, draws: Any, where: Any, _: Any, initial: Any) -> Any:
        return build(samples, draws, where, CPU, initial)

    monkeypatch.setattr(_api._Cells, "build", classmethod(on_the_cpu))
    emulator = Emulator(method="density_matrix")
    emulator.device = torch.device("cuda")
    strict(lambda: emulator.run(short(13), spec=REF, dt=0.1), "DM_SIZE")
    assert calls == []


def test_strict_errors_never_mention_a_bypass() -> None:
    with pytest.raises(FormatRefusal) as info:
        Emulator(method="density_matrix").run(short(13), spec=REF, dt=0.1)
    assert "bypass" not in str(info.value)


# --- exit 2c: two codes, one warning ---------------------------------------------------------


def test_two_codes_in_one_call_give_one_warning_naming_both() -> None:
    """TRAJ_C64 (replayed from construction) and TRAJ_SIZE (audit M2)."""
    emulator = Emulator(gradient="trajectory", precision="single", unverified=REASON)
    schedule, omega = with_grad(7)
    result, warning = bypassed(
        lambda: emulator.run(
            schedule, spec=REF, noise="hardware", trajectories=512, observables=[density()], seed=1
        ),
        "TRAJ_C64",
        "TRAJ_SIZE",
    )
    assert warning.codes == ("TRAJ_C64", "TRAJ_SIZE")
    assert result.report.bypassed == ("TRAJ_C64", "TRAJ_SIZE")
    reported(emulator, result, "TRAJ_C64", "TRAJ_SIZE")
    torch.autograd.backward(result.expectations["density"].sum())
    assert finite(omega.grad)


# --- exit 2d: a hit the front end misses still refuses, in the engine ------------------------


def blind(monkeypatch: pytest.MonkeyPatch, missed: str) -> None:
    """The front end's hit of `missed` patched out at its `_api.py` call sites: the `Checks`
    `_api` builds drops it (the shared check function is untouched)."""

    class Blind(Checks):
        def hit(self, code: str, **detail: object) -> None:
            if code != missed:
                super().hit(code, **detail)

    monkeypatch.setattr(_api, "Checks", Blind)


def engine_refuses(call: Callable[[], Any], cell: str, tail: list[str]) -> list[str]:
    """No warning, no count, and the engine's refusal: `cell`'s line, raised at `tail` (the
    last frames' functions)."""
    before = count()
    with pytest.raises(FormatRefusal) as info:
        call()
    assert count() == before
    names = [entry.name for entry in info.traceback]
    assert names[-len(tail) :] == tail, names
    assert info.value.codes == (cell,)
    return names


def test_fail_safe_dm_size(monkeypatch: pytest.MonkeyPatch) -> None:
    blind(monkeypatch, "DM_SIZE")
    emulator = Emulator(method="density_matrix", unverified=REASON)
    names = engine_refuses(
        lambda: emulator.run(short(13), spec=REF, dt=0.1),
        "DM_SIZE",
        ["memory_estimate", "check_size", "hit"],
    )
    assert "_chunk" in names


def test_fail_safe_dm_grad_size(monkeypatch: pytest.MonkeyPatch) -> None:
    blind(monkeypatch, "DM_GRAD_SIZE")
    emulator = Emulator(method="density_matrix", unverified=REASON)
    engine_refuses(
        lambda: emulator.vjp(
            document(11), [density()], {"density": np.ones((1, 11))}, spec=REF, dt=0.1
        ),
        "DM_GRAD_SIZE",
        ["memory_estimate", "check_size", "hit"],
    )


def test_fail_safe_traj_size(monkeypatch: pytest.MonkeyPatch) -> None:
    blind(monkeypatch, "TRAJ_SIZE")
    emulator = Emulator(gradient="trajectory", unverified=REASON)
    schedule, _ = with_grad(7)
    engine_refuses(
        lambda: emulator.run(
            schedule, spec=REF, noise="hardware", trajectories=64, observables=[density()]
        ),
        "TRAJ_SIZE",
        ["_check_open", "check", "hit"],
    )


def test_fail_safe_traj_c64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Checks, "replay", lambda self, hits: None)
    emulator = Emulator(gradient="trajectory", precision="single", unverified=REASON)
    schedule, _ = with_grad(4)
    names = engine_refuses(
        lambda: emulator.run(
            schedule, spec=REF, noise="hardware", trajectories=64, observables=[density()]
        ),
        "TRAJ_C64",
        ["_check_options", "check_options", "hit"],
    )
    assert "memory_estimate" in names


def test_fail_safe_eng_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The device mocked where `check_cpu` reads it; the front end's hit patched out."""
    blind(monkeypatch, "ENG_CPU")
    original = _engine.check_cpu

    def on_cuda(device: torch.device, what: str, gate: Any = STRICT) -> None:
        original(torch.device("cuda"), what, gate)

    monkeypatch.setattr(_engine, "check_cpu", on_cuda)
    emulator = Emulator(method="density_matrix", unverified=REASON)
    engine_refuses(
        lambda: emulator.run(short(2), spec=REF, dt=0.1, observables=[density()]),
        "ENG_CPU",
        ["_evolve_density", "on_cuda", "check_cpu", "hit"],
    )


def test_a_direct_engine_call_at_13_atoms_refuses_as_before() -> None:
    from emulator.test_density import problem

    options = EngineOptions(method="density_matrix")
    strict(lambda: _engine.evolve(problem(13, 2), options), "DM_SIZE")
    strict(
        lambda: _engine.memory_estimate(
            13, 1, shared_positions=True, requires_grad=False, options=options, device=CPU
        ),
        "DM_SIZE",
    )


# --- exit 2e: tested calls are unchanged -----------------------------------------------------


def through_both(call: Callable[[Emulator], Any], **options: Any) -> list[Any]:
    """`call` through a strict and an unverified emulator: verified, no warning (warnings are
    errors here), the count unchanged."""
    before = count()
    out = []
    for unverified in (None, REASON):
        emulator = Emulator(unverified=unverified, **options)
        value = call(emulator)
        report = emulator.last_report
        assert report is not None
        assert (report.verified, report.bypassed, report.reason) == (True, (), None)
        assert UNVERIFIED_NOTE not in report.notes
        out.append((value, report.notes))
    assert count() == before
    return out


def same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, tuple | list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and bool(np.array_equal(a, b))
    return bool(a == b)


def test_density_forward_and_gradient_are_unchanged() -> None:
    def forward(e: Emulator) -> Any:
        with torch.no_grad():
            result = e.run(
                short(6),
                spec=REF,
                dt=0.1,
                noise="device",
                trajectories=4,
                seed=3,
                observables=[density(), correlation()],
            )
        return dict(result.expectations)

    def gradient(e: Emulator) -> Any:
        schedule, omega = with_grad(6)
        result = e.run(schedule, spec=REF, dt=0.1, observables=[density()])
        value = result.expectations["density"]
        torch.autograd.backward(value.sum())
        return [value.detach(), omega.grad]

    for call in (forward, gradient):
        (a, notes_a), (b, notes_b) = through_both(call, method="density_matrix")
        assert same(a, b)
        assert notes_a == notes_b


def test_trajectory_gradient_at_4_atoms_is_unchanged() -> None:
    def call(e: Emulator) -> Any:
        schedule, omega = with_grad(4)
        result = e.run(
            schedule, spec=REF, noise="hardware", trajectories=512, observables=[density()], seed=5
        )
        value = result.expectations["density"]
        torch.autograd.backward(value.sum())
        return [value.detach(), omega.grad]

    (a, notes_a), (b, notes_b) = through_both(call, gradient="trajectory")
    assert same(a, b)
    assert notes_a == notes_b


def test_a_split_run_is_unchanged() -> None:
    def call(e: Emulator) -> Any:
        with torch.no_grad():
            result = e.run(
                short(4), spec=REF, noise="device", shots=50, seed=2, observables=[density()]
            )
        assert result.shots is not None
        return [result.expectations["density"], [s.labels for s in result.shots]]

    (a, notes_a), (b, notes_b) = through_both(call, method="split")
    assert same(a, b)
    assert notes_a == notes_b


# --- exit 2f: a hard refusal after a bypass --------------------------------------------------


def test_a_memory_refusal_after_a_bypass_names_it() -> None:
    """The pinned text (m6, moved to an N = 13 forward call by the lead's ruling): before the
    point of record, so not counted or warned about."""
    emulator = Emulator(method="density_matrix", max_memory=1 << 20, unverified=REASON)
    before = count()
    with pytest.raises(MemoryError) as info:
        emulator.run(short(13), spec=REF, dt=0.1, observables=[density()])
    assert count() == before
    assert emulator.last_report is None
    lines = str(info.value).splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("[ENG_MEMORY] one trajectory of 13 atoms needs about ")
    assert lines[0].endswith(" budget; fix: raise max_memory=, or emulate fewer atoms")
    assert lines[1:] == [
        "not bypassable by unverified=: ENG_MEMORY",
        "this call had bypassed: DM_SIZE",
    ]


def test_a_memory_refusal_after_a_vjp_bypass_names_it() -> None:
    """The contract's pinned text (m6): an unverified vjp at 11 atoms with too small a
    max_memory, refused sizing the chunks, before the point of record."""
    emulator = Emulator(method="density_matrix", max_memory=1 << 20, unverified=REASON)
    before = count()
    with pytest.raises(MemoryError) as info:
        emulator.vjp(document(11), [density()], {"density": np.ones((1, 11))}, spec=REF, dt=0.1)
    assert count() == before
    assert emulator.last_report is None
    lines = str(info.value).splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("[ENG_MEMORY] one trajectory of 11 atoms needs about ")
    assert lines[0].endswith(" budget; fix: raise max_memory=, or emulate fewer atoms")
    assert lines[1:] == [
        "not bypassable by unverified=: ENG_MEMORY",
        "this call had bypassed: DM_GRAD_SIZE",
    ]


def test_a_hard_pre_run_refusal_after_a_hit_isnt_counted() -> None:
    before = count()
    with pytest.raises(FormatRefusal) as info:
        Emulator(gradient="trajectory", precision="single", unverified=REASON).run(
            short(4), spec=REF, noise="hardware", keep_state=True
        )
    assert count() == before
    lines = str(info.value).splitlines()
    assert lines[0].startswith("[API_STATE_NOISE] keep_state is for noiseless runs")
    assert lines[1:] == [
        "not bypassable by unverified=: API_STATE_NOISE",
        "this call had bypassed: TRAJ_C64",
    ]


def test_a_refusal_in_the_run_after_the_point_of_record_is_counted() -> None:
    """ENG_TOL_FLOOR comes from the engine, inside the chunk loop: the count stands (C5.2.3).
    It's refused before rho is allocated; max_memory= only lets the chunk sizing pass anywhere."""
    emulator = Emulator(method="density_matrix", tol=1e-20, max_memory=1 << 40, unverified=REASON)
    before = count()
    with pytest.warns(UnverifiedWarning) as caught, pytest.raises(FormatRefusal) as info:
        emulator.run(short(13), spec=REF, dt=0.1)
    assert count() == before + 1
    found = [r.message for r in caught if isinstance(r.message, UnverifiedWarning)]
    assert len(found) == 1
    warning = found[0]
    assert isinstance(warning, UnverifiedWarning)
    assert warning.codes == ("DM_SIZE",)
    assert emulator.last_report is None
    lines = str(info.value).splitlines()
    assert lines[0].startswith("[ENG_TOL_FLOOR] tol must be at least ")
    assert lines[1:] == [
        "not bypassable by unverified=: ENG_TOL_FLOOR",
        "this call had bypassed: DM_SIZE",
    ]


def test_a_plain_error_after_a_hit_passes_as_it_is() -> None:
    emulator = Emulator(gradient="trajectory", precision="single", unverified=REASON)
    with pytest.raises(FormatError) as info:  # TRAJ_C64 is replayed first, then the seed's check
        emulator.run(short(4), spec=REF, noise="hardware", seed=-1)
    assert not isinstance(info.value, Refused)
    assert str(info.value) == "seed must be a whole number >= 0, not -1"
