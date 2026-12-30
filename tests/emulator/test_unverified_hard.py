"""Hard stays hard (Stage 6c-1, contracts C2-C3, exit 3; rerun by Stage 6c-2, exit 2f): through an
unverified emulator, every code `unverified=` doesn't open still raises, names its fix where
contracts C3 gives one, and says it isn't bypassable. The full space's five bypassable codes
(DM_SIZE, DM_GRAD_SIZE, TRAJ_SIZE, TRAJ_C64, ENG_CPU) left this list in 6c-2 (the two size
codes of gradients once 6c-2's follow-up fixed their memory estimates): they're
test_unverified_full.py's. 8.2's TN_* codes stay on it, held hard (none of them opens in v0.1),
and say why. The argument checks (MISUSE) raise the same with and without the flag.

Most codes are met through `Emulator(..., unverified=...)`. A few sit where no call of an
emulator reaches them on a CPU box (a CUDA-only check, an engine option the emulator doesn't
expose, a krylov or replay corner): those are raised by their own site under
`_errors.through(True)`, the wrapper every unverified call runs in. `refuse` takes no flag at
all, and the lint (rule 3) keeps every bypassable code out of it."""

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest
import torch

import cosmiq as cq
from cosmiq import UnverifiedWarning
from cosmiq._errors import NOT_BYPASSABLE, REFUSALS, Refused, through
from cosmiq.devices import get
from cosmiq.emulator import (
    Emulator,
    NoiseModel,
    _dense,
    _engine,
    _split,
    _trajectory,
    density,
    diagonal,
    probabilities,
)
from cosmiq.emulator import _blockade as engine
from cosmiq.emulator import _blockade_envelope as env
from cosmiq.emulator._contracts import EngineOptions
from reference._schedules import spec_with

REF = get("cosmiq-ref-1")
OM, DM = env.OMEGA_MAX, env.DELTA_MAX
F64 = torch.float64
REASON = "trying a cell outside the table"


def sweep(omega: float = OM, s: float = 1.0, phase: Any = 0.0) -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [0.0, omega, omega, 0.0]),
        cq.pwl([0.0, 4.0], [-40.0 * s, DM * s]),
        phase,
    )


def layout(theta: Any) -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [0.0, theta[0], theta[1], theta[2], 0.0]),
        cq.pwl([0.0, 2.0, 4.0], list(theta[3:])),
    )


def schedule(register: cq.Register, drive: cq.GlobalDrive, local: Any = None) -> cq.Schedule:
    return cq.Schedule.from_drive(register, cq.Drive(drive, local))


def chain(n: int, drive: cq.GlobalDrive | None = None, spacing: float = 4.8) -> cq.Schedule:
    return schedule(cq.Register.chain(n, spacing), drive or sweep())


def short(n: int, grad: bool = False) -> cq.Schedule:
    """A 0.2 µs constant drive on n atoms, for the full space; Ω requires grad with `grad`."""
    om: Any = torch.tensor(3.0, dtype=F64, requires_grad=True) if grad else 3.0
    drive = cq.GlobalDrive(cq.pwl([0.0, 0.2], [om, om]), cq.constant(0.2, 1.0))
    return schedule(cq.Register.chain(n, 8.0), drive)


def blockade(**kwargs: Any) -> Emulator:
    return Emulator(space="blockade", unverified=REASON, **kwargs)


def full(**kwargs: Any) -> Emulator:
    return Emulator(unverified=REASON, **kwargs)


def tensor(**kwargs: Any) -> Emulator:
    """Stage 8.2: every TN_* code is hard in v0.1, so an unverified tensor emulator opens none."""
    return Emulator(space="tensor", unverified=REASON, **kwargs)


def tensor_on_cuda() -> Any:
    emulator = tensor()
    emulator.device = torch.device("cuda")  # a schedule's tensors on CUDA would do the same
    return emulator.run(chain(8, sweep()), spec=REF)


def tensor_lanczos(monkeypatch: pytest.MonkeyPatch) -> Callable[[], Any]:
    from cosmiq.emulator import _tensor_tdvp

    monkeypatch.setattr(_tensor_tdvp, "LANCZOS_MAX", 2)  # far above the limit at m = 2
    return site(tensor_guard)(monkeypatch)


def tensor_guard() -> Any:
    import numpy as np

    from cosmiq.emulator import _tensor_mpo, _tensor_tdvp

    positions = np.stack([6.0 * np.arange(4.0), np.zeros(4)], 1)
    mpo = _tensor_mpo.static(positions, REF.species.c6, 3)
    drive = torch.full((3,), 15.0, dtype=F64)
    return _tensor_tdvp.evolve(mpo, drive, drive * 0, dt=0.02, chi=1, checkpointed=False)


def cf4_phase() -> Any:
    """0.2.0: CF4_PHASE through an unverified emulator: a schedule whose phase is a PWL ramp,
    built by hand (`GlobalDrive` refuses one, R16), moves between cell 0's two Gauss points."""
    from cosmiq._schedule import Channel

    base = short(2)
    channels = dict(base.channels)
    values = torch.tensor([[0.0, 0.4]], dtype=F64)
    channels["phase"] = Channel("phase", "pwl", (0.0, 0.2), values, (False, False))
    moving = dataclasses.replace(base, channels=channels)
    return full(cells="cf4").run(moving, spec=REF)


GRADIENT = [OM, 10.0, 7.0, -40.0, 36.5, 113.0]
HOT = layout([3.4, 3.4, 3.4, -99.0, 25.5, 25.5])
"""Kings 3x4 at 4.8 µm: min G/(Ω·w) = 8.79 < κ (the 6b API test's)."""


def constant(omega: float = OM) -> cq.GlobalDrive:
    return cq.GlobalDrive(cq.constant(4.0, omega), cq.constant(4.0, 0.0))


def frame_unconverged(monkeypatch: pytest.MonkeyPatch, n: int = 8) -> Callable[[], Any]:
    """The frame series cut to 2 terms, on the constant drive (Ω > 0 in the last cell): chain
    8 is a tested cell (no warning), chain 10 isn't."""
    monkeypatch.setattr(engine, "FRAME_TERMS", 2)
    return lambda: blockade().run(chain(n, constant()), spec=REF, observables=[density()])


def no_cuda(monkeypatch: pytest.MonkeyPatch) -> Callable[[], Any]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return lambda: full(device="cuda")


def krylov_unresolved(monkeypatch: pytest.MonkeyPatch) -> Callable[[], Any]:
    from cosmiq.emulator import _krylov

    monkeypatch.setattr(_krylov, "M_MAX", 2)
    monkeypatch.setattr(_krylov, "MAX_PIECES", 2)
    return lambda: full(method="krylov").run(short(4), spec=REF, observables=[density()])


def n_sub_limit(monkeypatch: pytest.MonkeyPatch) -> Callable[[], Any]:
    monkeypatch.setattr(_split, "N_SUB_LIMIT", 1)
    return lambda: full(method="split", tol=1e-12).run(short(3), spec=REF, observables=[density()])


def site(call: Callable[[], Any]) -> Callable[[pytest.MonkeyPatch], Callable[[], Any]]:
    """A code no emulator call reaches on the CPU: its site, as an unverified call would meet
    it (inside `through(True)`)."""

    def make(_: pytest.MonkeyPatch) -> Callable[[], Any]:
        def run() -> Any:
            with through(True):
                return call()

        return run

    return make


def plain(call: Callable[[], Any]) -> Callable[[pytest.MonkeyPatch], Callable[[], Any]]:
    return lambda _: call


phase = torch.tensor(0.1, dtype=F64, requires_grad=True)
eps = torch.tensor(0.02, dtype=F64, requires_grad=True)

HARD: list[tuple[str, Callable[[pytest.MonkeyPatch], Callable[[], Any]]]] = [
    ("BLK_REGISTER", plain(lambda: blockade().run(chain(8, spacing=5.0), spec=REF))),
    (
        "BLK_BAND",
        plain(
            lambda: blockade().run(schedule(cq.Register.rectangular(4, 6, 5.3), sweep()), spec=REF)
        ),
    ),
    ("BLK_PROGRAM", plain(lambda: blockade().run(chain(8, sweep(omega=10.0)), spec=REF))),
    (
        "BLK_STEP",
        plain(
            lambda: blockade().run(
                chain(8, sweep(phase=cq.pwc([0.0, 1.0, 2.0, 4.0], [0.0, 0.1, 0.2]))), spec=REF
            )
        ),
    ),
    (
        "BLK_FEATURES",
        plain(
            lambda: blockade().run(
                schedule(
                    cq.Register.chain(8, 4.8),
                    sweep(),
                    cq.LocalDetuning([0.5] * 8, cq.constant(4.0, -50.0)),
                ),
                spec=REF,
            )
        ),
    ),
    (
        "BLK_GRAD_PHASE",
        plain(
            lambda: blockade().run(
                chain(
                    8,
                    cq.GlobalDrive(
                        layout(GRADIENT).amplitude,
                        layout(GRADIENT).detuning,
                        cq.pwc([0.0, 4.0], [phase]),
                    ),
                ),
                spec=REF,
                observables=[density()],
            )
        ),
    ),
    (
        "BLK_GRAD_READOUT",
        plain(
            lambda: blockade().run(
                chain(8),
                spec=REF,
                observables=[density()],
                noise=NoiseModel({"spam.false_positive": eps}),
            )
        ),
    ),
    (
        "BLK_OBSERVABLE",
        plain(
            lambda: blockade().run(
                chain(8), spec=REF, observables=[diagonal(lambda b: b.sum(1).double())]
            )
        ),
    ),
    ("BLK_SAMPLES_ONLY", plain(lambda: blockade(samples_only=True))),
    ("BLK_OPTIONS", plain(lambda: blockade(method="split"))),
    ("BLK_STATE", plain(lambda: blockade().run(chain(8), spec=REF, keep_state=True))),
    ("BLK_NOISE", plain(lambda: blockade().run(chain(8), spec=REF, noise="hardware"))),
    ("BLK_ATOMS_63", plain(lambda: blockade().run(chain(64), spec=REF))),
    (
        "BLK_REGIME",
        plain(
            lambda: blockade(blockade="kings").run(
                schedule(cq.Register.rectangular(3, 4, 4.8), HOT), spec=REF
            )
        ),
    ),
    (
        "BLK_JUMP",
        plain(
            lambda: blockade(blockade="kings").run(
                schedule(
                    cq.Register.rectangular(3, 4, 4.8),
                    sweep(3.4, env.kings_scale(4.8, 3.4), cq.pwc([0.0, 2.0, 4.0], [0.0, 0.3])),
                ),
                spec=REF,
            )
        ),
    ),
    ("BLK_DT_GRID", plain(lambda: blockade().run(chain(8), spec=REF, dt=0.03))),
    ("BLK_FRAME", frame_unconverged),
    ("BLK_MEMORY", plain(lambda: blockade(max_memory=10**6).run(chain(10), spec=REF))),
    ("DM_C64", plain(lambda: full(method="density_matrix", precision="single"))),
    ("DM_OPTIONS", plain(lambda: full(method="density_matrix", backend="triton"))),
    (
        "TRAJ_ORDER4",
        site(
            lambda: _trajectory.check_options(
                EngineOptions(gradient="trajectory", n_sub=1, order=4)
            )
        ),
    ),
    ("TRAJ_SCOPE", plain(lambda: full(gradient="trajectory", method="krylov"))),
    ("TRAJ_CHUNK", plain(lambda: one_chunk())),
    ("TRAJ_DEFERRAL", site(lambda: _engine.evolve(*deferred()))),
    (
        "ENG_KRYLOV_GRAD",
        plain(
            lambda: full(method="krylov").run(
                short(2, grad=True), spec=REF, observables=[density()]
            )
        ),
    ),
    ("ENG_OPEN", plain(lambda: full(method="krylov").run(short(2), spec=REF, noise="hardware"))),
    (
        "NOISE_HW_GRAD",
        plain(
            lambda: full().run(
                short(2, grad=True), spec=REF, observables=[density()], noise="hardware"
            )
        ),
    ),
    (
        "API_STATE_NOISE",
        plain(lambda: full().run(short(2), spec=REF, keep_state=True, noise="device")),
    ),
    ("API_MPS", plain(lambda: full(device="mps"))),
    ("ENG_TOL_FLOOR", plain(lambda: full(tol=1e-20).run(short(2), spec=REF))),
    # 0.2.0 (contracts §4): cells="cf4" outside its scope, and a phase that moves in a cell.
    ("CF4_SCOPE", plain(lambda: blockade(cells="cf4"))),
    ("CF4_PHASE", plain(cf4_phase)),
    ("ENG_CONVERGE", krylov_unresolved),
    ("ENG_MEMORY", plain(lambda: full(max_memory=1000).run(short(4), spec=REF))),
    ("ENG_NSUB", n_sub_limit),
    ("DENSE_SIZE", site(lambda: _dense.check_size(13))),
    ("API_NO_CUDA", no_cuda),
    (
        "PROBS_LARGE",
        plain(lambda: full().run(short(29), spec=REF, observables=[probabilities()])),
    ),
    # Stage 8.2: space="tensor", none bypassable in v0.1.
    ("TN_REGISTER", plain(lambda: tensor().run(chain(8, sweep(), spacing=5.0), spec=REF))),
    ("TN_SIZE", plain(lambda: tensor().run(chain(10, sweep()), spec=REF))),
    ("TN_PROGRAM", plain(lambda: tensor().run(chain(8, sweep(omega=10.0)), spec=REF))),
    ("TN_DRIVE", plain(lambda: tensor().run(chain(8, sweep(phase=0.1)), spec=REF))),
    ("TN_LEVEL", plain(lambda: tensor().run(chain(8, sweep()), spec=REF, shots=10))),
    (
        "TN_GRAD",
        plain(
            lambda: tensor().run(
                chain(8, sweep(omega=torch.tensor(OM, dtype=F64, requires_grad=True))),  # type: ignore[arg-type,unused-ignore]
                spec=REF,
                observables=[density()],
            )
        ),
    ),
    ("TN_BOND", plain(lambda: tensor(bond_dim=16))),
    ("TN_DT", plain(lambda: tensor().run(chain(8, sweep()), spec=REF, dt=0.004))),
    ("TN_DEVICE", plain(tensor_on_cuda)),
    ("TN_PRECISION", plain(lambda: tensor(precision="single"))),
    ("TN_NOISE", plain(lambda: tensor().run(chain(8, sweep()), spec=REF, noise="device"))),
    ("TN_OPTIONS", plain(lambda: tensor(method="split"))),
    ("TN_PATH", site(lambda: tensor().vjp(None, [density()], {}))),  # type: ignore[arg-type,unused-ignore]
    ("TN_TRUNCATION", site(tensor_guard)),
    ("TN_LANCZOS", tensor_lanczos),
]
"""Every code `unverified=` doesn't open, and how a call meets it (PL_UNVERIFIED and
GE_UNVERIFIED are exit 5's: tests/plugin and tests/gradients)."""


def deferred() -> tuple[Any, ...]:
    """A trajectory-gradient problem whose record has a deferred jump (test_trajectory's)."""
    from emulator.test_trajectory import recorded

    problem, jumps = recorded(rows=2, cells=4)
    original = jumps.boundary

    def boundary(k: int, state: torch.Tensor, decay: torch.Tensor | None, rerun: Any) -> None:
        if k == 2:  # all in g, with a clock past its threshold, due at the cell's end
            state.zero_()
            state[:, 0] = 1.0
            jumps.threshold[:] = 0.0
            jumps.kept = jumps.kept[:0]
        original(k, state, decay, rerun)

    options = EngineOptions(gradient="trajectory", n_sub=1, order=2)
    return dataclasses.replace(problem, boundary=boundary), options


def one_chunk() -> Any:
    """test_trajectory's one-chunk case, through an unverified emulator."""
    from emulator.test_trajectory import BOTH, program, strang

    need = _engine.memory_estimate(
        2,
        1,
        shared_positions=True,
        requires_grad=True,
        options=EngineOptions(gradient="trajectory"),
        device=torch.device("cpu"),
        n_cells=50,
    )
    emulator = strang(max_memory=need + (1 << 16), unverified=REASON)
    return emulator.run(
        program()(), spec=REF, noise=BOTH, observables=[density()], trajectories=64, seed=1
    )


def test_every_hard_code_is_listed() -> None:
    hard = {code for code, r in REFUSALS.items() if not r.bypassable}
    others = {"PL_UNVERIFIED", "GE_UNVERIFIED", "BLK_MPS", "BLK_C64_OMEGA_GRAD"}
    # Stage 8.1a: the digital path's codes, which no emulator raises (tests/digital, A8)
    others |= {code for code in REFUSALS if code.startswith("DIGITAL_")}
    # Stage 8.3: the algorithm library's codes, which no emulator raises (tests/library)
    others |= {code for code in REFUSALS if code.startswith("LIB_")}
    # Stage 8.4: the QEC codes, which no emulator raises (tests/qec)
    others |= {code for code in REFUSALS if code.startswith("QEC_")}
    assert {code for code, _ in HARD} == hard - others


@pytest.mark.parametrize(("code", "make"), HARD, ids=[code for code, _ in HARD])
def test_a_hard_code_stays_hard(
    code: str,
    make: Callable[[pytest.MonkeyPatch], Callable[[], Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refusal = REFUSALS[code]
    call = make(monkeypatch)
    with pytest.raises(refusal.raises) as info:
        call()
    error = info.value
    assert isinstance(error, Refused)
    assert code in error.codes
    text = str(error)
    lines = text.splitlines()
    if refusal.alternative and refusal.kind != "UNTESTED":
        own = [h.detail["fix"] for h in error.hits if h.code == code and "fix" in h.detail]
        assert f"; fix: {own[0] if own else refusal.alternative}" in text  # a site's own (m5)
    if refusal.held:
        assert any(line.startswith(f"[{code}]") and line.endswith(refusal.held) for line in lines)
    hard = [c for c in error.codes if not REFUSALS[c].bypassable]
    assert lines[-1] == f"{NOT_BYPASSABLE}: {', '.join(hard)}" or lines[-1].startswith(
        "this call had bypassed:"
    )


def test_mps_stays_hard() -> None:
    emulator = blockade()
    emulator.device = torch.device("mps")  # a schedule's tensors on mps would do the same
    with pytest.raises(cq.FormatError) as info:
        emulator.run(chain(8), spec=REF)
    assert info.value.codes == ("BLK_MPS",)  # type: ignore[attr-defined]
    assert "; fix: device='cpu' or 'cuda'" in str(info.value)


def test_a_complex64_omega_gradient_stays_hard_after_the_point_of_record() -> None:
    """complex64 is bypassed (BLK_C64), so the call is counted and warned about; its Ω
    gradient is then refused in the run (BLK_C64_OMEGA_GRAD), and the error says what the call
    had bypassed (contracts C5.2)."""
    from cosmiq.emulator import _provenance

    theta = torch.tensor(GRADIENT, dtype=F64, requires_grad=True)
    before = _provenance.unverified_bypass_count()
    with pytest.warns(UnverifiedWarning), pytest.raises(cq.CapabilityError) as info:
        blockade(precision="single").run(
            chain(8, layout([theta[i] for i in range(6)])), spec=REF, observables=[density()]
        )
    assert _provenance.unverified_bypass_count() == before + 1  # the count stands
    lines = str(info.value).splitlines()
    assert lines[0].startswith("[BLK_C64_OMEGA_GRAD] a complex64 step takes Ω as a constant")
    assert lines[0].endswith("; fix: complex128 (precision='double')")
    assert lines[-1] == "this call had bypassed: BLK_C64"
    # The refusal is raised outside torch.utils.checkpoint: on torch 2.5.1 and 2.8.0, one raised
    # inside a checkpoint's forward left its state behind, and the process's next checkpoint
    # recomputed the blockade step (the 0.2.0 integration box). This one recomputes its own.
    from torch.utils.checkpoint import checkpoint

    x = torch.tensor([1.5], dtype=F64, requires_grad=True)
    (grad,) = torch.autograd.grad(checkpoint(torch.sin, x, use_reentrant=False).sum(), [x])
    assert torch.equal(grad, torch.cos(x.detach()))


def test_the_frame_refusal_says_what_the_call_had_bypassed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = frame_unconverged(monkeypatch, 10)
    with pytest.warns(UnverifiedWarning), pytest.raises(RuntimeError) as info:
        run()
    assert str(info.value).splitlines()[-1] == "this call had bypassed: BLK_SIZE"
    with pytest.raises(RuntimeError) as strict:  # a tested cell: nothing to name
        Emulator(space="blockade").run(chain(8, constant()), spec=REF, observables=[density()])
    assert "bypassed" not in str(strict.value)


# --- MISUSE: the same with and without the flag ----------------------------------------------

MISUSE: list[tuple[str, Callable[[Emulator], Any], dict[str, Any]]] = [
    ("seed", lambda e: e.run(short(2), spec=REF, seed=-1), {}),
    ("observables", lambda e: e.run(short(2), spec=REF, observables="density"), {}),  # type: ignore[arg-type]
    ("noise", lambda e: e.run(short(2), spec=REF, noise="loud"), {}),  # type: ignore[arg-type]
    ("dt", lambda e: e.run(short(2), spec=REF, dt=-1.0), {}),
    ("shots", lambda e: e.run(short(2), spec=REF, shots=0), {}),
    ("trajectories", lambda e: e.run(short(2), spec=REF, trajectories=0), {}),
    ("keep_state", lambda e: e.run(short(2), spec=REF, keep_state="yes"), {}),  # type: ignore[arg-type]
    ("spec", lambda e: e.run(short(2), spec="cosmiq-ref-1"), {}),  # type: ignore[arg-type]
    ("schedule", lambda e: e.run(1), {}),  # type: ignore[arg-type]
    ("no device", lambda e: e.run(short(2)), {}),
    ("initial", lambda e: e.run(short(2), spec=REF, initial=torch.zeros(4)), {}),
    ("two names", lambda e: e.run(short(2), spec=REF, observables=[density(), density()]), {}),
    ("forward", lambda e: e(short(2)), {}),
    ("vjp data", lambda e: e.vjp(short(2), [density()], {}), {}),  # type: ignore[arg-type]
    ("blockade seed", lambda e: e.run(chain(8), spec=REF, seed=-1), {"space": "blockade"}),
    ("blockade dt", lambda e: e.run(chain(8), spec=REF, dt=0.0), {"space": "blockade"}),
    ("blockade=", lambda _: None, {"space": "blockade", "blockade": "diagonal"}),
    ("precision", lambda _: None, {"precision": "quad"}),
    ("max_memory", lambda _: None, {"max_memory": 0}),
    ("observable=", lambda _: None, {"observable": 1}),
    ("space", lambda _: None, {"space": "subspace"}),
    ("device", lambda _: None, {"device": 1}),
]


@pytest.mark.parametrize(("label", "call", "options"), MISUSE, ids=[m[0] for m in MISUSE])
def test_misuse_raises_the_same_with_and_without_the_flag(
    label: str, call: Callable[[Emulator], Any], options: dict[str, Any]
) -> None:
    raised = []
    for unverified in (None, "a study"):
        with pytest.raises((TypeError, ValueError)) as info:
            call(Emulator(unverified=unverified, **options))
        assert not isinstance(info.value, Refused)
        raised.append((type(info.value), str(info.value)))
    assert raised[0] == raised[1]


def test_another_c6_is_bypassable_but_not_its_regime() -> None:
    """A weaker C6 (BLK_C6, bypassed) makes the regime check fail (BLK_REGIME, hard)."""
    weak = spec_with({"species.c6": 862690.0})
    with pytest.raises(cq.CapabilityError) as info:
        blockade().run(chain(8), spec=weak, observables=[density()])
    assert info.value.codes == ("BLK_REGIME",)  # type: ignore[attr-defined]
