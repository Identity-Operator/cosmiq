"""The gradient selector, `cosmiq.gradients.estimate` (plan §2.1, m4): exact methods through a
copy of the emulator, sampled ones on the raw parameters with seeds from one root, one-sided
steps at a clamp limit, and every refusal. Two atoms, double precision, fixed seeds."""

import itertools
import math
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import FormatError
from cosmiq.emulator import EmulationResult, Emulator, NoiseModel, _engine, density
from cosmiq.gradients import GradientEstimate, estimate
from cosmiq.gradients._estimate import _value_names
from cosmiq.results import RYDBERG

F64 = torch.float64
REF = "cosmiq-ref-1"
AMPLITUDE_MAX = "analog.rydberg_global.amplitude.max"
OMEGA_MAX = 15.079  # cosmiq-ref-1's Ω maximum (D44), on its 1e-3 grid
T = [0.0, 0.08, 0.14, 0.22]
WEIGHTS = torch.tensor([1.0, -0.5], dtype=F64)
# tol well below the comparisons' rtol: the default tol bounds the state's error, not the
# gradient's, so a gradient checked to 1e-6 needs a tighter run.
EXACT = Emulator(precision="double", tol=1e-9, observable=density())
SPLIT = Emulator(method="split", precision="double", tol=1e-9, observable=density())
"""EXACT on split, where the adjoint and its certificate run: since 0.2.0 `method="auto"` runs
dense at N <= N_DENSE on the CPU (B2), whose gradient is plain autograd."""


class Pulse(cq.AnalogProgram):
    """Ω (a bounded value) and a detuning ramp (a plain parameter), on two atoms."""

    def __init__(self, omega: float = 12.0, *, mode: Any = "sigmoid", low: float = 0.0) -> None:
        super().__init__(cq.Register.chain(2, spacing=9.0))
        self.omega = cq.bounded(omega, low=low, high="device", field=AMPLITUDE_MAX, mode=mode)
        self.delta = torch.nn.Parameter(torch.tensor([20.0, -10.0], dtype=F64))

    def drive(self, gain: torch.Tensor | None = None) -> cq.GlobalDrive:
        omega = self.omega() if gain is None else self.omega() * gain
        return cq.GlobalDrive(
            cq.pwl(T, [0.0, omega, omega, 0.0]), cq.pwl([0.0, 0.22], [self.delta[0], self.delta[1]])
        )


def pulse(**kwargs: Any) -> Pulse:
    return Pulse(**kwargs).to_target(REF)


def weighted(result: EmulationResult) -> torch.Tensor:
    value: torch.Tensor = (result.expectations["density"][0] * WEIGHTS).sum()
    return value


def from_state(result: EmulationResult) -> torch.Tensor:
    assert result.state is not None
    value: torch.Tensor = result.probabilities()[0, 3]  # both atoms in r
    return value


def from_shots(result: EmulationResult) -> float:
    assert result.shots is not None
    labels = result.shots[0].labels
    return float(((labels == RYDBERG).mean(0) * WEIGHTS.numpy()).sum())


def autograd(program: cq.AnalogProgram, loss: Any = weighted) -> dict[str, torch.Tensor]:
    value = loss(EXACT.run(program(), observables=[density()], keep_state=True))
    names = [name for name, p in program.named_parameters() if p.requires_grad]
    grads = torch.autograd.grad(
        value, [p for _, p in program.named_parameters() if p.requires_grad]
    )
    return dict(zip(names, grads, strict=True))


def close(g: GradientEstimate, reference: dict[str, torch.Tensor], **tolerance: float) -> None:
    assert set(g.value) == set(reference)
    for name, value in reference.items():
        torch.testing.assert_close(g.value[name], value, **tolerance)  # type: ignore[arg-type]


def within(g: GradientEstimate, reference: dict[str, torch.Tensor], bias: float) -> None:
    """|value - g| <= 4·stderr + bias, value by value."""
    assert g.stderr is not None
    for name, value in reference.items():
        gap = (g.value[name] - value).abs()
        assert bool((gap <= 4 * g.stderr[name] + bias).all()), (name, gap, g.stderr[name])


def test_auto_is_the_adjoint_and_matches_autograd() -> None:
    program = pulse()
    g = estimate(program, weighted, emulator=SPLIT)
    assert (g.method, g.stderr, g.shots, g.evaluations) == ("adjoint", None, 0, 1)
    assert set(g.value) == {"omega.raw", "delta"}
    assert g.value["delta"].shape == (2,)
    assert g.value["omega.raw"].shape == ()
    assert all(v.dtype == F64 for v in g.value.values())
    close(g, autograd(program))
    # On method="auto" two atoms run dense (0.2.0 B2): plain autograd, the same gradient.
    routed = estimate(program, weighted, emulator=EXACT)
    assert (routed.method, routed.stderr, routed.shots, routed.evaluations) == (
        "autograd",
        None,
        0,
        1,
    )
    close(routed, autograd(program))


def test_the_exact_methods_run_a_copy_of_the_emulator() -> None:
    program = pulse()
    seen: list[EmulationResult] = []

    def recording(result: EmulationResult) -> torch.Tensor:
        seen.append(result)
        return weighted(result)

    adjoint = estimate(program, recording, method="adjoint", emulator=EXACT)
    checkpoint = estimate(program, recording, method="checkpoint", emulator=EXACT)
    assert checkpoint.method == "checkpoint"
    close(checkpoint, dict(adjoint.value), rtol=1e-9, atol=1e-12)
    modes = [r.report.infos[0].gradient_mode for r in seen]  # type: ignore[union-attr]
    assert modes == ["adjoint", "checkpoint"]
    assert EXACT.options.gradient == "auto"  # the caller's emulator is unchanged


def test_auto_falls_back_to_checkpointing_when_the_certificate_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = pulse()
    reference = estimate(program, weighted, method="checkpoint", emulator=SPLIT)
    seen: list[EmulationResult] = []

    def recording(result: EmulationResult) -> torch.Tensor:
        seen.append(result)
        return weighted(result)

    monkeypatch.setattr(_engine, "certificate_limit", lambda dtype: -1.0)  # every one fails
    fallback = estimate(program, recording, emulator=SPLIT)
    assert fallback.method == "checkpoint"  # the mode the engine took, not "auto"
    close(fallback, dict(reference.value), rtol=1e-9, atol=1e-12)
    assert any("recomputed by checkpointing" in note for note in seen[0].report.all_notes)
    strict = estimate(program, recording, method="adjoint", emulator=SPLIT)
    assert strict.method == "adjoint"  # explicit methods are strict: no fallback
    assert any("keeps the adjoint's gradient" in note for note in seen[1].report.all_notes)


def test_auto_on_dense_reports_autograd() -> None:
    # dense is differentiated by plain autograd: neither the adjoint nor checkpointing.
    dense = Emulator(method="dense", precision="double", observable=density())
    program = pulse()
    g = estimate(program, weighted, emulator=dense)
    assert g.method == "autograd"
    close(g, autograd(program), rtol=1e-6, atol=1e-9)


def test_the_default_emulator_keeps_the_state() -> None:
    program = pulse()
    g = estimate(program, from_state)  # Emulator(): noiseless, so result.state is kept
    close(g, autograd(program, from_state))


def test_finite_differences_match_the_adjoint() -> None:
    program = pulse()
    g = estimate(program, weighted, method="finite-diff", emulator=EXACT)
    assert (g.method, g.shots, g.evaluations) == ("finite-diff", 0, 6)
    assert g.stderr is not None
    assert all(bool((s == 0).all()) for s in g.stderr.values())  # exact runs: no spread
    # The device rounds Ω to 1e-3 rad/µs, which an Ω step of about 0.15 sees as < 1%.
    close(g, autograd(program), rtol=1e-2, atol=1e-5)


def test_spsa_on_exact_values_is_within_its_spread() -> None:
    program = pulse()
    g = estimate(program, weighted, method="spsa", emulator=EXACT, samples=30, seed=4)
    assert (g.method, g.shots, g.evaluations) == ("spsa", 0, 60)
    assert g.stderr is not None
    assert all(bool((s > 0).all()) for s in g.stderr.values())
    within(g, autograd(program), bias=1e-3)


def test_samples_only_mode_takes_spsa_on_shots() -> None:
    program = pulse()
    hardware = Emulator(precision="double", samples_only=True)
    g = estimate(program, from_shots, emulator=hardware, shots=4000, samples=20, step=0.3, seed=2)
    assert (g.method, g.shots, g.evaluations) == ("spsa", 4000 * 40, 40)
    within(g, autograd(program), bias=2e-3)


def test_finite_differences_of_shots_measure_their_spread() -> None:
    program = pulse()
    g = estimate(
        program,
        from_shots,
        method="finite-diff",
        emulator=EXACT,
        shots=2000,
        samples=3,
        step=0.3,
        seed=1,
    )
    assert (g.shots, g.evaluations) == (2000 * 18, 18)
    within(g, autograd(program), bias=2e-3)
    once = estimate(program, from_shots, method="finite-diff", emulator=EXACT, shots=100, seed=1)
    assert once.stderr is not None
    assert all(bool(torch.isnan(s).all()) for s in once.stderr.values())  # no spread from one


def test_seeds_reproduce_and_every_run_draws_its_own() -> None:
    program = pulse()
    seeds: list[int | None] = []

    def recording(result: EmulationResult) -> float:
        seeds.append(result.report.seed)
        return from_shots(result)

    kwargs: dict[str, Any] = {"method": "spsa", "emulator": EXACT, "shots": 50, "samples": 3}
    first = estimate(program, recording, seed=9, **kwargs)
    assert len(set(seeds)) == 6  # the + and - runs of each direction draw differently
    again = estimate(program, recording, seed=9, **kwargs)
    close(again, dict(first.value), rtol=0, atol=0)
    other = estimate(program, recording, seed=10, **kwargs)
    assert any(not torch.equal(other.value[n], first.value[n]) for n in first.value)
    estimate(program, recording, **kwargs)  # seed=None: a root drawn from torch's generator


def test_noise_reaches_every_method() -> None:
    program = pulse()
    noisy = estimate(program, weighted, emulator=EXACT, noise="device", seed=3)
    assert noisy.method == "autograd"  # two atoms on method="auto": dense (0.2.0 B2)
    g = estimate(
        program,
        weighted,
        method="finite-diff",
        emulator=EXACT,
        noise="device",
        samples=2,
        step=0.3,
        seed=3,
    )
    assert g.stderr is not None
    assert all(bool((s > 0).all()) for s in g.stderr.values())  # trajectories: not exact
    quiet = estimate(program, from_state, method="finite-diff", noise=NoiseModel.none())
    assert quiet.stderr is not None
    assert all(bool((s == 0).all()) for s in quiet.stderr.values())


def test_inputs_reach_the_program() -> None:
    program = pulse()
    gain = torch.tensor([0.5], dtype=F64)
    exact = estimate(program, weighted, inputs=(gain,), emulator=EXACT)
    sampled = estimate(program, weighted, inputs=[gain], method="finite-diff", emulator=EXACT)
    close(sampled, dict(exact.value), rtol=1e-2, atol=1e-5)


def test_an_unused_parameter_gets_a_zero_gradient() -> None:
    program = pulse()
    program.spare = torch.nn.Parameter(torch.ones(3, dtype=torch.float32))
    g = estimate(program, weighted, emulator=EXACT)
    torch.testing.assert_close(g.value["spare"], torch.zeros(3, dtype=F64))
    sampled = estimate(program, weighted, method="finite-diff", emulator=EXACT)
    torch.testing.assert_close(sampled.value["spare"], torch.zeros(3, dtype=F64))
    frozen = pulse()
    frozen.delta.requires_grad_(False)
    assert set(estimate(frozen, weighted, emulator=EXACT).value) == {"omega.raw"}


class AtLimit(cq.AnalogProgram):
    """Ω, clamp-bounded with its value on the upper limit 9 rad/µs, and optionally a
    detuning ramp; a fixed pulse of `plateau` µs at full Ω."""

    def __init__(self, atoms: int, plateau: float, delta: list[float] | None) -> None:
        super().__init__(cq.Register.chain(atoms, spacing=9.0))
        self.omega = cq.bounded(9.0, low=0.0, high=9.0, mode="clamp")
        values = torch.tensor(delta or [0.0, 0.0], dtype=F64)
        self.delta = torch.nn.Parameter(values, requires_grad=delta is not None)
        self.t = [0.0, 0.08, 0.08 + plateau, 0.16 + plateau]

    def drive(self) -> cq.GlobalDrive:
        omega = self.omega()
        detuning = cq.pwl([0.0, self.t[-1]], [self.delta[0], self.delta[1]])
        return cq.GlobalDrive(cq.pwl(self.t, [0.0, omega, omega, 0.0]), detuning)


ONE_SIDED_C = 7.64e-4
"""|FD - g| / h² of Ω at its limit in the two-atom AtLimit program, measured at h = 0.4 ...
0.05 (it held to 3 digits): the one-sided difference's -h²/3·∂³f."""


def test_at_a_clamp_limit_the_difference_is_one_sided_and_second_order() -> None:
    program = AtLimit(2, 0.06, delta=[20.0, -10.0]).to_target(REF)
    tight = Emulator(precision="double", tol=1e-10, observable=density())
    exact = estimate(program, weighted, emulator=tight).value
    values: list[float] = []
    original = AtLimit.drive

    def watched(self: AtLimit) -> cq.GlobalDrive:
        values.append(float(self.omega().detach()))
        return original(self)

    errors = []
    for h in (0.4, 0.2, 0.1, 0.05):
        values.clear()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(AtLimit, "drive", watched)
            g = estimate(program, weighted, method="finite-diff", emulator=tight, step=h)
        assert sorted(set(values)) == pytest.approx([9.0 - 2 * h, 9.0 - h, 9.0])  # anchored
        assert g.evaluations == 2 * 2 + 3  # central for Δ, one-sided for Ω
        error = abs(float(g.value["omega.raw"] - exact["omega.raw"]))
        assert error <= 1.05 * ONE_SIDED_C * h**2
        errors.append(error)
        torch.testing.assert_close(g.value["delta"], exact["delta"], rtol=0, atol=1e-6)
    for wide, narrow in itertools.pairwise(errors):
        assert 3.9 < wide / narrow < 4.1  # second order on the limit itself
    # SPSA holds Ω at its limit in the random steps, and takes the one-sided difference.
    s = estimate(program, weighted, method="spsa", emulator=tight, samples=20, step=0.1, seed=3)
    assert s.evaluations == 20 * (2 + 3)
    one_sided = estimate(program, weighted, method="finite-diff", emulator=tight, step=0.1)
    torch.testing.assert_close(s.value["omega.raw"], one_sided.value["omega.raw"])
    assert s.stderr is not None
    assert float(s.stderr["omega.raw"]) == 0.0  # exact runs: its samples can't vary
    within(s, {"delta": exact["delta"]}, bias=1e-6)


def test_at_an_optimum_on_the_limit_the_sign_is_right() -> None:
    # The audit's case: Ω's optimum lies just inside the limit, so the gradient there is small
    # and negative. A difference centred a step inside (the old stencil) got +0.0015.
    program = AtLimit(1, 0.272, delta=None).to_target(REF)  # resonant: no detuning

    def summed(result: EmulationResult) -> torch.Tensor:
        return result.expectations["density"].sum()

    exact = float(estimate(program, summed, emulator=EXACT).value["omega.raw"])
    assert exact == pytest.approx(-0.004647, abs=1e-6)
    for h in (0.2, 0.1, 0.05):
        g = estimate(program, summed, method="finite-diff", emulator=EXACT, step=h)
        assert float(g.value["omega.raw"]) < 0
        assert abs(float(g.value["omega.raw"]) - exact) < 1e-5
    s = estimate(program, summed, method="spsa", emulator=EXACT, samples=4, step=0.1, seed=0)
    assert s.evaluations == 4 * 3  # P = 1, on the limit: one-sided differences only
    assert abs(float(s.value["omega.raw"]) - exact) < 1e-5
    assert s.stderr is not None
    assert float(s.stderr["omega.raw"]) == 0.0


def test_a_clamp_limit_too_tight_for_the_step_or_a_value_outside_is_refused() -> None:
    narrow = pulse(omega=OMEGA_MAX, mode="clamp", low=14.972)
    with pytest.raises(
        FormatError,
        match=r"a step of 0.1 doesn't fit inside omega\.raw's limits \(14\.972, 15\.079\) at "
        r"15\.079: .* two steps on one side; fix: a step= of at most 0\.0356667",
    ):
        estimate(narrow, weighted, method="spsa", emulator=EXACT)
    outside = pulse(omega=10.0, mode="clamp")
    with torch.no_grad():
        outside.omega.raw.fill_(16.0)
    with pytest.raises(
        FormatError, match=r"omega\.raw = 16\.0 is outside its limits \(0\.0, 15\.079\)"
    ):
        estimate(outside, weighted, method="finite-diff", emulator=EXACT)
    below = pulse(omega=10.0, mode="clamp", low=5.0)
    with torch.no_grad():
        below.omega.raw.fill_(4.0)
    with pytest.raises(FormatError, match=r"omega\.raw = 4\.0 is outside its limits"):
        estimate(below, weighted, method="finite-diff", emulator=EXACT)


def test_values_are_named_for_errors() -> None:
    named = list(pulse().named_parameters())
    assert _value_names(named) == ["delta[0]", "delta[1]", "omega.raw"]


def test_the_selector_is_reachable_from_the_top_level() -> None:
    assert cq.gradients.estimate is estimate


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"program": "p"}, TypeError, "estimate needs an AnalogProgram, not str"),
        ({"loss_fn": 3}, TypeError, "loss_fn must be callable, not int"),
        ({"method": "shift"}, FormatError, "method must be one of auto, adjoint, checkpoint, "),
        ({"emulator": "cpu"}, TypeError, "a cq.Emulator or a cq.remote session, not str"),
        ({"shots": 0}, FormatError, "shots must be a whole number >= 1, not 0"),
        ({"samples": -1}, FormatError, "samples must be a whole number >= 1"),
        ({"step": 0.0}, FormatError, "step must be positive"),
        ({"seed": -2}, FormatError, "seed must be a whole number >= 0"),
        (
            {"emulator": Emulator(samples_only=True)},
            FormatError,
            "samples-only mode returns shots only; fix: pass shots=",
        ),
        (
            {"emulator": Emulator(samples_only=True), "shots": 10, "method": "adjoint"},
            FormatError,
            "samples-only mode exposes shots only, so no adjoint gradient",
        ),
        (
            {"emulator": Emulator(), "noise": "device"},
            FormatError,
            r"with noise=, the run keeps no state.*observable=density\(\)",
        ),
        ({"shots": 10}, FormatError, "shots= is for the sampled methods, and the adjoint is exact"),
        ({"samples": 3, "method": "checkpoint"}, FormatError, "samples= is for the sampled"),
        ({"step": 0.1}, FormatError, "step= is for the sampled methods"),
    ],
)
def test_the_arguments_are_checked(
    kwargs: dict[str, Any], error: type[Exception], message: str
) -> None:
    arguments: dict[str, Any] = {"program": pulse(), "loss_fn": weighted, "emulator": EXACT}
    arguments.update(kwargs)
    with pytest.raises(error, match=message):
        estimate(arguments.pop("program"), arguments.pop("loss_fn"), **arguments)


def test_a_program_needs_something_to_differentiate() -> None:
    program = pulse()
    program.requires_grad_(False)
    with pytest.raises(FormatError, match="no parameters that require grad"):
        estimate(program, weighted, emulator=EXACT)


@pytest.mark.parametrize(
    ("loss", "error", "message"),
    [
        (lambda r: r.expectations["density"], FormatError, r"one real number, got .* \[1, 2\]"),
        (lambda r: "low", TypeError, "loss_fn must return a real scalar tensor, not str"),
        (lambda r: torch.ones((), dtype=torch.complex128), FormatError, "one real number"),
        (lambda r: weighted(r).detach(), FormatError, "loss_fn's value carries no gradient"),
        (lambda r: 0.5, FormatError, "carries no gradient"),
    ],
)
def test_the_loss_is_checked(loss: Any, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        estimate(pulse(), loss, emulator=EXACT)


def test_a_sampled_loss_may_be_a_number() -> None:
    g = estimate(pulse(), lambda r: float(weighted(r)), method="finite-diff", emulator=EXACT)
    assert all(np.isfinite(v.numpy()).all() for v in g.value.values())
    assert not math.isnan(float(g.value["omega.raw"]))
