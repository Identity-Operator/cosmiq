"""The blockade fast mode's envelope (Stage 6b, contracts §B2 and exit B3.4): every boundary of
the allowed-cell table, allowed or refused, with the limit named. Only checks, no physics."""

import math
from typing import Any

import numpy as np
import pytest
import torch

import cosmiq as cq
from cosmiq import CapabilityError
from cosmiq.emulator import _blockade_envelope as env
from cosmiq.emulator._blockade_envelope import ALL, DENSITY, Program

OM, DM = env.OMEGA_MAX, env.DELTA_MAX
TESTED_SPACINGS = (4.8, 5.2, 5.6)


def register(family: str, rows: int, cols: int, spacing: float = 4.8) -> cq.Register:
    if family == "chain":
        return cq.Register.chain(cols, spacing)
    if family == "tri":
        return cq.Register.triangular(rows, cols, spacing)
    return cq.Register.rectangular(rows, cols, spacing)


def shape_of(family: str, n: int, spacing: float = 4.8) -> env.Shape:
    table = {"chain": {n: (1, n)}, "tri": env.TRI_SHAPES, "square": env.SQUARE_SHAPES}
    rows, cols = env.KINGS_SHAPES[n] if family == "kings" else table[family][n]
    reg = register("square" if family == "kings" else family, rows, cols, spacing)
    return env.recognise(reg.positions, "kings" if family == "kings" else None)


def sweep(omega: float = OM, s: float = 1.0, phase: Any = 0.0) -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 3.5, 4.0], [0.0, omega, omega, 0.0]),
        cq.pwl([0.0, 4.0], [-40.0 * s, DM * s]),
        phase,
    )


def constant(omega: float = OM, phase: Any = 0.0, duration: float = 4.0) -> cq.GlobalDrive:
    return cq.GlobalDrive(cq.constant(duration, omega), cq.constant(duration, 0.0), phase)


def layout(theta: Any) -> cq.GlobalDrive:
    return cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [0.0, theta[0], theta[1], theta[2], 0.0]),
        cq.pwl([0.0, 2.0, 4.0], list(theta[3:])),
    )


def classify(shape: env.Shape, drive: cq.GlobalDrive, local: Any = None) -> Program:
    reg = cq.Register(shape.nominal)
    schedule = cq.Schedule.from_drive(reg, cq.Drive(drive, local))
    return env.classify(schedule, schedule.sample(env.DT), 0, shape)


# --- the register ------------------------------------------------------------------------


@pytest.mark.parametrize("n", range(8, 29))
def test_every_tested_chain_is_recognised(n: int) -> None:
    shape = env.recognise(cq.Register.chain(n, 4.8).positions, None)
    assert (shape.family, shape.n, shape.name) == ("chain", n, f"chain {n}")


@pytest.mark.parametrize("n", [1, 7, 29, 30])
def test_chains_outside_8_to_28_are_refused(n: int) -> None:
    with pytest.raises(
        CapabilityError, match="isn't a tested shape: space='blockade' takes chains"
    ):
        env.recognise(cq.Register.chain(n, 4.8).positions, None)


@pytest.mark.parametrize(
    ("family", "table"), [("tri", env.TRI_SHAPES), ("square", env.SQUARE_SHAPES)]
)
def test_the_whitelisted_patches_are_recognised(family: str, table: dict[int, Any]) -> None:
    for rows, cols in table.values():
        shape = env.recognise(register(family, rows, cols).positions, None)
        assert (shape.family, shape.rows, shape.cols, shape.radius) == (family, rows, cols, 4.8)
        assert shape.name == f"{family} {rows}x{cols}"
        assert shape.omega == OM


@pytest.mark.parametrize("spacing", TESTED_SPACINGS)
def test_kings_lattices_at_their_three_spacings(spacing: float) -> None:
    for rows, cols in env.KINGS_SHAPES.values():
        shape = env.recognise(register("square", rows, cols, spacing).positions, "kings")
        assert (shape.family, shape.spacing) == ("kings", spacing)
        assert shape.radius == pytest.approx(spacing * math.sqrt(2))
        assert shape.omega == dict(env.KINGS_PAIRS)[spacing]
        assert shape.name == f"kings {rows}x{cols} at {spacing:g} µm"


@pytest.mark.parametrize(
    ("family", "rows", "cols", "spacing", "kings"),
    [
        ("tri", 4, 3, 4.8, False),  # 4x3 isn't 3x4: rows x columns
        ("tri", 3, 5, 4.8, False),  # not whitelisted
        ("square", 3, 3, 4.8, False),  # only as kings
        ("square", 2, 6, 4.8, False),  # a ladder
        ("square", 3, 5, 4.8, False),
        ("square", 4, 6, 5.0, False),  # untested spacing
        ("chain", 1, 12, 5.0, False),
        ("square", 3, 4, 5.4, True),  # a kings spacing outside the pairs
        ("square", 2, 6, 4.8, True),
        ("chain", 1, 12, 4.8, True),
    ],
)
def test_untested_shapes_are_refused(
    family: str, rows: int, cols: int, spacing: float, kings: bool
) -> None:
    positions = register(family, rows, cols, spacing).positions
    with pytest.raises(CapabilityError, match="isn't a tested shape"):
        env.recognise(positions, "kings" if kings else None)


def test_the_refused_band_is_named() -> None:
    positions = cq.Register.rectangular(4, 6, 5.3).positions
    with pytest.raises(CapabilityError, match=r"the 5.15-5.45 µm band is refused"):
        env.recognise(positions, None)
    with pytest.raises(CapabilityError, match="blockade='kings' takes the square lattices"):
        env.recognise(positions, "kings")


def test_positions_match_within_a_hundredth_of_a_micron_after_a_translation() -> None:
    base = cq.Register.triangular(4, 8, 4.8).positions + np.array([3.0, -7.0])
    jitter = np.zeros_like(base)
    jitter[5] = [0.009, -0.009]
    shape = env.recognise(base + jitter, None)
    assert shape.name == "tri 4x8"
    np.testing.assert_allclose(shape.nominal[0], base[0])
    np.testing.assert_allclose(shape.nominal, base, atol=1e-12)
    jitter[5] = [0.011, 0.0]
    with pytest.raises(CapabilityError, match=r"within 0.01 µm"):
        env.recognise(base + jitter, None)


def test_rotated_reflected_or_reordered_registers_are_refused() -> None:
    chain = cq.Register.chain(12, 4.8).positions
    with pytest.raises(CapabilityError, match="rotated or reflected"):
        env.recognise(chain[:, ::-1], None)  # along y
    tri = cq.Register.triangular(3, 4, 4.8).positions
    with pytest.raises(CapabilityError):
        env.recognise(tri * np.array([1.0, -1.0]), None)  # reflected
    with pytest.raises(CapabilityError):
        env.recognise(chain[::-1], None)  # atom order reversed


# --- the programs ------------------------------------------------------------------------


def test_the_classes_are_recognised() -> None:
    chain = shape_of("chain", 12)
    assert classify(chain, sweep()) == Program("a")
    assert classify(chain, constant()) == Program("b")
    assert classify(chain, constant(phase=0.7)) == Program("b")  # a constant phase is no step
    step = cq.pwc([0.0, 2.0, 4.0], [0.4, 0.15])
    stepped = classify(chain, sweep(phase=step))
    assert stepped.kind == "a"
    assert stepped.step == pytest.approx(-0.25)
    assert Program("a", -0.25).cell == "e"
    assert classify(chain, layout([OM, 10.0, 7.0, -40.0, 36.5, 113.0])) == Program("f")
    for spacing, omega in env.KINGS_PAIRS:
        kings = shape_of("kings", 9, spacing)
        s = env.kings_scale(spacing, omega)
        assert classify(kings, sweep(omega, s)) == Program("d")
        assert classify(kings, constant(omega)) == Program("d")
    assert env.kings_scale(4.8, 3.4) == 3.4 / OM
    v_diag = env.C6 / (5.6 * math.sqrt(2)) ** 6
    assert env.kings_scale(5.6, 1.4) == pytest.approx(0.995 * (v_diag - 14.0) / 93.96016858807848)


@pytest.mark.parametrize(
    ("drive", "match"),
    [
        (sweep(phase=cq.pwc([0.0, 1.0, 2.0, 4.0], [0.0, 0.1, 0.2])), "steps 2 times"),
        (sweep(phase=cq.pwc([0.0, 1.0, 4.0], [0.0, 0.1])), r"\+0.1 rad at t = 1 µs"),
        (sweep(phase=cq.pwc([0.0, 2.0, 4.0], [0.0, 0.31])), r"\+0.31 rad at t = 2 µs"),
        (constant(duration=3.0), "lasts 3 µs; classes a, b, d, e and f last 4 µs"),
        (sweep(omega=10.0), "isn't a tested class: the sweep"),
        (constant(omega=OM - 1e-5), "isn't a tested class"),
        (
            cq.GlobalDrive(
                cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [0.0, OM, OM, OM, 0.0]),
                cq.pwl([0.0, 2.0, 4.0], [-40.0, 36.5, 113.0]),
                cq.pwc([0.0, 2.0, 4.0], [0.0, 0.1]),
            ),
            "a phase step inside the gradient layout",
        ),
        (layout([OM, OM, 6.0, -40.0, 36.5, 113.0]), r"Ω knots must be in \[6.21272, 15.0796\]"),
        (layout([OM, OM, OM, -90.0, 36.5, 113.0]), r"Δ knots must be in \[-89.5949, 113\]"),
        (
            cq.GlobalDrive(
                cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [1.0, OM, OM, OM, 0.0]),
                cq.pwl([0.0, 2.0, 4.0], [-40.0, 36.5, 113.0]),
            ),
            "starts and ends at Ω = 0",
        ),
    ],
)
def test_untested_programs_are_refused(drive: cq.GlobalDrive, match: str) -> None:
    with pytest.raises(CapabilityError, match=match):
        classify(shape_of("chain", 12), drive)


def test_kings_programs_and_their_refusals() -> None:
    kings = shape_of("kings", 12, 5.2)
    with pytest.raises(CapabilityError, match=r"at 5.2 µm runs the energy-scaled sweep") as info:
        classify(kings, sweep())
    assert "gradient layout" not in str(info.value)
    first = shape_of("kings", 12, 4.8)
    with pytest.raises(CapabilityError, match=r"and round 4's gradient layout \(class f\)"):
        classify(first, constant())
    assert classify(first, layout([3.4, 2.0, 1.5, -99.0, 0.0, 25.5])) == Program("f")
    with pytest.raises(CapabilityError, match=r"Δ knots must be in \[-99.2104, 25.5\]"):
        classify(first, layout([3.4, 2.0, 1.5, -99.0, 0.0, 26.0]))


def test_feature_programs_are_refused_through_the_api() -> None:
    chain = shape_of("chain", 12)
    local = cq.LocalDetuning([0.5] * 12, cq.constant(4.0, -50.0))
    with pytest.raises(CapabilityError, match="a local detuning makes a feature program") as info:
        classify(chain, sweep(), local)
    assert "phase is piecewise-constant, R16" in str(info.value)


def test_a_batch_names_its_row() -> None:
    chain = shape_of("chain", 12)
    om = torch.tensor([OM, OM - 1.0], dtype=torch.float64)
    drive = cq.GlobalDrive(cq.pwl([0.0, 4.0], [om, om]), cq.constant(4.0, 0.0))
    schedule = cq.Schedule.from_drive(cq.Register(chain.nominal), cq.Drive(drive))
    samples = schedule.sample(env.DT)
    assert env.classify(schedule, samples, 0, chain) == Program("b")
    with pytest.raises(CapabilityError, match=r"^batch row 1: this program isn't a tested class"):
        env.classify(schedule, samples, 1, chain)


# --- the cells (exit B3.4: every boundary of the table) -------------------------------------

EXPECTED_C128 = {
    ("chain", "a"): {**dict.fromkeys(range(8, 25), ALL), **dict.fromkeys(range(25, 29), DENSITY)},
    ("chain", "b"): dict.fromkeys(range(8, 29), ALL),
    ("chain", "e"): dict.fromkeys(range(12, 25), ALL),
    ("chain", "f"): dict.fromkeys(range(8, 17), ALL),
    ("tri", "a"): {
        9: ALL,
        12: ALL,
        16: ALL,
        20: ALL,
        24: ALL,
        28: DENSITY,
        30: DENSITY,
        32: DENSITY,
        35: DENSITY,
    },
    ("tri", "b"): dict.fromkeys((9, 12, 16, 20, 24, 28, 30, 32, 35), ALL),
    ("tri", "c"): {32: ALL},
    ("tri", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("tri", "f"): dict.fromkeys((9, 12, 16), ALL),
    ("square", "a"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("square", "c"): {24: ALL},
    ("square", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("square", "f"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("kings", "c"): dict.fromkeys((9, 12, 16, 20, 24), ALL),
    ("kings", "d"): dict.fromkeys((9, 12, 16, 20, 24), ALL),
    ("kings", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("kings", "f"): dict.fromkeys((12, 16, 20, 24), ALL),
}
"""contracts §B2's table, written out by hand (chains with D65's in-between sizes)."""
EXPECTED_C64 = {
    ("chain", "a"): {24: ALL, 25: DENSITY, 26: DENSITY, 27: DENSITY, 28: DENSITY},
    ("chain", "b"): dict.fromkeys(range(24, 29), ALL),
    ("tri", "a"): {24: ALL, 28: DENSITY, 30: DENSITY, 32: DENSITY, 35: DENSITY},
    ("tri", "b"): dict.fromkeys((24, 28, 30, 32, 35), ALL),
}
SIZES = {
    "chain": list(range(8, 29)),
    "tri": list(env.TRI_SHAPES),
    "square": list(env.SQUARE_SHAPES),
    "kings": list(env.KINGS_SHAPES),
}


def test_the_table_is_the_contracts() -> None:
    assert dict(env.CELLS) == EXPECTED_C128
    assert dict(env.C64_CELLS) == EXPECTED_C64


@pytest.mark.parametrize("family", ["chain", "tri", "square", "kings"])
@pytest.mark.parametrize("cell", ["a", "b", "d", "e", "f"])
def test_every_cell_is_allowed_or_refused_by_name(family: str, cell: str) -> None:
    program = Program("a", 0.1) if cell == "e" else Program(cell)
    spacings = TESTED_SPACINGS if family == "kings" else (4.8,)
    for spacing in spacings:
        for n in SIZES[family]:
            shape = shape_of(family, n, spacing)
            expected = EXPECTED_C128.get((family, cell), {}).get(n)
            if family == "kings" and cell in ("e", "f") and spacing != 4.8:
                expected = None
            if expected is None:
                with pytest.raises(CapabilityError, match=r"^(the|a|one) .* on "):
                    env.allowed(shape, program, False, False)
            else:
                assert env.allowed(shape, program, False, False) == expected
            c64 = EXPECTED_C64.get((family, cell), {}).get(n)
            if c64 is None:
                with pytest.raises(CapabilityError):
                    env.allowed(shape, program, True, True)
            else:
                assert env.allowed(shape, program, True, True) == c64
                with pytest.raises(CapabilityError, match="runs only on CUDA"):
                    env.allowed(shape, program, True, False)


def test_the_refusals_name_the_limit() -> None:
    chain = shape_of("chain", 20)
    with pytest.raises(
        CapabilityError,
        match=r"gradient layout \(class f\) on chain 20: tested only at N 8-16; got N = 20",
    ):
        env.allowed(chain, Program("f"), False, False)
    with pytest.raises(CapabilityError, match="this class wasn't tested on chain registers"):
        env.allowed(chain, Program("d"), False, False)
    with pytest.raises(
        CapabilityError,
        match=r"complex64 \(precision='single'\) runs at N 24, 25-28 \(density only\)",
    ):
        env.allowed(chain, Program("a"), True, True)
    with pytest.raises(CapabilityError, match=r"complex64 .* runs nowhere for it"):
        env.allowed(shape_of("square", 24), Program("a"), True, True)
    kings = shape_of("kings", 12, 5.6)
    with pytest.raises(
        CapabilityError, match=r"kings run one phase step \(class e\) only at \(4.8 µm, Ω 3.4\)"
    ):
        env.allowed(kings, Program("d", 0.1), False, False)
    assert env._listed({8: ALL, 9: ALL, 11: DENSITY}) == "8-9, 11 (density only)"


# --- class c's caps (the feature programs, refused through the API) -------------------------


def features(shape: env.Shape, **changes: Any) -> list[str]:
    om = np.array([0.0, 5.0, 10.0, 0.0])
    args: dict[str, Any] = dict(
        omega=om,
        delta=np.array([-100.0, 0.0, 100.0, 50.0]),
        duration=3.0,
        gap=30.0,
        slews=(100.0, 1000.0),
        local=(-50.0, 0.0),
    )
    args.update(changes)
    return env.check_features(shape, **args)


def test_class_c_caps_are_round_5s() -> None:
    tri = shape_of("tri", 32)
    assert features(tri) == []
    assert features(tri, duration=5.5) == ["T = 5.5 µs is outside 2-5 µs"]
    assert features(tri, omega=np.array([1.0, 0.0])) == ["Ω must start and end at 0"]
    assert features(tri, slews=(201.0, 1.0)) == ["slews 201/1 above 200/2000"]
    assert features(tri, local=(-114.0, 0.0)) == ["local detuning outside [-113.097, 0]"]
    assert features(tri, delta=np.array([-110.0])) == ["Δ outside the tested [-109.281, 110.811]"]
    assert features(tri, omega=np.array([0.0, 14.0, 0.0])) == ["peak Ω 14 above the tested 13.8951"]
    assert features(tri, gap=25.0) == ["G/(Ωw) 25 below the tested 25.3298"]
    kings = shape_of("kings", 9, 5.6)
    assert "peak Ω 10 above the tested 1.29897" in features(kings, delta=np.array([0.0]))
    assert features(shape_of("tri", 24)) == ["class c wasn't tested on tri 4x6"]
    assert features(shape_of("chain", 24)) == ["class c wasn't tested on chain 24"]
    assert env.FEATURE_CAPS[("square", 4.8)].peak == 14.870034777260875


# --- gradients ---------------------------------------------------------------------------


def gradient_schedule(free: set[int]) -> cq.Schedule:
    values = [OM, 10.0, 7.0, -40.0, 36.5, 113.0]
    theta = [
        torch.tensor(v, dtype=torch.float64, requires_grad=True) if i in free else v
        for i, v in enumerate(values)
    ]
    return cq.Schedule.from_drive(cq.Register.chain(8, 4.8), cq.Drive(layout(theta)))


def chain8(drive: cq.GlobalDrive, local: Any = None) -> cq.Schedule:
    return cq.Schedule.from_drive(cq.Register.chain(8, 4.8), cq.Drive(drive, local))


def test_gradients_only_on_class_fs_knots() -> None:
    schedule = gradient_schedule({0, 4})
    assert env.requires_grad(schedule)
    env.check_gradient(schedule, Program("f"))
    with pytest.raises(CapabilityError, match=r"not on the sweep \(class a\)"):
        env.check_gradient(schedule, Program("a"))
    t = torch.tensor(OM, dtype=torch.float64, requires_grad=True)
    loose = cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [t * 0, t, t, t, 0.0]),
        cq.pwl([0.0, 2.0, 4.0], [-40.0, 0.0, 9.0]),
    )
    bad = chain8(loose)
    with pytest.raises(
        CapabilityError, match=r"the amplitude's knot\(s\) \[0\] depend on parameters"
    ):
        env.check_gradient(bad, Program("f"))
    phi = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    phased = cq.GlobalDrive(loose.amplitude, loose.detuning, cq.pwc([0.0, 4.0], [phi]))
    with pytest.raises(CapabilityError, match="not the phase"):
        env.check_gradient(chain8(phased), Program("f"))
    level = torch.tensor(-10.0, dtype=torch.float64, requires_grad=True)
    local = cq.LocalDetuning([1.0] * 8, cq.pwl([0.0, 4.0], [level, level]))
    with pytest.raises(CapabilityError, match="not the local_detuning"):
        env.check_gradient(chain8(layout([OM, 9.0, 8.0, 0.0, 0.0, 0.0]), local), Program("f"))
    plain = gradient_schedule(set())
    assert not env.requires_grad(plain)
    env.check_gradient(plain, Program("f"))
    assert env.any_requires_grad([0.0, t])
    assert not env.any_requires_grad([0.0, t.detach()])
