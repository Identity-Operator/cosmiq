"""The blockade fast mode's envelope (Stage 6b, contracts §B2 and exit B3.4): every boundary of
the allowed-cell table, allowed or refused, with the limit named. Only checks, no physics."""

import dataclasses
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
A, B = Program("a", drive=env.SWEEP), Program("b", drive=env.CONSTANT)
D_SWEEP, D_CONSTANT = Program("d", drive=env.SWEEP), Program("d", drive=env.CONSTANT)
"""The base programs as `classify` returns them."""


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


def classify(
    shape: env.Shape, drive: cq.GlobalDrive, local: Any = None, gradient: bool = False
) -> Program:
    reg = cq.Register(shape.nominal)
    schedule = cq.Schedule.from_drive(reg, cq.Drive(drive, local))
    return env.classify(schedule, 0, shape, gradient)


# --- the register ------------------------------------------------------------------------


@pytest.mark.parametrize("n", [8, 12, 16, 20, 24, 28])
def test_every_tested_chain_is_recognised(n: int) -> None:
    shape = env.recognise(cq.Register.chain(n, 4.8).positions, None)
    assert (shape.family, shape.n, shape.name) == ("chain", n, f"chain {n}")


@pytest.mark.parametrize("n", [1, 7, 9, 10, 13, 25, 26, 27, 29, 30])
def test_chains_of_untested_lengths_are_refused(n: int) -> None:
    """Only the tested lengths, none in between (D67 drops D65's interpolation)."""
    with pytest.raises(
        CapabilityError,
        match=r"isn't a tested shape: space='blockade' takes chains of 8, 12, 16, 20, 24 or 28 "
        r"atoms \(Register.chain; no lengths in between\)",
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
    jitter[5] = [0.007, -0.007]  # 0.0099 µm away
    shape = env.recognise(base + jitter, None)
    assert shape.name == "tri 4x8"
    np.testing.assert_allclose(shape.nominal[0], base[0])
    np.testing.assert_allclose(shape.nominal, base, atol=1e-12)
    for off in ([0.011, 0.0], [0.0075, -0.0075]):  # the second is 0.0106 µm away (Euclidean)
        jitter[5] = off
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
    assert classify(chain, sweep()) == A
    assert classify(chain, constant()) == B
    assert classify(chain, constant(phase=0.7)) == B  # a constant phase is no step
    step = cq.pwc([0.0, 2.0, 4.0], [0.4, 0.15])
    stepped = classify(chain, sweep(phase=step))
    assert (stepped.kind, stepped.drive) == ("a", env.SWEEP)
    assert stepped.step == pytest.approx(-0.25)
    assert Program("a", -0.25).cell == "e"
    assert classify(chain, layout([OM, 10.0, 7.0, -40.0, 36.5, 113.0])) == Program("f")
    for spacing, omega in env.KINGS_PAIRS:
        kings = shape_of("kings", 9, spacing)
        s = env.kings_scale(spacing, omega)
        assert classify(kings, sweep(omega, s)) == D_SWEEP
        assert classify(kings, constant(omega)) == D_CONSTANT
        kicked = classify(kings, constant(omega, cq.pwc([0.0, 2.0, 4.0], [0.0, 0.1])))
        assert kicked == Program("d", 0.1, env.CONSTANT)
    assert env.kings_scale(4.8, 3.4) == 3.4 / OM
    v_diag = env.C6 / (5.6 * math.sqrt(2)) ** 6
    assert env.kings_scale(5.6, 1.4) == pytest.approx(0.995 * (v_diag - 14.0) / 93.96016858807848)


@pytest.mark.parametrize(
    ("drive", "match"),
    [
        (sweep(phase=cq.pwc([0.0, 1.0, 2.0, 4.0], [0.0, 0.1, 0.2])), "steps 2 times"),
        (sweep(phase=cq.pwc([0.0, 1.0, 4.0], [0.0, 0.1])), r"\+0.1 rad at t = 1.0 µs"),
        (sweep(phase=cq.pwc([0.0, 1.98, 4.0], [0.0, 0.1])), r"\+0.1 rad at t = 1.98 µs"),
        (sweep(phase=cq.pwc([0.0, 2.0, 4.0], [0.0, 0.31])), r"\+0.31 rad at t = 2.0 µs"),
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


@pytest.mark.parametrize(
    "drive",
    [
        cq.GlobalDrive(  # an Ω knot at 2.02 µs, not 2 µs
            cq.pwl([0.0, 0.5, 2.02, 3.5, 4.0], [0.0, OM, 10.0, 7.0, 0.0]),
            cq.pwl([0.0, 2.0, 4.0], [-40.0, 36.5, 113.0]),
        ),
        cq.GlobalDrive(  # a Δ knot at 2.02 µs
            cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [0.0, OM, 10.0, 7.0, 0.0]),
            cq.pwl([0.0, 2.02, 4.0], [-40.0, 36.5, 113.0]),
        ),
        cq.GlobalDrive(  # an extra Ω knot on the line: the layout's function, not its knots
            cq.pwl([0.0, 0.5, 1.25, 2.0, 3.5, 4.0], [0.0, OM, (OM + 10.0) / 2, 10.0, 7.0, 0.0]),
            cq.pwl([0.0, 2.0, 4.0], [-40.0, 36.5, 113.0]),
        ),
        cq.GlobalDrive(  # an extra Δ knot on the line
            cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [0.0, OM, 10.0, 7.0, 0.0]),
            cq.pwl([0.0, 1.0, 2.0, 4.0], [-40.0, -1.75, 36.5, 113.0]),
        ),
    ],
)
def test_class_f_is_its_knot_times_exactly(drive: cq.GlobalDrive) -> None:
    """Class f is round 4's layout at its exact knot times (fix audit m6): a knot moved by
    20 ns, or an extra knot on the line (the same function), isn't the tested layout, with or
    without a gradient."""
    chain = shape_of("chain", 12)
    for gradient in (False, True):
        with pytest.raises(CapabilityError, match="this program isn't a tested class"):
            classify(chain, drive, gradient=gradient)


def test_kings_programs_and_their_refusals() -> None:
    kings = shape_of("kings", 12, 5.2)
    with pytest.raises(CapabilityError, match=r"at 5.2 µm runs the energy-scaled sweep") as info:
        classify(kings, sweep())
    assert "gradient layout" not in str(info.value)
    first = shape_of("kings", 12, 4.8)
    with pytest.raises(CapabilityError, match=r"and the gradient layout \(class f\)"):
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
    assert env.classify(schedule, 0, chain) == B
    with pytest.raises(
        CapabilityError, match=r"^\[BLK_PROGRAM\] batch row 1: this program isn't a tested class"
    ):
        env.classify(schedule, 1, chain)


# --- exact matching (the code audit's M1) ----------------------------------------------------


def test_a_program_that_differs_between_the_cell_midpoints_is_refused() -> None:
    """A Δ that zigzags by ±0.5 rad/µs around the sweep's on the 20 ns grid has the sweep's
    midpoint values, so on 20 ns cells it looks like the sweep; as a function it isn't."""
    chain = shape_of("chain", 12)
    t = np.linspace(0.0, 4.0, 201)
    zigzag = -40.0 + (DM + 40.0) * t / 4.0 + 0.5 * (-1.0) ** np.arange(201)
    drive = cq.GlobalDrive(sweep().amplitude, cq.pwl(t.tolist(), zigzag.tolist()))
    schedule = cq.Schedule.from_drive(cq.Register(chain.nominal), cq.Drive(drive))
    plain = cq.Schedule.from_drive(cq.Register(chain.nominal), cq.Drive(sweep()))
    on_cells = schedule.sample(env.DT).detuning - plain.sample(env.DT).detuning
    assert float(on_cells.abs().max()) < 1e-9  # the trap: equal on the 20 ns cells
    with pytest.raises(CapabilityError, match="isn't a tested class"):
        env.classify(schedule, 0, chain)


def test_programs_match_as_functions_whatever_their_breakpoints() -> None:
    chain = shape_of("chain", 12)
    extra = cq.GlobalDrive(
        cq.pwl([0.0, 1.0, 4.0], [OM, OM, OM]), cq.pwl([0.0, 3.0, 4.0], [0.0] * 3)
    )
    assert classify(chain, extra) == B
    split = cq.GlobalDrive(
        cq.pwl([0.0, 0.5, 2.0, 3.5, 4.0], [0.0, OM, OM, OM, 0.0]),
        cq.pwl([0.0, 1.0, 4.0], [-40.0, -40.0 + (DM + 40.0) / 4.0, DM]),
    )
    assert classify(chain, split) == A
    off = cq.GlobalDrive(sweep().amplitude, cq.pwl([0.0, 1.0, 4.0], [-40.0, 0.0, DM]))
    with pytest.raises(CapabilityError, match="isn't a tested class"):
        classify(chain, off)


def test_piecewise_constant_amplitudes_or_detunings_are_refused() -> None:
    """R16 makes Ω and Δ pwl in every Schedule; a hand-built one with a pwc channel is refused
    anyway (the class f layout's times on a pwc Ω are not the tested pulse)."""
    chain = shape_of("chain", 12)
    schedule = cq.Schedule.from_drive(
        cq.Register(chain.nominal), cq.Drive(layout([OM, 10.0, 7.0, -40.0, 36.5, 113.0]))
    )
    amplitude = schedule.channels["amplitude"]
    stairs = dataclasses.replace(
        amplitude, kind="pwc", values=torch.tensor([[0.0, 10.0, 7.0, 0.0]], dtype=torch.float64)
    )
    pwc_amplitude = dataclasses.replace(
        schedule, channels={**schedule.channels, "amplitude": stairs}
    )
    with pytest.raises(CapabilityError, match="Ω and Δ must be piecewise linear"):
        env.classify(pwc_amplitude, 0, chain)


def test_the_phase_step_is_at_exactly_two_microseconds() -> None:
    chain = shape_of("chain", 12)
    near = classify(chain, sweep(phase=cq.pwc([0.0, 2.0 + 5e-10, 4.0], [0.0, 0.1])))
    assert (near.kind, near.step) == ("a", 0.1)
    with pytest.raises(CapabilityError, match=r"at t = 2.000000005 µs; .* at t = 2 µs exactly"):
        classify(chain, sweep(phase=cq.pwc([0.0, 2.0 + 5e-9, 4.0], [0.0, 0.1])))
    # An edge where the phase doesn't change is no step.
    flat = classify(chain, sweep(phase=cq.pwc([0.0, 1.0, 2.0, 4.0], [0.3, 0.3, 0.2])))
    assert flat.kind == "a"
    assert flat.step == pytest.approx(-0.1)


def test_a_gradient_takes_the_layout_even_on_a_class_programs_knots() -> None:
    """The layout's knots can draw a class program exactly (here the kings sweep at 4.8 µm):
    forward it is that class, but a gradient is taken in the layout (class f), with its knot
    checks."""
    kings = shape_of("kings", 12, 4.8)
    s = env.kings_scale(4.8, 3.4)
    swept = layout([3.4, 3.4, 3.4, -40.0 * s, (DM - 40.0) * s / 2, DM * s])
    assert classify(kings, swept) == D_SWEEP
    assert classify(kings, swept, gradient=True) == Program("f")
    assert classify(kings, sweep(3.4, s), gradient=True) == D_SWEEP  # not the layout
    chain = shape_of("chain", 8)
    exact = layout([OM, OM, OM, -40.0, (DM - 40.0) / 2, DM])  # the sweep: Δ ends above 113
    assert classify(chain, exact) == A
    with pytest.raises(CapabilityError, match=r"Δ knots must be in \[-89.5949, 113\]"):
        classify(chain, exact, gradient=True)


# --- the cells (exit B3.4: every boundary of the table) -------------------------------------

EXPECTED_C128 = {
    ("chain", "a"): {8: ALL, 12: ALL, 16: ALL, 20: ALL, 24: ALL, 28: DENSITY},
    ("chain", "b"): dict.fromkeys((8, 12, 16, 20, 24, 28), ALL),
    ("chain", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("chain", "f"): dict.fromkeys((8, 12, 16), ALL),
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
    ("tri", "f"): dict.fromkeys((12, 16), ALL),
    ("square", "a"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("square", "c"): {24: ALL},
    ("square", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("square", "f"): dict.fromkeys((12, 16, 20), ALL),
    ("kings", "c"): dict.fromkeys((9, 12, 16, 20, 24), ALL),
    ("kings", "d"): dict.fromkeys((9, 12, 16, 20, 24), ALL),
    ("kings", "e"): dict.fromkeys((12, 16, 20, 24), ALL),
    ("kings", "f"): dict.fromkeys((12, 16, 20, 24), ALL),
}
"""contracts §B2's table, written out by hand (chains at their tested lengths only, D67), less
tri 3x3's and square 4x6's class f (refused by name, D66)."""
EXPECTED_C64 = {
    ("chain", "a"): {24: DENSITY},
    ("chain", "b"): {24: DENSITY, 28: DENSITY},
    ("tri", "a"): {24: DENSITY, 28: DENSITY, 32: DENSITY},
    ("tri", "b"): dict.fromkeys((24, 28, 32), DENSITY),
}
"""complex64 on CUDA: densities only, the GPU session's passed cells."""
EXPECTED_CUDA = {
    ("chain", "a"): {24},
    ("chain", "b"): {24, 28},
    ("chain", "e"): {24},
    ("tri", "a"): {24, 28, 32},
    ("tri", "b"): {24, 28, 30, 32},
    ("tri", "e"): {24},
    ("square", "e"): {24},
    ("kings", "d"): {24},
    ("kings", "e"): {24},
    ("kings", "f"): {24},
}
"""complex128 on CUDA: the GPU session's passed cells (N >= 24). square a at 24 had no case of
its own (fix audit M1), so it is refused by name, and square e at 24 with it (its base)."""
EXPECTED_CUDA_REFUSED = {("square", "a", 24)}
EXPECTED_CUDA_STEP = {
    "chain": ("b", "constant"),
    "tri": ("b", "constant"),
    "square": ("a", "sweep"),
    "kings": ("d", "constant"),
}
"""Class e on CUDA: only inside the base program its GPU case stepped (fix audit m1)."""
SIZES = {
    "chain": [8, 12, 16, 20, 24, 28],
    "tri": list(env.TRI_SHAPES),
    "square": list(env.SQUARE_SHAPES),
    "kings": list(env.KINGS_SHAPES),
}


def test_the_table_is_the_contracts() -> None:
    assert dict(env.CELLS) == EXPECTED_C128
    assert dict(env.C64_CELLS) == EXPECTED_C64
    assert {key: set(sizes) for key, sizes in env.CUDA_CELLS.items()} == EXPECTED_CUDA
    assert set(env.CUDA_REFUSED) == EXPECTED_CUDA_REFUSED
    assert dict(env.CUDA_STEP_BASES) == EXPECTED_CUDA_STEP


def expected_level(family: str, program: Program, n: int, spacing: float) -> str | None:
    """The hand-written table's answer for a complex128 run, None for a refusal."""
    if family == "kings" and program.cell in ("e", "f") and spacing != 4.8:
        return None
    if (
        program.step is not None
        and expected_level(family, Program(program.kind), n, spacing) is None
    ):
        return None  # a step only inside a base allowed on its own
    return EXPECTED_C128.get((family, program.cell), {}).get(n)


def expected_cuda(family: str, program: Program, n: int) -> bool:
    """The hand-written CUDA table's answer for a complex128 run the CPU table allows."""
    if program.step is not None:
        base = Program(program.kind, drive=program.drive)
        if not expected_cuda(family, base, n):
            return False  # a step only inside a base allowed on its own, on CUDA too
        if (program.kind, program.drive) != EXPECTED_CUDA_STEP[family]:
            return False  # and only inside the base its GPU case stepped
    if (family, program.cell, n) in EXPECTED_CUDA_REFUSED:
        return False
    return n in EXPECTED_CUDA.get((family, program.cell), set())


BASES = [A, B, D_SWEEP, D_CONSTANT]
PROGRAMS = [*BASES, Program("f"), *(dataclasses.replace(p, step=0.1) for p in BASES)]
"""Every class, and class e on each base program."""


@pytest.mark.parametrize("family", ["chain", "tri", "square", "kings"])
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda p: f"{p.kind}-{p.drive}-{p.step}")
def test_every_cell_is_allowed_or_refused_by_name(family: str, program: Program) -> None:
    """Every (family, class, N, spacing), on the CPU, on CUDA and in complex64; class e on
    each base program (a step inside a base that isn't allowed on its own is refused)."""
    spacings = TESTED_SPACINGS if family == "kings" else (4.8,)
    key = (family, program.cell)
    for spacing in spacings:
        for n in SIZES[family]:
            shape = shape_of(family, n, spacing)
            expected = expected_level(family, program, n, spacing)
            if expected is None:
                for single, cuda in ((False, False), (False, True), (True, True)):
                    with pytest.raises(
                        CapabilityError, match=r"^\[[A-Z0-9_]+\] (the|a|one) .* on "
                    ):
                        env.allowed(shape, program, single, cuda)
                continue
            assert env.allowed(shape, program, False, False) == expected
            if expected_cuda(family, program, n):
                assert env.allowed(shape, program, False, True) == expected
            else:
                with pytest.raises(CapabilityError, match=r"on CUDA\b.*; fix: device='cpu'$"):
                    env.allowed(shape, program, False, True)
            c64 = EXPECTED_C64.get(key, {}).get(n)
            if c64 is None:
                with pytest.raises(CapabilityError, match="complex64"):
                    env.allowed(shape, program, True, True)
            else:
                assert env.allowed(shape, program, True, True) == c64
                with pytest.raises(CapabilityError, match="runs only on CUDA"):
                    env.allowed(shape, program, True, False)


def test_the_refusals_name_the_limit() -> None:
    chain = shape_of("chain", 20)
    with pytest.raises(
        CapabilityError,
        match=r"gradient layout \(class f\) on chain 20: tested only at N 8, 12, 16; got N = 20",
    ):
        env.allowed(chain, Program("f"), False, False)
    with pytest.raises(CapabilityError, match="this class wasn't tested on chain registers"):
        env.allowed(chain, Program("d"), False, False)
    with pytest.raises(
        CapabilityError, match=r"complex64 \(precision='single'\) runs at N 24 \(density only\)"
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
    with pytest.raises(
        CapabilityError,
        match=r"gradient layout \(class f\) on tri 3x3 is refused: against the full space on "
        r"the device's 4 ns clock its densities missed the 1e-3 rule \(1.0022708198137997e-3",
    ):
        env.allowed(shape_of("tri", 9), Program("f"), False, False)
    with pytest.raises(
        CapabilityError,
        match=r"gradient layout \(class f\) on square 4x6 is refused: its Jacobians against the "
        r"stored reference Jacobians weren't run",
    ):
        env.allowed(shape_of("square", 24), Program("f"), False, False)
    with pytest.raises(
        CapabilityError,
        match=r"^\[BLK_CELL\] one phase step \(class e\) on square 4x6 runs only inside a program "
        r"allowed there on its own, and the constant drive \(class b\) on square 4x6: this class",
    ):
        env.allowed(shape_of("square", 24), Program("b", 1e-9), False, False)
    with pytest.raises(
        CapabilityError,
        match=r"the sweep \(class a\) on chain 16: on CUDA it was tested at N 24 only \(the GPU "
        r"session ran N >= 24\); fix: device='cpu'",
    ):
        env.allowed(shape_of("chain", 16), Program("a", 0.1), False, True)
    with pytest.raises(CapabilityError, match=r"on chain 16: on CUDA it was tested nowhere"):
        env.allowed(shape_of("chain", 16), Program("f"), False, True)


@pytest.mark.parametrize(
    ("single", "cuda"), [(False, False), (False, True), (True, False), (True, True)]
)
def test_the_named_refusals_hold_on_every_device_and_precision(single: bool, cuda: bool) -> None:
    """D66's refusals are checked before the precision and the device (fix audit m6)."""
    with pytest.raises(
        CapabilityError,
        match=r"^\[BLK_FAILED\] the gradient layout \(class f\) on tri 3x3 is refused: .*its "
        r"densities missed the 1e-3 rule \(1.0022708198137997e-3",
    ):
        env.allowed(shape_of("tri", 9), Program("f"), single, cuda)
    with pytest.raises(
        CapabilityError,
        match=r"^\[BLK_UNRUN\] the gradient layout \(class f\) on square 4x6 is refused: its "
        r"Jacobians against the stored reference Jacobians weren't run",
    ):
        env.allowed(shape_of("square", 24), Program("f"), single, cuda)


def test_the_cuda_refusals_name_the_limit() -> None:
    """Fix audit M1: square 4x6's sweep had no passing case of its own on CUDA (its only case
    stepped every branch at 2 µs), so it is refused there by name, and a step inside it with
    it; both stay allowed on the CPU. m1: on CUDA a step runs only inside the base program its
    GPU case stepped."""
    square = shape_of("square", 24)
    assert env.allowed(square, A, False, False) == ALL
    with pytest.raises(
        CapabilityError,
        match=r"^\[BLK_CUDA\] the sweep \(class a\) on square 4x6 is refused on CUDA: the GPU "
        r"session ran no "
        r"case of its own: its only square 4x6 case was the phase-step test's sweep, whose "
        r"branches all step the phase at 2 µs, so the sweep without a step was compared only up "
        r"to 2 µs; "
        r"fix: device='cpu'$",
    ):
        env.allowed(square, A, False, True)
    stepped = Program("a", 0.1, env.SWEEP)
    assert env.allowed(square, stepped, False, False) == ALL
    with pytest.raises(
        CapabilityError,
        match=r"^\[BLK_CUDA\] one phase step \(class e\) on square 4x6 runs only inside a "
        r"program allowed there on its own, and the sweep \(class a\) on square 4x6 is refused "
        r"on CUDA: ",
    ):
        env.allowed(square, stepped, False, True)
    for family in ("chain", "tri"):
        shape = shape_of(family, 24)
        assert env.allowed(shape, A, False, True) == ALL
        assert env.allowed(shape, Program("b", -0.3, env.CONSTANT), False, True) == ALL
        with pytest.raises(
            CapabilityError,
            match=r"^\[BLK_CUDA\] one phase step \(class e\) on (chain 24|tri 4x6): on CUDA it "
            r"was tested "
            r"only inside the constant drive \(class b\) \(the phase-step test at N = 24\), not "
            r"inside the sweep \(class a\); fix: device='cpu'$",
        ):
            env.allowed(shape, Program("a", -0.3, env.SWEEP), False, True)
    kings = shape_of("kings", 24, 4.8)
    assert env.allowed(kings, D_SWEEP, False, True) == ALL
    assert env.allowed(kings, Program("d", 0.2, env.CONSTANT), False, True) == ALL
    with pytest.raises(
        CapabilityError,
        match=r"^\[BLK_CUDA\] one phase step \(class e\) on kings 4x6 at 4.8 µm: on CUDA it was "
        r"tested only "
        r"inside the kings constant drive \(class d\) .*, not inside the kings sweep "
        r"\(class d\); fix: device='cpu'$",
    ):
        env.allowed(kings, Program("d", 0.2, env.SWEEP), False, True)
    with pytest.raises(CapabilityError, match=r"not inside a kings program \(class d\)"):
        env.allowed(kings, Program("d", 0.2), False, True)  # no drive: not a tested base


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
    first = shape_of("kings", 9, 4.8)
    assert features(first) == ["class c has no caps pinned for kings 3x3 at 4.8 µm"]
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
