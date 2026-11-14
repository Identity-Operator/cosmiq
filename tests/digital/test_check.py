"""Exit A6, legality (contracts 8.1a): 30 fixed programs, each allowed or refused with the right
code, on a register with distances at and just past the profile's 6 µm CZ range."""

import numpy as np
import pytest

from cosmiq._errors import CapabilityRefusal
from cosmiq.digital import profile
from cosmiq.digital._check import MAX_QUBITS, apart, check, check_size, pairs
from cosmiq.digital._ir import Angle, Op, Program

REF = profile("cosmiq-ref-1")
POSITIONS = np.array(
    [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [0.0, 6.0], [0.0, -6.000001], [5.0, 6.0]]
)
"""d01 = 5, d03 = 6.0 (in range: within means ≤), d04 = 6.000001 (out), d02 = 10, d05 = √61."""
ZERO = Angle((), 0.0)


def program(*ops: Op, measures: dict[int, int] | None = None, n: int = 6) -> Program:
    return Program(n, (), tuple(ops), measures or {})


def gate(name: str, *qubits: int) -> Op:
    angles = {"r": (ZERO, ZERO), "rz": (ZERO,)}.get(name, ())
    return Op(name, qubits, angles)


CASES: list[tuple[str, Program, str | None]] = [
    ("cz 0-1 at 5 µm", program(gate("cz", 0, 1)), None),
    ("cz 1-0", program(gate("cz", 1, 0)), None),
    ("cz 1-2", program(gate("cz", 1, 2)), None),
    ("cz 0-3 at exactly 6 µm", program(gate("cz", 0, 3)), None),
    ("cz 3-5", program(gate("cz", 3, 5)), None),
    ("cz 1-5 at exactly 6 µm", program(gate("cz", 1, 5)), None),
    ("r on 0", program(gate("r", 0)), None),
    ("rz on 5", program(gate("rz", 5)), None),
    ("barrier on all", program(gate("barrier", *range(6))), None),
    ("barrier on 0 and 2", program(gate("barrier", 0, 2)), None),
    ("r on 4", program(gate("r", 4)), None),
    ("measures only", program(measures={0: 0, 1: 5}), None),
    ("cz 0-2 at 10 µm", program(gate("cz", 0, 2)), "DIGITAL_RANGE"),
    ("cz 0-4 at 6.000001 µm", program(gate("cz", 0, 4)), "DIGITAL_RANGE"),
    ("cz 0-5 at √61 µm", program(gate("cz", 0, 5)), "DIGITAL_RANGE"),
    ("cz 2-3", program(gate("cz", 2, 3)), "DIGITAL_RANGE"),
    ("cz 2-5", program(gate("cz", 2, 5)), "DIGITAL_RANGE"),
    ("r on qubit 6 of 6", program(gate("r", 6)), "DIGITAL_RANGE"),
    ("r on qubit -1", program(gate("r", -1)), "DIGITAL_RANGE"),
    ("cz 0-6, a bad qubit", program(gate("cz", 0, 6)), "DIGITAL_RANGE"),
    ("cz 1-1, a duplicate operand", program(gate("cz", 1, 1)), "DIGITAL_RANGE"),
    ("barrier 2-2, a duplicate operand", program(gate("barrier", 2, 2)), "DIGITAL_RANGE"),
    ("a measure of qubit 7", program(measures={0: 7}), "DIGITAL_RANGE"),
    ("cz 4-4, a duplicate operand", program(gate("cz", 4, 4)), "DIGITAL_RANGE"),
    ("h", program(gate("h", 0)), "DIGITAL_GATE"),
    ("cx", program(gate("cx", 0, 1)), "DIGITAL_GATE"),
    ("r on two qubits", program(Op("r", (0, 1), (ZERO, ZERO))), "DIGITAL_GATE"),
    ("cz on one qubit", program(Op("cz", (0,))), "DIGITAL_GATE"),
    ("measure as an op", program(Op("measure", (0,))), "DIGITAL_GATE"),
    (
        "17 qubits",
        program(gate("r", 0), n=17),
        "DIGITAL_SIZE",
    ),
]


def test_there_are_30_cases() -> None:
    assert len(CASES) == 30


@pytest.mark.parametrize(("label", "case", "code"), CASES, ids=[c[0] for c in CASES])
def test_a6_each_case_is_allowed_or_refused_with_its_code(
    label: str, case: Program, code: str | None
) -> None:
    positions = np.zeros((17, 2)) if case.num_qubits == 17 else POSITIONS
    if code is None:
        check(case, REF, positions)
        return
    with pytest.raises(CapabilityRefusal) as caught:
        check(case, REF, positions)
    assert caught.value.codes == (code,), label


def test_the_refusals_name_what_was_wrong() -> None:
    def message(case: Program) -> str:
        with pytest.raises(CapabilityRefusal) as caught:
            check(case, REF, POSITIONS)
        return str(caught.value)

    assert "a duplicate operand" in message(program(gate("cz", 1, 1)))
    assert "qubit 6 isn't one of the circuit's 6 qubits" in message(program(gate("r", 6)))
    assert "6.000001" in message(program(gate("cz", 0, 4)))
    assert "beyond cz_range_um = 6.0" in message(program(gate("cz", 0, 4)))
    assert "'r' takes 1 qubit(s)" in message(program(Op("r", (0, 1), (ZERO, ZERO))))
    assert "'h' isn't a native op" in message(program(gate("h", 0)))
    assert "clbit 0 reads qubit 7" in message(program(measures={0: 7}))
    wide = program(gate("r", 0), n=7)
    assert "the circuit has 7 qubits, but the register has 6 atoms" in message(wide)


def test_the_size_limit() -> None:
    check_size(MAX_QUBITS)
    with pytest.raises(CapabilityRefusal, match=r"\[DIGITAL_SIZE\] 17 qubits"):
        check_size(17)


def test_pairs_within_reach() -> None:
    assert apart(POSITIONS, 0, 3) == 6.0
    found = pairs(POSITIONS, REF.cz_range_um)
    assert (0, 3) in found
    assert (3, 0) in found
    assert (0, 4) not in found
    assert set(pairs(POSITIONS[:1], 6.0)) == set()
