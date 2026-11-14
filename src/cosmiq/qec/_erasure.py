"""Atom loss as a heralded erasure (Stage 8.4): `HERALDED_ERASE` added to a Stim memory
circuit, once per qubit per round (the atom is replaced), and where each erasure's Paulis land
in the decoding graph.

Each erasure writes a herald bit into the measurement record, so every `rec[-k]` after it is
re-pointed to the measurement it meant. The herald's record index is kept in its `Erasure`: the
decoder and the herald count read the same columns (contracts 8.4, the frozen read)."""

from collections.abc import Sequence

import stim

from cosmiq.qec._protocols import Erasure

LOOKUPS = frozenset({"DETECTOR", "OBSERVABLE_INCLUDE"})
"""The instructions whose `rec[-k]` targets are re-pointed."""
NOISE = frozenset(
    {
        "DEPOLARIZE1",
        "DEPOLARIZE2",
        "X_ERROR",
        "Y_ERROR",
        "Z_ERROR",
        "PAULI_CHANNEL_1",
        "PAULI_CHANNEL_2",
        "E",
        "ELSE_CORRELATED_ERROR",
        "HERALDED_PAULI_CHANNEL_1",
    }
)
"""Stim's noise channels, silenced when one erasure is isolated."""
SILENT = LOOKUPS | {"TICK", "QUBIT_COORDS", "SHIFT_COORDS"} | (NOISE - {"HERALDED_PAULI_CHANNEL_1"})
"""Instructions that write no record bits (no need to ask Stim)."""


def records(instruction: stim.CircuitInstruction) -> int:
    """How many measurement-record bits one instruction writes, as Stim counts them."""
    if instruction.name in SILENT:
        return 0
    alone = stim.Circuit()
    alone.append(instruction)
    return int(alone.num_measurements)


def with_erasure(
    circuit: stim.Circuit, p_loss: float, rounds: int, *, ancillas: bool = True
) -> tuple[stim.Circuit, tuple[Erasure, ...]]:
    """`circuit` (a Stim generated memory circuit) with a heralded erasure on every qubit in
    every round, and the erasures' locations.

    - Data qubits (the final `M`'s targets): at the start of each of the `rounds` rounds, just
      after the `TICK` that follows the initial reset or the previous round's `MR`.
    - Ancillas (each `MR`'s targets), unless `ancillas=False` (code capacity, Q3): just before
      their measurement.

    The erasures are there even at `p_loss = 0`, so the record's layout doesn't depend on the
    noise."""
    flat = circuit.flattened()
    data = sorted({t.value for inst in flat if inst.name == "M" for t in inst.targets_copy()})
    out = stim.Circuit()
    moved: list[int] = []  # old record index -> new record index
    count = 0
    erasures: list[Erasure] = []
    started = 0
    pending = False

    def erase(qubits: Sequence[int], index: int) -> None:
        nonlocal count
        out.append("HERALDED_ERASE", list(qubits), p_loss)
        for qubit in qubits:
            erasures.append(Erasure(qubit, index, count))
            count += 1

    for inst in flat:
        name = inst.name
        if name == "MR" and ancillas:
            erase([t.value for t in inst.targets_copy()], max(started - 1, 0))
        if name in LOOKUPS:
            targets = [
                stim.target_rec(moved[len(moved) + t.value] - count)
                if t.is_measurement_record_target
                else t
                for t in inst.targets_copy()
            ]
            out.append(name, targets, inst.gate_args_copy())
        else:
            out.append(inst)
        written = records(inst)
        moved.extend(range(count, count + written))
        count += written
        if name in ("R", "MR"):
            pending = started < rounds
        elif name == "TICK" and pending:
            erase(data, started)
            started += 1
            pending = False
    return out, tuple(erasures)


def isolated(circuit: stim.Circuit, erasures: Sequence[Erasure]) -> list[stim.Circuit]:
    """For each erasure, `circuit` with every noise channel silenced but that one erasure: the
    circuits whose error models say where its Paulis land. Each `HERALDED_ERASE` is split per
    target, so the record keeps its layout."""
    wanted = {erasure.record: index for index, erasure in enumerate(erasures)}
    silent: list[stim.CircuitInstruction] = []
    slots: dict[int, int] = {}  # erasure index -> its instruction's position in `silent`
    count = 0
    for inst in circuit.flattened():
        name = inst.name
        if name == "HERALDED_ERASE":
            for target in inst.targets_copy():
                if count in wanted:
                    slots[wanted[count]] = len(silent)
                silent.append(stim.CircuitInstruction(name, [target], [0.0]))
                count += 1
            continue
        if name in NOISE:
            args = [0.0] * len(inst.gate_args_copy())
            inst = stim.CircuitInstruction(name, inst.targets_copy(), args)
        elif records(inst) and inst.gate_args_copy():  # a noisy measurement, M(p)
            inst = stim.CircuitInstruction(name, inst.targets_copy(), [])
        silent.append(inst)
        count += records(inst)
    missing = [erasures[i] for i in range(len(erasures)) if i not in slots]
    if missing:
        raise ValueError(f"no HERALDED_ERASE writes these heralds: {missing[:3]}")
    out = []
    for index in range(len(erasures)):
        pieces = list(silent)
        target = pieces[slots[index]].targets_copy()
        pieces[slots[index]] = stim.CircuitInstruction("HERALDED_ERASE", target, [0.5])
        one = stim.Circuit()
        for piece in pieces:
            one.append(piece)
        out.append(one)
    return out
