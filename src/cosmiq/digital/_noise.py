"""The digital path's noise (Stage 8.1a): Pauli trajectories, every draw seeded per (row,
trajectory) from one root seed (`cosmiq.emulator._noise.child_seed`), so a run reproduces
whatever its chunking.

**The channels,** each after the gates of its layer (Pauli channels commute, so their order
there doesn't matter):
- a local r or rz: depolarising with `depol_1q_local` (X, Y or Z, each a third); each qubit of a
  global r: with `depol_1q_global`;
- a CZ: two-qubit depolarising with `depol_cz` (the 15 non-identity Paulis, each a fifteenth),
  then Z with `spectator_z` on each other atom within `spectator_range_um` of either of its two;
- each qubit, every layer: Z with probability (1 - exp(-t·idle_dephasing))/2 for its idle time t
  (`_timing`);
- before the first layer: each atom prepared in 1 with `spam_preparation`, and lost with
  `loss_sequence`. A lost atom idles: it's held in 1, and no gate and no channel acts on it. A CZ
  with a lost atom acts as the identity, but its channels still act on its other atoms;
- the readout (the sampler only): 0 read as 1 with `spam_false_01`, 1 read as 0 with
  `spam_false_10`. A lost atom reads as 1 (pushed out, dark), with no readout error.

**One trajectory's stream,** `uniforms(child_seed(seed, row, trajectory, "digital"), width)`: N
uniforms for the preparation, N for the loss, then per layer one per gate (a CZ's then one per
spectator, in atom order), then one per qubit for idling. One uniform u draws an event and its
Pauli: the event when u < p, then Pauli floor(3u/p) (X, Y, Z) or floor(15u/p) + 1 (the pair (k // 4,
k % 4), with 0, 1, 2, 3 for I, X, Y, Z). The layout is fixed by the program, whatever the rates.

**One row's readout streams** (the sampler): `"digital-outcomes"`, one uniform per shot (its
outcome, by the inverse CDF of its trajectory's state), and `"digital-readout"`, N per shot (the
readout errors). Shot j uses trajectory j mod T. They don't depend on the trajectories, so a
noiseless profile gives the noise-free counts, bit for bit."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from cosmiq.digital._check import apart
from cosmiq.digital._profile import DigitalProfile
from cosmiq.digital._timing import Layer
from cosmiq.emulator._noise import child_seed, uniforms


@dataclass(frozen=True)
class Slot:
    """One uniform of a layer: its column in the stream, what it draws ("1q", "cz",
    "spectator" or "idle"), on which qubits, and with what probability (idle's is per row)."""

    kind: str
    column: int
    qubits: tuple[int, ...]
    probability: float = 0.0


@dataclass(frozen=True)
class Layout:
    """A program's stream layout: `width` uniforms per trajectory, and each layer's slots."""

    width: int
    layers: tuple[tuple[Slot, ...], ...]


def layout(
    layers: tuple[Layer, ...], positions: npt.NDArray[np.float64], profile: DigitalProfile
) -> Layout:
    """The stream layout of these layers on the program's atoms (`positions`, [qubits, 2])."""
    n = positions.shape[0]
    column = 2 * n
    out = []
    for layer in layers:
        slots = []
        for op in layer.ops:
            if op.name == "cz":
                slots.append(Slot("cz", column, op.qubits, profile.depol_cz))
                column += 1
                a, b = op.qubits
                for s in range(n):
                    near = min(apart(positions, a, s), apart(positions, b, s))
                    if s not in op.qubits and near <= profile.spectator_range_um:
                        slots.append(Slot("spectator", column, (s,), profile.spectator_z))
                        column += 1
            else:
                p = profile.depol_1q_global if layer.is_global else profile.depol_1q_local
                slots.append(Slot("1q", column, op.qubits, p))
                column += 1
        for q in range(n):
            slots.append(Slot("idle", column, (q,)))
            column += 1
        out.append(tuple(slots))
    return Layout(column, tuple(out))


def draws(seed: int, rows: list[int], trajectories: list[int], width: int) -> torch.Tensor:
    """The streams of these (row, trajectory) pairs: [pairs, width] float64."""
    return torch.stack(
        [
            uniforms(child_seed(seed, row, trajectory, "digital"), width)
            for row, trajectory in zip(rows, trajectories, strict=True)
        ]
    )


def row_stream(seed: int, row: int, name: str, count: int) -> torch.Tensor:
    """One row's readout stream ("digital-outcomes" or "digital-readout"): [count]."""
    return uniforms(child_seed(seed, row, name), count)


def frame(
    slots: tuple[Slot, ...], u: torch.Tensor, idle: torch.Tensor, n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """One layer's Pauli errors per state, as X and Z parts ([states, n] bool each; Y is both,
    up to a phase): from the states' streams `u` and their idle probabilities `idle`
    ([states, n])."""
    states = u.shape[0]
    x = torch.zeros((states, n), dtype=torch.bool)
    z = torch.zeros((states, n), dtype=torch.bool)
    for slot in slots:
        v = u[:, slot.column]
        if slot.kind == "idle":
            q = slot.qubits[0]
            z[:, q] ^= v < idle[:, q]
            continue
        p = slot.probability
        if p == 0.0:
            continue
        hit = v < p
        if slot.kind == "spectator":
            z[:, slot.qubits[0]] ^= hit
        elif slot.kind == "1q":
            k = torch.clamp(torch.floor(v * 3.0 / p), max=2.0)
            q = slot.qubits[0]
            x[:, q] ^= hit & (k <= 1.0)
            z[:, q] ^= hit & (k >= 1.0)
        else:
            k = torch.clamp(torch.floor(v * 15.0 / p), max=14.0).to(torch.int64) + 1
            for q, pauli in zip(slot.qubits, (k // 4, k % 4), strict=True):
                x[:, q] ^= hit & ((pauli == 1) | (pauli == 2))
                z[:, q] ^= hit & ((pauli == 2) | (pauli == 3))
    return x, z


def readout(
    bits: torch.Tensor, u: torch.Tensor, lost: torch.Tensor, profile: DigitalProfile
) -> torch.Tensor:
    """Readout errors on measured bits (bool, any shape), from uniforms of the same shape; a
    lost atom (broadcast) reads 1."""
    flip = torch.where(bits, u < profile.spam_false_10, u < profile.spam_false_01)
    return (bits ^ flip) | lost
