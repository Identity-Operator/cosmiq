"""The digital path's simulator (Stage 8.1a): a torch state vector, complex128, of shape
[states, 2^N], where the states are rows x trajectories (row-major: state s is row s // T,
trajectory s % T), every parameter point batched from one compile.

- **Gates** are ideal unitaries, applied elementwise (no matrix products), so a state's values
  don't depend on the batch around it. The channels are Pauli errors per trajectory
  (`_noise`).
- **Chunking:** the states run in contiguous chunks that fit a memory budget (`plan`); each
  state's draws depend only on (seed, row, trajectory), so results don't depend on the chunks
  or their order.
- **Sizes:** N ≤ 16 (`_check`)."""

import secrets
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from cosmiq.digital import _noise, _timing
from cosmiq.digital._check import check
from cosmiq.digital._ir import Op, Program
from cosmiq.digital._profile import DigitalProfile

DEFAULT_MEMORY = 2 * 1024**3
"""The default memory budget, bytes (2 GiB)."""
WORKSPACE = 5
"""A state and the temporaries of one gate, a Pauli frame or a readout, in states."""


def state_bytes(num_qubits: int, width: int) -> int:
    """The bytes one state needs while it runs: `WORKSPACE` complex128 vectors, and its stream
    and masks."""
    return WORKSPACE * 16 * (1 << num_qubits) + 8 * width + 2 * num_qubits


def plan(num_qubits: int, states: int, width: int, budget: int) -> tuple[tuple[int, int], ...]:
    """The chunks of [0, states) that run together, each within `budget` bytes. Raises
    ValueError when one state alone doesn't fit."""
    per = state_bytes(num_qubits, width)
    if per > budget:
        raise ValueError(
            f"max_memory={budget} bytes is too small: one state of {num_qubits} qubits needs {per}"
        )
    size = budget // per
    return tuple((start, min(start + size, states)) for start in range(0, states, size))


@dataclass(frozen=True)
class Compiled:
    """A checked program, its layers and its noise layout (None when noise is off)."""

    program: Program
    profile: DigitalProfile
    positions: npt.NDArray[np.float64]
    layers: tuple[_timing.Layer, ...]
    layout: _noise.Layout | None

    @property
    def width(self) -> int:
        """The uniforms per trajectory (0 when noise is off)."""
        return 0 if self.layout is None else self.layout.width


def compile_program(
    program: Program, profile: DigitalProfile, positions: npt.NDArray[np.float64], noise: bool
) -> Compiled:
    """Checks the program (`_check`) on the register's atoms ([atoms, 2], µm), and layers it."""
    check(program, profile, positions)
    mine = np.asarray(positions[: program.num_qubits], dtype=np.float64)
    layers = _timing.layers(program)
    return Compiled(
        program, profile, mine, layers, _noise.layout(layers, mine, profile) if noise else None
    )


@dataclass(frozen=True)
class Chunk:
    """One chunk's final states: `rows` and `trajectories` ([states] int64), `psi` ([states,
    2^N] complex128), and `lost` ([states, N] bool, None when noise is off)."""

    start: int
    rows: torch.Tensor
    trajectories: torch.Tensor
    psi: torch.Tensor
    lost: torch.Tensor | None


def evolve(
    compiled: Compiled,
    points: npt.NDArray[np.float64],
    *,
    trajectories: int,
    seed: int,
    chunks: Sequence[tuple[int, int]],
) -> Iterator[Chunk]:
    """Runs every row of `points` ([rows, parameters]) with `trajectories` each (1 when noise is
    off), chunk by chunk in the order given; `chunks` must tile [0, rows x trajectories)."""
    rows = points.shape[0]
    _tiles(chunks, rows * trajectories)
    n = compiled.program.num_qubits
    angles = {
        id(op): [torch.from_numpy(a.values(points)) for a in op.angles]
        for layer in compiled.layers
        for op in layer.ops
    }
    idle: torch.Tensor | None = None
    if compiled.layout is not None:
        _, idle_time = _timing.durations(compiled.layers, compiled.profile, points, n)
        rate = compiled.profile.idle_dephasing
        idle = torch.from_numpy(-np.expm1(-rate * idle_time) / 2.0)  # [rows, layers, n]
    for start, stop in chunks:
        index = torch.arange(start, stop, dtype=torch.int64)
        row, trajectory = index // trajectories, index % trajectories
        yield _run(compiled, angles, idle, row, trajectory, seed, start)


def _tiles(chunks: Sequence[tuple[int, int]], states: int) -> None:
    edges = sorted(chunks)
    if not edges or any(a >= b for a, b in edges) or edges[0][0] != 0 or edges[-1][1] != states:
        raise ValueError(f"the chunks {list(chunks)} don't tile [0, {states})")
    if any(edges[i][1] != edges[i + 1][0] for i in range(len(edges) - 1)):
        raise ValueError(f"the chunks {list(chunks)} don't tile [0, {states})")


def _run(
    compiled: Compiled,
    angles: dict[int, list[torch.Tensor]],
    idle: torch.Tensor | None,
    row: torch.Tensor,
    trajectory: torch.Tensor,
    seed: int,
    start: int,
) -> Chunk:
    n = compiled.program.num_qubits
    states = row.shape[0]
    bit = torch.arange(n, dtype=torch.int64)
    lost: torch.Tensor | None = None
    keep: torch.Tensor | None = None
    u: torch.Tensor | None = None
    first = torch.zeros(states, dtype=torch.int64)
    layout, profile = compiled.layout, compiled.profile
    if layout is not None:
        u = _noise.draws(seed, row.tolist(), trajectory.tolist(), layout.width)
        lost = u[:, n : 2 * n] < profile.loss_sequence
        keep = ~lost
        first = (((u[:, :n] < profile.spam_preparation) | lost).to(torch.int64) << bit).sum(1)
    psi = torch.zeros((states, 1 << n), dtype=torch.complex128)
    psi[torch.arange(states), first] = 1.0
    for index, layer in enumerate(compiled.layers):
        for op in layer.ops:
            psi = _gate(psi, n, op, [a[row] for a in angles[id(op)]], keep)
        if layout is not None and u is not None and idle is not None and keep is not None:
            x, z = _noise.frame(layout.layers[index], u, idle[row, index], n)
            psi = pauli(psi, n, x & keep, z & keep)
    return Chunk(start, row, trajectory, psi, lost)


def _gate(
    psi: torch.Tensor, n: int, op: Op, values: list[torch.Tensor], keep: torch.Tensor | None
) -> torch.Tensor:
    if op.name == "cz":
        a, b = op.qubits
        apply = None if keep is None else keep[:, a] & keep[:, b]
        return cz(psi, n, a, b, apply)
    q = op.qubits[0]
    apply = None if keep is None else keep[:, q]
    if op.name == "rz":
        half = values[0] / 2.0
        phase = torch.polar(torch.ones_like(half), half)
        return one(psi, n, q, (phase.conj(), phase), None, apply)
    theta, phi = values
    c = torch.cos(theta / 2.0).to(torch.complex128)
    s = torch.sin(theta / 2.0)
    m01 = torch.complex(-torch.sin(phi) * s, -torch.cos(phi) * s)
    m10 = torch.complex(torch.sin(phi) * s, -torch.cos(phi) * s)
    return one(psi, n, q, (c, c), (m01, m10), apply)


def one(
    psi: torch.Tensor,
    n: int,
    q: int,
    diagonal: tuple[torch.Tensor, torch.Tensor],
    off: tuple[torch.Tensor, torch.Tensor] | None,
    apply: torch.Tensor | None,
) -> torch.Tensor:
    """A one-qubit gate on qubit q, per state: `diagonal` = (m00, m11) and `off` = (m01, m10)
    (None for a diagonal gate), each [states], applied where `apply` ([states] bool) holds."""
    states = psi.shape[0]
    view = psi.reshape(states, 1 << (n - q - 1), 2, 1 << q)
    a0, a1 = view[:, :, 0, :], view[:, :, 1, :]
    m00, m11 = (e.reshape(states, 1, 1) for e in diagonal)
    if off is None:
        n0, n1 = m00 * a0, m11 * a1
    else:
        m01, m10 = (e.reshape(states, 1, 1) for e in off)
        n0, n1 = m00 * a0 + m01 * a1, m10 * a0 + m11 * a1
    if apply is not None and not bool(apply.all()):
        hold = apply.reshape(states, 1, 1)
        n0, n1 = torch.where(hold, n0, a0), torch.where(hold, n1, a1)
    return torch.stack((n0, n1), dim=2).reshape(states, -1)


def cz(psi: torch.Tensor, n: int, a: int, b: int, apply: torch.Tensor | None) -> torch.Tensor:
    """CZ on qubits a and b, where `apply` ([states] bool) holds."""
    index = torch.arange(1 << n, dtype=torch.int64)
    both = (((index >> a) & 1) & ((index >> b) & 1)).to(torch.bool)
    mask = both if apply is None else both[None, :] & apply[:, None]
    return torch.where(mask, -psi, psi)


def pauli(psi: torch.Tensor, n: int, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Z then X on each qubit where `z` and `x` ([states, n] bool) hold: a Pauli per state, up to
    its global phase."""
    states = psi.shape[0]
    for q in range(n):
        shape = (states, 1 << (n - q - 1), 2, 1 << q)
        if bool(z[:, q].any()):
            view = psi.reshape(shape)
            sign = torch.where(z[:, q], -1.0, 1.0).to(torch.complex128).reshape(states, 1, 1)
            psi = torch.stack((view[:, :, 0, :], view[:, :, 1, :] * sign), dim=2).reshape(
                states, -1
            )
        if bool(x[:, q].any()):
            flipped = psi.reshape(shape).flip(2).reshape(states, -1)
            psi = torch.where(x[:, q].reshape(states, 1), flipped, psi)
    return psi


def probabilities(psi: torch.Tensor) -> torch.Tensor:
    """|ψ|² per state, float64."""
    return psi.real**2 + psi.imag**2


def expectation(psi: torch.Tensor, n: int, label: str) -> torch.Tensor:
    """⟨ψ|P|ψ⟩ per state for a Pauli string `label` (Qiskit's order: qubit 0 last), real."""
    x = z = 0
    for q, char in enumerate(reversed(label)):
        x |= int(char in "XY") << q
        z |= int(char in "YZ") << q
    index = torch.arange(1 << n, dtype=torch.int64)
    parity = torch.zeros(1 << n, dtype=torch.int64)
    for q in range(n):
        if z >> q & 1:
            parity ^= (index >> q) & 1
    sign = (1 - 2 * parity).to(torch.complex128)
    phase = 1j ** label.count("Y")
    value = (psi.conj()[:, index ^ x] * psi * sign).sum(dim=1) * phase
    return value.real


def sample_outcomes(cdf: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Basis-state indices by the inverse CDF: `cdf` [states, 2^N], `u` [states, k] in [0, 1)."""
    found = torch.searchsorted(cdf, u * cdf[:, -1:], right=True)
    return torch.clamp(found, max=cdf.shape[1] - 1)


def seed_or_random(seed: int | None) -> int:
    """The root seed: the given one, or a fresh random one (63 bits)."""
    return secrets.randbits(63) if seed is None else int(seed)
