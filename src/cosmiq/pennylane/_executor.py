"""The tape executor (Stage 3 WP4, agent B; plan §3.1): a tape runs on one torch state vector
from |g…g⟩, so the whole tape is one torch graph.

- **Gates** (RX, RY, RZ, Hadamard, PhaseShift, Rot, Identity, GlobalPhase) are ideal 2x2
  matrices (or a phase), built in torch from their angles, so autograd gives their
  gradients in closed form. They are emulator-only: cosmiq-ref-1 has no local Rabi drive.
- **RydbergEvolution** blocks call back into the device, which targets the block's schedule
  and runs it with `Emulator.run(..., initial=psi, keep_state=True)`. Every operation that
  isn't one of the gates is a block, handed to the device's runner: the compile pipeline lets
  nothing else through, and a box running a remote circuit (`_circuits`) holds its blocks as
  slots, without the user's drive_fn.
- **Measurements:** exact ones (expval, var, probs) are computed from the state in torch,
  float64, differentiable; sampled ones draw bitstrings in each group's eigenbasis and hand
  them to PennyLane's own `process_samples`.

States carry a batch axis of rows, [B, 2^N] (a tape runs as one row), and the basis is
`CONVENTIONS.state_order` (atom 0 the most significant bit), which is PennyLane's wire order.
"""

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pennylane as qml
import torch

C128 = torch.complex128
F64 = torch.float64

GATES = ("RX", "RY", "RZ", "Hadamard", "PhaseShift", "Rot", "Identity", "GlobalPhase")
"""The single-qubit gates the executor applies itself (the plan's list; m8)."""

EXACT = ("ExpectationMP", "VarianceMP", "ProbabilityMP")
"""Measurements with an exact value (analytic mode, and the gradient's outputs)."""
SAMPLED = ("ExpectationMP", "VarianceMP", "ProbabilityMP", "SampleMP", "CountsMP")

BlockRunner = Callable[[Any, torch.Tensor, torch.Tensor], torch.Tensor]
"""`run(op, state [1, D], values [1, P]) -> state [1, D]`: the device's way to run a block (a
RydbergEvolution on the device, a slots block on a box)."""


# --- gates ------------------------------------------------------------------------------------


def _matrix(rows: Sequence[Sequence[torch.Tensor]]) -> torch.Tensor:
    """[[a, b], [c, d]] of [B] tensors as one [B, 2, 2] complex tensor."""
    return torch.stack([torch.stack(list(row), -1) for row in rows], -2)


def gate_matrix(name: str, angles: Sequence[torch.Tensor]) -> torch.Tensor:
    """The [B, 2, 2] matrix of a single-qubit gate, from its angles ([B] float64 each), in
    PennyLane's conventions (RZ(φ) = diag(e^{-iφ/2}, e^{iφ/2}), Rot = RZ(ω)·RY(θ)·RZ(φ))."""
    if name == "Hadamard":
        h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=C128) / math.sqrt(2.0)
        return h[None]
    if name == "Rot":
        phi, theta, omega = angles
        c = torch.cos(theta / 2).to(C128)
        s = torch.sin(theta / 2).to(C128)
        plus = torch.exp(-0.5j * (phi + omega))
        minus = torch.exp(0.5j * (phi - omega))
        return _matrix([[plus * c, -minus * s], [minus.conj() * s, plus.conj() * c]])
    (angle,) = angles
    one = torch.ones_like(angle, dtype=C128)
    zero = torch.zeros_like(one)
    if name == "PhaseShift":
        return _matrix([[one, zero], [zero, torch.exp(1j * angle)]])
    if name == "RZ":
        return _matrix([[torch.exp(-0.5j * angle), zero], [zero, torch.exp(0.5j * angle)]])
    c = torch.cos(angle / 2).to(C128)
    s = torch.sin(angle / 2).to(C128)
    if name == "RX":
        return _matrix([[c, -1j * s], [-1j * s, c]])
    return _matrix([[c, -s], [s, c]])  # RY


def apply_matrix(state: torch.Tensor, matrix: torch.Tensor, axes: Sequence[int]) -> torch.Tensor:
    """U·ψ for a k-atom matrix [B or 1, 2^k, 2^k] on the atoms `axes` (in the matrix's own
    big-endian order), for every row of `state` [B, 2^N]."""
    batch, size = state.shape
    n, k = size.bit_length() - 1, len(axes)
    source = [1 + a for a in axes]
    target = list(range(n + 1 - k, n + 1))
    psi = torch.movedim(state.reshape(batch, *([2] * n)), source, target)
    shape = psi.shape
    psi = psi.reshape(batch, -1, 1 << k) @ matrix.to(state.dtype).transpose(-1, -2)
    return torch.movedim(psi.reshape(shape), target, source).reshape(batch, size)


def apply_diagonal(
    state: torch.Tensor, diagonal: torch.Tensor, axes: Sequence[int]
) -> torch.Tensor:
    """D·ψ for a diagonal [2^k] (big-endian over `axes`)."""
    batch, size = state.shape
    n, k = size.bit_length() - 1, len(axes)
    source = [1 + a for a in axes]
    target = list(range(n + 1 - k, n + 1))
    psi = torch.movedim(state.reshape(batch, *([2] * n)), source, target)
    shape = psi.shape
    psi = psi.reshape(batch, -1, 1 << k) * diagonal.to(state.dtype)
    return torch.movedim(psi.reshape(shape), target, source).reshape(batch, size)


def apply_operator(state: torch.Tensor, op: Any, order: qml.wires.Wires) -> torch.Tensor:
    """A constant operator from its PennyLane matrix (diagonalizing gates, observables)."""
    matrix = torch.tensor(np.asarray(qml.matrix(op, wire_order=op.wires)), dtype=C128)
    return apply_matrix(state, matrix.to(state.device)[None], order.indices(op.wires))


# --- the state --------------------------------------------------------------------------------


def evolve(
    tape: Any,
    values: Sequence[torch.Tensor],
    order: qml.wires.Wires,
    block: BlockRunner,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """The tape's final state, [1, 2^N] complex, from |g…g⟩. `values` holds one tensor per
    operation parameter, in tape order, each with a row first ([1] for an angle, [1, P] for a
    block's values). An operation that isn't one of GATES is a block, run by `block`."""
    state = torch.zeros(1, 1 << len(order), dtype=C128, device=device)
    state[:, 0] = 1.0
    k = 0
    for op in tape.operations:
        args = values[k : k + len(op.data)]
        k += len(op.data)
        if op.name not in GATES:
            state = block(op, state, args[0])
        elif op.name == "GlobalPhase":
            state = state * torch.exp(-1j * args[0]).to(state)[:, None]
        elif op.name != "Identity":
            matrix = gate_matrix(op.name, [a.to(state.device) for a in args])
            state = apply_matrix(state, matrix.to(state.device), order.indices(op.wires))
    return state


# --- exact measurements -----------------------------------------------------------------------


def apply_observable(obs: Any, state: torch.Tensor, order: qml.wires.Wires) -> torch.Tensor:
    """O·ψ for the supported observables: Paulis, Identity, Projector, and their products,
    sums and scalar multiples."""
    if isinstance(obs, qml.ops.SProd):
        scalar = complex(qml.math.to_numpy(obs.scalar))
        return scalar * apply_observable(obs.base, state, order)
    if isinstance(obs, qml.ops.Sum):
        terms = [apply_observable(term, state, order) for term in obs.operands]
        return torch.stack(terms).sum(0)
    if isinstance(obs, qml.ops.Prod):
        for factor in reversed(obs.operands):
            state = apply_observable(factor, state, order)
        return state
    if isinstance(obs, qml.Identity):
        return state
    if obs.diagonalizing_gates():
        return apply_operator(state, obs, order)
    eigvals = torch.tensor(np.asarray(obs.eigvals()), dtype=C128, device=state.device)
    return apply_diagonal(state, eigvals, order.indices(obs.wires))


def marginal(state: torch.Tensor, wires: qml.wires.Wires, order: qml.wires.Wires) -> torch.Tensor:
    """The probabilities of `wires` (in that order), [B, 2^k] float64."""
    batch, size = state.shape
    n = size.bit_length() - 1
    p = squared(state).reshape(batch, *([2] * n))
    axes = order.indices(wires)
    others = [1 + a for a in range(n) if a not in axes]
    if others:
        p = p.sum(others)
    kept = sorted(axes)
    p = p.permute(0, *(1 + kept.index(a) for a in axes))
    return p.reshape(batch, 1 << len(axes))


def squared(state: torch.Tensor) -> torch.Tensor:
    """|ψ|² in float64."""
    real: torch.Tensor = state.real.to(F64) ** 2 + state.imag.to(F64) ** 2
    return real


def exact(mp: Any, state: torch.Tensor, order: qml.wires.Wires) -> torch.Tensor:
    """An expval, var or probs, [B, ...] float64, differentiable."""
    state = state.to(C128)
    name = type(mp).__name__
    if name == "ProbabilityMP":
        if mp.obs is not None:
            for gate in mp.obs.diagonalizing_gates():
                state = apply_operator(state, gate, order)
        return marginal(state, mp.wires or order, order)
    applied = apply_observable(mp.obs, state, order)
    mean = (state.conj() * applied).sum(-1).real
    if name == "ExpectationMP":
        return mean
    squares = (applied.conj() * applied).sum(-1).real
    return squares - mean * mean


# --- sampled measurements ---------------------------------------------------------------------


def _basis(mp: Any, order: qml.wires.Wires) -> tuple[list[Any], dict[Any, tuple[Any, ...]]]:
    """A measurement's diagonalizing gates, and per wire it reads or rotates, the keys of the
    gates acting on that wire (empty: the computational basis)."""
    gates = list(mp.diagonalizing_gates())
    basis: dict[Any, tuple[Any, ...]] = {w: () for w in (mp.wires or order)}
    for gate in gates:
        for w in gate.wires:
            basis[w] = (*basis.get(w, ()), _key(gate))
    return gates, basis


def _key(gate: Any) -> tuple[Any, ...]:
    """A gate by value: its name, wires and data."""
    return (gate.name, tuple(gate.wires), tuple(np.asarray(d).tobytes() for d in gate.data))


def groups(measurements: Sequence[Any], order: qml.wires.Wires) -> list[list[int]]:
    """Measurements that can share one set of shots: those that read every wire they have in
    common in the same basis. Each group is sampled once, as one execution would be."""
    found: list[tuple[dict[Any, tuple[Any, ...]], list[int]]] = []
    for i, mp in enumerate(measurements):
        _, basis = _basis(mp, order)
        for shared, members in found:
            if all(shared.get(w, b) == b for w, b in basis.items()):
                shared.update(basis)
                members.append(i)
                break
        else:
            found.append((dict(basis), [i]))
    return [members for _, members in found]


def draw(state: torch.Tensor, shots: int, rng: np.random.Generator) -> npt.NDArray[np.int64]:
    """`shots` bitstrings from |ψ|² (one row), [shots, N] int64, atom 0 first."""
    p = squared(state[0].detach()).cpu().numpy()
    p = p / p.sum()
    n = len(p).bit_length() - 1
    index = rng.choice(len(p), size=shots, p=p)
    bits: npt.NDArray[np.int64] = (index[:, None] >> np.arange(n - 1, -1, -1)) & 1
    return bits.astype(np.int64)


def sampled(
    tape: Any, state: torch.Tensor, order: qml.wires.Wires, rng: np.random.Generator
) -> list[list[Any]]:
    """Every measurement of a shot-mode tape, per shot bin: [bin][measurement]."""
    bins = list(tape.shots.bins())
    total = tape.shots.total_shots
    out: list[list[Any]] = [[None] * len(tape.measurements) for _ in bins]
    for members in groups(tape.measurements, order):
        rotated = state
        done: set[Any] = set()
        for i in members:
            for gate in _basis(tape.measurements[i], order)[0]:
                if _key(gate) not in done:
                    done.add(_key(gate))
                    rotated = apply_operator(rotated, gate, order)
        samples = draw(rotated, total, rng)
        for i in members:
            mp = tape.measurements[i]
            for j, (low, high) in enumerate(bins):
                out[j][i] = mp.process_samples(samples, wire_order=order, shot_range=(low, high))
    return out
