"""Memory (WP4, agent A): what a run needs, and what it may use.

The model counts what the engine allocates: state-sized arrays of B·D amplitudes, V in float64
and the interaction phases (shared by the batch when the positions are, P = 1, per row
otherwise); the per-cell arrays (uᵢ, its cotangent: [W, B, n_t, N] entries); and the bounded
buffers (a block of operands per rotation weight, a piece of uᵢ's closed form, a chunk widened
for a reduction). It's an upper estimate of the allocator's peak, measured on the CPU
(tests/emulator/test_memory.py), not of the slack an allocator keeps around it.
"""

import math
import os
import sys

import torch

from cosmiq.emulator import _split
from cosmiq.emulator._precision import CHUNK

OVERHEAD = 64 << 20
"""Bytes for torch itself and the engine's small tensors (the terms below count the rest)."""
KRYLOV_M_MAX = 30
"""The largest Krylov dimension `krylov` builds."""
READOUT = 2
"""States for the caller's observables of ψ(T) (|ψ|², their weights) and, with a gradient,
their cotangent."""
CHECKPOINT_SLOTS = 64
"""The most states the checkpoint path stores at once (its marks and a block's states), so its
memory doesn't grow with n_t: a longer run recomputes the forward more times instead."""
U_BYTES = 64, 128
"""Bytes per (weight, row, cell, atom) entry of the per-cell arrays: uᵢ (2 x 2 complex128),
and with a gradient uᵢ and its cotangent (or uᵢ's pieces and their concatenation)."""
INPUT_BYTES = 16, 32
"""Bytes per (row, cell, atom) for the drive's copies and, with a gradient, its cotangents."""
PIECE_BYTES = 320, 512
"""Bytes per entry of a piece of uᵢ's closed form (`_split.U_PIECE`): its temporaries (≤ 250
measured) and, with a gradient, its recomputed graph and that graph's backward (≤ 420)."""


def default_max_memory(device: torch.device) -> int:
    """80% of the free CUDA memory, or half of the machine's RAM (sys.maxsize when the OS
    doesn't say)."""
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        return int(0.8 * free)
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2)
    except (AttributeError, ValueError, OSError):
        return sys.maxsize


def capacity(device: torch.device) -> int:
    """The memory the engine's choices assume: 80% of the CUDA device's total, or half of the
    RAM. Unlike the free memory, it's the same on every call."""
    if device.type == "cuda":
        return int(0.8 * torch.cuda.get_device_properties(device).total_memory)
    return default_max_memory(device)


def estimate(
    n_atoms: int,
    batch: int,
    *,
    shared_positions: bool,
    requires_grad: bool,
    method: str,
    backend: str,
    dtype: torch.dtype,
    n_cells: int | None = None,
    n_steps: int | None = None,
    checkpoint: bool = False,
    phase_arrays: int = 2,
    rotation_weights: int = 1,
    slots: int = CHECKPOINT_SLOTS,
) -> int:
    """Peak bytes for one `evolve` and its backward pass, from the arrays each phase holds:

    - the forward (the error control's probe runs and the run itself): V, ψ₀, one probe
      state kept while the next pair runs (two buffers each), their difference, and one
      scheme's phases;
    - the adjoint backward: ψ(T) saved, its cotangent λ, the pair (ψ̄, λ) and its spare
      buffer, and the phases (the sweep applies their conjugates in place);
    - checkpointing adds its two recompute buffers and its marks (`checkpoint_plan`);
    - `READOUT` states for the caller's observables of ψ(T), and their gradient;
    - the per-cell arrays, for `n_cells` cells (none counted without it);
    - the bounded buffers: a block of operands per rotation weight and the one being built,
      a piece of uᵢ, a chunk of a widened reduction or of the phases being built.

    `n_cells` (dense with grad, the per-cell arrays) and `n_steps` (checkpointing; unknown
    counts as `slots` marks) refine it when they're known; `phase_arrays` and
    `rotation_weights` are the split scheme's distinct phases (2 for Strang, each [P, D]) and
    rotation weights (1 for Strang)."""
    size = 1 << n_atoms
    item = torch.empty((), dtype=dtype).element_size()
    rows = 1 if shared_positions else batch
    state = batch * size * item
    v = rows * size * 8 + rows * max(1, size // 2) * 8
    grad = int(requires_grad)
    inputs = (n_cells or 0) * batch * n_atoms * INPUT_BYTES[grad]
    if method == "dense":
        matrix = batch * size * size * 16
        saved = 2 * matrix * (n_cells or 1) if requires_grad else 0
        return OVERHEAD + v + 8 * matrix + saved + 3 * batch * size * 16 + inputs
    wide = 16 * min(batch * size, CHUNK) if dtype == torch.complex64 else 0
    if method == "krylov":
        krylov = (KRYLOV_M_MAX + 3 + READOUT) * state + wide
        return OVERHEAD + v + batch * size * item // 2 + krylov + inputs
    weights = rotation_weights
    phases = phase_arrays * rows * size * item
    build = 32 * min(rows * size, CHUNK)  # a chunk of the phases being built
    operands: _split.Backend = (
        _split.RefBackend(n_atoms) if backend == "torch-ref" else _split.KronBackend(n_atoms)
    )
    cells = _split.block_cells(operands, batch)
    entries = max(_split.U_PIECE, weights * batch * n_atoms)  # a piece of uᵢ
    if n_cells is not None:
        cells = min(cells, n_cells)
        entries = min(entries, weights * batch * n_atoms * n_cells)
    piece = PIECE_BYTES[grad] * entries
    per_cell = (n_cells or 0) * weights * batch * n_atoms * U_BYTES[grad] + inputs

    def buffers(backward: bool) -> int:
        return operands.buffer_bytes(batch, dtype, weights, cells, backward=backward)

    forward = v + 5 * state + phases + max(wide, build) + buffers(False) + piece
    forward += READOUT * state
    if not requires_grad:
        return OVERHEAD + forward + per_cell
    backward = 6 * state + phases + wide + buffers(True) + piece + READOUT * state
    if checkpoint:
        backward += (2 + checkpoint_states(n_steps, slots)) * state + buffers(False)
    return OVERHEAD + max(forward, backward) + per_cell


def checkpoint_plan(n_steps: int, slots: int = CHECKPOINT_SLOTS) -> tuple[int, int]:
    """(levels L, fan-out f) for checkpointing n steps: each level splits its range into f
    pieces (storing f marks) down to pieces of at most f steps, stored whole. The smallest L
    with L·f ≤ slots, f = ⌈n^(1/L)⌉: every state of a run of at most `slots` steps (L = 1),
    √n marks and pieces of √n steps while 2⌈√n⌉ ≤ slots, more levels after. It stores at
    most L·f states and runs the forward L times."""
    levels = 1
    while True:
        fan = max(2, math.ceil(n_steps ** (1 / levels) - 1e-9))
        if levels * fan <= slots or fan == 2:
            return levels, fan
        levels += 1


def checkpoint_states(n_steps: int | None, slots: int = CHECKPOINT_SLOTS) -> int:
    """States the checkpoint path stores at most. Unknown n (memory_estimate has no n_t)
    counts as the cap."""
    if n_steps is None:
        return slots
    levels, fan = checkpoint_plan(n_steps, slots)
    return levels * fan
