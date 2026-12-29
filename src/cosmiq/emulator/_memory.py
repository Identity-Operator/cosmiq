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
from collections.abc import Sequence

import torch

from cosmiq.emulator import _dense, _kron, _split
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
DENSE_EXP = 16
"""`dense`: arrays of a chunk's bytes (`_dense.chunk_cells`) live while torch's batched matrix_exp
runs, its input and output included. Its degree-18 Taylor step with scaling and squaring holds
the input, its scaled copy, two stacks of five powers and their combinations, and the output
(13); the scaled H being built is one more. Its backward exponentiates the 2D x 2D blocks
[[Aᴴ, G], [0, Aᴴ]] (`_dense.GRAD_BLOCK` times the bytes) the same way."""
DENSE_PIECE_BYTES = 1 << 10
"""`dense` on `rust`: bytes per piece (a run of identical cells in a row, at most a (row, cell)
of a chunk) for the engine's own records of it: its solver's struct and vector headers in a
list that doubles as it grows, its place in the chunk's piece list."""
DENSE_H_BYTES = 192, 256
"""`dense`: bytes per (row, cell, atom) for the cells' 2 x 2 hᵢ (`single_atom_h`: the complex128
output and the stacks it's built from) and, with a gradient, what autograd keeps of them."""
DENSITY_ARRAYS = 4
"""`density_matrix`: [D²] complex128 arrays per row its forward holds (contracts §A1): rho, the
runner's two work buffers, and the phases' share (the error control's kept probe, or its
difference with the next)."""
DENSITY_LOSS_GRAD = 4
"""`density_matrix` with a gradient: 1/4 of a rho row more per row (M/4 bytes), live at the
backward's peak at a loss on torch 2.5.1 and 2.8.0 (an `aten::mul` in the backward of
`_density.damp`, the loss channel's index_copy; issue #4), and not on 2.14 or 2.15."""
DENSITY_SUBSTEPS = 8
"""`density_matrix` with a gradient: the substeps a cell its estimate assumes when n_sub isn't
known yet (the front end's chunking); the engine checks the run's own n_sub."""
NATIVE_ARRAYS = 4, 7
"""`density_matrix` on `rust` (`_rust_density`): [D²] complex128 arrays per row besides the
adjoint's checkpoints. The forward and its error control: the kept probe, rho₀ and the copy
the engine evolves, then the probes' difference and its norm's float64 moduli. With a
gradient: rho(T), rho₀ kept for the backward, rho(T)'s cotangent and the engine's λ, and three
for the caller's loss on rho(T) (what autograd keeps of it, such as |rho|, and its backward's
temporaries; 5.5 rows were live at a peak in rust step 2's first measurement, with 5
counted)."""
NATIVE_KQ = 10
"""dm.rs's diagonal tables span the low min(2N, `NATIVE_KQ`) bits (lib.rs KQ)."""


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
    sub_cells: int = 1,
    recompute: bool = True,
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
    counts as `slots` marks; `density_matrix`'s n_sub, `density`) refine it when they're
    known; `phase_arrays` and
    `rotation_weights` are the split scheme's distinct phases (2 for Strang, each [P, D]) and
    rotation weights (1 for Strang). `sub_cells`: engine cells per user cell (2 under
    cells="cf4"), so the per-cell terms count n_cells·sub_cells cells. `recompute`:
    `density_matrix` on `rust`, whether its adjoint recomputes cells (`native_density`)."""
    if n_cells is not None:
        n_cells *= sub_cells
    if method == "density_matrix":
        return OVERHEAD + density(
            n_atoms,
            batch,
            requires_grad=requires_grad,
            backend=backend,
            n_cells=n_cells,
            n_sub=n_steps,
            recompute=recompute,
        )
    size = 1 << n_atoms
    item = torch.empty((), dtype=dtype).element_size()
    rows = 1 if shared_positions else batch
    state = batch * size * item
    v = rows * size * 8 + rows * max(1, size // 2) * 8
    grad = int(requires_grad)
    inputs = (n_cells or 0) * batch * n_atoms * INPUT_BYTES[grad]
    if method == "dense" and backend == "rust":
        return OVERHEAD + native_dense(n_atoms, batch, requires_grad, n_cells) + v + inputs
    if method == "dense":
        return OVERHEAD + _dense_bytes(n_atoms, batch, rows, requires_grad, n_cells) + v + inputs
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


def native_dense(
    n_atoms: int,
    batch: int,
    requires_grad: bool,
    n_cells: int | None,
    threads: int | None = None,
) -> int:
    """`dense`'s peak bytes on `rust` (`_rust_dense`, dense.rs) beyond OVERHEAD, V and the
    drive's copies:

    - the tensors: ψ₀, ψ and the engine's copy (three states); with a gradient, every cell's
      input state ([B, n_t, D]: n_t states), ψ(T)'s cotangent and the engine's copy of it;
    - the engine's heap: a chunk's buffers per (row, cell), for `_rust_dense.chunk_cells`
      cells (n_t when fewer): a piece's eigensolver, 76·D² + 32·D bytes with its QL rotations'
      vectors grown twice (room for 4·D² rotations, 17 bytes each), and `DENSE_PIECE_BYTES`
      of bookkeeping; with a gradient also its R and Rᵀ and vectors (16·D² + 96·D more) and
      the cell's linear forms (16·(2N + 1)·D); and per thread (`threads`, torch's intra-op
      count when None) a row's work (two [D] float64 forward; a backward's scratch, four D x D
      float64 and 14 D float64 more) and one rotation vector being moved as it grows (32·D²).

    An upper bound while no decomposition takes more than 4·D² QL rotations; rust step 2's
    first measurement (test_memory) found pieces past D² and a few past 2·D², none past 4·D².
    Without `n_cells`, a chunk is as many cells as `_rust_dense.chunk_cells` allows and one
    cell is kept."""
    from cosmiq.emulator import _rust_dense

    size = 1 << n_atoms
    state = batch * size * 16
    threads = torch.get_num_threads() if threads is None else threads
    cells = _rust_dense.chunk_cells(n_atoms, batch)
    if n_cells is not None:
        cells = min(cells, n_cells)
    eig = 76 * size * size + 32 * size + DENSE_PIECE_BYTES
    moving = 32 * size * size
    if not requires_grad:
        return 3 * state + cells * batch * eig + threads * (16 * size + moving)
    back = eig + 16 * size * size + 96 * size + 16 * (2 * n_atoms + 1) * size
    scratch = 32 * size * size + 112 * size
    kept = ((n_cells or 1) + 2) * state
    return 3 * state + kept + cells * batch * back + threads * (scratch + moving)


def _dense_bytes(
    n_atoms: int, batch: int, rows: int, requires_grad: bool, n_cells: int | None
) -> int:
    """`dense`'s peak bytes beyond OVERHEAD, V and the drive's copies (`_dense.evolve_dense`):

    - the forward: the cells' hᵢ (`DENSE_H_BYTES`), a chunk's `matrix_exp` (`DENSE_EXP` arrays
      of the chunk's bytes; V repeated per cell when it's per row), and three states;
    - with a gradient, what autograd keeps for every cell: its scaled H (matrix_exp's input),
      its U (the matvec's) and the state it acted on; and the backward of the last chunk: the
      cotangents of its U stacked (two chunks), and the exponential of its 2D x 2D blocks
      (`_dense.GRAD_BLOCK` x `DENSE_EXP` chunks).

    Without `n_cells`, a chunk is as many cells as `_dense.chunk_cells` allows and one cell is
    kept."""
    size = 1 << n_atoms
    matrix = 16 * size * size  # one row's cell matrix, complex128
    state = batch * size * 16
    grad = int(requires_grad)
    per_chunk = _dense.chunk_cells(n_atoms, batch, requires_grad)
    cells = per_chunk if n_cells is None else min(n_cells, per_chunk)
    chunk = cells * batch * matrix
    repeated = 0 if rows == 1 else cells * batch * size * 8
    built = (n_cells or 0) * batch * n_atoms * DENSE_H_BYTES[grad] + 3 * state + repeated
    forward = DENSE_EXP * chunk + built
    if not requires_grad:
        return forward
    saved = (n_cells or 1) * (2 * batch * matrix + state)
    backward = (2 + _dense.GRAD_BLOCK * DENSE_EXP) * chunk + built
    return saved + max(forward, backward)


def native_density(
    n_atoms: int,
    batch: int,
    *,
    requires_grad: bool,
    n_cells: int | None = None,
    n_sub: int | None = None,
    threads: int | None = None,
    recompute: bool = True,
) -> int:
    """`density_matrix`'s peak bytes beyond OVERHEAD on `rust` (`_rust_density`, dm.rs), with
    M = 16·D² a row's rho:

    - the tensors: `NATIVE_ARRAYS` rows per row, and with a gradient the adjoint's checkpoints
      ((n_t + 1)·M a row, held from the error control's first probe to the end of the
      backward);
    - the engine's own heap: a positions row's five diagonal tables and a thread's chunk table
      (16·2^kq bytes each, kq = min(2N, `NATIVE_KQ`), the first counted for every row running,
      shared positions or not), and with a gradient, per row running, its work state (M), one
      layer's per-block and per-tile sums (64·2N bytes each) and, with `recompute`
      (`_rust_density.recomputes`; unknown counts as True), the n_sub - 1 states of the cell it
      recomputes;
    - the rows running at once: `threads` (torch's intra-op count, which the engine follows;
      None reads it) up to the batch when rows run on threads (B > 1 and D² ≤ 2^16), else one;
    - the per-cell arrays and a piece of uᵢ, as torch's path counts them.

    n_sub None counts `DENSITY_SUBSTEPS`."""
    matrix = 16 << (2 * n_atoms)
    bits = 2 * n_atoms
    grad = int(requires_grad)
    threads = torch.get_num_threads() if threads is None else threads
    by_rows = batch > 1 and bits <= 16
    running = min(batch, threads) if by_rows else 1
    table = 16 << min(bits, NATIVE_KQ)
    heap = (5 * running + threads) * table
    entries = max(_split.U_PIECE, batch * n_atoms)
    if n_cells is not None:
        entries = min(entries, batch * n_atoms * n_cells)
    piece = PIECE_BYTES[grad] * entries
    inputs = (n_cells or 0) * batch * n_atoms * INPUT_BYTES[grad]
    per_cell = (n_cells or 0) * batch * 2 * n_atoms * U_BYTES[grad] + inputs
    arrays = NATIVE_ARRAYS[grad] * batch * matrix
    if not requires_grad:
        return arrays + heap + per_cell + piece
    substeps = DENSITY_SUBSTEPS if n_sub is None else n_sub
    kept = ((n_cells or 1) + 1) * batch * matrix
    sums = 64 * bits * ((1 << max(bits - 8, 0)) + (1 << max(bits - 12, 0)) + 1)
    heap += running * ((substeps if recompute else 1) * matrix + sums)
    return kept + arrays + heap + per_cell + piece


def density(
    n_atoms: int,
    batch: int,
    *,
    requires_grad: bool,
    backend: str,
    n_cells: int | None = None,
    n_sub: int | None = None,
    recompute: bool = True,
) -> int:
    """`density_matrix`'s peak bytes beyond OVERHEAD (`_density`), with M = 16·D² a row's rho;
    on `rust`, `native_density`'s count (`recompute` is its own). On torch's backends:

    - the forward and its error control: `DENSITY_ARRAYS`·M per row, one row's phase (M) and
      the float64 V(a) - V(b) it's built from (M/2), the channels' two float64 tables (M), and
      a block of the 2N-atom operands;
    - with a gradient, the run under autograd: every cell's input rho, which the per-cell
      checkpoint keeps (n_t + 1 a row); rho(T)'s cotangent (M a row: the caller's loss's
      gradient with respect to rho(T), which autograd holds while it recomputes the last cell;
      the state vector's `READOUT` counts the same); and the backward's recompute of one cell,
      whose rotation layers keep their inputs (a GEMM group's, or on `torch-ref` an atom's, of
      2N atoms) in each of its n_sub substeps (`DENSITY_SUBSTEPS` when n_sub isn't known), with
      `DENSITY_ARRAYS` more for its temporaries (at a loss: rho, its lost rows, and the
      channel's two halves of them and their stack), and a quarter row more at a loss on older
      torch (`DENSITY_LOSS_GRAD`);
    - the per-cell arrays: uᵢ and conj(uᵢ) for 2N atoms ([B, n_t, 2N, 2, 2]), and a piece of
      uᵢ's closed form.

    Exit M (6c-2) measured density N = 11 with a gradient (2 cells, batch 1, n_sub 3) at 25 rho
    rows and 78,936 bytes: the 3 kept, the cotangent, the 2 of the phase and the tables, 3·5
    layer inputs and the 4 temporaries; without the cotangent the estimate was one row short
    (6c-2's follow-up). On torch 2.5.1 and 2.8.0 that peak was 16,635,736 bytes higher (issue
    #4): the loss channel's quarter row, counted since 0.1.1."""
    if backend == "rust":
        return native_density(
            n_atoms,
            batch,
            requires_grad=requires_grad,
            n_cells=n_cells,
            n_sub=n_sub,
            recompute=recompute,
        )
    matrix = 16 << (2 * n_atoms)
    grad = int(requires_grad)
    operands: _split.Backend = (
        _split.RefBackend(2 * n_atoms)
        if backend == "torch-ref"
        else _split.KronBackend(2 * n_atoms)
    )
    cells = _split.block_cells(operands, batch)
    if n_cells is not None:
        cells = min(cells, n_cells)
    blocks = operands.buffer_bytes(batch, torch.complex128, 1, cells, backward=False)
    entries = max(_split.U_PIECE, batch * n_atoms)
    if n_cells is not None:
        entries = min(entries, batch * n_atoms * n_cells)
    piece = PIECE_BYTES[grad] * entries
    inputs = (n_cells or 0) * batch * n_atoms * INPUT_BYTES[grad]
    per_cell = (n_cells or 0) * batch * 2 * n_atoms * U_BYTES[grad] + inputs
    forward = batch * DENSITY_ARRAYS * matrix + 2 * matrix + matrix // 2 + blocks
    if not requires_grad:
        return forward + per_cell + piece
    layers = 2 * n_atoms if backend == "torch-ref" else len(_kron.groups(2 * n_atoms))
    substeps = DENSITY_SUBSTEPS if n_sub is None else n_sub
    kept = ((n_cells or 1) + 1) * batch * matrix
    cotangent = batch * matrix
    redo = (substeps * layers + DENSITY_ARRAYS) * batch * matrix
    loss = batch * matrix // DENSITY_LOSS_GRAD  # issue #4
    backward = kept + cotangent + redo + loss + 2 * matrix + blocks
    return max(forward, backward) + per_cell + piece


def trajectory(
    n_atoms: int,
    batch: int,
    *,
    shared_positions: bool,
    backend: str,
    dtype: torch.dtype,
    n_cells: int | None,
    steps: int,
    phase_arrays: int,
    rotation_weights: int,
    events: Sequence[tuple[int, int, int]] | None = None,
) -> int:
    """`gradient="trajectory"`'s replay (`_trajectory.replay`), in bytes with OVERHEAD: what
    autograd holds while the backward pass recomputes one cell (the last one holds the most):

    - every cell's input state, which its checkpoint keeps, and ψ(T) (n_t + 1 states);
    - ψ(T)'s cotangent (a state, as the state vector's `READOUT` counts it);
    - the cell's `steps` rotation layers, each keeping its input (a GEMM group's, or on
      `torch-ref` an atom's): a state each;
    - on `torch-kron`, the cell's operands per rotation weight: each group's 2^k x 2^k factor
      for every row (`_kron.kron_factors`; at 10 atoms, two groups of 5: two states' worth),
      and the smaller products autograd keeps from building it (complex128);
    - the state before its renormalisation, which the norm keeps;
    - the cell's boundary: with no events, two states of temporaries (the last layer's output
      and its phase product, or the renormalised state and the norm's squares); with events,
      two rows kept per event (the rows read for ⟨nᵢ⟩, and the projected rows their
      renormalisation keeps), three states (the state the events start from, the copy being
      written and the next copy) and 2.5 rows per row of the largest group moved at once (its
      rows, their zero half and their renormalised copy; a bound over the events' moments and
      orders), at the boundary where that's most;
    - a cell run again after jumps placed at its start: per such jump, its row's layers, the
      state before its renormalisation and its renormalised copy, and its row's operands.
      `events` are (events, the largest group's rows, the jumps placed at the next cell's start)
      per boundary, from the record (`_trajectory.boundaries`); None, before the record exists
      (the front end), assumes one event in every row at a boundary, as one group, and one jump
      at the next cell's start in every row;
    - V and the damped phases, and the per-cell arrays with a gradient.

    Exit M (6c-2) measured N = 10, K = 4,096 (2 cells, n_sub 5) at 1,425,015,102 bytes, above
    the 1,174,974,464 estimated without the cotangent, the factors, the norm's state and the
    events; each was live at that peak, in the last cell's recompute (6c-2's follow-up)."""
    size = 1 << n_atoms
    item = torch.empty((), dtype=dtype).element_size()
    row = size * item
    state = batch * row
    rows = 1 if shared_positions else batch
    v = rows * size * 8 + rows * max(1, size // 2) * 8
    phases = phase_arrays * rows * size * item
    operands = 0
    if backend == "torch-ref":
        layers = n_atoms
    else:
        plan = _kron.groups(n_atoms)
        layers = len(plan)
        for _, k in plan:
            factor = 1 << 2 * k
            products = (factor - 16) // 3 if k > 1 else 0  # 16 + 64 + ... + 4^(k - 1) entries
            operands += rotation_weights * batch * (factor * item + products * 16)
    kept = ((n_cells or 1) + 1) * state
    cotangent = norm = state
    boundary = 2 * state
    for count, largest, early in [(batch, batch, batch)] if events is None else events:
        again = early * (steps * layers + 2) * row + operands * early // batch
        boundary = max(boundary, 2 * count * row + 3 * state + 5 * largest * row // 2 + again)
    recompute = steps * layers * state + operands + norm + boundary
    entries = max(_split.U_PIECE, rotation_weights * batch * n_atoms)
    per_cell = (n_cells or 0) * rotation_weights * batch * n_atoms * U_BYTES[1]
    per_cell += (n_cells or 0) * batch * n_atoms * INPUT_BYTES[1]
    tail = PIECE_BYTES[1] * entries + per_cell
    return OVERHEAD + v + phases + kept + cotangent + recompute + tail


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
