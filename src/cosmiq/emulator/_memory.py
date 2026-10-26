"""Memory (WP4, agent A): what a run needs, and what it may use.

The model counts state-sized arrays of B·D amplitudes, plus V in float64 and the interaction
phases, which are shared by the batch when the positions are (P = 1) and per row otherwise.
It's an upper estimate of the engine's own tensors, not of the allocator's slack.
"""

import math
import os
import sys

import torch

OVERHEAD = 64 << 20
"""Bytes for everything that isn't D-sized: the per-cell u, the 32 x 32 factors, torch itself."""
KRYLOV_M_MAX = 30
"""The largest Krylov dimension `krylov` builds."""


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
) -> int:
    """Peak bytes for one `evolve`. `n_cells` (dense with grad) and `n_steps` (checkpointing)
    refine it when they're known; `phase_arrays` is the split scheme's distinct phases (2 for
    Strang), each [P, D], and doubled by their conjugates in a backward pass."""
    size = 1 << n_atoms
    item = torch.empty((), dtype=dtype).element_size()
    rows = 1 if shared_positions else batch
    state = batch * size * item
    v = rows * size * 8 + rows * max(1, size // 2) * 8
    if method == "dense":
        matrix = batch * size * size * 16
        saved = 2 * matrix * (n_cells or 1) if requires_grad else 0
        return OVERHEAD + v + 8 * matrix + saved + 3 * batch * size * 16
    if method == "krylov":
        return OVERHEAD + v + batch * size * item // 2 + (KRYLOV_M_MAX + 3) * state
    phases = phase_arrays * rows * size * item
    forward = (4 if backend == "torch-ref" else 3) + 2
    peak = v + 2 * phases + forward * state
    if requires_grad:
        peak = max(peak, v + 2 * phases + 6 * state)
        if checkpoint:
            peak += checkpoint_states(n_steps) * state
    return OVERHEAD + peak


def checkpoint_states(n_steps: int | None) -> int:
    """States √n checkpointing stores: ⌈n/b⌉ marks and b block states, b = ⌈√n⌉. Unknown n
    (memory_estimate has no n_t) counts as 1024 steps."""
    n = 1024 if n_steps is None else n_steps
    block = math.ceil(math.sqrt(n))
    return math.ceil(n / block) + block
