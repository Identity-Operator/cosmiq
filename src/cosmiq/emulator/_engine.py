"""The engine's entry points (owner: agent A). The signatures and docstrings are the contract
with the front end; the bodies are agent A's.
"""

import torch

from cosmiq.emulator._contracts import EngineOptions, Evolution, Problem


def evolve(problem: Problem, options: EngineOptions | None = None) -> Evolution:
    """ψ(T) for every row of `problem`, on the problem's torch device.

    - Gradients: when any of `omega`, `phase`, `detuning` or `initial` requires grad, the
      returned state is differentiable with respect to them, by the reversible adjoint
      (`gradient="adjoint"`) or by √n_t checkpointing. The forward pass keeps only ψ(T) and
      the per-cell inputs, whatever n_t is.
    - The batch is evolved as given: chunking is the front end's job (`memory_estimate`).
    - Raises FormatError for options that contradict the problem (`gradient="none"` with
      inputs that require grad, `dense` above 12 atoms, `krylov` with inputs that require
      grad, `device="mps"`), and MemoryError, naming the estimate, when the batch can't fit
      `max_memory`.
    """
    raise NotImplementedError("WP1-WP5 (agent A)")


def memory_estimate(
    n_atoms: int,
    batch_size: int,
    *,
    shared_positions: bool,
    requires_grad: bool,
    options: EngineOptions,
    device: torch.device,
) -> int:
    """Bytes `evolve` would need for a problem of this size, with the method, backend and
    precision that `options` resolve to on `device`. The front end chunks its batch with it,
    and wraps each chunk in `torch.utils.checkpoint` when a gradient run needs more than one
    chunk."""
    raise NotImplementedError("WP4 (agent A)")
