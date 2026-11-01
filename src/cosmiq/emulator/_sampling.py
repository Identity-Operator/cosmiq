"""Shots (WP8, agent B; plan §3, §4.10): outcomes sampled from |ψ|², then read out.

Sampling inverts a float64 cumulative sum with `searchsorted`, so it's exact for any N (a
float32 sum loses probabilities near 2^24 states). Each trajectory's shots come from its own
CPU float64 stream (`_noise.child_seed`): the outcome, then per atom the loss and the readout
flip, in a fixed layout.

Reading a shot, per atom:
- an empty site (pre 0) reads 0, and its post image is 0;
- a lost atom (`loss.sequence_probability`, at readout; or during the sequence under
  `noise="hardware"`, the same atoms for the same seed) reads 2, whatever its outcome;
- otherwise the outcome, flipped g -> r with ε and r -> g with ε' (T3);
- post is 1 where the atom was seen in g: present, not lost, and read 0.

Samples-only mode reads like the analog hardware, which can't tell a lost atom from a
Rydberg atom (both are dark in the post image): a lost atom reads 1 (D35).
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from cosmiq.emulator._noise import uniforms
from cosmiq.results import GROUND, LOST, RYDBERG

UInt8s = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class Readout:
    """The per-shot readout of one run: probabilities in [0, 1]."""

    loss: float = 0.0
    false_positive: float = 0.0
    false_negative: float = 0.0
    samples_only: bool = False


def sample(
    probabilities: torch.Tensor,
    shots: int,
    seed: int,
    present: torch.Tensor | None,
    readout: Readout,
    lost: torch.Tensor | None = None,
) -> tuple[UInt8s, UInt8s, UInt8s]:
    """(labels, pre, post), each [shots, N] uint8, for one trajectory: `probabilities` is its
    [D] float64 |ψ|², `present` its [N] filled sites (None: all). `lost` ([N] bool,
    `noise="hardware"`): the atoms the trajectory lost during the sequence, lost in every one of
    its shots instead of the per-shot loss draw (whose uniforms keep their place)."""
    size = probabilities.shape[-1]
    count = size.bit_length() - 1
    u = uniforms(seed, shots * (1 + 2 * count))
    outcome_u = u[:shots]
    loss_u = u[shots : shots * (1 + count)].reshape(shots, count)
    flip_u = u[shots * (1 + count) :].reshape(shots, count)

    cdf = torch.cumsum(probabilities.detach().to(torch.float64), 0)
    targets = outcome_u.to(cdf.device) * cdf[-1]
    index = torch.searchsorted(cdf, targets, right=True).clamp(max=size - 1).cpu()
    shifts = torch.arange(count - 1, -1, -1, dtype=torch.int64)
    bits = ((index[:, None] >> shifts) & 1).numpy().astype(np.uint8)

    filled = np.ones(count, dtype=bool)
    if present is not None:
        filled = present.detach().cpu().numpy() > 0.5
    pre = np.broadcast_to(filled, (shots, count))
    if lost is None:
        gone = pre & (loss_u.numpy() < readout.loss)
    else:
        gone = pre & lost.detach().cpu().numpy()[None, :]
    flip = flip_u.numpy()
    read = np.where(bits == 1, flip >= readout.false_negative, flip < readout.false_positive)
    seen = pre & ~gone
    labels = np.where(seen & read, RYDBERG, GROUND).astype(np.uint8)
    post = (seen & ~read).astype(np.uint8)
    if readout.samples_only:
        labels = np.where(pre & (post == 0), RYDBERG, GROUND).astype(np.uint8)
    else:
        labels[gone] = LOST
    return labels, pre.astype(np.uint8), post
