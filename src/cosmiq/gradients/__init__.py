"""Gradients of a program's loss, chosen in one place.

    g = cq.gradients.estimate(program, loss_fn, method="spsa", shots=2000, samples=50, seed=1)
    g.value, g.stderr, g.shots

- `estimate`: the selector. "adjoint" and "checkpoint" are exact, through the emulator;
  "spsa" and "finite-diff" sample, as the hardware would have to; "auto" picks the adjoint, or
  SPSA in samples-only mode.
- `spsa` and `finite_diff`: the two sampled estimators, for any function of a flat parameter
  vector (the PennyLane device's shot mode calls `spsa`). No parameter-shift rule: an analog
  block has none.
"""

from cosmiq.gradients._estimate import GradientEstimate, Method, estimate
from cosmiq.gradients._estimators import Jacobian, finite_diff, spsa

__all__ = ["GradientEstimate", "Jacobian", "Method", "estimate", "finite_diff", "spsa"]
