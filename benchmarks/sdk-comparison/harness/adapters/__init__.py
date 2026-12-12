"""One module per SDK. Each module defines:

  NAME                     the SDK's row name
  DEVICES                  the devices it genuinely supports ("cpu", "cuda")
  PACKAGES                 the distributions whose versions go in every row
  ladders(device, purpose) [(variant, [settings, ...])]: settings loosest (fastest) first;
                           purpose is "forward" or "grad"
  default_settings(device) the SDK's own defaults on its fast path (T10)
  Runner(problem, settings, device)
      .forward(problem) -> [N] densities (same structure, possibly other values)
      .forward_batch(problems) -> [B, N]   (BATCH_METHOD says how)
      .value_and_grad(problem) -> (loss, grad over problem.theta())  or None -> central FD
      .reset_peak(), .gpu_peak_gib()
      .info() -> dict of what the run reported about itself (engine, solver ...)
The worker owns timing, accuracy and rows; adapters only run the SDK.
"""

import importlib

SDKS = ("cosmiq", "scipy", "bloqade", "braket", "pulser", "pennylane")


def load(name: str):
    return importlib.import_module(f"adapters.{name}_a")


class BaseRunner:
    BATCH_METHOD = "python loop over the parameter sets"
    GRAD_METHOD = "central finite differences"

    def forward(self, problem):  # pragma: no cover - abstract
        raise NotImplementedError

    def forward_batch(self, problems):
        import numpy as np

        return np.stack([np.asarray(self.forward(p), float) for p in problems])

    def value_and_grad(self, problem):
        return None

    def reset_peak(self):
        pass

    def gpu_peak_gib(self):
        return None

    def info(self) -> dict:
        return {}
