"""The exit model (contracts R6, as amended by A1 and D72).

- **The program:** a 12-atom chain at 6.1 µm, emulated with cosmiq-ref-1's spec, T = 0.32 µs, 9
  `pwl` knots per channel (every 0.04 µs), cells of dt = 0.02 µs (16). Ω: knots 0 and 8 are 0,
  the 7 inner ones are parameters from 0.5 x `amplitude.max`. Δ: all 9 are parameters, from
  -0.25 x to +0.5 x `detuning.max`, linearly.
- **The data:** 64 rows of `torch.randn` (seed 20261110), label `x0 + x1 > 0`; the features x
  0.1 x `detuning.max` are added to Δ knots 3 and 5.
- **The batch:** each step draws `torch.randperm(64)` on the global generator and takes 8 rows.
- **Training:** Python's, NumPy's and torch's global generators seeded with 7 first (D77), then
  density() → Linear(12, 2) → cross-entropy,
  Adam at lr 0.02, `Emulator(precision="double", gradient="adjoint")`,
  `steps(cfg["steps"], state={"program", "head", "opt"}, save_every=100)`; 2 threads.
- **The 7b hooks** (`digest_at_start`, `audit_net`, `hold_commit_at`) are `_hooks`'s; none
  changes the computation. The model runs on the CPU only, here.

The knots are 0.04 µs apart, under cosmiq-ref-1's 0.052 µs minimum segment (R13), so the program
isn't targeted at the device (which would refuse it): it runs with `spec=` (its C6) and `dt=`."""

import random
import time
from typing import Any

import numpy as np
import torch

import cosmiq as cq
from cosmiq.devices import get
from cosmiq.emulator import density
from cosmiq.runtime import log, runtime, steps

from . import _hooks

REF = get("cosmiq-ref-1")
ATOMS, SPACING = 12, 6.1
KNOTS, GAP = 9, 0.04
TIMES = [round(GAP * k, 10) for k in range(KNOTS)]
DT = 0.02
AMPLITUDE = REF.analog.rydberg_global.amplitude.max
DETUNING = REF.analog.rydberg_global.detuning.max
ROWS, BATCH, LR = 64, 8, 0.02
DATA_SEED, INIT_SEED = 20261110, 7
THREADS = 2
SAVE_EVERY = 100


class ExitProgram(cq.AnalogProgram):
    mix: torch.Tensor

    def __init__(self) -> None:
        super().__init__(cq.Register.chain(ATOMS, SPACING))
        self.omega = torch.nn.Parameter(
            torch.full((KNOTS - 2,), 0.5 * AMPLITUDE, dtype=torch.float64)
        )
        self.delta = torch.nn.Parameter(
            torch.linspace(-0.25 * DETUNING, 0.5 * DETUNING, KNOTS, dtype=torch.float64)
        )
        mix = torch.zeros(2, KNOTS, dtype=torch.float64)
        mix[0, 3] = 0.1 * DETUNING
        mix[1, 5] = 0.1 * DETUNING
        self.register_buffer("mix", mix)

    def drive(self, x: torch.Tensor) -> cq.GlobalDrive:
        rows = x.shape[0]
        edge = self.omega.new_zeros(rows, 1)
        omega = torch.cat([edge, self.omega.expand(rows, -1), edge], dim=1)
        delta = self.delta.expand(rows, -1) + x @ self.mix
        return cq.GlobalDrive(cq.pwl(TIMES, omega), cq.pwl(TIMES, delta))


def build() -> tuple[dict[str, object], torch.Tensor, torch.Tensor]:
    """The state (program, head, optimizer) as a run starts it, and the data, after seeding all
    three global generators (D77)."""
    random.seed(INIT_SEED)
    np.random.seed(INIT_SEED)
    torch.manual_seed(INIT_SEED)
    data = torch.Generator().manual_seed(DATA_SEED)
    features = torch.randn(ROWS, 2, generator=data, dtype=torch.float64)
    labels = (features[:, 0] + features[:, 1] > 0).long()
    program = ExitProgram()
    head = torch.nn.Linear(ATOMS, 2, dtype=torch.float64)
    opt = torch.optim.Adam([*program.parameters(), *head.parameters()], lr=LR)
    return {"program": program, "head": head, "opt": opt}, features, labels


@runtime(target="emu:gpu", max_minutes=120, include=["runtime/fixtures"])
def train(cfg: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(THREADS)
    _hooks.hold_commit(cfg)
    state, features, labels = build()
    program, head, opt = state["program"], state["head"], state["opt"]
    assert isinstance(program, ExitProgram)
    assert isinstance(head, torch.nn.Linear)
    assert isinstance(opt, torch.optim.Adam)
    emulator = cq.Emulator(precision="double", gradient="adjoint")
    loop = steps(cfg["steps"], state=state, save_every=SAVE_EVERY)
    _hooks.restored(state)
    loss: torch.Tensor | None = None
    first: int | None = None
    out: dict[str, Any] = {}
    with _hooks.audit(cfg), _hooks.audit_net(cfg, out):
        for step in loop:
            first = step if first is None else first
            _hooks.start_digest(cfg, state, step, first)
            _hooks.body(cfg, step)
            _hooks.probe(cfg, step)
            batch = torch.randperm(ROWS)[:BATCH]
            opt.zero_grad()
            result = emulator.run(
                program(features[batch]), observables=[density()], spec=REF, dt=DT
            )
            loss = torch.nn.functional.cross_entropy(
                head(result.expectations["density"]), labels[batch]
            )
            torch.autograd.backward(loss)
            opt.step()
            log(step=step, loss=loss.item(), clock=time.perf_counter())  # times the steps
            _hooks.end_of_body(cfg, step)
    _hooks.final(cfg, state)
    value = None if loss is None else loss.item()
    hex_value = None if value is None else float(value).hex()
    return {"steps": cfg["steps"], "loss": value, "hex": hex_value, **out}
