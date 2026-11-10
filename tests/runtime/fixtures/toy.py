"""A fast stand-in for the exit model, for the runtime's mechanics tests (seconds, not minutes).

It draws from every global generator (Python's, NumPy's legacy, torch's) each step, as well as
from a torch and a numpy Generator of its own, and its state holds every kind `state=` takes, so
a resume that restores anything wrongly shows in its final state. Its cfg takes R6's hooks
(`_hooks`), `save_every`, and the behaviours the E5-L tests need."""

import os
import random
import sys
from typing import Any

import numpy as np
import torch

import cosmiq as cq
from cosmiq.runtime import Stopped, log, runtime, steps

from . import _hooks


def build() -> dict[str, object]:
    """The state as a run starts it (the global generators seeded first)."""
    torch.manual_seed(7)
    random.seed(7)
    np.random.seed(7)
    head = torch.nn.Linear(2, 2, dtype=torch.float64)
    opt = torch.optim.Adam(head.parameters(), lr=0.02)
    return {
        "head": head,
        "opt": opt,
        "schedule": torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5),
        "gen": torch.Generator().manual_seed(3),
        "npgen": np.random.default_rng(5),
        "history": [],
        "extra": {"seen": [], "nan": float("nan"), "big": 2**60, "pair": (1, -0.0)},
        "buffer": torch.zeros(3, dtype=torch.float32),
        "counts": np.zeros(2, dtype=np.int64),
    }


@runtime(target="emu:gpu", max_minutes=10, include=["runtime/fixtures"])
def train(cfg: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    _hooks.point(cfg, "before_steps")
    if cfg.get("nested_local"):
        train.local({"steps": 1})
    if cfg.get("remote_session"):
        cq.remote.session("emu:gpu", max_minutes=1)
    if cfg.get("raise"):
        raise ValueError("the toy was asked to fail")
    if cfg.get("env"):
        first = sys.path[0]
        return {"env": sorted(os.environ), "path": first, "count": sys.path.count(first)}
    data = torch.randn(
        64, 2, generator=torch.Generator().manual_seed(20261110), dtype=torch.float64
    )
    labels = (data[:, 0] + data[:, 1] > 0).long()
    state = build()
    head, opt, schedule = state["head"], state["opt"], state["schedule"]
    history, extra, buffer, counts = (
        state["history"],
        state["extra"],
        state["buffer"],
        state["counts"],
    )
    assert isinstance(head, torch.nn.Linear)
    assert isinstance(opt, torch.optim.Adam)
    assert isinstance(schedule, torch.optim.lr_scheduler.StepLR)
    assert isinstance(history, list)
    assert isinstance(extra, dict)
    assert isinstance(buffer, torch.Tensor)
    assert isinstance(counts, np.ndarray)
    loop = steps(cfg["steps"], state=state, save_every=cfg.get("save_every", 5))
    if cfg.get("steps_twice"):
        steps(1, state=state, save_every=1)
    _hooks.restored(state)
    loss: torch.Tensor | None = None
    try:
        with _hooks.audit(cfg):
            for step in loop:
                _hooks.body(cfg, step)
                _hooks.probe(cfg, step)
                _hooks.bypass(cfg, step)
                generator, npgen = state["gen"], state["npgen"]
                assert isinstance(generator, torch.Generator)
                assert isinstance(npgen, np.random.Generator)
                batch = torch.randperm(64)[:8]
                jitter = 1e-3 * (
                    random.random()  # noqa: S311 (a test's draw)
                    + np.random.random()
                    + torch.rand(1, generator=generator).item()
                    + npgen.random()
                )
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(head(data[batch] + jitter), labels[batch])
                torch.autograd.backward(loss)
                opt.step()
                schedule.step()
                extra["seen"].append(int(batch[0]))
                buffer.add_(1.0)
                counts += 1
                history.append(loss.item())
                log(step=step, loss=loss.item())
                _hooks.end_of_body(cfg, step)
    except Stopped:
        if not cfg.get("swallow"):
            raise
    _hooks.point(cfg, "after_steps")
    _hooks.final(cfg, state)
    if cfg.get("bad_result"):
        return {"loss": float("nan")}
    value = None if loss is None else loss.item()
    return {"steps": cfg["steps"], "loss": value, "history": len(history)}
