"""Issue #4 diagnosis: the N = 11 density_matrix gradient cell of
tests/emulator/test_density.py::test_the_estimate_bounds_the_measured_peak, run as its PROBE
runs it (OMP 1, the profiler's memory records), with record_shapes and with_stack, and the
allocations live at the peak listed with the op that made each one, its input shapes and the
innermost cosmiq frame. One JSON line on stdout.

    python diag_issue4.py '{"atoms": 11, "cells": 2, "batch": 1, "grad": true, ...}'
"""

import bisect
import json
import os
import sys
import tempfile
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

from cosmiq._errors import Accepted
from cosmiq.emulator import _density, _engine, _memory
from cosmiq.emulator._contracts import Channels, EngineOptions, Problem

cfg = json.loads(sys.argv[1])
torch.set_num_threads(1)
F64 = torch.float64
atoms, cells, batch, grad = cfg["atoms"], cfg["cells"], cfg["batch"], cfg["grad"]
g = torch.Generator().manual_seed(0)
rows = 1 if cfg["shared"] else batch
grid = torch.stack([8.0 * torch.arange(atoms, dtype=F64), torch.zeros(atoms, dtype=F64)], 1)
lost = torch.full((batch, atoms), -1, dtype=torch.int64)
lost[0, 0] = cells // 2
p = Problem(
    dt=0.004,
    omega=(6 * torch.rand(batch, cells, atoms, generator=g, dtype=F64)).requires_grad_(grad),
    phase=torch.zeros(batch, cells, dtype=F64),
    detuning=torch.rand(batch, cells, atoms, generator=g, dtype=F64),
    positions=grid[None] + 0.05 * torch.randn(rows, atoms, 2, generator=g, dtype=F64),
    c6=5420158.53,
    channels=Channels(
        torch.full((atoms,), 0.7, dtype=F64), torch.full((atoms,), 0.3, dtype=F64), lost
    ),
)
options = EngineOptions(method="density_matrix", backend=cfg["backend"])


class Opened(Accepted):
    def hit(self, code, **detail):  # type: ignore[no-untyped-def]
        if code not in self.codes:
            super().hit(code, **detail)


gate = Opened(frozenset(cfg.get("accepted", [])))


def run():  # type: ignore[no-untyped-def]
    e = _engine.evolve(p, options, gate)
    loss = (_density.populations(e.state) * torch.arange(1 << atoms)).sum()
    if grad:
        loss.backward()
    return e


with profile(
    activities=[ProfilerActivity.CPU],
    profile_memory=True,
    record_shapes=True,
    with_stack=os.environ.get("DIAG_STACK", "1") == "1",  # torch 2.5.1's profiler asserts with it
) as prof:
    e = run()
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "trace.json")
    prof.export_chrome_trace(path)
    with open(path) as f:
        events = json.load(f)["traceEvents"]

memory = sorted((x for x in events if x.get("name") == "[memory]"), key=lambda x: x["ts"])
live = top = 0
peak_index = 0
for i, record in enumerate(memory):
    live += record["args"]["Bytes"]
    if live > top:
        top, peak_index = live, i

# Allocations alive at the peak: replay up to it, by address.
alive: dict[object, dict] = {}
for record in memory[: peak_index + 1]:
    a = record["args"]
    if a["Bytes"] > 0:
        alive[a.get("Addr")] = record
    else:
        alive.pop(a.get("Addr"), None)

# Innermost op and cosmiq frame around each allocation (same thread).
spans = defaultdict(list)  # tid -> [(ts, end, name, dims, kind)]
for x in events:
    if x.get("ph") != "X" or "dur" not in x:
        continue
    cat = x.get("cat", "")
    if cat in ("cpu_op", "python_function"):
        spans[x.get("tid")].append(
            (x["ts"], x["ts"] + x["dur"], x["name"], (x.get("args") or {}).get("Input Dims"), cat)
        )
for v in spans.values():
    v.sort()
starts = {tid: [s[0] for s in v] for tid, v in spans.items()}


def where(record: dict) -> dict:
    tid, ts = record.get("tid"), record["ts"]
    v = spans.get(tid, [])
    k = bisect.bisect_right(starts.get(tid, []), ts)
    op = frame = None
    for s in reversed(v[max(0, k - 4000) : k]):
        if s[0] <= ts <= s[1]:
            if s[4] == "cpu_op" and op is None:
                op = (s[2], s[3])
            if s[4] == "python_function" and frame is None and "cosmiq" in s[2]:
                frame = s[2]
        if op is not None and frame is not None:
            break
    return {"op": op[0] if op else None, "dims": op[1] if op else None, "frame": frame}


rows_out = []
for record in alive.values():
    rows_out.append({"bytes": record["args"]["Bytes"], **where(record)})
rows_out.sort(key=lambda r: -r["bytes"])
sizes = dict(shared_positions=cfg["shared"], requires_grad=grad, n_cells=cells)
engine = _memory.estimate(
    atoms,
    batch,
    method="density_matrix",
    backend=cfg["backend"],
    dtype=torch.complex128,
    n_steps=e.info.n_sub,
    **sizes,
)
matrix = 16 << (2 * atoms)
print(
    json.dumps(
        {
            "probe": "issue4-diagnosis",
            "torch": torch.__version__,
            "cfg": cfg,
            "measured": top,
            "engine": engine - _memory.OVERHEAD,
            "gap": top - (engine - _memory.OVERHEAD),
            "rho_row_bytes": matrix,
            "n_sub": e.info.n_sub,
            "live_at_peak": len(rows_out),
            "live_bytes": sum(r["bytes"] for r in rows_out),
            "top_live": rows_out[:60],
            "peak_record": memory[peak_index],
        }
    )
)
