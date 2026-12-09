"""The GPU memory probe: one exact gradient on one CUDA card, its peak memory and its time.
One fresh process per run, one JSON line each on stdout. The cosmiq under test is whatever
`import cosmiq` finds; every row records its version and file (run_gpu.sh installs 0.1.0 and
0.1.1 from PyPI in two venvs).

The program is the one in ../../0.1.0/gpu_stats.py, with the same device spec: a register of N
atoms (2x13 for 26, 3x9 for 27, 4x7 for 28, at 5 um), one global drive, amplitude pwl through 0, cells - 1
random values in [4, 12] rad/us, then 0; detuning pwl through cells + 1 random values in
[-10, 10]; one knot per 4 ns cell (seed 5). Emulator(device="cuda", precision="single"), the
rest auto. Loss: the odd sites' densities summed, backward to both value tensors.

    python gpu_a1.py grad '{"n": 27, "cells": 25, "grid": [3, 9], "grad": true, "save": "x.pt"}'
    python gpu_a1.py oracle <repo>/tests   # N = 10 on CUDA against 0.1.0's readout (test_observables)
    python gpu_a1.py pairs '{"n": 27}'   # the bit blocks' time at N = 27, forward and backward
"""

import json
import sys
import time
import traceback

import torch

import cosmiq as cq

DEV = torch.device("cuda")
DT = 0.004
F64 = torch.float64
data = cq.devices.get("cosmiq-ref-1").model_dump()
data["device"]["id"] = "bench"
data["geometry"]["half_width"] = 500.0
data["geometry"]["half_height"] = 500.0
data["timing"]["min_segment"] = DT
data["analog"]["rydberg_global"]["amplitude"]["slew_max"] = 1e9
data["analog"]["rydberg_global"]["detuning"]["slew_max"] = 1e9
SPEC = cq.devices.DeviceSpec.model_validate(data)


def emit(**row: object) -> None:
    print(json.dumps(row, default=str), flush=True)


def env() -> dict:
    p = torch.cuda.get_device_properties(0)
    return dict(
        gpu=torch.cuda.get_device_name(0),
        gpu_mem_gib=p.total_memory / 2**30,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cosmiq=cq.__version__,
        cosmiq_file=cq.__file__,
    )


def problem(n: int, cells: int, grid: list[int] | None, grad: bool, seed: int = 5):
    g = torch.Generator().manual_seed(seed)
    sp = 5.0 if grid else 6.0
    xy = (
        [(sp * i, 0.0) for i in range(n)]
        if grid is None
        else [(sp * c, sp * r) for r in range(grid[0]) for c in range(grid[1])]
    )
    reg = cq.Register.from_coordinates(xy)
    knots = [round(DT * k, 9) for k in range(cells + 1)]
    amp_in = (4.0 + 8.0 * torch.rand(cells - 1, generator=g, dtype=F64)).requires_grad_(grad)
    det = (20.0 * torch.rand(cells + 1, generator=g, dtype=F64) - 10.0).requires_grad_(grad)
    z = torch.zeros(1, dtype=F64)
    drive = cq.GlobalDrive(cq.pwl(knots, torch.cat([z, amp_in, z])), cq.pwl(knots, det))
    return cq.Schedule.from_drive(reg, drive), (amp_in, det)


def counted() -> dict:
    """Wraps the private Emulator._chunk (0.1.1 only) to record the front end's whole estimate."""
    from cosmiq.emulator import _api, _engine

    seen: dict = {}
    chunk = _api.Emulator._chunk
    if "table" not in chunk.__code__.co_varnames:  # 0.1.0: no table argument
        return seen

    def wrapped(self, n_atoms, total, n_cells, shared, grad, device, extra, kept, options, gate,
                table=0):
        engine = _engine.memory_estimate(
            n_atoms, total, shared_positions=shared, requires_grad=grad, options=options,
            device=device, n_cells=n_cells, gate=gate,
        )
        seen.update(engine=engine, extra=extra, kept=kept, total=total,
                    estimate=engine + total * extra + kept)
        return chunk(self, n_atoms, total, n_cells, shared, grad, device, extra, kept, options,
                     gate, table)

    _api.Emulator._chunk = wrapped
    return seen


def grad_run(cfg: dict) -> None:
    from cosmiq.emulator import _memory

    seen = counted()
    n, cells, grid, grad = cfg["n"], cfg["cells"], cfg.get("grid"), cfg.get("grad", True)
    # warm-up (CUDA context, kernels), not reported
    sched, _ = problem(12, 25, None, True)
    w = cq.Emulator(device=DEV, precision="single").run(
        sched, observables=[cq.emulator.density()], spec=SPEC, dt=DT
    )
    w.expectations["density"].sum().backward()
    del w, sched
    seen.clear()
    sched, leaves = problem(n, cells, grid, grad)
    emu = cq.Emulator(device=DEV, precision="single")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(DEV)
    torch.cuda.reset_peak_memory_stats(DEV)
    t0 = time.perf_counter()
    row: dict = dict(cfg=cfg, **env())
    try:
        context = torch.enable_grad() if grad else torch.no_grad()
        with context:
            r = emu.run(sched, observables=[cq.emulator.density()], spec=SPEC, dt=DT)
            dens = r.expectations["density"][0]
            torch.cuda.synchronize()
            fwd = time.perf_counter() - t0
            if grad:
                dens[1::2].sum().backward()
            torch.cuda.synchronize()
        total = time.perf_counter() - t0
        e = r.report.engines[0]
        row.update(
            status="ok",
            forward_s=fwd,
            total_s=total,
            peak_bytes=torch.cuda.max_memory_allocated(DEV),
            base_bytes=base,
            density_finite=bool(torch.isfinite(dens).all()),
            method=e.method,
            backend=e.backend,
            dtype=e.dtype,
            n_sub=e.n_sub,
            order=e.order,
            error_estimate=e.error_estimate,
            certificate=e.certificate,
            gradient_mode=e.gradient_mode,
            verified=r.report.verified,
            chunks=r.report.chunks,
            notes=list(r.report.notes) + list(e.notes),
        )
        if grad:
            gs = [leaf.grad.detach().cpu() for leaf in leaves]
            row.update(grad_norm=float(torch.cat(gs).norm()),
                       grad_finite=all(bool(torch.isfinite(x).all()) for x in gs))
            if cfg.get("save"):
                torch.save(gs, cfg["save"])
            if cfg.get("against"):
                ref = torch.load(cfg["against"])
                rel = [float((a - b).norm() / b.norm()) for a, b in zip(gs, ref, strict=True)]
                row.update(grad_rel_diff=rel, grad_bitwise=[bool(torch.equal(a, b))
                                                            for a, b in zip(gs, ref, strict=True)])
    except Exception as err:  # noqa: BLE001
        row.update(
            status="refused" if getattr(err, "code", None) else "error",
            error_type=type(err).__name__,
            code=getattr(err, "code", None),
            message=str(err),
            tb=traceback.format_exc().splitlines()[-4:],
            peak_bytes=torch.cuda.max_memory_allocated(DEV),
            seconds=time.perf_counter() - t0,
        )
    if seen:
        row.update(estimate_bytes=seen.get("estimate"), engine_bytes=seen.get("engine"),
                   extra_bytes=seen.get("extra"), kept_bytes=seen.get("kept"),
                   overhead_bytes=_memory.OVERHEAD)
        if row.get("status") == "ok" and seen.get("estimate"):
            row.update(estimate_bounds_peak=row["peak_bytes"] <= seen["estimate"])
    emit(**row)


def oracle() -> None:
    sys.path.insert(0, sys.argv[2] if len(sys.argv) > 2 else "tests")
    from emulator.test_observables import compare

    for rows in (1, 3):
        for masked in (False, True):
            for spam in ("off", "on", "grad"):
                out = compare(10, rows, masked, spam, device=DEV)
                emit(probe="oracle-cuda", n=10, rows=rows, masked=masked, spam=spam,
                     results=[dict(what=a, bitwise=b, rel_l2=c) for a, b, c in out], **env())


def pairs(cfg: dict) -> None:
    from cosmiq.emulator._observables import Readout

    n = cfg["n"]
    g = torch.Generator(device=DEV).manual_seed(1)
    p = torch.rand(1, 2**n, generator=g, dtype=F64, device=DEV)
    p /= p.sum()
    w = torch.randn(1, n, n, dtype=F64, device=DEV)
    out = []
    for _ in range(2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            Readout(p, n).raw_pairs.sum().item()
        torch.cuda.synchronize()
        fwd = time.perf_counter() - t0
        leaf = p.clone().requires_grad_(True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        (Readout(leaf, n).raw_pairs * w).sum().backward()
        torch.cuda.synchronize()
        out.append(dict(forward_s=fwd, forward_backward_s=time.perf_counter() - t0))
        del leaf
    emit(probe="pairs-time", n=n, runs=out, peak_bytes=torch.cuda.max_memory_allocated(DEV),
         **env())


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "grad":
        grad_run(json.loads(sys.argv[2]))
    elif what == "oracle":
        oracle()
    elif what == "pairs":
        pairs(json.loads(sys.argv[2]))
