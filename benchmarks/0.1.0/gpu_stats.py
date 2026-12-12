"""GPU benchmark, cosmiq 0.1.0 from PyPI, public API only. One JSON line per result.

Problem (C, D): a register of N atoms (chains at 6 um for N <= 24, grids 2x13 and 3x9 at 5 um),
one global drive: amplitude pwl through 0, then cells-1 random values in [4, 12] rad/us, then 0;
detuning pwl through cells+1 random values in [-10, 10] rad/us; one knot per 4 ns cell (seed 5).
Spec: cosmiq-ref-1 with the window widened to 500 um, min_segment 4 ns and the slew limits lifted
(a benchmark spec, as in the CPU check). Emulator(device="cuda", precision="single") (complex64), everything
else auto. Loss: sum of the odd sites' densities; gradient by loss.backward() to both value
tensors. forward_s: emu.run to the densities; total_s: forward + backward (cuda synchronized).
peak_gb: torch.cuda.max_memory_allocated over the whole call. Refusals recorded verbatim.
E: the same problem, 100 cells, B = 1, no gradient, Emulator(device="cuda") with every option
auto; per substep = (wall - error control) / (cells * n_sub)."""

import json
import os
import statistics
import time
import traceback

import torch

import cosmiq as cq

DEV = torch.device("cuda")
DT = 0.004
data = cq.devices.get("cosmiq-ref-1").model_dump()
data["device"]["id"] = "bench"
data["geometry"]["half_width"] = 500.0
data["geometry"]["half_height"] = 500.0
data["timing"]["min_segment"] = DT
data["analog"]["rydberg_global"]["amplitude"]["slew_max"] = 1e9
data["analog"]["rydberg_global"]["detuning"]["slew_max"] = 1e9
SPEC = cq.devices.DeviceSpec.model_validate(data)
F64 = torch.float64
WANT = set(os.environ.get("SECTIONS", "C,E,D").split(","))  # rerun: one section per fresh process


def emit(**row):
    print(json.dumps(row, default=str), flush=True)


def problem(n, cells, grid, grad=True, seed=5):
    g = torch.Generator().manual_seed(seed)
    sp = 5.0 if grid else 6.0
    xy = [(sp * i, 0.0) for i in range(n)] if grid is None else \
        [(sp * c, sp * r) for r in range(grid[0]) for c in range(grid[1])]
    reg = cq.Register.from_coordinates(xy)
    knots = [round(DT * k, 9) for k in range(cells + 1)]
    amp_in = (4.0 + 8.0 * torch.rand(cells - 1, generator=g, dtype=F64)).requires_grad_(grad)
    det = (20.0 * torch.rand(cells + 1, generator=g, dtype=F64) - 10.0).requires_grad_(grad)
    z = torch.zeros(1, dtype=F64)
    drive = cq.GlobalDrive(cq.pwl(knots, torch.cat([z, amp_in, z])), cq.pwl(knots, det))
    return cq.Schedule.from_drive(reg, drive), (amp_in, det)


def sync():
    torch.cuda.synchronize(DEV)


def info(r):
    e = r.report.engines[0]
    return dict(method=e.method, backend=e.backend, dtype=e.dtype, n_sub=e.n_sub, order=e.order,
                error_estimate=e.error_estimate, certificate=e.certificate,
                gradient_mode=e.gradient_mode, error_control_s=e.estimate_seconds,
                engine_wall_s=e.wall_seconds, engine_peak_gb=(e.peak_memory or 0) / 2**30,
                verified=r.report.verified, notes=list(e.notes))


def refusal(err):
    return dict(error_type=type(err).__name__, code=getattr(err, "code", None), message=str(err),
                tb=traceback.format_exc().splitlines()[-3:])


def grad_run(n, cells, grid, **emu_kw):
    sched, leaves = problem(n, cells, grid)
    emu = cq.Emulator(device=DEV, precision="single", **emu_kw)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEV)
    sync()
    t0 = time.perf_counter()
    r = emu.run(sched, observables=[cq.emulator.density()], spec=SPEC, dt=DT)
    dens = r.expectations["density"][0]
    sync()
    fwd = time.perf_counter() - t0
    loss = dens[1::2].sum()
    loss.backward()
    sync()
    total = time.perf_counter() - t0
    gnorm = float(torch.cat([leaf.grad.flatten() for leaf in leaves]).norm())
    return dict(forward_s=fwd, total_s=total, peak_gb=torch.cuda.max_memory_allocated(DEV) / 2**30,
                grad_norm=gnorm, finite=bool(torch.isfinite(dens).all()), **info(r))


def block_c(n, cells, grid, reps, section, **emu_kw):
    rows = []
    for i in range(reps):
        try:
            row = grad_run(n, cells, grid, **emu_kw)
        except Exception as err:  # noqa: BLE001
            emit(section=section, N=n, cells=cells, grid=grid, emu_kw=emu_kw, run=i, refused=True, **refusal(err))
            torch.cuda.empty_cache()
            return None
        emit(section=section, N=n, cells=cells, grid=grid, emu_kw=emu_kw, run=i, **row)
        rows.append(row)
        torch.cuda.empty_cache()
        if row["total_s"] > 20:
            break
    emit(section=section + "-summary", N=n, cells=cells, grid=grid, emu_kw=emu_kw, runs=len(rows),
         forward_median_s=statistics.median(r["forward_s"] for r in rows),
         total_median_s=statistics.median(r["total_s"] for r in rows),
         peak_gb=max(r["peak_gb"] for r in rows))
    return rows


p = torch.cuda.get_device_properties(0)
emit(section="env", gpu=torch.cuda.get_device_name(0), gpu_mem_gb=p.total_memory / 2**30,
     torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
     cosmiq=cq.__version__, free_gb=torch.cuda.mem_get_info()[0] / 2**30)
try:
    import triton
    emit(section="env", triton=triton.__version__)
except Exception as err:  # noqa: BLE001
    emit(section="env", triton=repr(err))

# warm-up (CUDA context, kernels), not reported
try:
    grad_run(12, 25, None)
    emit(section="warmup", ok=True)
except Exception as err:  # noqa: BLE001
    emit(section="warmup", ok=False, **refusal(err))

# C: exact gradient at scale, complex64, 25 cells
C_SIZES = [(20, None, 3), (22, None, 3), (24, None, 3), (26, (2, 13), 2), (27, (3, 9), 2)]
if "C27" in WANT:
    C_SIZES = [(27, (3, 9), 1)]
for n, grid, reps in (C_SIZES if WANT & {"C", "C27"} else []):
    rows = block_c(n, 25, grid, reps, "C")
    if rows is None and n == 27:
        # default memory budget refused it: one run with max_memory raised (an option the refusal
        # names, not unverified=), labelled as such
        block_c(n, 25, grid, 1, "C-max_memory-raised", max_memory=int(23.0 * 2**30))

# E: forward per substep, B = 1, every option auto
for n in ((20, 22, 24) if "E" in WANT else ()):
    for label, kw in (("auto", {}), ("single", {"precision": "single"})):
        try:
            sched, _ = problem(n, 100, None, grad=False)
            emu = cq.Emulator(device=DEV, **kw)
            times = []
            for i in range(4):
                sync()
                t0 = time.perf_counter()
                with torch.no_grad():
                    r = emu.run(sched, observables=[cq.emulator.density()], spec=SPEC, dt=DT)
                    r.expectations["density"][0].sum().item()
                sync()
                wall = time.perf_counter() - t0
                e = info(r)
                steps = 100 * (e["n_sub"] or 1)
                per = (wall - (e["error_control_s"] or 0.0)) / steps
                times.append(per)
                emit(section="E", N=n, cells=100, option=label, run=i, wall_s=wall, substeps=steps,
                     per_substep_ms=per * 1e3, **e)
            emit(section="E-summary", N=n, option=label, runs=len(times) - 1,
                 per_substep_ms_median_warm=statistics.median(times[1:]) * 1e3)
        except Exception as err:  # noqa: BLE001
            emit(section="E", N=n, option=label, refused=True, **refusal(err))

# D: N = 27, 250 cells
rows = block_c(27, 250, (3, 9), 1, "D") if "D" in WANT else 0
if rows is None:
    block_c(27, 250, (3, 9), 1, "D-max_memory-raised", max_memory=int(23.0 * 2**30))
emit(section="done", sections=sorted(WANT))
