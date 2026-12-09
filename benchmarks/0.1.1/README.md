# Benchmarks: cosmiq 0.1.1

The raw records behind cosmiq 0.1.1's evidence
([evidence/emulator-evidence.md](../../evidence/emulator-evidence.md#cosmiq-011)), measured on
8 December 2026 on rented Linux machines. Each pass rule was written before its run. Every
number in the evidence is copied from a row here, unrounded.

## What is here

| Folder | What it holds | Machine |
| --- | --- | --- |
| `data/a1-cpu/` | Issue #4: what is live at the density matrix's gradient peak (`diag-base-*.jsonl`, on 0.1.0's code) and the estimate against the peak on every torch (`issue4-*.jsonl`); the readout's memory at 18 and 20 atoms (`readout-peaks-cpu-torch2.15.jsonl`); the readout's speed at 20 atoms under load (`pairs-speed-n20.jsonl`) | AMD EPYC, torch 2.5.1, 2.8.0, 2.14.1 and 2.15.0 (CPU) |
| `data/a1-gpu/` | 26, 27 and 28 atoms with a gradient on one GPU, 0.1.0 against 0.1.1's readout; the readout against 0.1.0's at 10 atoms on CUDA | NVIDIA RTX 3090, torch 2.15.0 (CUDA 13.2) |
| `data/a2-cpu/` | The gradient against a continuous pulse (`diag.jsonl`); import times (`imports.jsonl`); small programs' run times at 1 and 15 threads (`overhead.jsonl`) | AMD EPYC 7302, torch 2.15.0 and 2.5.1 (CPU) |
| `data/gate-cpu/` | The release gate's records on the merged code: the memory probes of every torch, the quiet speed re-measure against 0.1.0; the 13-atom density-matrix checks (`dm13-*.json`); the gate's log and package lists | AMD EPYC 7402 (a 15-CPU share), torch 2.5.1, 2.8.0, 2.14.1 and 2.15.0 (CPU) |
| `data/gate-gpu/` | The release gate's GPU runs on the merged code: 27 atoms, single precision's warning (§5a), the CUDA readout against 0.1.0's | NVIDIA RTX 3090, driver 595.91.07, torch 2.15.0 (CUDA 13.2) |

Each row records the torch version and the file cosmiq was imported from. The scripts that wrote
them are in [`scripts/`](scripts/).

## Run it yourself: the GPU memory probe

The 26- and 27-atom rows behind the memory chart on
[identityoperator.com/cosmiq](https://identityoperator.com/en/cosmiq) come from
`scripts/gpu_a1.py`. On Linux with an NVIDIA GPU and Python 3.12:

```bash
git clone https://github.com/Identity-Operator/cosmiq.git
cd cosmiq/benchmarks/0.1.1/scripts
bash run_gpu.sh
```

`run_gpu.sh` builds two venvs, one with cosmiq 0.1.0 and one with cosmiq 0.1.1, both from PyPI
with torch 2.15.0 (`requirements-gpu.txt`). It checks each wheel's sha256 before it installs it,
then runs one fresh process per row and appends the rows to `out/gpu.jsonl`:

| Atoms | Layout | cosmiq | Gradient | Published row |
| --- | --- | --- | --- | --- |
| 26 | 2 × 13 grid | 0.1.0, then 0.1.1 (its gradient compared with 0.1.0's) | yes | `data/a1-gpu/` |
| 27 | 3 × 9 grid | 0.1.1 | yes, and no | `data/gate-gpu/gpu.jsonl` and `data/a1-gpu/` |
| 28 | 4 × 7 grid | 0.1.1 | yes | `data/a1-gpu/` |
| 27 | 3 × 9 grid | 0.1.0 | yes | none here; 0.1.0's own 27-atom run is `../0.1.0/data/gpu/gpu-rerun-C27.jsonl` |

`bash run_gpu.sh 27` runs only 0.1.1 at 27 atoms.

What each row measures:

- **The program:** 25 random 4 ns cells (seed 5) on one global drive, in single precision
  (`cq.Emulator(device="cuda", precision="single")`), the same program as
  [`../0.1.0/gpu_stats.py`](../0.1.0/gpu_stats.py).
- **The loss and gradient:** the sum of the odd atoms' Rydberg densities, then `loss.backward()`
  to every pulse value.
- **Before the measured run:** one warm-up at 12 atoms, not reported.
- **`peak_bytes`:** `torch.cuda.max_memory_allocated` over the run and its backward pass.
- **`total_s`:** the forward run and the backward pass together.
- **The estimate:** on 0.1.1, the row also holds cosmiq's own memory estimate for the run
  (`estimate_bytes`) and whether it bounds the measured peak.

The page's values are the published rows: 4.83 GB in 16.4 s at 26 atoms, and 9.66 GB in 36.4 s
at 27 atoms (10⁹ bytes to a GB). The 26-atom row was measured on the 0.1.1 code before its version
number was set, so its `cosmiq` field reads 0.1.0 and its `cosmiq_file` is that tree's. The
27-atom row in `data/gate-gpu/` is the release gate's run on the merged code. Times depend on the
machine; the peaks should come out the same on a 24 GB card.

## The other scripts

Run them from `scripts/` with Python 3.12, in a venv with cosmiq 0.1.1 and the torch the row
names. Where a command compares two versions, `<src>` is a folder holding that version's
`cosmiq` package (for example `src/` of a checkout at its tag). `diag_issue4.py`,
`speed_pairs.py`, `quiet_speed.py` and `gpu_a1.py`'s estimate read cosmiq's private modules to
measure them; they change nothing in cosmiq.

| Rows | Script and command |
| --- | --- |
| `data/gate-gpu/gpu_5a.jsonl` | `python gpu_5a.py --out gpu_5a.jsonl` (CUDA) |
| `data/a1-gpu/` (`oracle-cuda`, `pairs-time`) | `python gpu_a1.py oracle ../../../tests`; `python gpu_a1.py pairs '{"n": 27}'` (CUDA) |
| `data/a1-cpu/diag-base-*.jsonl` | `python diag_issue4.py '{"atoms": 11, "cells": 2, "batch": 1, "grad": true, "shared": true, "backend": "torch-kron", "accepted": ["DM_GRAD_SIZE"]}'` with cosmiq 0.1.0 and `OMP_NUM_THREADS=1`, once per torch |
| `data/a1-cpu/pairs-speed-n20.jsonl` | `OMP_NUM_THREADS=4 taskset -c 0-3 python speed_pairs.py '{"n": 20, "rows": 1, "threads": 4}'`, with 0.1.0 and with 0.1.1, alternating |
| `data/gate-cpu/quiet-speed.jsonl` | `python quiet_speed.py <0.1.0 src> <0.1.1 src> quiet-speed.jsonl` |
| `data/gate-cpu/dm13-*.json` | `python dm13.py ../../../tests [seed]` |
| `data/a2-cpu/diag.jsonl` | `python diag_grad.py --out diag.jsonl --threads 6 --procs 6` (needs SciPy) |
| `data/a2-cpu/imports.jsonl` | `python imports.py --label torch2.15 --reps 8 --variant 0.1.0=<src> --variant 0.1.1=<src> --out imports.jsonl --rawdir raw` |
| `data/a2-cpu/overhead.jsonl` | `python overhead.py --out overhead.jsonl` |

The rows written by the test suite come from a checkout of the `v0.1.1` tag. Run
`ci/setup.sh 3.12` there, install the torch the row names, and use `.venv/bin/python` for
`python`:

| Rows | Command, from the repository's root |
| --- | --- |
| `data/a1-cpu/issue4-*.jsonl`, `data/gate-cpu/exitm-*.jsonl` | `COSMIQ_EXIT_M=0 COSMIQ_EXIT_M_OUT=issue4.jsonl OMP_NUM_THREADS=1 python -m pytest "tests/emulator/test_density.py::test_the_estimate_bounds_the_measured_peak"` (`COSMIQ_EXIT_M=1` adds the 13-atom cells, about 6.4 GB) |
| `data/a1-cpu/readout-peaks-*.jsonl`, `data/gate-cpu/readout-peaks-main.jsonl` | `COSMIQ_EXIT_M=0 COSMIQ_READOUT_PEAKS_OUT=readout-peaks.jsonl python -m pytest tests/emulator/test_memory.py` |

## Limits

- Nothing here was measured on a real quantum computer.
- The 27- and 28-atom rows are one program (a 3 × 9 and a 4 × 7 grid, 25 random 4 ns cells,
  seed 5) in single precision on one 24 GB card. Other programs at those sizes are governed by
  the memory check, and not claimed.
- The continuous-pulse comparison ran at 4 atoms (3 and 10 parameters); the 8-atom run was
  stopped before it finished, so 8 atoms is not measured.
