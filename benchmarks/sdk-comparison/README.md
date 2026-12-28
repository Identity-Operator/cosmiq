# Benchmarks: cosmiq 0.1.0 next to five other simulators

The scripts and raw rows behind the cross-SDK charts on
[identityoperator.com/cosmiq](https://identityoperator.com/en/cosmiq). They were measured on
8 and 9 December 2026 with cosmiq 0.1.0 installed from PyPI (wheel sha256
`a12d5d08f611433a1b2dbbc0c6050969cc02ef2d5726d86239530b430c4b488f`).

Every SDK solves the same Rydberg problems, and each one is set only as tight as it needs to be to
meet one shared accuracy target. The SDKs:

| Name here | What runs | On |
| --- | --- | --- |
| cosmiq | `cq.Emulator`, public API | CPU and GPU |
| SciPy | `scipy.integrate.solve_ivp` (DOP853) on the full state vector: a plain baseline | CPU |
| Bloqade | bloqade-analog's Python emulator (`bloqade.python()`) | CPU |
| Braket | Amazon Braket's local AHS simulator (`LocalSimulator("braket_ahs")`) | CPU |
| Pulser | Pulser with pulser-simulation's `QutipBackendV2` | CPU |
| PennyLane | `qml.pulse` on `default.qubit`, with JAX, under `jax.jit` | CPU and GPU |

Only cosmiq and PennyLane have a GPU path in these packages, so the GPU tests compare those two.

## Run it yourself

On a Linux x86_64 machine with Python 3.12:

```bash
git clone https://github.com/Identity-Operator/cosmiq.git
cd cosmiq/benchmarks/sdk-comparison
bash setup.sh cpu
venvs/scipy/bin/python t7_grad.py --device cpu --n 8 --P 3,10,30
```

This is the gradient test (T7 + T8) at 8 atoms. `setup.sh` builds one venv per SDK under `venvs/`
from the exact pins in `requirements/`, and checks the cosmiq wheel's sha256 first. PyTorch's
default Linux wheel brings its CUDA libraries, so the download is large. The rows go to
`out/t7.jsonl`, one JSON object per line. Times depend on the machine; the accuracy columns should
come out the same. Every other test is under [All the commands](#all-the-commands).

## The problem

Every test uses the same model:

- **Hamiltonian:** H(t) = Σᵢ Ω(t)/2 Xᵢ − Σᵢ Δ(t) nᵢ + Σᵢ<ⱼ C₆/rᵢⱼ⁶ nᵢnⱼ, with phase 0 and
  C₆ = 2π × 862690 rad/µs·µm⁶ (⁸⁷Rb, 70S).
- **Atoms:** a chain 5.5 µm apart, all starting in the ground state.
- **Output:** each atom's Rydberg density ⟨nᵢ⟩ at the end of the pulse.
- **Pulses:** Ω(t) and Δ(t) are piecewise linear, and every knot sits on a 10 ns grid.

There are two pulses (`harness/problems.py`):

| Problem | Used by | Definition |
| --- | --- | --- |
| The 3 µs sweep (P-a) | T1/T2, T3, T5 | Ω rises 0 → 2π × 2.5 MHz in 0.25 µs, holds, and falls to 0 in the last 0.25 µs. Δ holds at −2π × 10 MHz for 0.25 µs, goes linearly to +2π × 10 MHz at 2.75 µs, then holds |
| knots(N, P) | T7 + T8 | 2 µs. Ω as in the sweep. Δ runs through P knots evenly spaced in time, with values on the line −2π × 10 → +2π × 10 MHz. The P knot values are the parameters |

Each adapter converts these canonical units (µs, µm, rad/µs) into its SDK's own units, and its
docstring says how (`harness/adapters/`).

## The tests

| Test | Script | What it measures |
| --- | --- | --- |
| T1 (CPU), T2 (GPU) | `t1_tta.py` | **Time to accuracy** on the 3 µs sweep: the warm time of one run at the loosest setting that meets the target, size by size |
| T3 | `t3_budget.py` | **Reach in a time budget:** the largest number of atoms whose single first run (in a fresh process) finishes within 60 s, at the settings T1/T2 selected |
| T5 | `t5_batch.py` | **Batches:** B parameter sets of the 3 µs sweep in one call (row 0 is the sweep; the others vary its three values by up to ±10 %). The time per parameter set, for B = 1, 8 and 64. cosmiq uses its batch axis, PennyLane `jax.vmap`, and the others a Python loop |
| T7 + T8 | `t7_grad.py` | **Gradient cost** (T7) and **gradient error** (T8): the gradient of the mean density with respect to the P detuning knots, for P = 3, 10 and 30 |

How each SDK takes a gradient in T7:

- **cosmiq:** its adjoint method (`gradient="auto"`, then `loss.backward()`).
- **PennyLane:** `jax.value_and_grad` through its ODE solver, jitted.
- **SciPy, Bloqade, Braket, Pulser:** central finite differences with a step of 10⁻² rad/µs, which
  takes 2P + 1 forward runs. These SDKs have no gradient of their own for this problem.

Before each gradient, the SDK's forward run is calibrated to the accuracy target, so every
gradient is taken at a setting that meets it. Only variants that can take a gradient are walked
there, so cosmiq's Krylov variant is left out of T7.

## The accuracy rule

- **The target:** every atom's final Rydberg density is within **10⁻⁵** of the reference. The
  error in each row (`max_err`) is the largest difference over the atoms.
- **The reference, up to 16 atoms:** SciPy DOP853 at rtol 10⁻⁸ and atol 10⁻¹⁰. For the 3 µs sweep
  this is `data/ref_pa_scipy.json`, the same values as `../0.1.0/results/numpy.json`. Set
  `BENCH_REF_RECOMPUTE=1` to compute them again.
- **The reference at 18 atoms:** cosmiq itself, in double precision at 0.5 ns steps and tol 10⁻⁹.
  At 12 atoms it differs from the SciPy reference by 3.4 × 10⁻⁷
  (`results/gpu-3090-a/refs/crosscheck.jsonl`). Each row's `ref` field names the reference it used.
- **The gradient reference (T8):** central differences with a step of 10⁻³ rad/µs on SciPy DOP853
  at rtol 10⁻¹² and atol 10⁻¹³. Each gradient row records its error against it
  (`grad_rel_l2_err`, `grad_max_abs_err`). T8 reports the error; it is not a pass rule.
- **T5:** the accuracy is checked on row 0 of each batch, the one parameter set with a reference.

## How each SDK runs

Each SDK runs on its own fastest documented path, and walks its own ladder of settings from the
loosest to the tightest. It stops at the first setting that meets the target. Where an SDK has
more than one variant, each variant is walked, and the one with the shortest time is selected;
the others stay in the rows. At the next size, each variant starts from the setting that passed
at the previous size, because errors grow with the number of atoms. Looser settings are not tried
again.

| SDK | Variants | Ladder, loosest first |
| --- | --- | --- |
| cosmiq, CPU | split, double precision; Krylov, double precision (forward runs only) | (step, tol) = (10 ns, 10⁻⁵), (5 ns, 10⁻⁵), (2 ns, 10⁻⁵), (2 ns, 10⁻⁶), (1 ns, 10⁻⁶), (0.5 ns, 10⁻⁷) |
| cosmiq, GPU | split, single precision; split, double precision | single: (10 ns, 10⁻⁵), (5 ns, 10⁻⁵), (2 ns, 10⁻⁵), (1 ns, 10⁻⁵), (2 ns, 2 × 10⁻⁶), (1 ns, 2 × 10⁻⁶); double: as on the CPU |
| SciPy | DOP853 | rtol 10⁻⁵, 3 × 10⁻⁶, 10⁻⁶, 3 × 10⁻⁷, 10⁻⁷, 10⁻⁸, 10⁻⁹, with atol = rtol/100 |
| Bloqade | Python waveform codegen, dop853 at its default rtol 10⁻¹⁴ | atol 10⁻⁷ (its default), 3 × 10⁻⁸, 10⁻⁸, 3 × 10⁻⁹, 10⁻⁹, 3 × 10⁻¹⁰ |
| Braket | its solver at default tolerances; with `BENCH_BRAKET_TOL=1`, also its solver at rtol 10⁻¹⁰ and atol 10⁻¹² (`zvode-tight`) | steps 250, 500, 1000 (its default), 2000, 4000, 8000, 16000, 32000; `zvode-tight` from 1000 steps |
| Pulser | `qutip.sesolve` | max_step 10 ns at QuTiP's default tolerances; Pulser's default max_step; then atol/rtol 10⁻¹⁰/10⁻⁸, 10⁻¹²/10⁻¹⁰, 10⁻¹³/10⁻¹² |
| PennyLane | sparse (its default here), dense | atol = rtol 10⁻⁶, 10⁻⁷, 1.4 × 10⁻⁸ (its default), 3 × 10⁻⁹, 10⁻⁹, 10⁻¹⁰ |

More about the paths:

- **cosmiq** runs values-only (`gradient="none"`) for forward runs. Its device is a benchmark copy
  of `cosmiq-ref-1` with C₆ set to the shared value and the window, step and slew limits widened,
  so that no value of the shared problem is rounded or refused. Every changed field is listed in
  `SPEC_CHANGES` in `harness/adapters/cosmiq_a.py`.
- **Bloqade** uses `waveform_runtime="python"`. Its default, `"interpret"`, uses exact decimal
  arithmetic and took 2.2 times as long in an earlier test.
- **Braket**: above 1000 configurations (10 atoms or more), its local simulator integrates each of
  its `steps` intervals with SciPy's `zvode`, restarted at every interval at its default
  rtol 10⁻⁶ and atol 10⁻⁸. At 12 atoms, its error stayed above 10⁻⁵ at every step count tried, and
  grew with the step count. `atol` and `rtol` are public arguments of its `run()`, and
  the `zvode-tight` variant passes them. The 12-atom Braket rows behind the batch test use it.
- **Pulser** fixes C₆ by the device's Rydberg level, so the adapter scales the positions by
  (C₆,Pulser / C₆)^(1/6), which gives exactly the shared interaction. Its waveforms are the shared
  piecewise-linear functions sampled at every nanosecond.
- **PennyLane** takes Ω/2π and Δ/2π in MHz. The whole QNode is wrapped in `jax.jit`, batches use
  `jax.vmap` and gradients `jax.value_and_grad`. It builds every Hamiltonian term as a dense
  2ᴺ × 2ᴺ matrix, also on the sparse path, so the harness doesn't start a size where one such
  matrix is over half the device's memory (`BENCH_PL_NO_GUARD=1` turns that off).

## Timing, threads and memory

- **Timing:** one first call with the setting (excluded: it includes JIT compilation, code
  generation and caches), then 5 warm runs if the first call took under 2 s, 3 if under 30 s, and
  1 otherwise. The number reported is the median of the warm runs (`warm_median_s`).
- **Threads:** every process is pinned with `taskset` to the same T cores. It also gets
  `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMBA_NUM_THREADS` = T, and
  cosmiq gets `torch.set_num_threads(T)`. Several of the tools run single-threaded code and use
  fewer. Set T with `BENCH_T`; the default is every usable core.
- **One program at a time:** the driver runs one worker process at a time, each in its SDK's own
  venv, and each measurement in a fresh process with a time cap. A process killed at its cap
  leaves a `timeout` row.
- **Memory:** `peak_rss_gib` is the process's peak resident memory over its whole life.
  `gpu_peak_gib` is the framework allocator's peak (`torch.cuda.max_memory_allocated` for
  cosmiq; JAX's `peak_bytes_in_use` for PennyLane, which has no reset, so it covers the whole
  process). See `harness/measure.py`.

## Machines and versions

All four machines were rented Linux machines.

| Name | Processor | Threads used (T) | Memory | GPU | Dates |
| --- | --- | --- | --- | --- | --- |
| CPU A | AMD Ryzen 9 3950X (16 cores, 32 threads) | 15 | 125.7 GiB | none used (`CUDA_VISIBLE_DEVICES=""`) | 8 Dec 2026 |
| CPU B | AMD Ryzen 9 5900XT (16 cores, 32 threads) | 15 | 62.7 GiB (60.2 GiB container limit) | none used (`CUDA_VISIBLE_DEVICES=""`) | 9 Dec 2026 |
| GPU A | AMD Ryzen 5 3600 host | 11 | 31.3 GiB | NVIDIA GeForce RTX 3090, 24 GB, driver 595.91.07 | 8 Dec 2026 |
| GPU B | Intel Xeon E5-2680 v4 host | 13 | 62.6 GiB (42.5 GiB container limit) | NVIDIA GeForce RTX 3090, 24 GB, driver 610.57.04 | 9 Dec 2026 |

Every row records its machine (`hw`), the thread count and the load average when it started.

Every venv on every machine had exactly the versions in `requirements/` (Python 3.12):

| SDK | Versions |
| --- | --- |
| cosmiq | cosmiq 0.1.0, torch 2.15.0 (PyPI's default Linux wheel, built with CUDA 13.2), numpy 2.5.5 |
| SciPy | scipy 1.18.1, numpy 2.5.5 |
| Bloqade | bloqade-analog 0.16.9, numpy 2.3.5 |
| Braket | amazon-braket-sdk 1.128.2, amazon-braket-default-simulator 1.43.2 |
| Pulser | pulser-core and pulser-simulation 1.10.1, qutip 5.3.1 |
| PennyLane | pennylane 0.45.1, jax and jaxlib 0.4.38 (`jax[cuda12]` on the GPU) |

## Results

These are the numbers on the page, with the rest of the same runs. Times are in seconds. Every
value is a row in `results/`.

### Gradient cost on the CPU: 8 atoms, 2 µs pulse (T7)

Seconds per gradient, by number of parameters P. CPU A, except where marked B:

| SDK | Gradient | P = 3 | P = 10 | P = 30 |
| --- | --- | --- | --- | --- |
| cosmiq | adjoint | 0.696 | 0.699 | 0.701; B: 0.429 |
| SciPy | finite differences | 1.211 | 3.905 | 12.49 |
| Bloqade | finite differences | 1.066 | 3.397 | 14.07 |
| Braket | finite differences | 16.72 | 49.54 | B: 119.4 |
| Pulser | finite differences | 1.491 | 4.480 | B: 8.854 |
| PennyLane | `jax.value_and_grad` | 27.29 | 27.56 | B: 11.88 |

- One forward run at the setting that met 10⁻⁵ took 0.26 s for cosmiq on CPU A.
- Rows: `results/cpu-3950x/t7.jsonl` and `results/cpu-5900xt/t7.jsonl`. Each forward calibration
  and each gradient is its own row; the gradient rows carry the T8 error.

### Batches on the CPU: 12 atoms, 3 µs sweep (T5)

Seconds per parameter set:

| SDK | How a batch runs | Sets per call | Seconds per set | Machine |
| --- | --- | --- | --- | --- |
| cosmiq | one call on its batch axis | 1 / 8 / 64 | 2.309 / 1.511 / 0.545 | CPU A |
| cosmiq | one call on its batch axis | 1 / 8 | 2.181 / 1.627 | CPU B |
| SciPy | a loop | 8 | 1.941 | CPU A |
| Bloqade | a loop | 8 | 5.289 | CPU A |
| Pulser | a loop | 8 | 5.888 | CPU A |
| Braket | a loop, `zvode-tight` at 1000 steps | 8 | 19.09 | CPU B |
| PennyLane | `jax.vmap`, sparse, tol 10⁻¹⁰ | 8 | 74.58 | CPU B |

- Each SDK ran at the setting that met 10⁻⁵ at 12 atoms in T1.
- Rows: `results/cpu-3950x/t5.jsonl`, `results/cpu-5900xt/t5.jsonl`. The rows also hold one set per
  call for every SDK. The 12-atom time-to-accuracy rows that chose Braket's and PennyLane's
  settings are in `results/cpu-5900xt/t1.jsonl`.

### Time to 10⁻⁵ on one RTX 3090: 3 µs sweep (T2)

| Atoms | cosmiq | cosmiq setting | PennyLane | PennyLane setting |
| --- | --- | --- | --- | --- |
| 6 | 0.902 | double, 2 ns | 0.867 | dense, tol 3 × 10⁻⁹ |
| 8 | 0.973 | double, 2 ns | 1.597 | dense, tol 3 × 10⁻⁹ |
| 10 | 0.934 | single, 2 ns | 2.224 | sparse, tol 10⁻⁹ |
| 12 | 1.244 | single, 2 ns | 3.562 | sparse, tol 10⁻¹⁰ |
| 14 | 5.603; GPU B: 5.865 | double, 2 ns | GPU B: 6.202 | sparse, tol 10⁻¹⁰ |
| 16 | 5.495 | double, 2 ns | no value: the process ran out of host memory | |
| 18 | 28.78 | double, 2 ns | no value: the process ran out of host memory | |

- GPU A, except where marked.
- At 14 atoms and above, cosmiq's single precision didn't meet 10⁻⁵, so double precision is
  listed.
- At 14 atoms, PennyLane's dense variant stopped with `RESOURCE_EXHAUSTED: Out of memory while
  trying to allocate 4294967296 bytes` on the GPU.
- At 16 and 18 atoms, PennyLane's process was killed by the kernel's out-of-memory killer, at
  GPU B's 42.5 GiB memory limit, while it built the Hamiltonian's dense matrices on the host.
  One dense 2¹⁶ × 2¹⁶ complex128 term is 64 GiB. These rows have `status: crash` and `rc: -9`.
- PennyLane's first call at 14 atoms took 275.9 s, and cosmiq's 5.93 s (GPU B).
- Rows: `results/gpu-3090-a/t2.jsonl`, `results/gpu-3090-b/t2.jsonl`.

### Reach in 60 s on one RTX 3090 (T3)

The largest number of atoms whose single first run took 60 s or less, at the settings T2 had
selected (GPU A):

| SDK | Settings | First run, by atoms | Largest within 60 s at 10⁻⁵ |
| --- | --- | --- | --- |
| cosmiq | double, 2 ns, tol 10⁻⁵ | 16: 6.17 s; 18: 29.35 s; 20: 122.0 s | 18 |
| PennyLane | sparse, tol 10⁻⁹ | 6: 6.12 s; 8: 6.83 s; 10: 8.07 s; 12: 20.14 s; 14: stopped at the 210 s cap | 10 |

- PennyLane's 12-atom run fit in 60 s, but its error was 1.52 × 10⁻⁵, above the target, at this
  setting (selected at 10 atoms).
- In T2, PennyLane met the target at 12 atoms with tol 10⁻¹⁰. T3 wasn't run again with that
  setting.
- Rows: `results/gpu-3090-a/t3.jsonl`. The `budget-summary` rows give the largest size that fit
  in time; the per-size rows give each error.

### Batches on one RTX 3090 (T5)

Seconds per parameter set:

| Atoms | Machine | Sets per call | cosmiq (batch axis) | PennyLane (`jax.vmap`) |
| --- | --- | --- | --- | --- |
| 8 | GPU A | 1 / 8 / 64 | 0.936 / 0.125 / 0.029 | 1.599 / 1.068 / 0.196 |
| 12 | GPU B | 1 / 8 / 64 | 2.740 / 0.741 / 0.268 | 3.578 / 0.805 / 0.461 |

Rows: `results/gpu-3090-a/t5.jsonl`, `results/gpu-3090-b/t5.jsonl`.

### Gradient on one RTX 3090: 8 atoms, 2 µs pulse (T7)

Seconds per gradient:

| P | Machine | cosmiq (adjoint) | PennyLane (`jax.value_and_grad`) |
| --- | --- | --- | --- |
| 3 | GPU A | 1.406 | 3.317 |
| 10 | GPU A | 1.415 | 3.712 |
| 30 | GPU A | 1.413 | 3.877 |
| 100 | GPU B | 2.938 | 4.739 |

Rows: `results/gpu-3090-a/t7.jsonl`, `results/gpu-3090-b/t7.jsonl`.

### cosmiq alone on the CPU: time to 10⁻⁵, 3 µs sweep (T1)

| Atoms | CPU A | CPU B |
| --- | --- | --- |
| 6 | 0.305 | |
| 8 | 0.390 | |
| 10 | 1.169 | 0.984 |
| 12 | 2.267 | 1.911 |
| 14 | 11.26 | 11.76 |
| 16 | | 39.36 |

- Every value is split, double precision, 2 ns steps, tol 10⁻⁵.
- On CPU A at 14 atoms, the split variant met the target (4.3 × 10⁻⁶) and its warm runs were
  recorded in a `search` row. The process then reached its 120 s cap while it walked the Krylov
  variant, so that size ends with a `timeout` row instead of a `result` row.
- The page's 16-atom value, 31.6 s, is from the cosmiq 0.1.0 benchmark on a Ryzen 9 3900X
  ([`../0.1.0/`](../0.1.0/README.md)).
- Rows: `results/cpu-3950x/t1.jsonl`, `results/cpu-5900xt/t1.jsonl`. These files hold cosmiq's
  rows, and the 12-atom rows that set the batch test's settings for Braket and PennyLane.

### Related numbers

- cosmiq 0.3.0 and every other SDK measured again on the CPU, on two Google Cloud machines with
  this harness: [`../0.3.0/`](../0.3.0/README.md). The page's CPU numbers come from there since
  0.3.0.
- cosmiq 0.1.0's GPU gradient at 20 to 26 atoms, and its accuracy on the CPU at 10 to 16 atoms:
  [`../0.1.0/`](../0.1.0/README.md).
- cosmiq 0.1.1's memory at 26 and 27 atoms with a gradient on one 24 GB GPU:
  [`../0.1.1/`](../0.1.1/README.md).

## All the commands

Run everything from this folder. The driver needs only NumPy, so it runs on the SciPy venv's
Python. Each test appends its rows to `out/<test>.jsonl` and writes references to `out/refs/`.

**On the CPU** (the published CPU runs used T = 15):

```bash
bash setup.sh cpu
export BENCH_T=15
PY=venvs/scipy/bin/python

# T7 + T8: gradient cost and error, 8 atoms, P = 3, 10, 30
$PY t7_grad.py --device cpu --n 8 --P 3,10,30 --cap 900

# T1: time to 1e-5 at 6-14 atoms (every SDK; add --sdks cosmiq for cosmiq alone)
$PY t1_tta.py --device cpu --sizes 6,8,10,12,14 --cap 3600

# T5: batches at 12 atoms, with each SDK's 12-atom setting from T1
$PY t5_batch.py --device cpu --n 12 --B 1,8,64 --sdks cosmiq --settings-from out/t1.jsonl
$PY t5_batch.py --device cpu --n 12 --B 1,8 --sdks scipy,bloqade,pulser,pennylane --settings-from out/t1.jsonl --cap 10800

# Braket at 12 atoms with its tighter solver tolerances (the zvode-tight variant), then its batch
BENCH_BRAKET_TOL=1 $PY t1_tta.py --device cpu --sizes 12 --sdks braket --start default-solver=8 --cap 1800
BENCH_BRAKET_TOL=1 $PY t5_batch.py --device cpu --n 12 --B 1,8 --sdks braket --settings-from out/t1.jsonl --cap 3600
```

**On one NVIDIA GPU:**

```bash
bash setup.sh gpu
PY=venvs/scipy/bin/python

# T2: time to 1e-5. cosmiq to 18 atoms (the 18-atom reference took 98 s on GPU A), PennyLane to 10
$PY t1_tta.py --device cuda --sizes 6,8,10,12,14,16,18 --sdks cosmiq --cap 600
$PY t1_tta.py --device cuda --sizes 6,8,10 --sdks pennylane --cap 600

# T3: largest size whose first run fits in 60 s, at the settings T2 selected
$PY t3_budget.py --device cuda --budgets 60 --start 16 --max-n 26 --sdks cosmiq --settings-from out/t2.jsonl
$PY t3_budget.py --device cuda --budgets 60 --start 6 --max-n 14 --sdks pennylane --settings-from out/t2.jsonl

# T5 and T7 at 8 atoms
$PY t5_batch.py --device cuda --n 8 --B 1,8,64 --cap 600
$PY t7_grad.py --device cuda --n 8 --P 3,10,30 --cap 600

# T2: PennyLane at 12 and 14 atoms, one variant per process
BENCH_PL_VARIANTS=sparse $PY t1_tta.py --device cuda --sizes 12,14 --sdks pennylane --seed-from out/t2.jsonl --cap 900
```

The T3 lines come before PennyLane's 12- and 14-atom run because T3 takes each SDK's setting
from its largest passing size in `out/t2.jsonl`, as in the published run.

Options (environment variables, all off by default):

| Variable | Effect |
| --- | --- |
| `BENCH_T` | Threads per tool (default: every usable core) |
| `BENCH_OUT`, `BENCH_VENVS` | The output folder (default `out/`) and the venv folder (default `venvs/`) |
| `BENCH_REF_RECOMPUTE=1` | Compute the 3 µs sweep's SciPy reference again instead of reading `data/ref_pa_scipy.json` |
| `BENCH_REF_SCIPY_MAX` | The largest size whose reference is SciPy (default 16); above it, cosmiq in double precision at 0.5 ns and tol 10⁻⁹ |
| `BENCH_BRAKET_TOL=1` | Adds Braket's `zvode-tight` variant |
| `BENCH_PL_VARIANTS=sparse` or `dense` | Walks one PennyLane variant only |
| `BENCH_PL_TIGHTER=1` | Adds PennyLane tolerances 3 × 10⁻¹¹ and 10⁻¹¹ after 10⁻¹⁰ |
| `BENCH_PL_NO_GUARD=1` | Runs PennyLane even where one dense term is over half the device's memory |
| `BENCH_COSMIQ_KRYLOV_CUDA=1` | Also walks cosmiq's Krylov variant on the GPU |
| `BENCH_PROGRESS=<s>` | Every s seconds, writes every thread's Python stack to the worker's log in `out/logs/` |

Every script also prints its own options with `--help`. `--sdks` picks SDKs, `--cap` sets the
time cap per process in seconds, and `--seed-from` and `--start` start a variant further up its
ladder (settings that already missed at a smaller size are not tried again).

## Files

| Path | What it is |
| --- | --- |
| `setup.sh` | Builds the venvs from `requirements/` |
| `requirements/<venv>.txt` | The exact pins of each venv |
| `t1_tta.py`, `t3_budget.py`, `t5_batch.py`, `t7_grad.py` | One script per test |
| `harness/problems.py` | The problems, units, C₆, the loss and the error metric (NumPy only) |
| `harness/adapters/<sdk>_a.py` | One file per SDK. Each docstring lists its unit conversions, fast path, ladder, and anything private it touches |
| `harness/worker.py` | One measurement process, run in an SDK's venv |
| `harness/driver.py` | Runs the workers one at a time, pinned to T cores, with a cap per process; computes and caches references |
| `harness/refs.py`, `harness/measure.py` | The references; the timing rule and memory fields |
| `data/ref_pa_scipy.json` | The 3 µs sweep's SciPy reference at 2 to 16 atoms |
| `results/cpu-3950x/` | CPU A: T1 (cosmiq), T5 and T7 rows, and the references they used |
| `results/cpu-5900xt/` | CPU B: T1 (cosmiq, and the 12-atom rows behind the batch settings), T5 and T7 rows, and references |
| `results/gpu-3090-a/` | GPU A: T2, T3, T5 and T7 rows, and references |
| `results/gpu-3090-b/` | GPU B: T2, T5 and T7 rows, and references |

A row's `status` is one of `ok`, `miss` (the setting didn't meet the target), `refused`, `oom`,
`error`, `skipped` (the harness's memory guard), `skipped-estimate`, `not-calibrated`, `timeout`
or `crash`. A failing row carries the error and the end of its traceback verbatim. Paths inside
the rows are relative to the run's output folder.

## Limits

- Nothing here was measured on a real quantum computer.
- The CPU and GPU machines differ between some cells. Each table says which machine every value
  is from, and every row records its machine.
- **Braket's densities** come from wrapping its simulator's internal `sample_state`, because its
  public result is shots only.
- **Pulser's QuTiP options** are set on the private `QutipBackendV2._qutip_options`, because
  `QutipConfig` has no public field for them.
- **PennyLane's GPU memory figure** covers the whole process, because JAX has no peak reset.
- **Peak RSS** is a process's lifetime peak. In a time-to-accuracy row it includes every setting
  the search tried.
- **T5 checks accuracy on row 0 only.**
- In `results/cpu-5900xt/t5.jsonl`, Braket's first 8-set run has `status: crash` (rc −11). It
  stopped at 120 s, the moment the opt-in `BENCH_PROGRESS` stack dump fired inside SciPy's
  `zvode`. Braket's runs after it were made without the stack dump; the row after it is the
  result.
- The worker also has a long-pulse job and a cold-start job (`pulse` and `pc` in
  `harness/problems.py`). Neither is on the page, and their scripts and rows are not here.
