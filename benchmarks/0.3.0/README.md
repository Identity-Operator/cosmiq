# Benchmarks: cosmiq 0.3.0 on the CPU, next to five other simulators

The raw rows behind the CPU numbers on
[identityoperator.com/cosmiq](https://identityoperator.com/en/cosmiq) since cosmiq 0.3.0. They
were measured on 27 December 2026 on two Google Cloud machines. The page's CPU values come from
the AMD machine's rows. The Intel machine ran the same plan as a second machine.

The tests, problems, accuracy target, setting ladders and timing rule are the ones in
[`../sdk-comparison/`](../sdk-comparison/README.md), and the accuracy check is
[`../0.1.0/`](../0.1.0/README.md)'s. New in this run: the machines, the thread count, and
cosmiq's version. Every other SDK was measured again on the same machine as cosmiq 0.3.0, at the
same pinned versions as before.

The page's GPU numbers are unchanged, and their rows are in `../sdk-comparison/results/gpu-3090-*/`:
cosmiq 0.3.0's compiled engine runs on the CPU only.

## What ran

| Test | What it measures | SDKs |
| --- | --- | --- |
| T1 | Time to a 10⁻⁵ density error, 3 µs sweep, 8 to 16 atoms | cosmiq 0.3.0, cosmiq 0.2.0, SciPy |
| T5 | Batches at 12 atoms: 1, 8 and 64 sets per call for cosmiq; 1 and 8 for the others | all six, and cosmiq 0.2.0 |
| T7 + T8 | Gradient cost and error, 8 atoms, P = 3, 10 and 30 parameters | all six; cosmiq 0.2.0 on its own |
| Accuracy | `../0.1.0/results-f8/f8_cosmiq.py` at 10 to 16 atoms, every step setting | cosmiq 0.3.0 and 0.2.0, AMD machine only |
| Repeat | T1 and T5 again for both cosmiq versions, on the same machine right after the plan | cosmiq 0.3.0 and 0.2.0 |

Settings for the batch test:

- **cosmiq** ran T5 at the 12-atom setting its own T1 rows selected on the same machine.
- **The other SDKs** ran T5 at the 12-atom settings that the 0.1 runs' T1 selected, as the 0.1
  batch runs did; they were not searched again. Those T1 rows are in
  `results/settings-t1-0.1.jsonl`, the file passed to `--settings-from`. It holds every T1 row of
  CPU A's and CPU B's 0.1 runs, a superset of the T1 rows published in
  `../sdk-comparison/results/`.

## Machines and versions

| Name | Google Cloud type | Processor | Threads used (T) | Memory | Run (UTC) |
| --- | --- | --- | --- | --- | --- |
| AMD (the page's machine) | c2d-standard-8, asia-southeast1-b | AMD EPYC 7B13, 8 vCPUs (4 cores × 2) | 8 | 31.3 GiB | 27 Dec 2026, 05:46 to 07:33 |
| Intel | n2-standard-8, asia-east1-b | Intel Xeon @ 2.60 GHz (Ice Lake), 8 vCPUs (4 cores × 2) | 8 | 31.3 GiB | 27 Dec 2026, 07:27 to 09:11 |

Both machines ran Ubuntu 24.04 (kernel 7.0.0-1022-gcp) and Python 3.12.3. No GPU was used.

| SDK | Version |
| --- | --- |
| cosmiq 0.3.0 | Commit `50eabf4` on the `rust-core` branch, built from source on each machine with `ci/setup.sh` (maturin, release profile); the rows say `0.3.0.dev0`. From that commit to the `v0.3.0` tag, `src/` and `rust/` change only in the version strings and in the density-matrix engine's atom limit, which none of these tests use. torch 2.14.1+cpu, numpy 2.5.4. The rows' `info.engine.backend` is `rust` |
| cosmiq 0.2.0 | Tag `v0.2.0`, built from source the same way, with the same torch and numpy. Its backend is `torch-kron` |
| SciPy, Bloqade, Braket, Pulser, PennyLane | The pins in `../sdk-comparison/requirements/`, unchanged from the 0.1 runs. Each machine's `pip freeze` is in `results/<machine>/freeze/` |

**Threads:** T = 8 for every SDK: every worker pinned with `taskset` to CPUs 0 to 7, with
`BENCH_T=8`, as described in `../sdk-comparison/`. The accuracy check ran with
`torch.set_num_threads(8)`. With this torch wheel, `OMP_NUM_THREADS=8` alone leaves torch at 4
threads. The harness rows are unaffected, because its cosmiq adapter calls
`torch.set_num_threads(T)`.

## Files

| Path | What it is |
| --- | --- |
| `results/<machine>/cosmiq-0.3.0/` | T1 (cosmiq and SciPy), T5 and T7 rows of the run with cosmiq 0.3.0 and every other SDK, and the references they used |
| `results/<machine>/cosmiq-0.2.0/` | T1, T5 and T7 rows of cosmiq 0.2.0 on the same machine, and references |
| `results/<machine>/repeat/` | The repeat of T1 and T5 for both cosmiq versions |
| `results/amd-c2d-standard-8/accuracy/` | The accuracy check's rows, one file per cosmiq version |
| `results/<machine>/freeze/` | `pip freeze` of the other SDKs' venvs |
| `results/settings-t1-0.1.jsonl` | The 0.1 runs' T1 rows that set the other SDKs' batch settings |
| `scripts/` | The scripts that ran on the machines, unchanged (below) |

The rows have the format described in `../sdk-comparison/` and `../0.1.0/`, with one more field:
`box` (and `hw.box`), a label the run's copy of the harness adds. The references in `refs/` hold
the same values as the 0.1 runs' references. Paths inside the rows are relative to the run's
output folder; the copies here differ from the machines' files only there and in the references'
`source` field, which names this repository's file.

## How the rows were made

The harness that ran was an internal copy of `../sdk-comparison/`. Its code is the same as the
published harness. It differs only in comments, in its default folders, and in the `box` field.
The accuracy check's scripts are the same as `../0.1.0/`'s, apart from comments.

The commands, with this repository's folders, run from `../sdk-comparison/`. `BENCH_VENVS` is a
folder of venvs whose `cosmiq` has the cosmiq version under test, and `BENCH_OUT` the output folder:

```bash
export BENCH_T=8
PY=venvs/scipy/bin/python
SEED=../0.3.0/results/settings-t1-0.1.jsonl

# cosmiq 0.3.0 (BENCH_OUT=.../cosmiq-0.3.0), then the same three lines for cosmiq 0.2.0
$PY t1_tta.py --device cpu --sizes 8,10,12,14,16 --cap 1800 --sdks cosmiq
$PY t5_batch.py --device cpu --n 12 --B 1,8,64 --cap 1800 --sdks cosmiq --settings-from $BENCH_OUT/t1.jsonl
$PY t7_grad.py --device cpu --n 8 --P 3,10,30 --cap 900            # 0.2.0: add --sdks cosmiq

# the other SDKs, into the cosmiq 0.3.0 folder
$PY t5_batch.py --device cpu --n 12 --B 1,8 --cap 1800 --sdks scipy,bloqade,pulser --settings-from $SEED
BENCH_BRAKET_TOL=1 $PY t5_batch.py --device cpu --n 12 --B 1,8 --cap 3600 --sdks braket --settings-from $SEED
$PY t1_tta.py --device cpu --sizes 8,10,12,14,16 --cap 1800 --sdks scipy
$PY t5_batch.py --device cpu --n 12 --B 1 --cap 3600 --sdks pennylane --settings-from $SEED
$PY t5_batch.py --device cpu --n 12 --B 8 --cap 10800 --sdks pennylane --settings-from $SEED
```

The T7 line without `--sdks` runs all six SDKs. The accuracy check ran
`f8_cosmiq.py pa 10 12 14 16` in a copy of `../0.1.0/`, once with each cosmiq version. Each run
called `torch.set_num_threads(8)` first and set the thread variables to 8. No process reached its
time cap.

The scripts in `scripts/` are the ones that ran, unchanged:

| Script | What it does |
| --- | --- |
| `a-setup.sh` | Builds the five SDKs' venvs from the pins, and two venv folders whose `cosmiq` is 0.3.0 or 0.2.0 |
| `a-plan2.sh` | Every step above, in order, one process at a time, with a timestamped log |
| `a-rep.sh` | The repeat |
| `a-tables.py` | Markdown tables from the rows (standard library only) |

They use the machines' folders:

- `~/h` is the harness copy. Its `results/cpu*/` folders are the 0.1 runs' rows: the references
  copied from them hold the same values as `refs/` here, and the T1 rows they join are
  `results/settings-t1-0.1.jsonl`.
- `~/w` and `~/g/v020` are the cosmiq 0.3.0 and 0.2.0 checkouts, and `~/st/bench` is a copy of
  `../0.1.0/`.
- The output folders `main`, `v020`, `rep/main`, `rep/v020`, `f8-030` and `f8-020` are
  `cosmiq-0.3.0/`, `cosmiq-0.2.0/`, `repeat/cosmiq-0.3.0/`, `repeat/cosmiq-0.2.0/` and
  `accuracy/` here.
- `a-plan2.sh` starts only while the machine's time-limit guard is running. The guard is not part
  of the benchmark and is not included.

## Limits

- Nothing here was measured on a real quantum computer.
- Each machine ran the plan once, plus the repeat of cosmiq's T1 and T5. The repeat shows how much
  one machine's times move between runs.
- A first AMD machine of the same type ran the same plan on 26 December. It was deleted at its time
  limit before its rows were copied, so none of its rows are here. Every row here comes from one
  of the two machines above, each of which ran the whole plan.
- The accuracy check ran on the AMD machine only.
- As in the 0.1 runs, T5 checks accuracy on row 0 only.
