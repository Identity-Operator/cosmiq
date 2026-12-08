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

The scripts that wrote them are in the project's internal benchmark kit; each row records the
torch version and the file cosmiq was imported from.

## Limits

- Nothing here was measured on a real quantum computer.
- The 27- and 28-atom rows are one program (a 3 × 9 and a 4 × 7 grid, 25 random 4 ns cells,
  seed 5) in single precision on one 24 GB card. Other programs at those sizes are governed by
  the memory check, and not claimed.
- The continuous-pulse comparison ran at 4 atoms (3 and 10 parameters); the 8-atom run was
  stopped before it finished, so 8 atoms is not measured.
