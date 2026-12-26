# What is tested

One row per claim, with the test behind it and what it showed. Test paths are in cosmiq's
repository. Every test under `tests/` runs on Linux before each change is merged; rows marked
"run once" were run once, outside that suite, with pass rules written before they ran. The
figures, with their rules, the machine, the versions and the date, are in the repository's
[evidence/ folder](https://github.com/Identity-Operator/cosmiq/tree/main/evidence) and
[benchmarks/ folder](https://github.com/Identity-Operator/cosmiq/tree/main/benchmarks).

## Programs, devices and the docs

Programs are checked against the device as you build them, and every example in these docs
runs as written.

| Claim | Test | Result | Details |
| --- | --- | --- | --- |
| A program is checked against a device's limits; a value outside one raises `ConstraintError`, naming the parameter behind it | `tests/test_check.py`, `tests/test_program.py`, `tests/test_fix_lines.py` | passes at every merge | [Quickstart](../quickstart.md#when-a-program-breaks-a-rule) |
| The quickstart runs as written, and its first example is short, on the device's 4 ns grid | `tests/test_quickstart.py` | passes at every merge | [Quickstart](../quickstart.md) |
| Every getting-started tutorial and the README's examples run as written | `tests/test_tutorials.py` (each in a fresh interpreter, warnings as errors, quick version); this site runs each tutorial in full at every build | passes at every merge and build | [Tutorials](../tutorials/index.md) |
| The Tutorials section's 25 runnable algorithm pages run as written | `tests/test_algorithms.py` (each page in full, in a fresh interpreter, warnings as errors; its code checked against the website's copy); this site runs each page in full at every build | passes at every merge and build | [Tutorials](../tutorials/index.md#basics) |

## The emulator: the full space

The full-space emulator's gradients are exact, and its noise methods agree with exact
references at the sizes tested.

| Claim | Test | Result | Details |
| --- | --- | --- | --- |
| Exact gradients from a reversible adjoint whose memory doesn't grow with the pulse length; above its certificate it recomputes by $\sqrt{n_t}$ checkpointing, and the report says so | `tests/emulator/test_adjoint.py` | passes at every merge | [Gradients](../emulator.md#gradients) |
| `method="density_matrix"` solves the cell model's Lindblad equation and agrees with a dense Lindblad solver on small registers; complex128, on the CPU, within its size limits (`DM_SIZE`, `DM_GRAD_SIZE`) | `tests/emulator/test_density.py` | passes at every merge | [density_matrix](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#the-density-matrix) |
| `gradient="trajectory"` (experimental) is unbiased within its standard error against the scheme's exact expectation for one atom; its gradients agree with `method="density_matrix"`'s on small registers, for T2, loss and both | `tests/emulator/test_trajectory.py` | passes at every merge | [The trajectory gradient](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#the-trajectory-gradient) |
| Above the tested sizes, the memory estimate held against torch's measured allocator peak at the cells measured, so `DM_SIZE`, `DM_GRAD_SIZE` and `TRAJ_SIZE` can be bypassed. It is not claimed as a bound for other sizes, batches or cell counts | `tests/emulator/test_density.py`, `tests/emulator/test_trajectory.py` (the largest cells opt in with `COSMIQ_EXIT_M=1`, set at every merge) | the estimate at or above the measured peak in every cell measured; Intel macOS's torch not measured | [Memory above the tested sizes](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#memory-above-the-tested-sizes) |
| With a gradient, the 0.1.0 benchmark's program runs on one 24 GB GPU at the largest size the memory check allows, in single precision; one atom more is refused with `ENG_MEMORY`. Other programs at these sizes are governed by the memory check, and not claimed | run once, cosmiq 0.1.1, torch 2.15.0 (CUDA 13.2); the readout's numbers bitwise equal to 0.1.0's: `tests/emulator/test_observables.py` | completed within the estimate; the next size refused; no run ran out of memory | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#27-atoms-on-a-24-gb-gpu-the-readouts-memory) |
| `cells="cf4"`: its gradient against a continuous-time reference on the [benchmarks' knots problem](https://github.com/Identity-Operator/cosmiq/blob/main/benchmarks/sdk-comparison/README.md) (a small register, double precision): close to the reference at small `dt`; its split part and its adjoint agree with finer and checkpointed runs. Its forward state is within `tol` of the continuous pulse (a PWC phase, multi-segment PWL, a local detuning, a batch), and its cell error falls as $dt^4$ | `tests/emulator/test_gradient_accuracy.py`, `tests/emulator/test_cells.py` | passes at every merge (midpoint cells are further from the reference on the same problem) | [cf4 on the knots problem](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#cells-cf4-on-the-knots-problem) |
| `cells="cf4"` on the same knots problem, at a larger register and more knots, double precision: against the reference, its split part and its adjoint, on the CPU and on CUDA | run once, 12 Dec 2026, cosmiq 0.2.0 development builds, torch 2.15.0 | met its rules at small step sizes; not at the largest step tested | [cf4 on the knots problem](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#cells-cf4-on-the-knots-problem) |
| `method="auto"` runs `dense` at $N \le 4$ on the CPU (with `gradient="auto"` or `"none"`, no named backend, not single precision, no fixed substeps, within `max_memory`), each exclusion keeps the split method, and its batched exponentials agree with the per-cell product; its gradient passes `gradcheck`; its memory estimate held against the measured peak | `tests/emulator/test_dense.py`, `tests/emulator/test_memory.py` (the largest size opts in with `COSMIQ_EXIT_M=1`, set at every gate) | passes at every merge | [What the tests cover](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#what-the-tests-cover) |
| `threads="auto"` restores torch's count after a run and after an error, leaves it alone when a count was set by the user (an environment variable, `torch.set_num_threads` after import, `threads=k`), on a GPU and under `threads="torch"`; runs from several Python threads at once each run at their own thread's count and give it back, leaving nothing set; and it changes no result beyond rounding | `tests/emulator/test_threads.py` | passes at every merge | [What the tests cover](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#what-the-tests-cover) |
| `precision="single"` with a `tol` below its rounding floor is refused (`ENG_TOL_SINGLE`) before any engine work; `unverified=` runs it, warns and reports the bypass | `tests/emulator/test_unverified_full.py`, `tests/emulator/test_precision.py`; on a GPU, run once, 12 Dec 2026 | passes at every merge; on the GPU every single-precision row was refused or warned | [Single precision on a GPU](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#single-precision-on-a-gpu) |

## The emulator: `space="blockade"`

On its allowed cells, the blockade space agrees with the full space; elsewhere it's refused.

| Claim | Test | Result | Details |
| --- | --- | --- | --- |
| On its allowed cells, the blockade subspace agrees with the full space on the same 20 ns cells: density, nearest-neighbour correlation, distributions, shots, and complex64 against complex128 | run once, before the space was built; the allowed cells are enforced by `tests/emulator/test_blockade_api.py` and `tests/emulator/test_blockade_envelope.py` | every cell passed but one (the error estimate as a bound, so no error estimate is shown); the cells not run are refused | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#blockade-accuracy-against-the-full-space) |
| The 20 ns step's own error, against `space="full"` on the device's 4 ns clock, on every allowed cell up to the exact size | run once | within its rules; the one case that missed is refused | [The 20 ns step](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#the-20-ns-step) |
| The same at a few larger programs | run once, on the CPU | within its rules on the programs run; every other size and program not measured | [The 20 ns step](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#the-20-ns-step) |
| complex128 on CUDA reproduces the CPU at its cells; complex64 on CUDA stays near complex128 at its cells | run once, on one GPU | within its rules | [The GPU validation](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#on-a-gpu) |
| A bypassed call's memory estimate is at least its measured peak RSS | run once, on a set of cells and a held-out set | every cell held | [Checked against the measured peak](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#the-memory-guard-against-measured-peaks) |

## The emulator: `space="tensor"`

On the tested chains, the tensor space agrees with the full space; nothing larger is claimed.

| Claim | Test | Result | Details |
| --- | --- | --- | --- |
| On its cells (the tested chains and bond dimensions), the tensor space agrees with cosmiq's full-space emulator; nothing beyond them is claimed | run once; every `TN_*` refusal is tested where it's raised: `tests/emulator/test_tensor_api.py` | within its rules against the full space and against the 4 ns clock | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#tensor-accuracy-against-the-full-space) |
| Its gradients of $L = \sum w_i \langle n_i \rangle$ with respect to the six knots agree with the full space's | run once, on two programs (a sweep and a second program) | within its rules | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#tensor-accuracy-against-the-full-space) |

## The digital path and Qiskit

Circuits on the digital path match Qiskit's own simulators, with and without noise.

| Claim | Test | Result | Details |
| --- | --- | --- | --- |
| Native circuits match Qiskit's `Statevector` at every size the digital path allows | `tests/qiskit_tests/test_ideal.py` | every circuit within its rule | [What was tested](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/digital-evidence.md#the-digital-path) |
| Standard-gate circuits transpile to Target-legal ops, equivalent with the layout | `tests/qiskit_tests/test_target.py` | every circuit | [What was tested](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/digital-evidence.md#the-digital-path) |
| The primitives' shapes are Qiskit's; noise-free values match `StatevectorEstimator` | `tests/qiskit_tests/test_ideal.py` | every case within its rule | [What was tested](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/digital-evidence.md#the-digital-path) |
| The sampler's counts match Qiskit's probabilities | `tests/qiskit_tests/test_ideal.py` | every case within its rule; basis states exact | [What was tested](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/digital-evidence.md#the-digital-path) |
| The noise matches a density matrix written from the channel definitions, and a control with each channel made stronger fails | `tests/qiskit_tests/test_noise.py`, run once | every circuit within its rule; each control fails | [What was tested](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/digital-evidence.md#the-digital-path) |
| Clifford circuits' noise agrees with Stim's | `tests/qiskit_tests/test_noise.py`, run once | every comparison within its rule | [What was tested](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/digital-evidence.md#the-digital-path) |
| The noisy estimator agrees with the density-matrix reference within its standard deviation rule | `tests/qiskit_tests/test_noise.py`, run once | every case within its rule; the stronger-CZ control fails | [What was tested](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/digital-evidence.md#the-digital-path) |
| The same seed gives identical counts whatever the chunking; another seed differs | `tests/qiskit_tests/test_noise.py` | every case | [What was tested](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/digital-evidence.md#the-digital-path) |
| Remote digital jobs give the local primitives' results, bitwise | `tests/remote/test_digital.py` | every pub bitwise equal across `execute(job)`, the vQPU session on a simulated site, `local()` and the local `SamplerV2` | [Remote](../qiskit.md#remote) |

## The algorithm library

The library's methods give valid answers and match exact references; no quantum benefit is
claimed.

| Claim | Test | Result | Details |
| --- | --- | --- | --- |
| `postprocess` turns any bitstring into a valid, maximal independent set | `tests/library/test_mis.py` | every graph, every random bitstring | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/library-evidence.md#maximum-independent-sets) |
| The exact MIS (brute force) is right | `tests/library/test_mis.py` | every graph, against networkx's maximum clique of the complement | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/library-evidence.md#maximum-independent-sets) |
| Without noise, the MIS sweep beats a random control and an exact baseline | `tests/library/test_mis_emulator.py` | every testable graph (the untestable ones are named in the evidence) | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/library-evidence.md#maximum-independent-sets) |
| The reservoir's features beat ridge on the raw window on NARMA2 (one seed). **The polynomial baselines beat the reservoir, so no quantum benefit is claimed** | `tests/library/test_reservoir.py`, on its second attempt (the first draw failed, and is on record) | beats ridge; loses to the polynomial baselines | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/library-evidence.md#the-reservoir) |
| IQP circuits and the fidelity kernel | `tests/library/test_iqp.py` | every map with no SWAPs; the kernel positive definite with a unit diagonal; `probabilities` agree with Qiskit's Statevector; the sampled kernel within its rule | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/library-evidence.md#iqp-circuits-and-kernels) |

## QEC with atom loss

The matching decoder is exact, and reading the loss signal makes it measurably better.

| Claim | Test | Result | Details |
| --- | --- | --- | --- |
| The matching is exact | `tests/qec/test_exits.py` (`COSMIQ_QEC_EXITS=1`), run once | total matching weight equals the exhaustive or `milp` reference's on every shot of every cell | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/qec-evidence.md#what-was-tested) |
| Loss-aware decoding beats loss-blind decoding, at the tested physical error rate | `tests/qec/test_exits.py` (a one-sided exact McNemar test), run once | every graded cell passes | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/qec-evidence.md#what-was-tested) |
| Erasures up to the code's distance decode right (code capacity) | `tests/qec/test_exits.py`, run once | every case decoded right, on the surface and repetition codes | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/qec-evidence.md#what-was-tested) |
| The same seed gives identical detection events and decisions on the same Stim version, machine architecture and SIMD width; nothing across machines | `tests/qec/test_experiment.py` | passes | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/qec-evidence.md#what-was-tested) |

## Exports to Braket and Pulser

On a set of small programs, the exports give cosmiq's results on Braket's and Pulser's own simulators.

| Claim | Test | Result | Details |
| --- | --- | --- | --- |
| On the tested programs (no noise, small registers), the Braket export run on Braket's local AHS simulator gives cosmiq's statistics | `tests_upstream/test_conformance_braket.py` | every program within its rule | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/export-evidence.md#results-14-nov-2026) |
| The same for the Pulser export on Pulser's QuTiP emulator | `tests_upstream/test_conformance_pulser.py` | every program within its rule | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/export-evidence.md#results-14-nov-2026) |
| Corrupted exports fail the same rules | both files above | a changed global detuning, a flipped phase sign and a reversed local pattern each fail as required | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/export-evidence.md#results-14-nov-2026) |

## Runs, rehearsals and remote runs

A run resumed on the CPU ends exactly where an uninterrupted one would, and a practice run's
totals match the virtual QPU's.

| Claim | Test | Result | Details |
| --- | --- | --- | --- |
| On the CPU, a resumed run continues bitwise identical to an uninterrupted one started with the same seeds (Python, NumPy, torch), on the same machine, thread count and versions | `tests/runtime/test_steps_exits.py` | runs stopped (SIGINT) and killed (SIGKILL, after a failed commit, and with a byte flipped in the newest checkpoint), every continued run bitwise equal | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#resuming-on-the-cpu) |
| Remote runs on `emu:gpu`: resume is bitwise on the CPU after a stop, a killed process, a corrupted checkpoint, or the loss of the whole box with a resume on a fresh one | run once, on GPU boxes | passes (graded twice from one run, after a fault in the first grading script was fixed) | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#remote-runs) |
| A site outage loses no remote run | run once | passes at every outage length tested | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#remote-runs) |
| No remote run starts twice, and none is orphaned; a lost box is detected within a few minutes | run once | every run (earlier attempts failed only on faults in the test harness, each recorded) | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#remote-runs) |
| A practice run's totals equal the virtual QPU pool's stored totals for the same loop | run once, against a local copy of the site | jobs, shots and projected seconds equal both ways | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#practice-runs) |
| The same practice run again (seed, snapshot, single-threaded order) gives a byte-identical job log on the CPU | `tests/runtime/test_rehearse.py` | the same seed twice gives the same log; another seed gives other lease seeds | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#practice-runs) |
| Sweeps: points on several boxes, the plan's jobs at once, a rate-limit response, a rerun with the same key, a failing point and Ctrl+C | `tests/runtime/test_sweep.py` | pass, against simulated sites in the same process; on real boxes, only the two-point sweep in the next row | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#sweeps) |
| On the site itself, with a released client: a run submitted, stopped, resumed on the same box, and a two-point sweep on two boxes | run twice, in production (the 0.1.0 client on 12 Dec 2026, the 0.2.0 client on 13 Dec 2026) | pass: the resumed run continued after its checkpoint, every run finished on CUDA, and no box was left running | [The evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#in-production) |
