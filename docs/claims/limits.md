# Named limits

What cosmiq doesn't do, doesn't claim, or hasn't measured, collected from the guides. Each guide
has the full list for its part.

## Everywhere

- **No validation against hardware.** Every accuracy figure is code against code: cosmiq's own
  exact references, Braket's and Pulser's simulators, Qiskit, Stim. No claim is made about any
  real QPU, and `cosmiq-ref-1`'s digital profile models no vendor's machine.
- **Only the tested cells run.** Sizes, programs, precisions and devices outside them are
  refused by name ([Refusal codes](refusals.md)). A result that bypassed a refusal
  (`unverified=`) carries no accuracy claim of any kind.
- **Operating systems.** CI runs on Linux and macOS: Windows has never been tested. The macOS CI
  job hasn't run since 26 Oct 2026; every merge gate since runs on Linux.
- **Intel Macs** take PyTorch 2.2 and NumPy 1, on Python 3.11 or 3.12, so the `pennylane`,
  `qiskit` and `qec` extras aren't available there ([Installation](../get-started/install.md)).

## The emulator

- **CUDA:** no claim that a run on CUDA continues bitwise after a resume
  ([the runtime](../runtime.md#what-is-claimed-and-what-was-measured)). CUDA execution under
  `unverified=` was not run, in either space.
- **The density matrix:** up to 12 atoms forward, 10 with a gradient; complex128, on the CPU.
  **The trajectory gradient:** up to 6 atoms, experimental, its variance not reported.
- **Memory estimates above the tested sizes** are checked at the measured cells only (exit M);
  they aren't claimed as bounds for other sizes, batches or cell counts.
- **`space="blockade"`** shows no error estimate (its self-check failed as a bound). Its 20 ns
  step error is measured at $N \le 12$, at 18 programs at $N = 16$ and one at $N = 20$, and nowhere else.
  Time and memory were measured at one cap only (the chain 28 sweep on CUDA).
- **`space="tensor"`:** 4.8 µm chains at $N = 8$ and 12 ($\chi = 32$) and $N = 16$ ($\chi = 64$), on the CPU,
  in complex128. $N = 20$, 28 and 32 tripped the truncation guard and are refused; nothing beyond
  $N = 16$ is claimed. Its codes can't be bypassed in v0.1. No error estimate is shown.
- **Not built yet:** Krylov gradients, non-diagonal observables, trainable positions, several
  GPUs ([What it doesn't do yet](../emulator.md#what-it-doesnt-do-yet)).

## The digital path and Qiskit

- At most 16 qubits; terminal measurement only; no moves, zones or pulse-level CZ; no gradients
  through the primitives; no error mitigation; no shot noise in the estimator; no CUDA claim.
- `max_memory=` there is a planning budget, not a bound: the process's peak memory wasn't
  measured ([Sizes, memory and the simulator](../digital.md#sizes-memory-and-the-simulator)).
- The remote estimator's statistics aren't compared with a reference by any exit
  ([Remote](../qiskit.md#remote)).

## The library and QEC

- **No quantum benefit is claimed**, for any method. On NARMA2 the reservoir beats ridge on the
  raw window but loses to simple polynomial baselines, by about a factor of 4. MIS quality is
  graded only on the dense, full-space emulator ([Not claimed](../library.md#not-claimed)).
- **QEC:** no persistent loss, no leakage, no qLDPC codes, no BP or OSD decoders; a pure-Python
  decoder; not on the virtual QPU; no novelty claim. Reproducibility only on the same Stim
  version, machine architecture and SIMD width ([Named limits](../qec.md#named-limits-not-built-not-claimed)).

## Exports

- Noise off only, $N \le 6$, and the corpus of 12 programs only. On Braket's local simulator a step
  edge can take effect one step late ([Limits](../export.md#limits)).

## PennyLane

- Single-qubit gates around analog blocks: no multi-qubit gates, no noise channels, no
  mid-circuit measurements, no higher-order derivatives; torch and autograd only
  ([What it doesn't do](../pennylane.md#what-it-doesnt-do)).

## Runs and remote jobs

- **Rehearsals** model only some of the site's submit rules, and none of its queue waits,
  maintenance windows or target status. CUDA is untested there.
- **Sweeps** were tested against in-process fake sites only, not on real boxes.
- **A remote run** whose box dies is declared lost within about 160 s; a site outage longer than
  the run's last 30 s at its end leaves it `failed` with `RESULT_MISSING`
  ([Limits, named](../runtime.md#limits-named)).
