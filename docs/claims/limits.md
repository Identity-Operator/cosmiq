# Named limits

What cosmiq doesn't do, doesn't claim, or hasn't measured, collected from the guides.

## Everywhere

- **No validation against hardware.** Every accuracy figure is code against code: cosmiq's own
  exact references, Braket's and Pulser's simulators, Qiskit, Stim. No claim is made about any
  real QPU, and `cosmiq-ref-1`'s digital profile models no vendor's machine.
- **Only the tested cells run.** Sizes, programs, precisions and devices outside them are
  refused by name ([Refusal codes](refusals.md)). A result that bypassed a refusal
  (`unverified=`) carries no accuracy claim of any kind.
- **Operating systems.** Tested on Linux at every release; macOS less often; Windows never.
- **Bitwise pins.** 0.2.0's results are pinned bitwise on Linux (torch 2.14.1, AMD); macOS isn't
  re-measured.
- **Intel Macs** take PyTorch 2.2 and NumPy 1, on Python 3.11 or 3.12, so the `pennylane`,
  `qiskit` and `qec` extras aren't available there ([Installation](../get-started/install.md)).

## The emulator

- **CUDA:** no claim that a run on CUDA continues bitwise after a resume
  ([the runtime](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#resuming-on-the-cpu)). CUDA execution under `unverified=`
  was not run, in either space.
- **The density matrix:** up to 12 atoms forward, 10 with a gradient; complex128, on the CPU.
  **The trajectory gradient:** up to 6 atoms, experimental, its variance not reported.
- **Memory estimates above the tested sizes** are checked at the measured cells only; they
  aren't claimed as bounds for other sizes, batches or cell counts.
- **`space="blockade"`** shows no error estimate (its self-check failed as a bound). Its 20 ns
  step error is measured at $N \le 12$, at 18 programs at $N = 16$ and one at $N = 20$, and
  nowhere else. Time and memory were measured at one size only (one large chain on a GPU).
- **`space="tensor"`:** 4.8 µm chains at $N = 8$ and 12 ($\chi = 32$) and $N = 16$
  ($\chi = 64$), on the CPU, in complex128. $N = 20$, 28 and 32 tripped the truncation guard and
  are refused; nothing beyond $N = 16$ is claimed. Its codes can't be bypassed in v0.1. No error
  estimate is shown.
- **Not built yet:** Krylov gradients, non-diagonal observables, trainable positions, several
  GPUs, forward-mode differentiation ([What it doesn't do yet](../emulator.md#what-it-doesnt-do-yet)).
- **`tol` bounds the cell model's error only:** the error against the cell model at `dt`, each
  channel held at its midpoint value. The cell model's own error against a continuous pulse
  falls as $dt^2$ and isn't estimated. On one 4-atom problem with a 2 ns cell, it put the
  gradient 1.5871919143569824e-3 (relative) from a continuous-time reference
  ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#gradients-against-a-continuous-pulse)).
- **`cells="cf4"`** is opt-in. Its gradient against a continuous pulse was measured on one
  problem (the knots problem, $N = 4$ and 8): within 1e-5 at `dt` of 2 and 5 ns, not at 10 ns;
  other programs, sizes and `dt` aren't claimed. It isn't built for the blockade and tensor
  spaces, `noise="hardware"`, the density matrix or the trajectory gradient, and it needs a
  phase that is constant within each cell. Remote jobs don't carry it.
- **`method="auto"` at $N \le 4$ on the CPU** runs `dense`, which shows no error estimate (it
  is exact for the cell model).
- **CPU threads:** `threads="auto"` only lowers torch's count, for $2^N B \le 4096$; above
  that, torch's count is left as it is. The gradient's backward pass isn't covered, and the
  count is process-wide (runs from several Python threads share it).
- **CPU speed at $N = 8$:** 0.2.0 takes 0.71× 0.1.0's time, short of the 0.55 target; no
  speed-up is claimed at this size.
- **Single precision on a GPU** didn't reach `tol=1e-5` on the 3 µs P-a chain at 14 to 18 atoms
  (cosmiq 0.1.0, torch 2.15.0, one RTX 3090, 8 December 2026). The smallest errors of the
  settings tried: 1.3514391077606991e-5 at $N = 14$, 2.6608745032352665e-5 at $N = 16$ and
  2.858860985910372e-5 at $N = 18$. Such a run warns from 0.1.1, and from 0.2.0 a `tol` below
  single precision's rounding floor is refused (`ENG_TOL_SINGLE`; `unverified=` bypasses it)
  ([GPU, precision and memory](../emulator.md#gpu-precision-and-memory)).
- **Single precision:** a run whose own error estimate exceeds `tol` raises the accuracy
  warning; it isn't refused or marked unverified. Check `report.error_estimate`.

## The digital path and Qiskit

- At most 16 qubits; terminal measurement only; no moves, zones or pulse-level CZ; no gradients
  through the primitives; no error mitigation; no shot noise in the estimator; no CUDA claim.
- `max_memory=` there is a planning budget, not a bound: the process's peak memory wasn't
  measured ([Sizes, memory and the simulator](../digital.md#sizes-memory-and-the-simulator)).
- The remote estimator's statistics aren't compared with a reference by any test
  ([Remote](../qiskit.md#remote)).

## The library and QEC

- **No quantum benefit is claimed**, for any method. On NARMA2 the reservoir beats ridge on the
  raw window but loses to simple polynomial baselines, by about a factor of 4. MIS quality is
  graded only on the dense, full-space emulator ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/library-evidence.md)).
- **QEC:** no persistent loss, no leakage, no qLDPC codes, no BP or OSD decoders; a pure-Python
  decoder; not on the virtual QPU; no novelty claim. Reproducibility only on the same Stim
  version, machine architecture and SIMD width ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/qec-evidence.md)).

## Exports

- No noise, $N \le 6$, and the set of 12 tested programs only. On Braket's local simulator a
  sudden change can take effect one step late
  ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/export-evidence.md#brakets-late-step)).

## PennyLane

- Single-qubit gates around analog blocks: no multi-qubit gates, no noise channels, no
  mid-circuit measurements, no higher-order derivatives; torch and autograd only
  ([What it doesn't do](../pennylane.md#what-it-doesnt-do)).

## Runs and remote jobs

- **Remote runs and sweeps** run on GPU boxes only (`emu:gpu`) and need a plan with GPU time.
  `train.local` runs the same code on your machine.
- **Practice runs** model only some of the site's submit rules, and none of its queue waits,
  maintenance windows or target status. CUDA is untested there.
- **Sweeps** were tested against simulated sites only, not on real boxes.
- **A remote run** whose box dies is declared lost within about 160 s; a site outage longer than
  the run's last 30 s at its end leaves it `failed` with `RESULT_MISSING`
  ([the runtime reference](https://github.com/Identity-Operator/cosmiq/blob/main/reference/runtime.md#named-limits)).

The size limits of a remote job:

| Limit | Value |
| --- | --- |
| A job | 1 MiB of canonical JSON |
| Rows per job | 4,096 |
| A result | 8 MiB inline (`too_large` above) |
| Shots | $10^6$ per row, $10^7$ per job |
| A job's run time | the session's `max_minutes`, at most 24 hours |
| A virtual QPU job | at most 256 rows, 1 to 1,000 shots a row, and 100,000 shots in all (shots $\times$ rows) |
| Results | kept 24 hours after they are first fetched |

And of a run's package and state:

| Limit | Value |
| --- | --- |
| `cfg` | JSON, at most 64 KiB |
| The package | at most 2,000 files, 64 MiB unpacked and 16 MiB compressed |
| A checkpoint | at most 32 MiB |
| An event | at most 4 KiB; after 20,000 events the rest are dropped |
| A sweep | 1 to 16 points, on 1 to 3 boxes at once |
