# Named limits

What cosmiq doesn't do, doesn't claim, or hasn't measured, collected from the guides.

## Everywhere

- **No validation against hardware.** Every accuracy figure is code against code: cosmiq's own
  exact references, Braket's and Pulser's simulators, Qiskit, Stim. No claim is made about any
  real QPU, and `cosmiq-ref-1`'s digital profile models no vendor's machine.
- **Only the tested cells run.** Sizes, programs, precisions and devices outside them are
  refused by name ([Refusal codes](refusals.md)). A result that bypassed a refusal
  (`unverified=`) carries no accuracy claim of any kind.
- **Operating systems.** Tested on Linux at every release; macOS less often; on Windows, only
  the wheel's install and a small program with a gradient.
- **Bitwise pins.** 0.3.0's results are pinned bitwise on Linux (torch 2.14.1, AMD); macOS isn't
  re-measured.
- **Intel Macs** take PyTorch 2.2 and NumPy 1, on Python 3.11 or 3.12, so the `pennylane`,
  `qiskit` and `qec` extras aren't available there ([Installation](../get-started/install.md)).

## The emulator

- **CUDA:** no claim that a run on CUDA continues bitwise after a resume
  ([the runtime](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/runtime-evidence.md#resuming-on-the-cpu)). CUDA execution under `unverified=`
  was not run, in either space.
- **The density matrix:** within its size limits (`DM_SIZE`, `DM_GRAD_SIZE`); complex128, on
  the CPU. **The trajectory gradient:** small registers only (`TRAJ_SIZE`), experimental, its
  variance not reported.
- **Memory estimates above the tested sizes** are checked at the measured cells only; they
  aren't claimed as bounds for other sizes, batches or cell counts.
- **`space="blockade"`** shows no error estimate (its self-check failed as a bound). Its 20 ns
  step error is measured up to the exact size and on a few larger programs, and nowhere else.
  Time and memory were measured at one size only, on a GPU
  ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#the-20-ns-step)).
- **`space="tensor"`:** the tested chains and bond dimensions only, on the CPU, in complex128.
  Larger chains tripped the truncation guard and are refused; nothing beyond the tested sizes is
  claimed ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#the-tensor-spaces-cells)). Its codes can't be
  bypassed. No error estimate is shown.
- **Not built yet:** Krylov gradients, non-diagonal observables, trainable positions, several
  GPUs, forward-mode differentiation ([What it doesn't do yet](../emulator.md#what-it-doesnt-do-yet)).
- **`tol` bounds the cell model's error only:** the error against the cell model at `dt`, each
  channel held at its midpoint value. The cell model's own error against a continuous pulse
  falls as $dt^2$ and isn't estimated; on one small problem it was the largest part of the
  gradient's error against a continuous-time reference
  ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/emulator-evidence.md#gradients-against-a-continuous-pulse)).
- **`cells="cf4"`** is opt-in. Its gradient against a continuous pulse was measured on one
  problem ([the knots problem](https://github.com/Identity-Operator/cosmiq/blob/main/benchmarks/sdk-comparison/README.md)): measured at small step sizes; not at the largest step
  tested. Other programs, sizes and `dt` aren't claimed. It isn't built for the blockade and tensor
  spaces, `noise="hardware"`, the density matrix or the trajectory gradient, and it needs a
  phase that is constant within each cell. Local runs only: remote sessions,
  `cq.remote.local()` and the `cosmiq.remote` PennyLane device refuse it (a `RemoteError`,
  `cells_local_only`).
- **`method="auto"` at $N \le 4$ on the CPU** runs `dense`, which shows no error estimate (it
  is exact for the cell model).
- **CPU threads:** `threads="auto"` only lowers torch's count, for $2^N B \le 4096$; above
  that, torch's count is left as it is unless it is more than the usable CPUs (the affinity
  mask and the cgroup CPU quota on Linux, the CPU count elsewhere), which it is then lowered
  to; `method="density_matrix"` gets that rule at every size. The gradient's backward pass
  isn't covered, except that the compiled engine's part of it is held to the usable CPUs. Each
  Python thread has its own count: runs from several threads at once each run at their own,
  and each thread gets its own back, with nothing left set.
- **CPU speed at $N = 8$:** no speed-up over 0.1.0 is claimed at this size.
- **Single precision on a GPU:** a `tol` below its rounding floor is refused (`ENG_TOL_SINGLE`;
  `unverified=` bypasses it). A run that isn't refused but whose own estimate ends above `tol`
  warns; it isn't refused or marked unverified. Check `report.error_estimate`, or use
  `precision="auto"` or `"double"` when `tol` matters
  ([GPU, precision and memory](../emulator.md#gpu-precision-and-memory)).

## The digital path and Qiskit

- At most 16 qubits; terminal measurement only; no moves, zones or pulse-level CZ; no gradients
  through the primitives; no error mitigation; no shot noise in the estimator; no CUDA claim.
- `max_memory=` there is a planning budget, not a bound: the process's peak memory wasn't
  measured ([Sizes, memory and the simulator](../digital.md#sizes-memory-and-the-simulator)).
- The remote estimator's statistics aren't compared with a reference by any test
  ([Remote](../qiskit.md#remote)).

## The library and QEC

- **No quantum benefit is claimed**, for any method. On NARMA2 the reservoir beats ridge on the
  raw window but loses to simple polynomial baselines. MIS quality is
  graded only on the dense, full-space emulator ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/library-evidence.md)).
- **QEC:** no persistent loss, no leakage, no qLDPC codes, no BP or OSD decoders; a pure-Python
  decoder; not on the virtual QPU; no novelty claim. Reproducibility only on the same Stim
  version, machine architecture and SIMD width ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/qec-evidence.md)).

## Exports

- No noise, small registers, and the set of tested programs only. On Braket's local simulator a
  sudden change can take effect one step late
  ([the evidence](https://github.com/Identity-Operator/cosmiq/blob/main/evidence/export-evidence.md#brakets-late-step)).

## PennyLane

- Single-qubit gates around analog blocks: no multi-qubit gates, no noise channels, no
  mid-circuit measurements, no higher-order derivatives; torch and autograd only
  ([What it doesn't do](../pennylane.md#what-it-doesnt-do)).

## Runs and remote jobs

- **Remote runs and sweeps** run on GPU boxes only (`emu:gpu`), and need an API key and a
  plan with GPU time. `train.local` runs the same code on
  your machine.
- **Practice runs** model only some of the site's submit rules, and none of its queue waits,
  maintenance windows or target status. CUDA is untested there.
- **Sweeps** were tested against simulated sites only, not on real boxes.
- **A remote run** whose box dies is declared lost within a few minutes; a site outage at the
  very end of a run can leave it `failed` with `RESULT_MISSING`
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
