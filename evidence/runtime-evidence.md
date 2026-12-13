# The runtime: the evidence

What was tested and measured for [the runtime](../docs/runtime.md), with the numbers as recorded. The
tests are in cosmiq's repository under `tests/runtime/`; their pass rules were written before
they ran.

## Resuming on the CPU

A resumed run continues bitwise identical to an uninterrupted run started with the same seeds,
on the same machine, thread count and versions. On CUDA, nothing like that is claimed yet.

| Device | Claim, and the tests behind it |
| --- | --- |
| CPU | A resumed run continues bitwise identical to an uninterrupted run started with the same seeds (Python, NumPy, torch), on the same machine, thread count and versions. Tested on 10 Nov 2026, 2 threads a run, torch 2.14.1+cpu, on Linux: two fresh runs of 200 steps and one stopped at step 99 and resumed, all bitwise equal in state, generators and result; and 2,000-step runs stopped (SIGINT at steps 963, 608 and 1108), killed (SIGKILL after the commits at 699, 899 and 999, after a failed commit at 1099, and with a byte flipped in the newest checkpoint), and run plainly against `train.local`, every continued run bitwise equal to the uninterrupted one in state, generators and result. Without seeding all three generators, the model's state still matched in the 200-step test, but the generators' states didn't |
| CUDA | No claim. A test on a real GPU box (two fresh 200-step runs and one stopped at step 99 and resumed in the same session, all bitwise equal) is still to run; until it passes, nothing is claimed about a CUDA run continuing after a resume |

A save itself changes no generator state or value (tested every time), and a resume restores
the saved state bitwise (tested every time).

## Stops and step times

These numbers help you size a run; they aren't a promise for your model.

- **A stop's delay** is the rest of the current step plus the save. On the test model (10 of 10
  stops, each signalled as its step began, 13 runs sharing the machine): signal to committed
  checkpoint at most 2.64 s, save plus commit at most 0.031 s. With longer steps the first
  number grows with the step.
- **The test model** is a 12-atom chain, 0.32 µs, 16 cells of 0.02 µs, batch 8, adjoint
  gradients, complex128: 0.627 s a step on the CPU (the mean of steps 2-20 of one run alone,
  2 threads, torch 2.14.1+cpu, 10 Nov 2026). It isn't a program cosmiq-ref-1 would take: its 9
  knots are 0.04 µs apart, under the device's 0.052 µs minimum segment, so it runs untargeted,
  with `spec=cosmiq-ref-1` (its $C_6$) and `dt=0.02`.
- **The same model over 4 µs** (1,000 cells of the 4 ns clock): 19.31 s a step on a 15-thread
  server CPU and 10.05 s on one consumer GPU (torch 2.8.0, 10 Nov 2026). At small sizes the
  emulator's cost is per call and per cell, so long pulses train slowly.

## Practice runs

A practice run's totals are the site's formula applied to the jobs the run sent (tested), and
they equal the virtual QPU pool's own stored totals for the same loop.

- **Against the pool**, 15 Nov 2026: a fixed loop of `cq.remote.session("vqpu:cosmiq-ref-1")`
  jobs ran twice, once as a practice run (the snapshot fetched from the site, nothing sent) and
  once on a local copy of the site, where the real virtual QPU pool ran them. Both gave 18
  jobs, 636 shots and $\sum$ `projected_seconds` 354.0: a relative difference of 0.0, against
  the bound 1e-9. It ran against a local copy of the site, not the production site.
- **The same run, again:** the same seed, snapshot and single-threaded order of jobs give a
  byte-identical job log on the CPU, on the same machine, thread count and versions
  (`tests/runtime/test_rehearse.py`: two runs with seed 11, the same supplied snapshot; a
  third with seed 12 gives other lease seeds).
- **CUDA is untested** for practice runs.

## Remote runs

Remote runs on `emu:gpu` were tested on real GPU boxes:

- **Resume is bitwise on the CPU** after a stop, a killed process, a corrupted checkpoint, or
  the loss of the whole box with a resume on a fresh one. It was graded twice from one run,
  after a fault in the first grading script was fixed.
- **A site outage of up to 10 minutes loses no remote run:** it passes at outages of 45 s, 60 s
  and 600 s.
- **No remote run starts twice, and none is orphaned:** 50 of 50. Earlier attempts failed only
  on faults in the test harness, each recorded.
- **A lost box is detected within 160 s;** in the test, it was detected in 124 s.
- **CUDA:** as on the CPU table above, no claim that a run on CUDA continues bitwise after a
  resume.

## Sweeps

Sweeps (`tests/runtime/test_sweep.py`) were tested against simulated sites in the same process,
not on real boxes: 7 points on 2 boxes, a plan allowing 1 and 0 jobs at once, a 429 and dropped
creates, a process killed after 3 starts and the sweep run again with the same key in a new
process (and after an edit), a failing point, and Ctrl+C. Not built yet: a shared pool of jobs
and box reuse, and CPU boxes. On real boxes, only the two-point sweep under
[In production](#in-production) has run.

## In production

The site's remote runs were run end to end with a released client, on a paid account and a
temporary API key revoked afterwards. The 0.1.0 client ran on 12 Dec 2026, and the 0.2.0
client on 13 Dec 2026, against the GPU image that carries cosmiq 0.2.0. Each time:

- `train.submit` on a kept `emu:gpu` session queued the run, with no version refusal.
- `stop()` mid-run ended it `stopped`, with a checkpoint.
- `run.resume(session=...)` on the same box completed, its first logged step right after that
  checkpoint, on CUDA.
- `cq.runtime.sweep(..., boxes=2)` with two points completed both, each on its own box, on
  CUDA.
- No run was left active. The sweep's sessions ended on their own when their runs did; the kept
  session was closed by the script.

It covers one small training function. It is no claim about long runs, large checkpoints or
CPU boxes.

## Remote jobs

- **SPSA and finite differences on a box** equal the local estimate bitwise, in the same image
  at the same precision; across machines they agree statistically.
- **A virtual QPU session's caps** hold within one process, across its threads (500 random
  sequences of analog and digital jobs on 1 to 8 threads), except a job booked above its
  projection that was already running when cancelled. They aren't enforced across processes,
  or by the site. A projection that changes after the status read is caught when the job is
  accepted, and that job is cancelled while queued. Tested against simulated sites in the same
  process; not run on real boxes.
