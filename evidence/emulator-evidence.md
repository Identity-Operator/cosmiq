# The emulator's evidence

This page holds the detail behind [the emulator](../docs/emulator.md)'s claims: how each simulator
models the device, where it is allowed to run, what it was tested against, and the numbers. The
numbers are copied as recorded, unrounded, next to the rule they had to meet. "Agrees with" means
code against code: cosmiq's simulators against cosmiq's own exact references. Anything not
listed here is not measured, and not claimed.

## The full space

### Time comes in cells

The emulator steps through the schedule in cells of length `dt`, the device's clock by default
(4 ns on `cosmiq-ref-1`), and holds every channel at its value at the middle of the cell, as the
device plays it in cosmiq's model ([Conventions](../docs/conventions.md)). The engine's substeps only
control its own error inside a cell; they don't turn the staircase back into a ramp. An
untargeted schedule can use finer cells: `run(schedule, spec=spec, dt=0.001)`. Every breakpoint
must sit on the `dt` grid; one that doesn't is refused, by name, because the cell around it would
be sampled wrong.

### Gradients

The default gradient is a reversible adjoint: it keeps only the final state and rebuilds the
earlier ones on the way back. Its own check compares the rebuilt initial state with the real one;
above the threshold below, the engine recomputes the gradient by $\sqrt{n_t}$ checkpointing, and the
report says so. Tested in `tests/emulator/test_adjoint.py`.

| Precision | The adjoint's check must stay below |
| --- | --- |
| complex128 | 1e-8 |
| complex64 | 1e-4 |

### The noise model, key by key

`noise="device"` uses every key below that the device's calibration has a value for, and
`noise="hardware"` adds the last row. Keys are checked when a device loads: a typo is an error.
A calibration's `valid_from` and `valid_until` are ISO 8601 times with a time zone.

| Key | Kind | What cosmiq models |
| --- | --- | --- |
| `filling.vacancy_probability` | discrete draw | an empty site: its drive is zeroed; densities leave it out |
| `spam.preparation_error` | discrete draw | **cosmiq's model:** the atom isn't driven, is present, and reads as ground |
| `loss.sequence_probability` | discrete draw | lost at readout (label 2), whatever the outcome; no effect on expectation values |
| `laser.amplitude_sigma` | jitter | $\Omega\,(1 + \sigma\xi)$ per noisy run |
| `laser.waist` | jitter | **cosmiq's model:** the beam travels along $y$, so $\Omega_i = \Omega \exp(-x_i^2/w^2)$ |
| `laser.detuning_sigma` | jitter | a global $\Delta$ jitter per noisy run |
| `laser.detuning_offset_sigma` | jitter | one global $\Delta$ offset per calibration snapshot, seeded by its id |
| `thermal.doppler_sigma` | jitter | a $\Delta$ offset per atom per noisy run |
| `thermal.position_sigma` | jitter | position jitter per atom per noisy run |
| `local.weight_sigma` | jitter | each local weight $c_i (1 + \sigma\xi)$ per noisy run |
| `local.crosstalk` | jitter | an atom within $1.5\times$ the nearest-neighbour distance of an addressed atom gets that fraction of its detuning |
| `spam.false_positive`, `spam.false_negative` | readout | $g$ read as $r$, and $r$ read as $g$, on shots and exactly on expectation values |
| `coherence.*`, `ramp.*` | during the sequence | `noise="hardware"` only. cosmiq-ref-1's ramp corrections (at 52, 100 and 200 ns) are cosmiq's model, not a measurement: the amplitude reached is $1 - \exp(-t/\tau)$ with $\tau = 25\,\mathrm{ns}$ |

- **Without shots**, values are averaged over $K$ noisy runs (100 by default), with the readout
  errors applied exactly. The jitter is reparameterised ($\text{value} + \sigma\xi$ with $\xi$
  fixed), so gradients reach the pulse.
- **With shots**, there is one noisy run per shot up to 1,000; above that, the shots are spread
  over the runs, and shots of one run share all its draws. The report gives the effective
  sample size.
- **Trainable noise values:** the jitter keys and the readout errors, given as 0-d tensors that
  require grad. `thermal.position_sigma` (positions aren't differentiated) and the discrete
  draws are refused as tensors, since a gradient would silently miss them.
- When nothing is drawn per run (no noise, or only readout errors and loss), one evolution per
  row is exact, and $K$ is 1.
- Every draw comes from a CPU float64 generator seeded per (row, run) from one root seed, so a
  run reproduces whatever its batch split. Results reproduce per device and precision.

### Hardware noise on the default simulator

`noise="hardware"` adds three mechanisms during the sequence.

- **Decay and dephasing, by quantum jumps.** Per atom, relaxation $L_1 = \sqrt{1/T_1}\,|g\rangle\langle r|$
  (`coherence.t1_rydberg`) and dephasing $L_2 = \sqrt{2 \cdot \text{rate}}\; n$
  (`coherence.dephasing_rate`), as in Pulser's standard model. Each noisy run evolves under the
  damped Hamiltonian and is renormalised at the end of every cell; a jump is applied at the cell
  boundary nearer to where it falls due. A jump at a cell's start acts on the state the cell
  started from, and the cell runs again from the jumped state, so a cell can hold more than one
  jump.
- **The lasers' rise time.** The global amplitude passes through a first-order low-pass filter
  whose time constant comes from the `ramp.rabi_correction_*` values, which must agree within
  2% (cosmiq-ref-1: $\tau \approx 24.9\,\mathrm{ns}$). For cosmiq-ref-1-future, a fraction
  $A \approx 0.5$ of the amplitude goes through the filter and the rest passes straight.
  Corrections that fit neither model are refused. The phase and detunings aren't filtered.
- **Loss during the sequence.** The atoms the readout-loss draw loses are lost at a uniformly
  drawn time: at the end of that cell the atom is measured, put in g, and no longer driven. It
  reads as lost; expectation values leave it out.

**Its bias.** Placing each jump at the nearer cell boundary makes the scheme second order in
the cell (the trapezoid rule's unravelling of the cell's jump term). The bias below was computed
exactly for one atom on the 4 ns clock, with no sampling; it falls by 4 when the cell halves.
Up to 0.3.0 every jump went to the end of its cell, which was first order, with a bias 100 to
800 times larger in these cases.

| Case | Bias in a density | The noise's own effect |
| --- | --- | --- |
| dephasing 0.5/µs, resonant $2\pi \cdot 1\,\mathrm{MHz}$ drive for 0.8 µs | +3.9e-6 | 0.045 |
| dephasing 1/µs, the same drive | +5.5e-6 | 0.082 |
| relaxation alone, $T_1 = 0.8\,\mathrm{\mu s}$ | −1.6e-6 | |
| cosmiq-ref-1's own rates, $2\pi \cdot 2.5\,\mathrm{MHz}$ drive, $\Delta = 2\pi \cdot 2\,\mathrm{MHz}$, 4 µs | +5.3e-6 | 0.037 |

The default simulator runs `"hardware"` forward only, with `method="split"` (`"auto"` resolves
to it); `"krylov"`, `"dense"` and Triton are refused. Its error control runs on the problem
without damping or jumps, so the report's error estimate is the noiseless one, and the jumps'
part is statistical (the report gives the jump counts). A run took 1.5 to 1.6 times as long as a
`"device"` run at 8 to 16 atoms. Not modelled: transfer to nearby Rydberg states by black-body
radiation, decay to dark states, and leakage.

### The density matrix

`method="density_matrix"` solves the cell model's master equation to the integrator's `tol`,
with every noise model. It was checked against a dense solver of the same equation
(`tests/emulator/test_density.py`).

| Check | Rule | Result |
| --- | --- | --- |
| against a dense solver at $N \le 4$, `tol=1e-11` | | $\rho$ within 1e-10 |

- **Where it runs:** up to 12 atoms forward and 10 with a gradient; complex128 on the CPU only,
  the only place it was tested; not on Triton, and not with `keep_state=True`. The virtual QPU
  and the job format refuse it.
- **How:** $\rho$ is held as a state of $2N$ "atoms" (its ket and bra bits) on the default
  engine's kernels, with each substep wrapped in the exact single-atom decay channels; second
  order.
- **Noise:** decay and dephasing need no noisy runs ($K = 1$); the discrete draws and the
  jitter are drawn per row as for the state vector. Loss during the sequence keeps its meaning,
  with an exact measurement.
- **Gradients** come from autograd through the integrator, each cell checkpointed; memory grows
  with the number of cells.

### The trajectory gradient

`gradient="trajectory"` (experimental) takes gradients through `noise="hardware"`'s jumps and
losses. Its gradients were tested up to 6 atoms against the density matrix's, for decay, loss
and both, and it is unbiased within its standard error against the scheme's exact expectation
for one atom (`tests/emulator/test_trajectory.py`).

- **How:** the forward run records each noisy run's jumps and loss measurements; the same runs
  are then replayed under autograd, each cell checkpointed, with the recorded events applied
  where they happened. The gradient is the pathwise one within each record plus a score-function
  term over the records, with a leave-one-out baseline.
- **Where it runs:** `noise="hardware"` with decay or loss acting; the default method on the
  CPU, complex128, order 2; up to 6 atoms; in one memory chunk. 4,096 noisy runs by default.
- **Its bias** is the jump scheme's (second order in the cell, above): it estimates the gradient
  of what the jumps average to. The report doesn't give its variance.
- **Refused:** a run in which a jump falls due with no atom in r, and gradients with respect to
  durations or `dt`. Memory grows with the number of cells. The job format refuses it.

### Single precision

In complex64, the default engine's error estimate adds a rounding term of
$\kappa \sqrt{N} \cdot \mathrm{eps}$ per rotation layer, with $\kappa$ measured per backend. With
the larger $\kappa$ a run reports a missed `tol` sooner, and under `precision="auto"` on a GPU it
moves sooner to complex128 (or to `krylov` in complex64 from 20 atoms). In complex128 the term is
negligible.

| Backend | $\kappa$, order 2 | $\kappa$, order 4 |
| --- | --- | --- |
| `torch-kron` | 0.1 | 0.05 |
| `torch-ref` | 0.3 | 0.2 |
| Triton | `torch-ref`'s, until measured on a GPU | |

A gradient run on Triton also runs the backward pass's reductions in Triton, after a one-time
self-test. Under `backend="auto"` they stay on `torch-kron` until a GPU measures them faster.

## The blockade mode

### The model

`space="blockade"` evolves only the configurations the blockade allows, with the blockade's
effect folded into an effective Hamiltonian: the third-order Schrieffer-Wolff Hamiltonian on the
blockade subspace, keeping the third-order terms whose two flips are within two lattice
spacings. It runs on 20 ns cells, not the device's 4 ns clock, each one Chebyshev expansion at
the cell's midpoint, and reads the result in the lab frame. The interaction uses the register's
actual positions; the blockade graph uses the matched shape's.

- **No error estimate.** Its self-check estimate turned out not to be a bound in testing, so none
  is computed or claimed.
- **Two checks on every run,** for every batch row before any row runs: the regime check,
  $G/(\Omega w) \ge \kappa = 10$ on every blockade edge in every driven cell, with
  $G = V - \max(\Delta + \text{local detuning})$; and the jump rule, which caps a phase step's
  leakage estimate $(\Omega w/2G)^2 \cdot 4 \sin^2(\delta\varphi/2)$ at 1e-4 on every edge.
  Below $\kappa$, measured errors reached 0.44; the check is necessary, not sufficient.
- **Gradients** come from autograd, each cell checkpointed; only class f's values, only final
  densities.
- **Precision and device:** complex128 on the CPU at every cell; complex128 on CUDA and
  complex64 only at the cells listed below.
- **Also refused:** `keep_state`, `initial=`, `diagonal()`, `dt=` other than 0.02, `method=`,
  `backend=` or `tol=` other than their defaults, `samples_only=True`, gradient modes other than
  `"auto"`, `"checkpoint"` or `"none"`, and a device whose $C_6$ isn't
  $5420158.53\,\mathrm{rad \cdot \mu m^6/\mu s}$.
- **Only in your process:** a job carries no space, so remote sessions, `cq.remote.local()` and
  the remote PennyLane device refuse it (`blockade_local_only`) rather than run the full space.

### The program classes

A program matches a class as a function of time: $\Omega$ and $\Delta$ must equal the class's
within 1e-6 rad/µs at every time, and a phase step must sit at $t = 2\,\mathrm{\mu s}$ within
1e-9 µs. Every class lasts 4 µs. $\Omega_\mathrm{max} = 2\pi \cdot 2.4\,\mathrm{MHz}$
(15.079644737231007 rad/µs).

- **a. Sweep.** $\Omega$ `pwl([0, 0.5, 3.5, 4], [0, Ω_max, Ω_max, 0])`; $\Delta$ linear from −40 to
  113.09733552923255 rad/µs.
- **b. Constant drive.** $\Omega_\mathrm{max}$ and $\Delta = 0$.
- **c. Feature programs.** Tested, but refused: the tested ones all had a phase ramp and
  per-atom amplitude weights, which a cosmiq program can't express (its phase is piecewise
  constant, and its weights belong to the local detuning).
- **d. Kings sweep and constant drive.** The same two at the kings pairs, peak $\Omega$ 3.4, 2.2
  or 1.4 rad/µs, with the sweep's $\Delta$ scaled by $s$: at (4.8 µm, 3.4), $s = 0.2254695027135184$,
  $\Delta$ from −9.018780108540735 to 25.5; at (5.2 µm, 2.2), $s = 0.12992414899712462$, $\Delta$ from
  −5.196965959884984 to 14.694075072477807; at (5.6 µm, 1.4), $s = 0.08437966027007719$, $\Delta$
  from −3.375186410803088 to 9.543114749407573.
- **e. A single phase step,** `pwc([0, 2, 4], [φ0, φ0 + δφ])` with $|\delta\varphi| \le 0.3$, inside
  a or b (d on kings), whose program without the step must itself be allowed there.
- **f. Gradients.** Exactly `pwl([0, 0.5, 2, 3.5, 4], [0, θ0, θ1, θ2, 0])` for $\Omega$ and
  `pwl([0, 2, 4], [θ3, θ4, θ5])` for $\Delta$, with $\Omega \in [6.2127201606066995, 15.079644737231007]$
  and $\Delta \in [-89.59489001081295, 113]$ rad/µs (kings at 4.8 µm: $\Omega \in [1.4007789251102427, 3.4]$,
  $\Delta \in [-99.21035395202898, 25.5]$).

### The blockade mode's cells

Registers are 4.8 µm apart (kings also at 5.2 and 5.6 µm, each with its own peak $\Omega$; the
5.15–5.45 µm band is refused), every atom within 0.01 µm of its place after a translation;
rotated or reflected registers don't match. Chains run at 8, 12, 16, 20, 24 and 28 atoms only,
with nothing in between; triangular patches (odd rows shifted by half a spacing) at
$3 \times 3$, $3 \times 4$, $4 \times 4$, $4 \times 5$, $4 \times 6$, $4 \times 7$, $5 \times 6$, $4 \times 8$
and $5 \times 7$; square registers at $3 \times 4$, $4 \times 4$, $4 \times 5$ and $4 \times 6$; kings
registers (`blockade="kings"`, diagonals blockaded too) at those and $3 \times 3$.

| Family | a. sweep | b. constant | d. kings | e. one step | f. gradients | complex64 (CUDA) |
| --- | --- | --- | --- | --- | --- | --- |
| chain | 8–24, all observables; 28, densities | 8–28, all | | 12–24 | 8–16 | a at 24; b at 24 and 28; densities |
| triangular | 9–24, all; 28–35, densities | 9–35, all | | 12–24 | 12–16 ($3 \times 3$ refused) | a and b at 24, 28 and 32; densities |
| square | 12–24, all | | | 12–24 (inside a) | 12–20 ($4 \times 6$ refused) | |
| kings | | | its three pairs, 9–24 | (4.8, 3.4), 12–24 | (4.8, 3.4), 12–24 | |

- **"All observables"** means densities, the correlations of the blockade graph's pairs, the
  final bitstring distribution and shots. Projector probabilities and other correlations aren't
  claimed.
- **Noise:** readout errors only, on the CPU (an exact map on bitstrings).
- **complex128 on CUDA:** chain a at 24, b at 24 and 28, e at 24 inside the constant drive;
  triangular a at 24, 28 and 32, b at 24, 28, 30 and 32, e at 24 inside the constant drive; kings
  d at 24 at its three pairs, e and f at 24 at (4.8, 3.4). Nothing on square registers.
- **Refused by name, with why:** gradients on triangular $3 \times 3$ (they missed the 20 ns step's
  rule, below); gradients on square $4 \times 6$ (their check didn't fit the test machines'
  memory and time); square $4 \times 6$'s sweep on CUDA (no case of its own ran there); and every
  combination outside the table.

### Blockade accuracy against the full space

On every allowed cell, the blockade mode agrees with the full space on the same 20 ns cells
(exact up to 12 atoms, a reference computation above). 93 cells passed, 1 failed (the self-check
as a bound) and 7 weren't run (refused above).

| Cell | Worst density | Worst neighbour correlation | Worst TVD |
| --- | --- | --- | --- |
| chain 8–28, constant drive | 3.9e-5 | 1.6e-5 | 3.2e-4 |
| chain 8–24, sweep (28: densities) | 6.1e-5 (28: 4.0e-5) | 5.6e-5 | 1.2e-4 |
| triangular 9–35, constant drive | 8.7e-5 | 1.3e-5 | 9.7e-4 |
| triangular 9–24, sweep (28–35: densities) | 4.5e-5 (28–35: 5.9e-5) | 3.7e-5 | 3.4e-5 |
| feature programs, 20 each on triangular $4 \times 8$, square and kings $4 \times 6$ (refused) | 7.1e-5 | 6.8e-5 | 7.9e-5 |
| kings at its three pairs, 9–24, sweep and constant | 3.4e-4 | 1.3e-4 | 1.7e-3 |
| one phase step, ±0.05–0.3 at 2 µs, 12–24 (248 cases) | 2.7e-4 | | |
| **Rule** | 1e-3 | 1e-3 | 1e-2 |

Gradients against the reference Jacobian, relative: chain and triangular at most 7.4e-4, square
at most 6.6e-4, kings at most 1.1e-3. Shots must sit within 1e-2 of the exact distribution beyond
their sampling error, and complex64 within 1e-4 of complex128.

### The 20 ns step

The 20 ns cells add an error of their own, measured against the full space on the device's 4 ns
clock.

| Where | Programs | Density | Neighbour correlation | TVD |
| --- | --- | --- | --- | --- |
| up to 12 atoms, every allowed family and class, readout errors included | 73 | 3.604039731986697e-4 | 7.809280759994136e-5 | 2.0558870159661847e-3 |
| 16 atoms: chain and triangular a, b, e, f; square a, e, f; kings d, e, f at (4.8, 3.4) | 18 | 2.1106001409872122e-4 | 5.234678398454806e-5 | 1.4524851149723063e-3 |
| 20 atoms: kings f at (4.8, 3.4), random pulse 2 | 1 | 2.6837698148257237e-6 | 1.334908216277759e-10 | 4.846753031658949e-5 |
| **Rule** | | 1e-3 | 1e-3 | 1e-2 |

Triangular $3 \times 3$'s gradient layout missed the density rule at 1.0022708198137997e-3 (random
pulse 2), so it is refused. At every other size and program, including the kings pairs at 5.2
and 5.6 µm above 12 atoms, the step's error is not measured, and not claimed.

### On a GPU

The production code was run on one NVIDIA GPU (torch 2.14), one case per cell, every branch.

| Check | Result | Rule |
| --- | --- | --- |
| complex128 on CUDA against the stored CPU numbers (densities and correlations every 200 ns) | 2.5979218776228663e-14 | 1e-8 |
| the same against the prototype rerun on the same machine, final distribution included | 7.105427357601002e-15 | 1e-8 |
| kings $4 \times 6$ through `Emulator(device="cuda", space="blockade")`, final values | 9.992007221626409e-16 | 1e-8 |
| kings $4 \times 6$ gradients on CUDA against the CPU's Jacobian | 1.8262494536424088e-13 | 1e-8 |
| complex64 against complex128, densities every 200 ns | 3.985911299797529e-6 | 1e-4 |
| complex64, forward then reverse drift | 8.681856605778543e-6 | 1e-4 |
| shots on CUDA, kings $4 \times 6$ (10 cases, 20 draws of 10,000) | 6.381504520596999e-4 | 1e-2 |
| shots on the CPU, 132 cases up to 24 atoms (313 branches) | 1.301462513918499e-3 | 1e-2 |

Time and memory were measured at one case only: the chain 28 sweep in complex128 on CUDA took
335.7546844482422 s and peaked at 8.759590148925781 GiB of GPU memory (that cell is itself
refused on CUDA). Elsewhere they are not measured, and none is claimed.

### The memory guard

A blockade call that bypassed a refusal meets a memory guard of its own; a tested call doesn't.
Before anything of the subspace's size is allocated, the guard counts the subspace exactly and
estimates the call's memory as a sum of bounds (the stored structure, the build's temporaries,
one cell's expansion, the readout and, with a gradient, the saved states and the autograd
graph), plus a fixed allowance for the runtime. The graph's share is fitted, not derived: 4,096
bytes per operation, fitted on the six gradient cells of the measured-peak check below.

Above the budget (`max_memory=`, else half the machine's RAM or, on Linux, the memory available
if less; on CUDA 80% of the free memory) the call is refused with `BLK_MEMORY`. A strict
emulator refuses `max_memory=` (`BLK_OPTIONS`). Near a two-photon resonance a gradient run can
need more memory than estimated.

### The memory guard against measured peaks

Every measured case held: the estimate was at least the measured peak (peak RSS less the RSS
before the call). Each case ran in a fresh process on a rented Linux CPU machine (48 CPUs,
125.8 GiB of RAM, torch 2.14.1, 4 threads per case). Forward runs are the sweep (kings: class d),
gradient runs the class f layout, densities only. The ratio is reported, not a rule. The
gradient cells other than chain 24 are the ones the graph term was fitted on, so they don't
test it.

| Cell | Run | Batch | Subspace size | Estimate (GiB) | Peak RSS (GiB) | Estimate/peak | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chain 16 | forward | 1 | 2584 | 0.278 | 0.030 | 9.19 | 2.8 |
| chain 16 | forward | 8 | 2584 | 0.278 | 0.028 | 9.79 | 22.4 |
| chain 16 | gradient | 1 | 2584 | 1.845 | 0.514 | 3.59 | 27.3 |
| chain 16 | gradient | 8 | 2584 | 12.665 | 3.267 | 3.88 | 196.4 |
| chain 24 | forward | 1 | 121393 | 2.362 | 1.219 | 1.94 | 298.8 |
| chain 24 | gradient | 1 | 121393 | 8.925 | 2.105 | 4.24 | 2416.5 |
| triangular $4 \times 6$ | forward | 1 | 9945 | 0.564 | 0.217 | 2.60 | 13.1 |
| triangular $4 \times 6$ | forward | 8 | 9945 | 0.564 | 0.217 | 2.60 | 119.2 |
| triangular $4 \times 6$ | gradient | 1 | 9945 | 4.063 | 0.696 | 5.84 | 85.8 |
| triangular $4 \times 6$ | gradient | 8 | 9945 | 27.289 | 3.918 | 6.97 | 1936.0 |
| kings $4 \times 6$ at (4.8, 3.4) | forward | 1 | 4375 | 0.363 | 0.079 | 4.60 | 3.8 |
| kings $4 \times 6$ at (4.8, 3.4) | forward | 8 | 4375 | 0.363 | 0.088 | 4.14 | 31.4 |
| kings $4 \times 6$ at (4.8, 3.4) | gradient | 1 | 4375 | 2.488 | 0.436 | 5.70 | 30.0 |
| kings $4 \times 6$ at (4.8, 3.4) | gradient | 8 | 4375 | 16.977 | 2.594 | 6.55 | 357.2 |

Not run (the machine's time): chain 24 gradient at batch 8 (estimate 46.226 GiB), chain 28
forward at batches 1 and 8 (14.649 GiB) and gradient at batch 1 (49.178 GiB), triangular
$4 \times 8$ forward at batches 1 and 8 (8.116 GiB) and gradient at batch 1 (24.895 GiB). Refused
there, as over half the machine's RAM: chain 28 gradient at batch 8 (222.636 GiB) and
triangular $4 \times 8$ gradient at batch 8 (112.152 GiB). These claim nothing.

The graph term was then checked on cells it wasn't fitted on, with the rule fixed before they
ran, on the same kind of machine. All 5 hold.

| Cell | Run | Batch | Subspace size | Estimate (GiB) | Peak RSS (GiB) | Estimate/peak | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chain 20 | gradient | 1 | 17711 | 3.020 | 0.667 | 4.53 | 87.2 |
| chain 20 | gradient | 4 | 17711 | 10.131 | 1.949 | 5.20 | 324.1 |
| triangular $4 \times 5$ | gradient | 4 | 2347 | 10.123 | 1.446 | 7.00 | 99.0 |
| square $4 \times 5$ | gradient | 1 | 6743 | 3.774 | 0.602 | 6.27 | 92.1 |
| kings $4 \times 5$ at (4.8, 3.4) | forward | 8 | 1213 | 0.275 | 0.027 | 10.20 | 13.4 |

## The tensor space

### The method

The state is a matrix product state with open boundaries, complex128 on the CPU. The Hamiltonian
is an exact matrix product operator holding every pair's interaction, from the actual positions.
Time runs on 20 ns cells with the Hamiltonian at each cell's midpoint, one symmetric two-site
TDVP sweep pair per cell. Local exponentials are Lanczos, to a residual of 1e-12 with at most
40 vectors; a stop above that warns, and a stop far above any passing run's is refused
(`TN_LANCZOS`). Truncation keeps singular values down to $10^{-10}$ of the largest, up to the bond
dimension, and a run whose summed discarded weight passes 1e-6 is refused (`TN_TRUNCATION`). The
discarded weight is a diagnostic, not an error bound; no error estimate is shown. Gradients are
reverse-mode autograd through this map, checkpointed cell by cell.

Every pair is kept because dropping the tail beyond 8 neighbours cost 6.8e-6 at 10 atoms and
2.0e-4 at 16 against the full space; with every pair, 1.1e-10 and 4.4e-9.

### The tensor space's cells

The register is `Register.chain(N, 4.8)`, every atom within 0.01 µm after a translation, on
cosmiq-ref-1's $C_6$. Class A is the blockade mode's class f layout (the sweep and three random
pulses were tested), with any values in its ranges; class B is the constant drive.

| Cell | Atoms (bond dimension) | Programs | Values |
| --- | --- | --- | --- |
| class A forward | 8, 12 (32); 16 (64) | the layout's ranges | densities, the full correlation matrix |
| class B forward | 12 (32); 16 (64) | the constant drive | densities, correlations |
| class A gradients | 8, 12 (32); 16 (64) | the layout's ranges (tested on the sweep and random pulse 1) | gradients of densities with respect to the six values |

Not claimed, and refused: 20, 28 and 32 atoms, and 16 at bond dimension 32, where a run tripped
the truncation guard (16 then passed at 64; 20 and 28 weren't retried); class B at 8 atoms,
which missed its rule (below); 10 atoms (tested, but not a cell); 24 and 48 atoms, whose
full-space references cost too much to run. None of the tensor space's refusals can be bypassed
in v0.1.

### Tensor accuracy against the full space

The tensor space agrees with cosmiq's full-space emulator on the same programs. Every value is
the largest absolute difference over the atoms (correlations in brackets, over the pairs).
Machine: a rented Linux CPU machine, 2 threads per process, torch 2.14.1, 14 Nov 2026; 16 atoms
on another, 15 Nov 2026. The full-space reference ran at `tol` 1e-10 up to 10 atoms, 1e-8 at
12 and 1e-7 at 16.

| Check (rule) | Atoms | Sweep | Random 1 | Random 2 | Random 3 | Class B |
| --- | --- | --- | --- | --- | --- | --- |
| same 20 ns cells (1e-6) | 8 | 2.4531232600821795e-10 (4.175636503234159e-10) | 1.4378858381736137e-09 (same) | 1.1166423341535392e-10 (1.1678511629975574e-10) | 7.982936534034479e-11 (2.135010224169065e-10) | **3.2458225981413236e-06 (same): fail** |
| same 20 ns cells (1e-6) | 10 | 1.059556604780798e-10 (1.5249246310133913e-10) | 8.707229104398806e-10 (same) | 1.5257309304850253e-10 (same) | 8.577893950700854e-11 (1.8871805507192363e-10) | **1.5154961448271553e-06 (2.193011794660027e-06): fail** |
| same 20 ns cells (1e-4) | 12 | 2.7004914970873983e-10 (6.01183547388473e-10) | 6.312264322350103e-10 (same) | 6.596197199559839e-11 (7.732086498846158e-11) | 8.694395203789895e-11 (1.9090135028321242e-10) | 1.7815916200092374e-06 (2.0687627320936652e-06) |
| same 20 ns cells (1e-4), bond 64 | 16 | 3.9959591191518484e-10 (9.697663783114763e-10) | 1.0239332437489423e-09 (1.0239349923502061e-09) | 5.874772890379631e-10 (5.874791209059538e-10) | 3.094640377288016e-09 (6.781714814718676e-09) | 7.161967560675997e-07 (1.6369877079425166e-06) |
| device's 4 ns clock, densities (1e-3) | 8 | 0.00026634526561919447 | 0.0001628740326078265 | 0.00035695272168354 | 0.0003038691767500712 | 3.2458009573410607e-06 |
| device's 4 ns clock, densities (1e-3) | 12 | 5.407525366529775e-05 | 9.917739453488283e-05 | 0.00017070773333308087 | 0.0003037261527227275 | 1.781568853997939e-06 |
| device's 4 ns clock, densities (1e-3), bond 64 | 16 | 8.536629129951567e-05 | 0.00024128273133572353 | 0.0001750778463211755 | 0.0003037291525843644 | 7.161628761132022e-07 |

Class B is claimed at 12 atoms with a difference like the one that failed at 8, because the rule
there is 1e-4. At both sizes the difference comes from the two-site method's projection while
the bonds are still small after the sudden drive.

Gradients of $L = \sum w_i \langle n_i \rangle$ with respect to the six values, against the full
space's on the same cells ($\lVert g - g_\mathrm{full} \rVert_\infty$):

| Atoms | Rule | Sweep | Random 1 |
| --- | --- | --- | --- |
| 8 | 1e-6 | 5.2472809151590805e-08 | 1.1354353377651671e-08 |
| 12 | 1e-3 | 7.38792385155014e-08 | 1.484336730438185e-08 |
| 16 (bond 64) | 1e-3 | 5.714325378787695e-07 | 1.288231992330191e-07 |

Every `TN_*` refusal is raised at its site (`tests/emulator/test_tensor_api.py`), and two
deliberately starved runs (bond dimension 4, 20 atoms) trip the truncation guard.

### Tensor run time and memory

One process per run, on the machines above. Anything else, including other machines and thread
counts, is not measured.

| Run | Seconds | Peak RSS (KiB) | Largest bond |
| --- | --- | --- | --- |
| 8 atoms forward: sweep / random 1 / 2 / 3 | 32.6 / 38.7 / 33.1 / 34.8 | 259436 / 259328 / 259740 / 260292 | 15 / 16 / 15 / 15 |
| 8 atoms gradient: sweep / random 1 | 238.2 / 230.6 | 3102068 / 3190588 | 15 / 16 |
| 12 atoms forward: sweep / random 1 / 2 / 3 / class B | 131.3 / 144.9 / 128.2 / 86.9 / 166.4 | 274552 / 272556 / 270984 / 271708 / 272960 | 32 |
| 12 atoms gradient: sweep / random 1 | 677.3 / 737.4 | 5803476 / 6107804 | 32 |
| 16 atoms forward (bond 64): sweep / random 1 / 2 / 3 / class B | 968.6 / 1191.4 / 814.4 / 460.5 / 1137.3 | 319484 / 327732 / 321024 / 323572 / 321000 | |
| 16 atoms gradient (bond 64): sweep / random 1 | 3183.6 / 3474.3 | 10926880 / 11697888 | |

At 16 atoms, random 3 and class B ran on 3 threads and the gradients on 9. In the 12-atom class B
and random 3 runs (and random 3 at 10 atoms), a Lanczos step reached 40 vectors above the 1e-12
residual (worst 4.38368553219427e-11); the run warned, the report recorded it, and the checks
passed as shown. The 16-atom random 3 and class B runs ran with the Lanczos refusal at 7e-8;
today's limit, 20 times the worst passing stop (3.441643285379835e-09), is 6.883286570759669e-08.

## Running outside the tested range

### What a bypassed call runs

- **The blockade mode:** a family's shape at another size runs on the same blockade-graph rule
  (built as `Register.chain`, `.triangular` and `.rectangular` build them, at 4.8 µm; kings only
  with `blockade="kings"`, at its three pairs). A cell outside the table, complex64 on the CPU,
  CUDA where it wasn't run, readout errors on CUDA and every observable of a density-only cell
  run as asked. Gradients outside class f run by autograd on whatever requires grad. Another
  `dt=` must divide 2 µs (`BLK_DT_GRID`). Another device $C_6$ is used for the couplings, the
  regime check and the engine.
- **The full space:** no new engine code; the code that runs the tested sizes runs the request as
  asked. The density matrix runs above 12 atoms (`DM_SIZE`) and takes gradients above 10
  (`DM_GRAD_SIZE`); the trajectory gradient runs above 6 atoms (`TRAJ_SIZE`, still in one
  memory chunk) and in complex64 (`TRAJ_C64`); and both run off the CPU (`ENG_CPU`), the density
  matrix in complex128 and the trajectory gradient in complex128 unless you ask for
  `precision="single"`.
- `TRAJ_SIZE` and `TRAJ_C64` are met on every call through such an emulator, so even its forward
  calls are labelled unverified, on purpose. Two codes in one call give one warning naming both.
- CUDA under `unverified=` was not run, in either space: those code paths were checked on the
  CPU with the device mocked.

### What stays refused, and why

- Registers that aren't a tested family at its spacing, programs outside classes a, b, d, e and
  f, and the 5.15–5.45 µm band: they would need a blockade-graph rule and a phase-step rule that
  nobody has designed or tested.
- The regime check ($\kappa = 10$): below it, measured errors reached 0.44. Under `unverified=` it
  is the only accuracy guard left.
- The jump rule: the subspace drops the norm a phase step leaks out of it (2.5e-3 to 7.3e-3 in
  testing); the rule caps the estimate of that leak at 1e-4. It is a design rule, not a measured
  break.
- Every refusal that names a fix (not built, known to break, or over a limit): see the
  [refusal table](../docs/claims/refusals.md).
- A refusal met after a bypassed one names it: its error ends with "this call had bypassed:
  <codes>".

### Memory above the tested sizes

Past the tested sizes, the full space's memory estimate (`ENG_MEMORY`, with `max_memory=` as its
budget) is all that stands between a bypassed call and the system running out of memory. It was
checked against torch's measured allocator peak (one thread, 2 cells, batch 1, with a fixed
runtime allowance left out of both) at one case per code, and each code was opened only once its
case passed.

| Case | Code | Substeps | Measured peak (bytes) | Estimate (bytes) |
| --- | --- | --- | --- | --- |
| density matrix, 13 atoms, forward | `DM_SIZE` | 3 | 6,442,618,144 | 6,979,555,104 |
| density matrix, 11 atoms, with a gradient | `DM_GRAD_SIZE` | 3 | 1,677,800,536 | 1,677,941,952 |
| trajectory gradient, 10 atoms, 4,096 noisy runs | `TRAJ_SIZE` | 5 | 1,425,015,102 | 1,572,032,512 |

The estimate isn't claimed as a bound for other sizes, batches or cell counts, and it is not
measured anywhere else.

## cosmiq 0.1.1

What 0.1.1 fixes, as measured on 8 December 2026 on rented Linux machines, with each pass rule
written before its run. The raw records are in the repository's
[benchmarks/0.1.1/](../benchmarks/0.1.1/README.md).

### Issue #4: the density matrix's gradient estimate

On torch 2.5.1 and 2.8.0, `method="density_matrix"`'s memory estimate with a gradient was below
the measured peak at the issue's cell (11 atoms, 2 cells, batch 1, one thread, the torch
allocator's peak). The gap was 16,635,736 bytes: one array more is live at the peak on those
versions, a quarter of a density-matrix row, made in the backward pass of the loss channel's
index copy (an `aten::mul`). 0.1.1 counts it (`DENSITY_LOSS_GRAD`), on every torch version.

Rule: the estimate is at least the measured peak, on each torch version.

| torch | Measured peak (bytes) | Estimate (bytes) | Holds |
| --- | --- | --- | --- |
| 2.5.1 | 1,694,577,688 | 1,694,719,168 | yes |
| 2.8.0 | 1,694,577,688 | 1,694,719,168 | yes |
| 2.14.1 | 1,677,800,536 | 1,694,719,168 | yes |
| 2.15.0 | 1,677,800,536 | 1,694,719,168 | yes |

Measured by the release gate (`tests/emulator/test_density.py`, AMD EPYC 7402), the same numbers
as the fix's own run.

The estimate is above the closest peak by 141,480 bytes (0.008%): a measured margin at this cell,
not a safety factor. Intel macOS's torch 2.2 is not measured.

`import cosmiq.emulator` no longer imports `torch.utils.checkpoint`, which pulled in sympy on
torch 2.5.1. On that version the import took 1.8037336911074817 s on 0.1.0 and
0.2206101007759571 s with 0.1.1's imports (the median of 7 warm runs, AMD EPYC 7302); on torch
2.15.0 nothing changed (0.21882311766967177 s and 0.21787682827562094 s). A test checks that
`import cosmiq.emulator` adds no sympy, triton or scipy to what `import torch` loads
(`tests/test_package.py`).

### 27 atoms on a 24 GB GPU: the readout's memory

In 0.1.0, `density()` and `correlation()` built the whole $[2^N, N]$ float64 table of bits
before reducing, and the memory check didn't count it: about 27 GiB at 27 atoms, so the
27-atom gradient ran out of memory on a 24 GB RTX 3090. 0.1.1 makes each block of bits, uses it
and frees it, with 0.1.0's arithmetic: the same blocks, the same expression per block, summed in
the same order. With a gradient, a table of at most 256 MiB (up to 20 atoms) is kept for the
backward pass, as 0.1.0 did, and a larger one is made again there, block by block. The memory
check now counts the blocks, the kept tables, $|\psi|^2$'s cotangent and the readout map's
per-site arrays.

**Bitwise equal to 0.1.0.** Rule: values and gradients (with respect to $|\psi|^2$, and to
`spam.false_positive` and `spam.false_negative` when they require grad) bitwise equal to 0.1.0's
code, kept as an oracle in `tests/emulator/test_observables.py`, at 1 to 12 atoms, batch 1 and
3, with and without empty sites and readout errors, both backward paths. Every case is equal on
CPU torch 2.5.1, 2.8.0, 2.14.1 and 2.15.0 (the release gate, below), and on CUDA at 10 atoms
(the release gate: 12 cases, every value and gradient bitwise equal). The pinned values of `tests/emulator/test_pinned.py` pass unchanged.

**On one RTX 3090** (24 GB, torch 2.15.0 with CUDA 13.2), the program of the 0.1.0 benchmark
(a 25-cell random pulse, 4 ns cells, seed 5, a grid 5 µm apart, `precision="single"`, the loss
the odd atoms' densities). Rule: each run completes, with finite gradients and the adjoint's
certificate within its limit, or is refused with `ENG_MEMORY`; running out of memory is a fail;
the estimate is at least the measured peak (`torch.cuda.max_memory_allocated`).

| Atoms | Run | Code | Result | Peak (bytes) | Estimate (bytes) |
| --- | --- | --- | --- | --- | --- |
| 26 (2 × 13) | gradient | 0.1.0 | completes, 17.327583383303136 s | 17,684,522,496 | not counted |
| 26 (2 × 13) | gradient | 0.1.1 (A1's branch) | completes, 16.43333566514775 s; gradients bitwise equal to 0.1.0's | 4,831,883,776 | 9,039,793,424 |
| 27 (3 × 9) | gradient | 0.1.1 (A1's branch) | completes, 38.13259575981647 s | 9,663,723,520 | 17,899,210,680 |
| 27 (3 × 9) | gradient | 0.1.1 (the release, gate) | completes, 36.4348579198122 s; error estimate 5.6754222963571955e-05, certificate 2.628150108336213e-05, finite gradients | 9,663,723,520 | 17,899,210,680 |
| 27 (3 × 9) | no gradient | 0.1.1 (the release, gate) | completes, 11.737930263392627 s | 7,525,529,088 | 16,824,939,656 |
| 28 (4 × 7) | gradient | 0.1.1 (A1's branch) | refused, `ENG_MEMORY` (about 33.08 GiB needed) | 3,584 | 35,616,997,984 |
| 27, 250 cells | gradient | 0.1.1 (A1's branch) | refused, `ENG_MEMORY`: the certificate 1.0e-04 was above 1e-04 and the checkpoint fallback needs about 41.37 GiB | 12,886,206,464 | 17,906,293,144 |

These sizes are claimed for this program only, in single precision on one 24 GB card. Other
programs at 27 and 28 atoms are governed by the memory check, and not claimed.

**On the CPU** (torch 2.15.0, one thread, the allocator's peak; a gradient run of `density()` and
`correlation()`, the readout errors off, on, and requiring grad, and with a diagonal): the
estimate held at 18 and 20 atoms in every variant (`tests/emulator/test_memory.py`, the release
gate on an AMD EPYC 7402): at 20 atoms, peaks of 448,083,968 to 448,090,560 bytes against an
estimate of 670,073,376, and 629,198,880 against 871,399,976 with a diagonal; at 18 atoms,
106,635,136 to 106,640,496 against 217,052,976, and 144,750,292 against 263,190,328.

**Speed.** The readout at 20 atoms (one row, 4 threads), 0.1.1 against 0.1.0 on the same idle
machine (AMD EPYC 7402, torch 2.15.0), a fresh process per run, the two versions interleaved,
the median of 5. Rule, written before the run: `density()` with a gradient within 1.2 times
0.1.0's time.

| Measure | 0.1.0 (s) | 0.1.1 (s) | 0.1.1 / 0.1.0 |
| --- | --- | --- | --- |
| `density()`, no gradient | 0.20349157403688878 | 0.13511617307085544 | 0.6639890310463749 |
| `density()` with a gradient | 0.2377720910590142 | 0.1744430580874905 | 0.7336565755490384 (rule: at most 1.2; passes) |
| `correlation()` with a gradient | 0.23442751297261566 | 0.3387315069558099 | 1.444930685227968 |

`correlation()` with a gradient is slower than in 0.1.0 at this size: the measured ratio is
1.444930685227968. The plan's rule for it was 1.5 times, which it meets.

### Gradients against a continuous pulse

The emulator's gradients are exact for its cell model: each channel held at its value at the
middle of each cell. `tol` and the error estimate bound the error against that model at `dt`;
the model's own error against a continuous pulse isn't estimated. On the `knots` problem of the
0.1.0 benchmark (4 atoms, a 2 µs pulse, $P$ detuning knots), against central finite differences
($h = 10^{-3}$) of SciPy's DOP853 (rtol $10^{-13}$), three causes were separated, with the
outcomes named before the run (AMD EPYC 7302, torch 2.15.0, complex128, cosmiq 0.1.0's engine):

| Comparison | Isolates | Rule | $P = 3$ | $P = 10$ |
| --- | --- | --- | --- | --- |
| the default run (G1) against `gradient="checkpoint"` at the same substeps and order | the adjoint | above 1e-7: a bug | 1.3385798024306816e-11 | 4.8539316223104685e-12 |
| G1 against 64 substeps a 2 ns cell, order 4 (G3) | the split error in the gradient | above 1e-6: needs gradient error control | 4.3922224780827344e-07 | 9.589846162038728e-08 |
| G3 against the reference at $dt$ = 2, 1, 0.5, 0.25 ns | the cell model | falls 3 to 5 times per halving: the cell model | 1.5871919143569824e-3, 3.968480926915874e-4, 9.921557888447413e-5, 2.48043119407002e-5 (ratios 3.9994948787380893, 3.9998566470460686, 3.9999327182172735) | 1.5367632342170676e-3, 3.8416534302571586e-4, 9.603977665676041e-5, 2.4009874408966566e-5 (ratios 4.000265151753154, 4.00006493558077, 4.000011621089281) |

All values are relative L2 differences of the gradient. The default run's own error against the
reference was 1.586944354039776e-3 ($P = 3$) and 1.5366956437792476e-3 ($P = 10$): almost all
of it is the cell model's, falling as $dt^2$. The reference's own floor was
3.7694305269960416e-10 and 1.556511831280874e-10. The 8-atom run was stopped before it finished,
so 8 atoms is not measured. 0.1.1 changes only the docs here; a scheme that follows the
continuous pulse is planned for 0.2.0.

### Single precision past `tol` warns

A run whose error estimate ends above `tol` now warns, beside the note it already left in its
report: `precision="single"`, `precision="auto"` in complex64 when complex128 doesn't fit
`max_memory`, and complex128 at its rounding floor, for `split`, `krylov` and `density_matrix`.
With `precision="single"` and a `tol` you set, the warning is a `CosmiqDeprecationWarning` naming
cosmiq 0.2.0, from which that combination is refused. The CPU tests are in
`tests/emulator/test_engine.py`.

On the GPU, the 0.1.0 benchmark's P-a chain at 14 atoms (3 µs, 2 ns cells, `tol=1e-5`, against
SciPy's DOP853 at rtol $10^{-8}$). Rules, written before the run: `precision="auto"` ends in
complex128 (`"; using double"` in its notes), raises no warning and is within 1e-5 of the
reference in every atom's density; `precision="single"` warns with `CosmiqDeprecationWarning`
naming 0.2.0, and keeps its note.

Both rules held on the release's code (RTX 3090, driver 595.91.07, torch 2.15.0 with CUDA 13.2):

| `precision` | Ran in | Error estimate | Largest density difference from the reference | Warning | Rule |
| --- | --- | --- | --- | --- | --- |
| `"auto"` | complex128, 3 substeps ("...; using double") | 1.3385911054485125e-07 | 4.316715348284816e-06 | none | passes |
| `"single"` | complex64, 1 substep | 4.0633096884554686e-04 | 1.3514391077606991e-05 | `CosmiqDeprecationWarning`, naming 0.2.0 | passes |

The single-precision run missed `tol` (1.35e-5 against 1e-5), so its warning was right; its
estimate was about 30 times its actual error, which is why the warning can also come with a result
that did meet `tol`.

For the record: in 0.1.0 on the same card, complex64 didn't reach `tol=1e-5` on P-a at 14 to 18
atoms; the smallest errors of the settings tried were 1.3514391077606991e-5 ($N = 14$),
2.6608745032352665e-5 ($N = 16$) and 2.858860985910372e-5 ($N = 18$).

### The release gate

The merged code (branch v0.1.1), 8 December 2026, on rented Linux machines:

- **`tools/check_all.sh`** (format, lint, types, every test with `COSMIQ_EXIT_M=1`, coverage, the
  API snapshot, `reno lint`, the build and `twine check --strict`) on torch 2.15.0, AMD EPYC 7402,
  pytest with 7 workers at one thread each: 3,473 passed, 97 skipped, coverage 100%. Two
  timing tests of `tests/runtime/test_checkpoint.py` (linear-time loading, a 2 s bound) missed
  on the loaded machine (2.07 to 2.31 s) and passed when run alone on the idle machine; the
  steps after pytest then ran and passed.
- **The emulator's tests on older torch** (`test_density`, `test_observables`, `test_adjoint`,
  `tests/gradients`, `test_split`, `test_engine`, `test_api`, `tests/test_package.py`): 417
  passed, 2 skipped (a CUDA-only test, and the opt-in 13-atom cell) on each of torch 2.5.1,
  2.8.0 and 2.14.1.
- **The pinned values** (`tests/emulator/test_pinned.py`) on the pinned environment, Linux
  x86_64, AuthenticAMD, torch 2.14.1: 2 passed, unchanged.
- **The wheel:** `tools/check_wheel.sh` passed (the wheel and the sdist in clean environments,
  and with the pennylane extra), and the quickstart's first example ran from the wheel.
  `cosmiq-0.1.1-py3-none-any.whl` sha256
  `4c53c36df6173c315672bd246f1f560dbd9fdb69a618b5c7eca79675247aed97`.
- **On the RTX 3090**, beside the runs above: `tests/emulator/test_observables.py` and
  `test_engine.py` and the CUDA run test, 119 passed. The two Triton GPU tests failed in the
  same way on 0.1.0's code on the same machine: Triton 3.9 warns during cosmiq's Triton
  self-test, the test suite turns warnings into errors, and the run falls back to
  `torch-kron`. Not measured outside the test suite.

## cosmiq 0.2.0

What 0.2.0 adds, as measured on 12 December 2026 on rented Linux machines, with each pass rule
written before its run. The builds are cosmiq 0.2.0 development builds (`0.2.0.dev0`) of the
code released as 0.2.0; each record names its commit. The problems are the cross-SDK
benchmark's, defined in [benchmarks/sdk-comparison/](../benchmarks/sdk-comparison/README.md):
the 3 µs sweep on a chain 5.5 µm apart, and knots(N, P), a 2 µs pulse whose detuning runs
through P trainable knots.

### Cells: cf4 on the knots problem

`cells="cf4"`'s gradient against a continuous-time reference, in complex128 on order 4. All
values are relative L2 differences of the gradient.

**At `dt` = 2 ns** (commit c6a7f7f; torch 2.15.0 with CUDA 13.2; the CPU rows on an Intel Xeon
E5-2690 v4, the CUDA row on an RTX 3090). Split, `tol=1e-9`. Rules: against the reference within
1e-5; the split part (against 64 substeps a cell) within 1e-6; the adjoint against
`gradient="checkpoint"` at the same substeps and order within 1e-7.

| Problem | Device | Substeps | Against the reference | Split part | Adjoint against checkpoint | Rules |
| --- | --- | --- | --- | --- | --- | --- |
| knots(8, 3) | CPU | 4 | 1.243494523461691e-07 | 3.3643874028476117e-10 | 3.0009479518534006e-10 | held |
| knots(8, 10) | CPU | 4 | 3.43357128624667e-08 | 1.0818576946707006e-10 | 4.3457697684251887e-11 | held |
| knots(8, 30) | CPU | 4 | 3.50655332300469e-08 | 9.14572152776448e-11 | 1.3268297046049467e-11 | held |
| a held-out PWL pulse, 6 atoms, 8 knots | CPU | 3 | 2.9038904852844256e-09 | 1.984791948087057e-10 | 3.553276751525237e-13 | held |
| knots(8, 3) | CUDA | 4 | 1.2427348584620738e-07 | 7.199122335200541e-10 | 2.0415679056309045e-10 | held |

The knots references are central finite differences ($h = 10^{-3}$) of SciPy's DOP853 at rtol
$10^{-12}$. The held-out pulse was fixed before any run: Ω through 6 knots, 2π × 1.5 to
2π × 2.5 MHz inside; Δ through 8 knots at k × 2/7 µs, drawn from U(−2π × 10, 2π × 10) rad/µs
with seed 707071; the Δ knots are trainable. Its reference is central finite differences on
DOP853 at rtol $10^{-12}$, Richardson-extrapolated over $h = 2 \times 10^{-3}$ and $10^{-3}$, with
a floor of 1.4e-8.

**At `dt` = 10 and 5 ns** (commit c6a7f7f; torch 2.15.0, CPU wheel; AMD EPYC 7302, 15 CPUs).
The benchmark's `tol=1e-5`, double precision. Rule: within 1e-5 of the same reference. The
largest `dt` is tried first and halved while it misses:

| Problem | cf4 at 10 ns | cf4 at 5 ns | Midpoint cells at 2 ns |
| --- | --- | --- | --- |
| knots(8, 3) | 5.839214744765098e-05 (misses) | 2.0123744462145787e-06 | 9.079037704110204e-04 |
| knots(8, 10) | 1.5605120225494823e-05 (misses) | 9.506300451001965e-07 | 3.9014617598676657e-04 |
| knots(8, 30) | 2.1233593472867656e-05 (misses) | 1.3430182940053426e-06 | 7.07260023464318e-04 |

cf4 misses at 10 ns on every P and meets the rule at 5 ns; midpoint cells at 2 ns, the default,
are further from the reference (cosmiq 0.1.0's midpoint cells give the same values). Only these
problems and step sizes were measured; other programs, sizes and `dt` aren't claimed. The
4-atom knots cell at 2 ns runs at every merge (`tests/emulator/test_gradient_accuracy.py`).

### Single precision on a GPU

The 3 µs sweep at 14, 16 and 18 atoms, 2 ns cells unless stated, `tol=1e-5` (commit 60606cb;
torch 2.15.0 with CUDA 13.2, Triton 3.9.0; an RTX 3090, driver 615.71). References: SciPy's
DOP853 at rtol $10^{-8}$ at 14 and 16 atoms; at 18 atoms, cosmiq 0.1.0 in complex128 at 0.5 ns
cells and `tol=1e-9`. Rule: each row meets `tol`, or is refused or marked unverified, or warns.

| N | `precision="single"`, 10 ns cells | `"single"` at 5, 2 and 1 ns, and at `tol=2e-6` at 2 and 1 ns | `precision="auto"` |
| --- | --- | --- | --- |
| 14 | ran in complex64; error 1.0632617851757953e-04, estimate 2.258894515040631e-04; warned | refused, `ENG_TOL_SINGLE` | complex128; error 4.316715348284816e-06 |
| 16 | ran in complex64; error 1.1132281677950218e-04, estimate 2.3591244467062783e-04; warned | refused, `ENG_TOL_SINGLE` | complex128; error 4.438409416551714e-06 |
| 18 | ran in complex64; error 1.1465482189809695e-04, estimate 2.602328064277467e-04; warned | refused, `ENG_TOL_SINGLE` | complex128; error 4.7593711862692345e-06 |

Every row held the rule. At 10 ns the cell count is small enough that the pre-run floor doesn't
refuse, and the run's own estimate ends above `tol`, so it warns. Most of that error is the
10 ns cell model's: the same runs in complex128 miss too (1.0698512690576756e-04,
1.099417599479402e-04 and 1.2864773958168318e-04).

At the default `tol` (1e-4), on the same card: `precision="single"` at 12 and 14 atoms, batch 1
and 8, ran in complex64 with errors of 9.732249659111236e-06 (12 atoms) and
1.3514391077606991e-05 (14 atoms), within `tol`; their estimates (2.996364392232493e-04 to
4.451929824409896e-04) ended above it, so each warned. `precision="auto"` at the same sizes, at
`tol=1e-5` and at the default, ran in complex128, with errors from 4.316715348284816e-06 to 5.485902776158902e-06.
torch's CPU thread count was the same before and after every CUDA run.

### What the tests cover

0.2.0's other changes are claimed by tests that run at every merge: `method="auto"`'s dense
routing at up to 4 atoms (`tests/emulator/test_dense.py`), the split control's fine run at 2
substeps (`tests/emulator/test_split.py`), `threads="auto"` (`tests/emulator/test_threads.py`)
and `ENG_TOL_SINGLE` (`tests/emulator/test_unverified_full.py`,
`tests/emulator/test_precision.py`). At commit 60606cb (AMD EPYC 7302; torch 2.15.0, CPU wheel;
`COSMIQ_EXIT_M=0`): `tools/check_all.sh` 3,738 passed, 100 skipped, coverage 100%; the
emulator's tests on torch 2.5.1 and 2.8.0, 1,494 passed and 93 skipped each; the pinned values
on torch 2.14.1, 2 passed.

On the 3 µs sweep at 12 atoms, batch 8, `tol=1e-5` (commit c6a7f7f, the same CPU): the split
control kept the fine run at 2 substeps where cosmiq 0.1.0 ran 3, with an error of
5.484424650203934e-06 against SciPy's DOP853 at rtol $10^{-8}$.

`threads="auto"` sets 1 thread up to $2^N B = 2^{10}$, 2 up to $2^{11}$ and 1 up to $2^{12}$.
The $2^{12}$ entry comes from the 3 µs sweep at 12 atoms, batch 1 (commit c6a7f7f, the same CPU,
15 CPUs): 1.755 s at 1 thread, 3.295 s at 4 and 3.323 s at 8 (the median of warm forward runs,
one process each).
