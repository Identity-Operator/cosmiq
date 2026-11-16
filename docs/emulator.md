# The emulator

`cosmiq.emulator` runs a program on a simulated device and returns its final state,
expectation values and shots. It's a full state-vector emulator ($2^N$ amplitudes per row) in
PyTorch, so every expectation value is differentiable: gradients flow back through the
device's rounding to the program's parameters, and to any network in front of it.

It runs on a laptop CPU (complex128) or one CUDA GPU (complex64, with float64 phases and
reductions). [Conventions](conventions.md) has the Hamiltonian, the signs and the state order.

## A first run

```python
import cosmiq as cq
from cosmiq.emulator import density

program = cq.program(
    cq.Register.chain(4, spacing=7.0),
    lambda p: cq.GlobalDrive(
        amplitude=cq.pwl([0.0, 0.1, 0.9, 1.0], [0.0, p["omega"], p["omega"], 0.0]),
        detuning=cq.pwl([0.0, 1.0], [-10.0, 10.0]),
    ),
    {"omega": 9.0},
).to_target("cosmiq-ref-1")

emulator = cq.Emulator()  # CPU, complex128, method "auto"
result = emulator.run(program(), observables=[density()])
rho = result.expectations["density"]  # [B, N] float64, differentiable
rho.sum().backward()  # the reversible adjoint
print(program.params["omega"].grad)
print(result.report)  # how it was done
```

## What it runs

A run needs the device's C6, its clock and its calibration, so it takes:

- **a targeted schedule**, a program's output after `to_target(...)`;
- **any schedule plus `spec=`**, a `DeviceSpec` (a custom device, or one with another C6), and
  `dt=` for the cell length;
- **a loaded document** (`formats.loads` gives a `ScheduleData`). It runs without gradients;
  its gradients go through `vjp` (below).

The emulator doesn't check device limits again: a targeted forward already did. Check a
loaded document with `cosmiq.devices.check` first.

### Time comes in cells

The emulator steps on the cells of `schedule.sample(dt)`, the device clock by default (4 ns on
`cosmiq-ref-1`), and holds every channel at the cell's midpoint value, as the device plays it in
our model. That's the **cell staircase** ([conventions](conventions.md#time)). The engine's
substeps only control its own error inside a cell; they don't turn the staircase back into a
ramp. An untargeted schedule can use finer cells: `run(schedule, spec=spec, dt=0.001)`.

Every breakpoint must sit on the dt grid: `sample` refuses one that doesn't, naming it,
because the cell around it would be sampled wrong.

## Observables

All are diagonal in the g/r basis, which is all an analog device measures. Each is reduced
from the state in float64.

| Observable                       | Value per row         | What it is                                       |
| -------------------------------- | --------------------- | ------------------------------------------------ |
| `density()`                      | [N]                   | $\langle n_i \rangle$, the Rydberg probability of each atom       |
| `correlation()`                  | [N, N]                | $\langle n_i n_j \rangle$, with $\langle n_i \rangle$ on the diagonal                |
| `probabilities()`                | $[2^N]$               | the bitstring distribution, in the state order   |
| `projector(["0101", "1010"])`    | []                    | the probability of any of these bitstrings       |
| `diagonal(weights, name="cost")` | []                    | $\sum_b w_b P(b)$; `weights` is a $[2^N]$ vector or a function of the bits |

A bitstring is atom 0 first: `"0110"`, `"grrg"` or `[0, 1, 1, 0]`. `diagonal` with a function
calls it once with the bits, a $[2^N, N]$ int64 tensor, so a cost such as
`lambda bits: bits.sum(1).double()` is one line. `probabilities()` is refused above 2 GiB
unless you pass `allow_large=True`.

## Starting from another state

`run(..., initial=psi)` starts from `psi` instead of every atom in g: a complex `[2^N]` state
for every row, or `[B, 2^N]`, in `CONVENTIONS.state_order`, each row of norm 1. Gradients flow
back to `psi`, so gates and runs chain into one torch graph (the PennyLane plugin does this).
It's for noiseless runs only, and samples-only mode refuses it, as the hardware always starts
in g.

```python
psi = torch.zeros(4, dtype=torch.complex128)
psi[3] = 1.0  # both atoms in r
result = cq.Emulator().run(schedule, initial=psi, keep_state=True)
```

## Results

`run` returns an `EmulationResult`:

- `expectations`: each observable's value by name, [B, ...] float64;
- `state`: $\psi(T)$, $[B, 2^N]$ complex, with `keep_state=True` (noiseless runs only);
- `probabilities()`: the `probabilities()` observable when the run asked for it, else $|\psi|^2$ of the
  kept state, computed when you call it;
- `shots`: one `cosmiq.results.Shots` per batch row, with `shots=`;
- `report`: an `EmulationReport`.

**The report** says what the result rests on:

- the method, backend, dtype, cells (`n_cells`, `dt`) and substeps (`n_sub`);
- the engine's error estimate, and the time the error control took (`estimate_seconds`: the
  probe runs other than the one kept, about half a forward pass);
- after `backward()`, the adjoint's `certificate` ($\lVert \psi_0^\mathrm{rebuilt} - \psi_0 \rVert_2$) and the `gradient_mode`;
- the noise used and the noise left out (with why), and the standard error over the
  trajectories;
- the calibration id, the seed and the device ref;
- the wall time, the peak memory, and every automatic choice in `all_notes`.

## Gradients

Gradients come from the engine's reversible adjoint, which keeps only $\psi(T)$ and rebuilds the
states on the way back, so their memory doesn't grow with the pulse length. When its
certificate is too large (above 1e-8 in complex128, 1e-4 in complex64) the engine recomputes
the gradient by $\sqrt{n_t}$ checkpointing, and the report says so.

- `cq.Emulator(gradient="adjoint" | "checkpoint" | "none")` forces a mode; `"none"` runs without
  gradients (the inputs are detached).
- `method="auto"` always uses `split` when a gradient may be needed. `krylov` is forward-only in
  this version, and `dense` (12 atoms at most) is the exact reference.
- **In `nn.Sequential`:** `cq.Emulator(observable=density())` makes `forward(schedule)` return that
  observable's value, so `torch.nn.Sequential(program, emulator)(x)` is a tensor.

### Server-side gradients: `vjp`

`cq.Emulator.vjp(data, observables, cotangents)` takes a loaded document and the cotangents of its
observables, and returns $\partial L/\partial\,\text{slots}$, [B, n_slots], for $L = \sum \text{cotangent} \cdot \text{value}$. The client
multiplies it by the document's Jacobian (`formats.dumps(schedule, jacobian_wrt=...)`):

```python
text = cq.formats.dumps(schedule, jacobian_wrt=dict(program.named_parameters()))
slots = emulator.vjp(cq.formats.loads(text), [density()], {"density": cotangent})
# the parameters' gradient: Σ_b slots[b] @ J_b, with J_b the document's per-row Jacobian
```

This is how a remote job will return gradients (Stage 4).

## Noise

`noise=None` is ideal. `noise="device"` uses every Stage 2 mechanism the target's calibration
has a value for; `noise="hardware"` adds T2, the ramp filter and loss during the sequence,
forward only (below); `NoiseModel` lets you choose:

```python
from cosmiq.emulator import NoiseModel

model = NoiseModel.from_spec(spec)  # every mechanism
model = NoiseModel.from_spec(spec, include={"spam", "laser"})
model = model.without("thermal").scaled(0.5)  # half the errors, no thermal
model = NoiseModel({"laser.amplitude_sigma": 0.02})  # by hand, in NoiseModel.KEYS's units
model = NoiseModel.from_spec(spec, hardware=True)  # what noise="hardware" runs
```

A calibration's keys are a fixed vocabulary, each with a unit and a range, checked when a spec
loads: a typo is an error, not "no noise of that kind" (units may write µ as `u`, `µ` or `μ`).
Its `valid_from` and `valid_until` are ISO 8601 times with a time zone, which is required:
`2026-10-31T00:00:00Z`. `cosmiq-ref-1-ideal` has no noise, so `noise="device"` there gives
exactly the noiseless answer. A hand-built model with a `laser.detuning_offset_sigma` needs a
`calibration_id=`, since the offset is drawn once per snapshot, from its id.

| Key                                          | Tier | Model                                                                     |
| -------------------------------------------- | ---- | ------------------------------------------------------------------------- |
| `filling.vacancy_probability`                | T0   | an empty site: its drive is zeroed, `pre = 0`; densities leave it out      |
| `spam.preparation_error`                     | T0   | **our model:** the atom isn't driven, is present, and reads as ground       |
| `loss.sequence_probability`                  | T0   | lost at readout: label 2, whatever the outcome; no effect on expectations  |
| `laser.amplitude_sigma`                      | T1   | $\Omega\,(1 + \sigma\xi)$ per trajectory                                   |
| `laser.waist`                                | T1   | **our model:** the beam propagates along $y$, so $\Omega_i = \Omega \exp(-x_i^2/w^2)$          |
| `laser.detuning_sigma`                       | T1   | a global $\Delta$ jitter per trajectory                                    |
| `laser.detuning_offset_sigma`                | T1   | one global $\Delta$ offset per calibration snapshot, seeded by its id      |
| `thermal.doppler_sigma`                      | T1   | a $\Delta$ offset per atom per trajectory                                  |
| `thermal.position_sigma`                     | T1   | position jitter per atom per trajectory (so V per trajectory)              |
| `local.weight_sigma`                         | T1   | each local weight $c_i (1 + \sigma\xi)$ per trajectory                     |
| `local.crosstalk`                            | T1   | an atom within $1.5\times$ the nearest-neighbour distance of an addressed atom gets that fraction of its $\delta$ |
| `spam.false_positive`, `spam.false_negative` | T3   | $g$ read as $r$ with $\varepsilon$, $r$ read as $g$ with $\varepsilon'$, on shots and exactly on expectations |
| `coherence.*`, `ramp.*`                      | T2   | `noise="hardware"` only (below); under `"device"` the report lists them as unused, "opt-in: noise='hardware'". cosmiq-ref-1's ramp corrections, at 52, 100 and 200 ns, are cosmiq's model, not a measurement: $\Omega$ reached $= 1 - \exp(-t/\tau)$ at the ramp time $t$, with $\tau = 25\,\mathrm{ns}$ |

**Two modes:**

- **Expectation mode** (no `shots`): the observables are averaged over K trajectories (100 by
  default, `trajectories=` to change it), with the readout map applied exactly. It's
  differentiable: the T1 noise is reparameterised, $\text{value} + \sigma\xi$ with $\xi$ fixed, so gradients pass to
  the pulse. The report has the standard error over K.
- **Shot mode** (`shots=S`): one trajectory per shot up to 1,000, then the shots are spread over
  them, and the report gives the effective sample size. A trajectory's noise is drawn once, so
  above 1,000 shots the shots of one trajectory share it: its empty sites and preparation
  errors too, not only its T1 draws.

**Gradients with respect to the noise itself** (to fit a model to data) reach these values,
when you give them as 0-d tensors that require grad: `laser.amplitude_sigma`, `laser.waist`,
`laser.detuning_sigma`, `laser.detuning_offset_sigma`, `thermal.doppler_sigma`,
`local.weight_sigma`, `local.crosstalk`, `spam.false_positive` and `spam.false_negative`.
The others are refused as trainable tensors, since a
gradient would silently miss them: `thermal.position_sigma` (positions aren't differentiated in
this version), and the probabilities of empty sites, preparation errors and loss, which pick
discrete outcomes.

**A site empty in every trajectory** of a row (likely with few trajectories and many
vacancies) has no density: its `density()` entry and the `correlation()` entries it's part of
are NaN, and so are their standard errors, while every other entry and every gradient stays
finite. The report names those atoms, so a loss over the present ones keeps training.

When nothing in the model is drawn per trajectory (no noise, or only the readout map and
loss), one evolution per row is exact, and K is 1.

**Seeds.** Every draw comes from a CPU float64 `torch.Generator`, seeded per (row, trajectory)
from one root seed, so a run reproduces whatever its chunking, and a row's draws don't depend
on the rest of the batch. Pass `seed=`; without one, a root is drawn from torch's generator
(so `torch.manual_seed` makes runs repeat), and the report and every `Shots.seed` record it.
Results reproduce per torch device and dtype, and agree only statistically across them.

### `noise="hardware"`: T2, the ramp filter and loss during the sequence

`noise="hardware"` is `NoiseModel.from_spec(spec, hardware=True)`: everything `"device"` has,
plus three mechanisms that act during the sequence. The virtual QPU always runs it
([remote.md](remote.md#the-virtual-qpu)); `"device"` is unchanged, bitwise.

- **T2, by quantum jumps.** Per atom, two channels:
  - **relaxation**, $L_1 = \sqrt{1/T_1}\,|g\rangle\langle r|$ (`coherence.t1_rydberg`, µs): the atom falls back to $g$
    and stays driven, as in Pulser's standard model;
  - **dephasing**, $L_2 = \sqrt{2 \cdot \text{rate}}\; n$ (`coherence.dephasing_rate`, 1/µs, "1/T2"): the $g$–$r$
    coherence decays at the rate itself, Pulser's convention (`sqrt(2*rate)·σ_rr`).

  Each trajectory evolves under $H_\mathrm{eff} = H - \frac{i}{2} \sum_i (1/T_1 + 2 \cdot \text{rate})\, n_i$, the damping a
  magnitude on `split`'s diagonal step, and is renormalised at the end of every cell. Its jump
  clock, in float64, adds each cell's own norm decay, $-\ln(\lVert\tilde\psi_\mathrm{end}\rVert^2/\lVert\tilde\psi_\mathrm{start}\rVert^2)$ (the exact
  integral of $\sum_i (1/T_1 + 2 \cdot \text{rate}) \langle n_i \rangle$ over the cell); when it passes a threshold $E = -\ln(u)$, a
  jump is applied **at the end of that cell** (the channel and atom drawn $\propto$ their rate times $\langle n_i \rangle$
  then), the state is renormalised, and a new threshold is drawn. **That's first order in the
  cell:** a jump lands on average about half a cell late. Computed exactly for one atom on the
  4 ns clock (`tests/reference/_scheme.py`, no sampling noise), the bias in a density is +0.0014
  at a dephasing rate of 0.5/µs and +0.0025 at 1/µs (a resonant $2\pi \cdot 1\,\mathrm{MHz}$ drive over 0.8 µs,
  where T2's effect is 0.045 and 0.082), −0.0013 for relaxation alone at $T_1 = 0.8\,\mathrm{\mu s}$, and
  +0.0005 at cosmiq-ref-1's own rates on a detuned drive ($2\pi \cdot 2.5\,\mathrm{MHz}$, $\Delta = 2\pi \cdot 2\,\mathrm{MHz}$, 4 µs; T2's
  effect 0.037). It halves with the cell. **At most one jump per cell and trajectory:** the
  clock's overshoot past $E$ is dropped and it restarts at the end of the cell, so a further jump
  due in the same cell isn't lost but delayed; that lowers the jump rate $\lambda$ by about $\lambda \cdot dt/2$,
  relative (first order too: at most about 0.5%, with all 20 atoms of cosmiq-ref-1 in $r$, on its
  4 ns clock).
- **The ramp filter.** The global amplitude passes through a first-order low-pass,
  $d\tilde\Omega/dt = (\Omega - \tilde\Omega)/\tau$ with $\tilde\Omega(0) = 0$, each cell taking the filtered value's exact average over
  the cell; the phase, the detuning and the local detuning aren't filtered. $\tau$ comes from the
  `ramp.rabi_correction_*` values $c_k$ at $t_k = 52$, 100 and 200 ns: $\tau_k = -t_k/\ln(1 - c_k)$, which
  must agree within 2% (cosmiq-ref-1: $\tau \approx 24.9\,\mathrm{ns}$). cosmiq-ref-1-future's corrections
  ("half the shortfall") fit no single $\tau$ that way: there a fraction $A$ of the amplitude goes
  through the filter and the rest passes straight, $c(t) = 1 - A \exp(-t/\tau)$, $A$ fitted on the
  two shortest ramps ($A \approx 0.5$, $\tau \approx 24.9\,\mathrm{ns}$). Corrections that fit neither are refused.
- **Loss during the sequence.** The atoms the T0 draw loses (the same atoms as under
  `"device"` for the same seed, with one shot per trajectory) are lost at a time drawn
  uniformly over the sequence: at the end of that cell the atom is measured (Born
  probabilities from the state), put in g, and its drive is switched off from the next cell, so
  its interaction and damping vanish. It reads as lost (2, or 1 in samples-only mode, D35), and
  the readout map applies to the atoms still there. Shots of one trajectory share its losses;
  expectations leave lost atoms out, as they do empty sites.

**Forward only, on `split`.** An input that requires grad raises FormatError ("noise='hardware'
(T2, ramps, mid-sequence loss) takes gradients only under method='density_matrix' (exact, at
most 10 atoms) or gradient='trajectory' (experimental, at most 6 atoms); fix: one of those, or
noise='device'"), and so does `Emulator.vjp`; samples-only and `gradient="none"` runs, and runs
under `torch.no_grad()`, are fine. `method="density_matrix"` (below) takes gradients under
`"hardware"`, up to 10 atoms, and so does `gradient="trajectory"` (experimental, below), up to
6. `method="auto"` resolves to `split`, and `"krylov"` and
`"dense"` raise: the evolution isn't Hermitian. It never runs on Triton. Its error control runs
on the problem without damping or jumps and fixes n_sub; the run itself is a separate one at
that n_sub (no reuse of the kept probe: 1.5-1.6x a `"device"` run's time, measured at
$N = 8\text{-}16$), so `error_estimate` is the noiseless discretisation's, and the report notes that the
jumps' part is statistical and gives the jump counts.

**Seeds.** A trajectory's jumps come from its own stream, `child_seed(root, row, trajectory,
"jumps")`, laid out as N loss times, N loss measurements, then the first threshold, then per
jump its channel uniform and the next threshold. Switching T2 off, or chunking the run, moves
no other draw.

**`NoiseModel` and `hardware`.** `from_spec(spec, hardware=True)` reads the groups
`"coherence"` and `"ramp"` too; asking for them without it raises FormatError, and so does a
model by hand with those keys unless `hardware=True`. `scaled(f)` scales the rates 1/T1 and the
dephasing rate ($T_1$ becomes $T_1/f$) and the ramp filter's $\tau$; `scaled(0)` switches each off without
raising. T2 and loss during the sequence count as drawn per trajectory (`stochastic`).

**Not modelled:** transfer to nearby Rydberg states by black-body radiation (push-out reads
those atoms as 1) and decay to dark states; leakage.

### `method="density_matrix"`: the exact noise, up to 12 atoms

`cq.Emulator(method="density_matrix")` evolves the density matrix $\rho$ instead of a state vector,
so T2 needs no trajectories: it's the Lindblad equation of the cell model, solved to the
integrator's `tol`. It takes every noise model, `"hardware"` included.

- **Limits.** Up to 12 atoms forward ($\rho$ is 268 MB a row there) and 10 with a gradient; above
  either, FormatError names the limit, before any memory estimate. complex128 only:
  `precision="single"` is refused. CPU only: it's tested on CPU only, so another device is
  refused. On `torch-kron` or `torch-ref` (`backend="triton"` is refused). `keep_state=True` is refused (there's no $\psi$); `initial=` takes
  a state vector, which starts $\rho = |\psi\rangle\langle\psi|$ (noiseless runs, as for every method).
- **The scheme.** $\rho$ is held as a state of $2N$ "atoms" (its ket and bra bits), so a rotation layer
  is $(\bigotimes_i u_i) \otimes (\bigotimes_i \bar u_i)$ and the interaction phase is $e^{-ic\tau (V(a) - V(b))}$, on `split`'s own
  kernels. Each substep is $D(\tau/2)\,\mathrm{Strang}(\tau)\,D(\tau/2)$, with $D(t)$ the exact single-atom channels:
  $\rho_{rr} \to e^{-t/T_1} \rho_{rr}$ into $\rho_{gg}$, and the coherences $\rho_{gr} \to e^{-(1/(2T_1) + \text{rate})\,t} \rho_{gr}$
  (`coherence.dephasing_rate`, the same convention as the jumps). It's second order; order 4
  is refused (`n_sub=` with `order=2` fixes the substeps).
- **The error control** is split's, run on the full problem, the channels included: Richardson
  on the Hilbert–Schmidt norm $\lVert\rho_c - \rho_n\rVert$, with a rounding term for $2N$ atoms. Against a dense
  Lindblad solver at $N \le 4$, `tol=1e-11` gives $\rho$ within 1e-10.
- **Rows.** T2 alone draws nothing: one row per batch row ($K = 1$), and `trajectories=` is
  ignored. T0 and T1 (vacancies, preparation errors, the Rabi and detuning jitter, position
  jitter) are drawn per row as for the state vector, $K = 100$ by default; so are the atoms lost
  during the sequence. Observables and shots read $\mathrm{diag}(\rho)$ as they'd read $|\psi|^2$.
- **Loss during the sequence** keeps `"hardware"`'s semantics with an exact measurement: the
  same atoms and loss times as in expectation mode (one shot a trajectory, whatever `shots=`),
  and at the end of its loss cell the atom gets the channel $|g\rangle\langle g|$, $|g\rangle\langle r|$ (its populations
  merge into $g$ and its coherences vanish); its drive is off from the next cell, and it reads as
  lost.
- **Gradients** (up to 10 atoms) come from autograd through the integrator, each cell under
  `torch.utils.checkpoint`: $\Omega$, $\varphi$, $\Delta$ and $\psi_0$, as for the state vector, and through the ramp
  filter. The report's `gradient_mode` reads `"autograd"` after `backward()`; `gradient="none"`
  works, and `"adjoint"` and `"checkpoint"` are refused. Memory grows with the cells: autograd
  keeps every cell's input $\rho$ (16 MB a row at 10 atoms).
- **Not in the job format:** the virtual QPU and `cosmiq.job/1` refuse
  `method="density_matrix"`.

### `gradient="trajectory"`: gradients through the jumps (experimental)

`cq.Emulator(gradient="trajectory")` takes gradients through `noise="hardware"`'s quantum jumps
and losses on `split`, for up to 6 atoms: the size its gradients are tested at against
`method="density_matrix"`'s, for T2, loss and both. It's experimental: an unbiased estimator with a
variance of its own, which the report doesn't give; the report notes "experimental: trajectory
gradient".

- **How.** The run is 5a's forward, unchanged, which records each trajectory's jumps (cell,
  atom, channel) and loss measurements (cell, atom, outcome). Then the same trajectories are
  replayed under autograd, each cell checkpointed, with the recorded events applied where they
  happened (so the replay can't take another path), and each trajectory's log-probability of
  its record summed on the way: the jump clock's terms from the replayed norms, the channel
  and atom chosen, the Born probability of each loss outcome. The gradient is the pathwise one
  within each record plus a score-function term over the records,
  $(O - b)\,\nabla \log p$, $b$ the mean of the other trajectories of the row (leave-one-out); the value is
  the plain mean.
- **When.** Only with `noise="hardware"` (or a `NoiseModel(..., hardware=True)`) whose T2 or
  loss during the sequence acts; on `method="split"` or `"auto"`, `torch-kron` or `torch-ref`;
  Strang only, in the record pass and the replay (`order=4` is refused); complex128 on the CPU
  only (it's tested on CPU only: `precision="single"` and other devices are refused); up to
  6 atoms; in one chunk (a run that needs more is refused: fewer trajectories, or more
  `max_memory`). K is 4,096 by default. Every other `gradient` still refuses `"hardware"`.
- **Refused:** a trajectory that was due a jump with nothing in r (5a keeps its clock for a
  later cell, which the replay doesn't model; it doesn't happen for a state that depends on the
  parameters). Durations and `dt` aren't differentiable (the cells are fixed).
- **Its bias** is 5a's scheme's (first order in the cell): it estimates the gradient of what the
  jumps average to, not of the exact Lindblad. Against the scheme's exact expectation for one
  atom (no sampling) it's unbiased within its standard error; against `method="density_matrix"`
  the difference is that first-order bias plus noise.
- **Memory** grows with the cells: the replay keeps every cell's input states (K rows).
- **Not in the job format** either.

## `space="blockade"`: the blockade fast mode (Stage 6b)

`cq.Emulator(space="blockade")` evolves only the configurations no blockade forbids, with the
blockade's effect folded into an effective Hamiltonian, so it reaches registers the full space
can't (chains of 28, triangular patches of 35). It runs **only where it was tested and
passed**; every other request is refused with a CapabilityError naming the limit. It shows
**no error estimate**: round 5 of the feasibility study found that the self-check estimate
isn't a bound (P4), so none is computed or claimed (D64). `blockade="kings"` blockades the
diagonals of a square lattice too.

```
emu = cq.Emulator(space="blockade")
reg = cq.Register.triangular(5, 7, 4.8)      # 35 atoms
result = emu.run(cq.Schedule.from_drive(reg, cq.Drive(drive)), spec=device, observables=[density()])
```

- **The model:** local SW3 at $r_c = 2$, the third-order Schrieffer-Wolff Hamiltonian on the
  blockade subspace with configuration-dependent denominators, keeping the third-order terms
  whose two flips are within two lattice spacings. It runs on **20 ns cells, not the device's
  4 ns clock**: each cell is one Chebyshev expansion to $|J_k| < 10^{-13}$ at its midpoint's $\Omega$ and
  $\Delta$ (see "The 20 ns step" below). The result is read in the lab frame (the first-order
  $e^{-S_1}$), on the subspace and the configurations one blockade violation away. $V$ uses the
  register's actual positions; the blockade graph uses the matched shape's.
- **The checks on every run,** for every batch row before any row runs: the regime check,
  $G/(\Omega w) \ge \kappa = 10$ on every blockade edge in every driven cell ($G = V - \max(\Delta + \text{local detuning})$
  of the pair); and a phase step's leakage, $(\Omega w/2G)^2 \cdot 4 \sin^2(\delta\varphi/2) \le 10^{-4}$ on every
  edge (the jump rule).
- **Gradients** come from autograd, each cell under `torch.utils.checkpoint` (`gradient_mode`
  reads `"checkpoint"`); only class f's knots, only final densities. When a gradient is asked,
  a program in class f's layout is class f even if its knots draw another class's program.
- **Precision and device:** complex128 on the CPU at every cell below. complex128 on CUDA only
  at the cells the GPU validation session passed, all at $N \ge 24$, and a phase step there only
  inside the program it was tested in (listed under the table); smaller registers run on the
  CPU. `precision="single"` (complex64) on CUDA only, in densities only, at its cells in the
  table.
- **What it refuses besides the table:** `keep_state`, `initial=`, `diagonal()`, any `dt=`
  other than 0.02, `method=`, `backend=` and `tol=` other than their defaults,
  `samples_only=True`, gradients other than `"auto"`, `"checkpoint"` or `"none"`, and a device
  whose $C_6$ isn't $5420158.53\,\mathrm{rad \cdot \mu m^6/\mu s}$. Every refusal names its code (`[BLK_SIZE] ...`); the
  table under "Unverified mode" lists them all.
- **Memory:** a call that bypassed a refusal through `unverified=` meets a memory guard: before
  anything of the subspace's size is allocated, it counts the subspace and estimates the call's
  bytes, and refuses it (`BLK_MEMORY`, a MemoryError) above the budget: `max_memory=` in bytes,
  by default half the machine's total RAM or, on Linux, the memory available, whichever is
  less, on the CPU (80% of the free GPU memory on CUDA). A tested call doesn't meet it (D75), so
  a strict blockade emulator refuses `max_memory=` (`BLK_OPTIONS`), as in 6b. See "The memory
  guard" below.
- **Only in your process:** a job carries no space, so a session (`cq.remote.session`,
  `cq.remote.local()`) or the `cosmiq.remote` PennyLane device given `space="blockade"` refuses
  it (`RemoteError`, code `blockade_local_only`) rather than run the full space.
- **How a program matches a class.** As a function of time, not on the 20 ns cells: $\Omega$ and $\Delta$
  (piecewise linear) must equal the class's within 1e-6 rad/µs at every time, whatever their
  breakpoints (they are compared at every breakpoint of either, between which both are
  linear); the phase may change once, at exactly $t = 2\,\mathrm{\mu s}$ (within 1e-9 µs).
- **The program classes as cosmiq programs.** a: $\Omega$ `pwl([0, 0.5, 3.5, 4], [0, Ω, Ω, 0])`
  with $\Omega = 15.079644737231007\,\mathrm{rad/\mu s}$ ($2\pi \cdot 2.4\,\mathrm{MHz}$), and $\Delta$ linear from −40 to
  113.09733552923255 rad/µs over 4 µs. b: $\Omega = 15.079644737231007$ and $\Delta = 0$ for 4 µs. d: the
  same two at the kings pairs, $\Omega = 3.4$, 2.2 or 1.4 rad/µs, with the sweep's $\Delta$ scaled by $s$:
  - (4.8 µm, 3.4): $s = 3.4/15.079644737231007 = 0.2254695027135184$, $\Delta$ from
    −9.018780108540735 to 25.5;
  - (5.2 µm, 2.2): $s = 0.12992414899712462$, $\Delta$ from −5.196965959884984 to 14.694075072477807;
  - (5.6 µm, 1.4): $s = 0.08437966027007719$, $\Delta$ from −3.375186410803088 to 9.543114749407573.

  Off 4.8 µm, $s = 0.995\,(V_\mathrm{diag} - 10\,\Omega)/93.96016858807848$, the energy scale that keeps
  $G/\Omega \ge 10$ ($93.96016858807848 = -40 + (113.09733552923255 + 40) \cdot 3.5/4$, the sweep's $\Delta$ at
  3.5 µs). e: a or b (d on kings) with a phase `pwc([0, 2, 4], [φ0, φ0 + δφ])`, $|\delta\varphi| \le 0.3$
  (a constant phase is no step); the program without the step must itself be allowed at that
  family and $N$ (so the square constant drive, refused, can't be reached through a step). f:
  exactly `pwl([0, 0.5, 2, 3.5, 4], [0, θ0, θ1, θ2, 0])` and `pwl([0, 2, 4], [θ3, θ4, θ5])`,
  with the knots within the tested pulses' extremes: $\Omega \in [6.2127201606066995, 15.079644737231007]$
  and $\Delta \in [-89.59489001081295, 113]$ rad/µs (kings at 4.8 µm: $\Omega \in
  [1.4007789251102427, 3.4]$, $\Delta \in [-99.21035395202898, 25.5]$).
- **Class c (feature programs) is refused through the API.** The tested ones (round 5's P2
  and P3) all carried a $\varphi$ ramp and per-atom $\Omega$ weights. A cosmiq program can express neither:
  its phase is piecewise-constant (R16), and its weights are the local detuning's. So no
  cosmiq program matches a tested feature program, and a local detuning is refused (D66).

#### The allowed cells

The contract's table, with the corrections of the 6b code audit and the GPU session (D66):
tri $3 \times 3$'s and square $4 \times 6$'s gradients refused, complex64 in densities only and without tri 30,
and correlations named by the pairs that were tested. On CUDA, square $4 \times 6$'s sweep and its step
are refused too, and a step runs only inside the program it was tested in (the 6b fix audit).
Chains run only at their tested lengths (D67).

**Spacing:** 4.8 µm only. Kings are allowed only at its three (a µm, peak $\Omega$ rad/µs) pairs:
(4.8, 3.4), (5.2, 2.2) and (5.6, 1.4). The 5.15–5.45 µm band is refused.

**Shapes.** These are whitelists. Every atom must be within 0.01 µm (Euclidean) of its
position, after a translation. Rotated or reflected registers don't match.
- **chain:** $N$ atoms in a line, $N = 8$, 12, 16, 20, 24 or 28 only (D67: no lengths in between).
- **tri:** the row-offset patch, odd rows shifted by $+a/2$, as round 1's `tri`. Allowed shapes:
  $3 \times 3$, $3 \times 4$, $4 \times 4$, $4 \times 5$, $4 \times 6$, $4 \times 7$, $5 \times 6$, $4 \times 8$ and $5 \times 7$.
- **square:** $3 \times 4$, $4 \times 4$, $4 \times 5$ and $4 \times 6$.
- **kings:** `blockade="kings"` on $3 \times 3$, $3 \times 4$, $4 \times 4$, $4 \times 5$ and $4 \times 6$.

**Program classes:**
- **a. Sweep.** Round 1's sweep: $\Omega$ ramps $0 \to \Omega_\mathrm{max}$ over 0.5 µs, holds, then ramps down over
  the last 0.5 µs. $\Delta$ goes linearly from −40 to +113.09733552923255. $T = 4\,\mathrm{\mu s}$.
- **b. Constant drive.** $\Omega_\mathrm{max}$, $\Delta = 0$, $T = 4\,\mathrm{\mu s}$.
- **c. Feature programs.** Refused through the API (above). Round 5 tested the ones
  `run5.py`'s P2 and P3 generator makes, within its limits: $\Omega$ starting and ending at 0 with the
  device slew; 2–5 $\varphi$ segments, $|\dot\varphi| \le 30$, $|\varphi| \le 50$; static local detuning in $[-113, 0]$;
  weights in $[0, 1]$; a 20 ns grid; $T = 2\text{–}5\,\mathrm{\mu s}$; per family, the $\Delta$ range, peak $\Omega$ and minimum
  $G/(\Omega w)$ capped at the tested values.
- **d. Kings sweep and constant drive.** The energy-scaled programs `run5.py` ran at each pair.
- **e. A single phase step.** One step at $t = 2\,\mathrm{\mu s}$, admitted by the 1e-4 jump rule, with
  $|\delta\varphi| \le 0.3$. Only inside class a or b (d on kings), allowed there on its own. On CUDA, only
  inside the program the GPU session stepped: the constant drive on chain, tri and kings; on
  square, the sweep, which is itself refused on CUDA at $4 \times 6$, so no step runs on square
  registers on CUDA.
- **f. Gradients.** Derivatives of final densities with respect to the 6 knot values of
  round 4's fixed pulse layout ($T = 4\,\mathrm{\mu s}$; the sweep and Q1's random global pulses). No
  features.

**Cells:**

| Family (shapes) | a. sweep | b. constant | c. features | d. kings | e. one step | f. gradients | c64 (CUDA) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chain (8, 12, 16, 20, 24, 28) | $N$ 8, 12, 16, 20 and 24, all observables†; 28, density only | all six, all† | refused | — | 12, 16, 20 and 24 | 8, 12 and 16 | a at 24; b at 24 and 28; densities only |
| tri | 9–24 all†; 28, 30, 32, 35 density only | 9–35, all† | refused | — | 12–24 | 12–16 ($3 \times 3$ refused) | a and b at 24, 28 and 32; densities only |
| square ($3 \times 4$–$4 \times 6$) | 12–24, all† | — | refused | — | 12–24 (on a only) | 12–20 ($4 \times 6$ refused) | — |
| kings ($3 \times 3$–$4 \times 6$) | — | — | refused | its three pairs, 9–24 | (4.8, 3.4), 12–24 | (4.8, 3.4), 12–24 | — |

**† The observables:**
- **Allowed:** atom densities, and the correlations of the blockade graph's pairs (nearest
  neighbours; on kings, diagonals included), as final-time values (the API returns final-time
  values only); the final bitstring distribution and shots (the TVD rule).
- **Not claimed:** projector probabilities (no pass rule) and the other correlations.
  Off-diagonal observables, energies, `keep_state` and `initial=` are refused.

**Noise:**
- **Allowed:** T3 readout only, on the CPU. It is an exact classical map on bitstrings, checked
  in round 4 (full SW3, $N \le 12$).
- **Refused:** T0, T1 and T2 in the subspace, and T3 on CUDA (the GPU session ran without
  readout errors).

**Chain lengths (D67):** only the tested ones, with no interpolation between them: a at 8, 12,
16, 20 and 24 (all observables) and 28 (densities); b at 8, 12, 16, 20, 24 and 28; e at 12, 16,
20 and 24; f at 8, 12 and 16; on CUDA and in complex64, b at 24 and 28, and a at 24. Any other
length is refused as an untested shape.

**Refused, with named messages:** anything outside the table, including:
- every feature program (class c) and any local detuning;
- chains of any length but 8, 12, 16, 20, 24 and 28 (D67);
- tri $3 \times 3$ gradients (class f): against the full space on the device's 4 ns clock its
  densities missed the 1e-3 rule (1.0022708198137997e-3, round 4's random pulse r2);
- square $4 \times 6$ gradients (class f): their Jacobians against round 5's stored reference
  Jacobians weren't run (the CPU box ran out of memory, and 24 checkpointed backward passes per
  pulse didn't fit the GPU session);
- programs other than 4 µs;
- several phase steps, a step at any time but 2 µs, or a step inside a gradient layout;
- a step on a program not allowed on its own (the square constant drive);
- kings gradients and steps other than at (4.8, 3.4);
- on CUDA, square $4 \times 6$'s sweep (class a): the GPU session ran no case of its own. Its only square
  $4 \times 6$ case was round 5's P5 sweep, whose branches all step the phase at 2 µs, so the sweep
  without a step was compared only up to 2 µs. A step inside it (class e) is refused on CUDA
  with it. Both run on the CPU;
- on CUDA, a phase step inside any program but the one the GPU session stepped (chain, tri and
  kings: the constant drive);
- complex128 on CUDA outside its cells (below), and complex64 outside its cells (the table): the
  GPU session ran neither at $N < 24$, nor on tri $5 \times 7$, nor the chain sweep above 24 (nor
  complex128's tri sweep at 30).

**complex128 on CUDA:** chain a at 24; chain b at 24 and 28; chain e at
24, inside the constant drive; tri a at 24, 28 and 32; tri b at 24, 28, 30 and 32; tri e at 24,
inside the constant drive; kings d at 24 at its three pairs; kings e at 24 at (4.8, 3.4), inside
the kings constant drive; kings f at 24 at (4.8, 3.4). Nothing on square registers: square $4 \times 6$'s
sweep had no case of its own on CUDA (above), and its step runs only inside it. Everything else
on CUDA is refused by name (fix: `device="cpu"`).

#### The evidence

Round 5 of the feasibility study (local SW3 at $r_c = 2$ against the full space at $N \le 12$ and
its L2 reference above): 93 cells pass, 1 fails (P4, the estimate as a bound), 7 weren't run
(refused above). The rules: density and NN correlation within 1e-3, TVD within 1e-2, shots
beyond the sampling SE within 1e-2, complex64 within 1e-4 of complex128.

| Cell | Worst numbers (density / NN / TVD) |
| --- | --- |
| chain 8, 12, 16, 20, 24, 28, constant drive | 3.9e-5 / 1.6e-5 / 3.2e-4 |
| chain 8, 12, 16, 20, 24, sweep (28: density) | 6.1e-5 / 5.6e-5 / 1.2e-4 (28: 4.0e-5) |
| tri 9-35, constant drive | 8.7e-5 / 1.3e-5 / 9.7e-4 |
| tri 9-24, sweep (28-35: density) | 4.5e-5 / 3.7e-5 / 3.4e-5 (28-35: 5.9e-5) |
| tri 4x8 / square 4x6 / kings 4x6 features, 20 programs each (class c: refused through the API) | 7.1e-5 / 6.8e-5 / 7.9e-5 |
| kings at (4.8, 3.4), (5.2, 2.2), (5.6, 1.4), 9-24, sweep and constant | 3.4e-4 / 1.3e-4 / 1.7e-3 |
| one phase step, $\pm 0.05\text{-}0.3$ at 2 µs, 12-24 (248 admitted branches) | 2.7e-4 worst density |
| gradients: relJ against the reference Jacobian (tri $3 \times 3$ and square $4 \times 6$: refused) | chain/tri $\le 7.4 \times 10^{-4}$, square $\le 6.6 \times 10^{-4}$, kings $\le 1.1 \times 10^{-3}$ |

**What the numbers are against.** Every figure above is against the full space on the same
20 ns cells (the program's 20 ns staircase) at every N: the exact full space at $N \le 12$, the
L2 reference above. They measure the subspace model, not the 20 ns step.

**The 20 ns step.** Against `space="full"` on the device's 4 ns clock, which adds the 20 ns
step's own error, it was measured at $N \le 12$ (exit B3.3: every allowed family and class there,
T3 readout included, 73 programs). The worst density was 1.0022708198137997e-3, on tri
$3 \times 3$'s gradient layout with round 4's random pulse r2: above the 1e-3 rule, so that cell is
refused (the subspace itself is 2.1e-5 from the full space on 20 ns cells there). On every
allowed cell: density 3.604039731986697e-4, nearest-neighbour correlation
7.809280759994136e-5, TVD 2.0558870159661847e-3 (rules 1e-3, 1e-3 and 1e-2). At $N = 16$, on the
GPU session's box (on its CPU, through `Emulator(space="blockade")` against `space="full"`), 18
programs passed: chain and tri a, b, e and f, square a, e and f, and kings d, e and f at
(4.8, 3.4); e a +0.3 rad step (inside the sweep; kings: the constant drive), f round 4's random
pulse r2 and the sweep pulse. The worst were density 2.1106001409872122e-4, NN
correlation 5.234678398454806e-5 and TVD 1.4524851149723063e-3. At $N = 20$ one program ran and
passed, kings f at (4.8, 3.4) on r2: density 2.6837698148257237e-6, NN correlation
1.334908216277759e-10, TVD 4.846753031658949e-5. **At every other N and program (the kings
pairs at 5.2 and 5.6 µm above $N = 12$ included), the step error is not measured, and not
claimed.**

**The GPU validation session** (one RTX 3090; the production code on CUDA, torch 2.14):
- **complex128 on CUDA** (its cells above): one round 5 case of its own per cell, every
  branch, run through the production engine cell by cell (not through `Emulator.run`, except
  on kings $4 \times 6$, below): densities and NN correlations every 200 ns against round 5's stored numbers
  within 2.5979218776228663e-14, and against round 5's prototype rerun on the same box within
  7.105427357601002e-15, the final distribution included (rule 1e-8). The phase step ran inside
  one program per family: the constant drive on chain, tri and kings, the sweep on square.
- **Kings $4 \times 6$ through the API:** its ten cases (the three pairs' sweep and constant drive, and
  the gradient layout's four pulses at (4.8, 3.4)) also ran through
  `Emulator(device="cuda", space="blockade")`: final densities and NN correlations within
  9.992007221626409e-16 of the stored ones (rule 1e-8), with shots (below). Its gradients at
  (4.8, 3.4): one vector-Jacobian product per stored pulse against the CPU's Jacobian, within
  1.8262494536424088e-13 (rule 1e-8). No other case ran through the API on CUDA.
- **complex64** (its cells in the table), through the production engine: densities every 200 ns
  within 3.985911299797529e-6 of complex128, and a forward-then-reverse drift of at most
  8.681856605778543e-6 (rules 1e-4).
- **Shots** through `Emulator(space="blockade")`, 20 draws of 10,000 per branch (B3.1's
  statistic: the empirical TVD beyond the exact sampler's plus its SE, rule 1e-2). On CUDA:
  kings $4 \times 6$'s ten cases, one branch each, at most 6.381504520596999e-4. On the box's CPU, not on
  CUDA: 132 round 5 cases up to $N = 24$, kings $4 \times 6$'s included (313 branches), at most
  1.301462513918499e-3, with final densities and NN correlations within 7.699396675775461e-13
  of round 5's stored numbers. The cases at $N = 28$–35 weren't run with shots.
- **Time and memory** (exit B3.5) were measured at one cap only: the chain 28 sweep in
  complex128, through `Emulator(device="cuda", space="blockade")`, took 335.7546844482422 s and
  peaked at 8.759590148925781 GiB of GPU memory. That cell is itself refused on CUDA (its
  accuracy case wasn't run there). At every other cap (tri $5 \times 7$, square $4 \times 6$, kings $4 \times 6$,
  complex64, gradients) the time and memory are not measured, and none is claimed.

T3 readout is an exact classical map on bitstrings, checked in round 4 (full SW3, $N \le 12$).
Chains run only at the lengths tested here (D67).

## Unverified mode (Stages 6c-1 and 6c-2)

A refusal for lack of evidence means "not shown to be accurate", not "wrong". If you need to
run such a cell anyway, for a study of your own, say so on the emulator:

```
emu = cq.Emulator(space="blockade", unverified="chain 10 study, compared elsewhere")
result = emu.run(cq.Schedule.from_drive(cq.Register.chain(10, 4.8), cq.Drive(drive)),
                 spec=device, observables=[density()])
result.report.verified      # False
result.report.bypassed      # ('BLK_SIZE',)
```

**No accuracy claim of any kind applies to a result that bypassed a refusal.** A tested call
through an unverified emulator keeps its claim, and reports `verified=True`.

- **What it is:** `Emulator(..., unverified="reason")`, on the object only: a reason of 1 to 500
  characters, read-only afterwards, shown in the emulator's repr. There's no global switch, no
  context manager and no environment variable. It bypasses only the UNTESTED and FAILED
  refusals marked "yes" in the table below: the blockade mode's (6c-1), and in the full space the
  density matrix above 12 atoms (its gradient above 10), the trajectory gradient above 6 atoms
  or in complex64, and either off the CPU (6c-2). Every other kind stays hard.
- **What a bypassed call runs.** A family's shape at another size runs on the same blockade
  graph rule (chains, then triangles, then squares, built as `Register.chain`, `.triangular` and
  `.rectangular` build them, at 4.8 µm; kings only with `blockade="kings"`, at its three
  pairs). A cell outside the table, complex64 on the CPU, CUDA where it wasn't run, readout
  errors on CUDA, and every observable of a density-only cell run as asked. Gradients outside
  class f run by autograd on whatever requires grad (but the phase and the local detuning,
  whose gradient would be 0). Another `dt=` must divide 2 µs (`BLK_DT_GRID`); it then sets every
  cell, the phase step's cell included. Another device C6 is used for the couplings, the regime
  check and the engine, while the programs are still matched against the tested constants.
- **What a bypassed full-space call runs (6c-2).** No new engine code: the code that runs the
  tested sizes runs the request as asked.
  - `DM_SIZE` (the density matrix above 12 atoms, forward): the same engine on $2N$ atoms. $\rho$ takes
    $16 \cdot 4^N$ bytes a row (1 GiB at 13 atoms).
  - `DM_GRAD_SIZE` (the density matrix's gradient, or `vjp`, above 10 atoms): autograd, each
    cell checkpointed, as at 10 atoms or fewer. A `vjp` meets it twice (its own check and the
    run's): the warning and the report name it once, and the warning shows both lines. Its
    memory grows with the cells and the substeps: at 11 atoms exit M's 2-cell program peaked at
    1,677,800,536 bytes, while at `dt=0.1` (two 0.1 µs cells) the engine's own estimate is about
    66 GiB, which `ENG_MEMORY` refuses on a smaller budget.
  - `TRAJ_SIZE` (the trajectory gradient above 6 atoms): the record pass and the replay, as at 6
    atoms or fewer. Like TRAJ_C64 it's met on every call through a `gradient="trajectory"`
    emulator, so **a forward call through one is labelled too.** `TRAJ_CHUNK` stays hard, and
    it's this bypass's ceiling: every row (batch $\times$ trajectories) must fit one chunk.
  - `TRAJ_C64` (the trajectory gradient in complex64, at its tested sizes, 6 atoms or fewer): the
    record pass and the replay in complex64 (the report's `dtype` says so); `ENG_TOL_FLOOR`
    stays hard at complex64's floor. TRAJ_C64 is met when such an emulator is built with
    `precision="single"`, stored, and replayed into each of its calls, so **every call through
    it is labelled, forward calls included.** A forward call takes no trajectory gradient, so
    this over-discloses, on purpose: a strict emulator stays exactly as it was.
  - `ENG_CPU` (the density matrix, or the trajectory gradient, off the CPU): the density matrix
    runs there in complex128, as it always does. The trajectory gradient runs in complex128
    too under `precision="auto"`, which on CUDA would otherwise pick complex64 (TRAJ_C64's
    untested case), and the report notes "precision auto: complex128 (the trajectory
    gradient's tested precision)". `precision="single"` bypasses TRAJ_C64 as well.
  - Two codes in one call give one warning that names both (TRAJ_C64 and TRAJ_SIZE at 7 atoms
    with `precision="single"`). A strict emulator raises the five full-space codes where and as
    it did before 6c-2: the same type, message and order.
  - DM_GRAD_SIZE and TRAJ_SIZE were held hard by 6c-2's exit M until their memory estimates were
    fixed (below).
- **What you get:**
  - one `cq.UnverifiedWarning` per call that bypassed something (a `UserWarning`, so shown by
    default; `warnings.filterwarnings("ignore")` hides it, which is why the rest exists). It
    points at your line, and names the reason, where the emulator was built, each code with its
    message (a FAILED one with its measured value against its rule), and says that no accuracy
    claim applies;
  - a WARNING line on the `cosmiq.emulator` logger when the emulator is built, and again when
    it's unpickled (pickle, `torch.load` of a whole model, `copy.deepcopy`);
  - `report.verified`, `report.bypassed` (the codes, in the order they were met) and
    `report.reason`, and the report's notes say "no accuracy claim (unverified)";
  - `emu.last_report`, the report of the emulator's last successful call (`run`, `forward`,
    `vjp`), for `forward()` users; shared across threads, the last writer wins;
  - `cq.emulator.unverified_bypass_count()`, the number of calls in this process that bypassed
    a refusal, in either space, and passed their pre-run checks: it only grows and can't be
    reset. A forked child
    starts from its parent's count at the fork; a spawned one from 0. The Stage 7 runtime reads
    it for a run's status; nothing that decides whether a call runs reads it.
- **What stays refused, and why:**
  - registers that aren't a tested family at its spacing, programs outside classes a, b, d, e
    and f, and the 5.15-5.45 µm band: they would need a blockade-graph rule and a kick rule,
    which are physics choices nobody has designed or tested;
  - the regime check ($\kappa = 10$): below $\kappa$, measured errors reached 0.44 (round 4, Q2). It is
    necessary but not sufficient (ud9 passed it and still missed 1e-3); under the hatch it is
    the only accuracy guard left;
  - the jump rule: the subspace drops the norm a phase step leaks out of it (2.5e-3 to 7.3e-3
    in round 3), and the rule caps the estimate of that leak at 1e-4. It is a design rule, not a
    measured break;
  - every NOT_IMPLEMENTED, INVALID and LIMIT code, whose error names the fix. In the full space
    that's DM_C64, DM_OPTIONS, TRAJ_ORDER4, TRAJ_SCOPE, TRAJ_CHUNK, TRAJ_DEFERRAL,
    ENG_KRYLOV_GRAD, ENG_OPEN, NOISE_HW_GRAD, API_STATE_NOISE and API_MPS; ENG_TOL_FLOOR and
    ENG_CONVERGE; ENG_MEMORY, ENG_NSUB, API_NO_CUDA, DENSE_SIZE and PROBS_LARGE. No code is
    deferred any more;
  - a refusal that comes after a bypassed one names it: its error ends with "this call had
    bypassed: <codes>". One that comes before the call's point of record (a hard pre-run code,
    or `ENG_MEMORY` sizing the chunks) leaves the count as it is; one in the run itself
    (`ENG_TOL_FLOOR`, `ENG_MEMORY` in the engine, `ENG_NSUB`, ...) comes after the warning and
    the count. A refusal in a later backward pass (a checkpoint's recompute) happens outside the
    call and doesn't name the codes.
- **Where it's refused:** a job carries no `unverified=` and its results no provenance, so
  remote sessions, `cq.remote.local()`, a run's `emulator=`, and the `cosmiq.remote` PennyLane
  device refuse an unverified emulator (`RemoteError`, code `unverified_local_only`); the local
  PennyLane device and `cq.gradients.estimate` refuse it too (`[PL_UNVERIFIED]`,
  `[GE_UNVERIFIED]`), since their results carry no report; a vQPU session takes no `emulator=`
  at all; and Stage 7's rehearsal (`train.local(rehearse=...)`, not built yet) is to refuse it
  with `REHEARSAL_UNVERIFIED`.
- **CUDA execution under the hatch was not run,** in either space: the blockade mode's CUDA
  codes, and `ENG_CPU` (the density matrix and the trajectory gradient off the CPU), are
  bypassed by the code paths the CPU runs, checked on the CPU with the device mocked. TRAJ_C64
  on CUDA wasn't run either.
- **The full space's memory guard is `ENG_MEMORY`,** on every call, tested or bypassed, as before
  6c-2, and `max_memory=` keeps its meaning there. Above the tested sizes the estimate is the
  only thing between a bypassed call and the system's out-of-memory kill.
- **Exit M: the estimate against the measured peak (6c-2, and its follow-up).** torch's
  allocator peak (the profiler's memory events, one thread, 2 cells, batch 1; not RSS), with the
  engine called directly and the code accepted, against the engine's estimate at the run's
  substeps (64 MiB of runtime overhead left out of both):
  - density $N = 13$ forward (DM_SIZE): 6,442,618,144 bytes measured, 6,979,555,104 estimated,
    n_sub 3. Passed in 6c-2, so `DM_SIZE` is bypassable;
  - density $N = 11$ with a gradient (DM_GRAD_SIZE): 1,677,800,536 measured, n_sub 3. 6c-2's
    estimate, 1,610,833,088, was one $\rho$ row (64 MiB) short: it left out $\rho(T)$'s cotangent, which
    autograd holds while it recomputes the last cell. With it the estimate is
    1,677,941,952 (about 1.00008 times the measured peak). Passed, so `DM_GRAD_SIZE` is
    bypassable;
  - the trajectory gradient at $N = 10$, $K = 4{,}096$ (TRAJ_SIZE): 1,425,015,102 measured, n_sub 5.
    6c-2's estimate (the replay's need), 1,174,974,464, left out $\psi(T)$'s cotangent, the kron
    factors of the cell being recomputed (two states' worth at 10 atoms) and the products
    they're built from, the state the renormalisation keeps, and the events' copies (the rows a
    loss measurement reads and projects, and the copies of the state they're written into). The
    estimate now counts them, sizing the events from the record pass's own record: it's
    1,572,032,512 (about 1.103 times the measured peak), an upper bound on every group
    order rather than this one's. Passed, so `TRAJ_SIZE` is bypassable.

  The estimate isn't claimed as a bound for other sizes, batches or cell counts, and it's not
  measured anywhere else. The trajectory replay's estimate was checked at that one cell only,
  tested sizes included. Before the record pass the front end (which chunks the batch) assumes
  one event in every row at a boundary; a record with more (several lost atoms measured at one
  boundary) is checked by the engine's own estimate, from the record, against `ENG_MEMORY`.

#### The refusal codes

Every refusal the emulator raises on purpose has a code (generated from the registry):

<!-- refusal table: generated by tools/refusal_table.py from the registry -->

| Code | Kind | Bypassable | Refuses | Fix, numbers or record |
| --- | --- | --- | --- | --- |
| `BLK_REGISTER` | NOT_IMPLEMENTED | no | a register that isn't a tested family at its tested spacing | fix: space='full' (other registers would need a blockade-graph rule, which isn't designed yet) |
| `BLK_BAND` | NOT_IMPLEMENTED | no | a register whose nearest spacing is in 5.15-5.45 µm (but kings at 5.2) | round 5's feasibility test P4: the largest feature errors anywhere (6.9e-5, 3.2e-4, 0.0096 in its records), cause unknown |
| `BLK_SIZE` | UNTESTED | yes | a tested family at a size outside the table | the envelope's CELLS (_blockade_envelope.py) |
| `BLK_CELL` | UNTESTED | yes | a (family, class) that wasn't tested; kings e or f off (4.8, 3.4) |  |
| `BLK_UNRUN` | UNTESTED | yes | a cell whose test wasn't run (square 4x6 class f) | D66 |
| `BLK_FAILED` | FAILED | yes | a cell that failed its rule (tri 3x3 class f) | measured 0.0010022708198137997 against the rule 0.001; D66 (exit B3.3) |
| `BLK_C64` | UNTESTED | yes | complex64 outside its tested cells, or on the CPU |  |
| `BLK_CUDA` | UNTESTED | yes | CUDA outside its tested cells (square a 24, steps outside their base) |  |
| `BLK_LEVEL` | UNTESTED | yes | correlations, probabilities, projectors or shots on a density-only cell |  |
| `BLK_GRAD_OBS` | UNTESTED | yes | gradients of anything but densities |  |
| `BLK_GRAD_CLASS` | UNTESTED | yes | gradients outside class f |  |
| `BLK_GRAD_KNOTS` | UNTESTED | yes | class f knots outside the tested ranges, or other knots with gradients |  |
| `BLK_DT` | UNTESTED | yes | a dt other than 0.02 µs |  |
| `BLK_C6` | UNTESTED | yes | a device C6 other than 5420158.53 |  |
| `BLK_READOUT_CUDA` | UNTESTED | yes | T3 readout errors on CUDA |  |
| `BLK_PROGRAM` | NOT_IMPLEMENTED | no | a program that isn't class a, b, d, e or f | fix: space='full' (other programs are beyond 6c's scope) |
| `BLK_STEP` | NOT_IMPLEMENTED | no | several phase steps, one off 2 µs or above 0.3 rad, one in class f | fix: space='full' |
| `BLK_FEATURES` | NOT_IMPLEMENTED | no | feature programs, a local detuning | fix: space='full' (D66) |
| `BLK_GRAD_PHASE` | NOT_IMPLEMENTED | no | gradients with respect to the phase or local detuning (they'd be 0) | fix: space='full' |
| `BLK_GRAD_READOUT` | NOT_IMPLEMENTED | no | gradients with respect to the readout errors | fix: detach the readout errors; kept hard conservatively (contracts C3, m3): reclassifying needs a test |
| `BLK_C64_OMEGA_GRAD` | NOT_IMPLEMENTED | no | complex64 with a gradient with respect to Ω | fix: complex128 (precision='double') |
| `BLK_OBSERVABLE` | NOT_IMPLEMENTED | no | observables other than density, correlation, probabilities, projector | fix: weight probabilities() yourself; kept hard conservatively (contracts C3, m3): reclassifying needs a test |
| `BLK_SAMPLES_ONLY` | NOT_IMPLEMENTED | no | samples-only mode |  |
| `BLK_OPTIONS` | NOT_IMPLEMENTED | no | method, backend, a gradient mode or tol= that blockade would ignore; max_memory= on a strict emulator | fix: leave method and backend 'auto', gradient 'auto', 'checkpoint' or 'none', and tol None |
| `BLK_STATE` | NOT_IMPLEMENTED | no | keep_state, initial= | fix: ask for observables or shots, or use space='full' |
| `BLK_NOISE` | NOT_IMPLEMENTED | no | noise='hardware', T0, T1 or T2 in the subspace | fix: NoiseModel.from_spec(spec, include=['spam']) without spam.preparation_error, or noise=None |
| `BLK_MPS` | NOT_IMPLEMENTED | no | the MPS device | fix: device='cpu' or 'cuda' |
| `BLK_ATOMS_63` | NOT_IMPLEMENTED | no | more than 63 atoms (int64 keys) |  |
| `BLK_REGIME` | INVALID | no | min G/(Ω·w) below κ = 10 | fix: a lower Ω or Δ, or space='full'; round 4's feasibility test Q2 |
| `BLK_JUMP` | INVALID | no | a phase step whose leakage estimate is above 1e-4 | fix: a smaller step, or space='full' |
| `BLK_DT_GRID` | INVALID | no | under unverified=, a dt that doesn't divide 2 µs | fix: a dt that divides 2 µs |
| `BLK_FRAME` | INVALID | no | a frame series that doesn't converge | fix: space='full' |
| `BLK_MEMORY` | LIMIT | no | an estimate above the memory budget | fix: max_memory=, a smaller register or a bigger machine |
| `DM_SIZE` | UNTESTED | yes | density matrix forward above 12 atoms |  |
| `DM_GRAD_SIZE` | UNTESTED | yes | density matrix gradients or vjp above 10 atoms |  |
| `TRAJ_SIZE` | UNTESTED | yes | the trajectory gradient above 6 atoms |  |
| `TRAJ_C64` | UNTESTED | yes | the trajectory gradient in complex64 |  |
| `ENG_CPU` | UNTESTED | yes | density matrix or trajectory gradient off the CPU | fix: device='cpu' |
| `DM_C64` | NOT_IMPLEMENTED | no | density matrix in complex64 | fix: precision='auto' or 'double' |
| `DM_OPTIONS` | NOT_IMPLEMENTED | no | density matrix with triton, order 4, adjoint or checkpoint, keep_state |  |
| `TRAJ_ORDER4` | NOT_IMPLEMENTED | no | order 4 with the trajectory gradient |  |
| `TRAJ_SCOPE` | NOT_IMPLEMENTED | no | the trajectory gradient outside its method, backend and noise |  |
| `TRAJ_CHUNK` | NOT_IMPLEMENTED | no | a trajectory gradient run that needs chunking |  |
| `TRAJ_DEFERRAL` | NOT_IMPLEMENTED | no | a deferred jump in a trajectory gradient run |  |
| `ENG_KRYLOV_GRAD` | NOT_IMPLEMENTED | no | krylov gradients | fix: method='split' |
| `ENG_OPEN` | NOT_IMPLEMENTED | no | noise='hardware' on krylov, dense or triton | fix: method='split' (or 'auto') on backend 'auto', 'torch-kron' or 'torch-ref' |
| `NOISE_HW_GRAD` | NOT_IMPLEMENTED | no | gradients under noise='hardware' but density_matrix and trajectory | fix: one of those, or noise='device' |
| `API_STATE_NOISE` | NOT_IMPLEMENTED | no | keep_state or initial= with noise |  |
| `API_MPS` | NOT_IMPLEMENTED | no | the MPS device | fix: device='cpu' or 'cuda' |
| `ENG_TOL_FLOOR` | INVALID | no | tol below the precision's floor | fix: a larger tol |
| `ENG_CONVERGE` | INVALID | no | krylov not converging | fix: method='split' |
| `ENG_MEMORY` | LIMIT | no | a run above the memory budget | fix: raise max_memory=, take a smaller batch, or emulate fewer atoms |
| `ENG_NSUB` | LIMIT | no | more substeps per cell than the limit | fix: a larger dt or tol |
| `API_NO_CUDA` | LIMIT | no | CUDA asked for, none present | fix: device='cpu', or install a CUDA build of torch on a machine with a GPU |
| `DENSE_SIZE` | LIMIT | no | dense above 12 atoms | fix: method='split' |
| `PROBS_LARGE` | LIMIT | no | probabilities() above 2 GiB | fix: pass allow_large=True, or ask for density(), correlation() or projector(...) instead |
| `TN_REGISTER` | NOT_IMPLEMENTED | no | a register that isn't a 4.8 µm chain, or a C6 other than 5420158.53 | fix: space='full' |
| `TN_SIZE` | UNTESTED | no (v0.1) | a chain length outside the cells (8, 12 and 16) | no escape hatch for space='tensor' in v0.1; the cells table (_tensor_cells.py) |
| `TN_PROGRAM` | NOT_IMPLEMENTED | no | a program outside classes A and B, or outside its cell |  |
| `TN_DRIVE` | NOT_IMPLEMENTED | no | a local detuning, or φ ≠ 0 | fix: space='full' |
| `TN_LEVEL` | NOT_IMPLEMENTED | no | shots, probabilities(), diagonal(), projector() | fix: space='full' |
| `TN_GRAD` | UNTESTED | no (v0.1) | gradients outside the gradient cells, or of anything but densities | no escape hatch for space='tensor' in v0.1 |
| `TN_BOND` | UNTESTED | no (v0.1) | bond_dim other than the cell's (32 at N <= 12, 64 at N = 16) | no escape hatch for space='tensor' in v0.1 |
| `TN_DT` | UNTESTED | no (v0.1) | a dt other than 0.02 µs | no escape hatch for space='tensor' in v0.1 |
| `TN_DEVICE` | NOT_IMPLEMENTED | no | CUDA (any device but the CPU) | fix: device='cpu' |
| `TN_PRECISION` | NOT_IMPLEMENTED | no | precision='single' | fix: precision='auto' or 'double' |
| `TN_NOISE` | NOT_IMPLEMENTED | no | any noise, SPAM or readout; trajectories= | fix: space='full' |
| `TN_OPTIONS` | NOT_IMPLEMENTED | no | keep_state, initial=, samples_only, method=, backend=, tol=, max_memory=, a gradient mode but auto, checkpoint or none |  |
| `TN_PATH` | NOT_IMPLEMENTED | no | remote sessions, cq.remote.local(), the virtual QPU, PennyLane, vjp | fix: run Emulator(space='tensor') here, or use space='full' |
| `TN_LANCZOS` | INVALID | no | a Lanczos stop at m = 40 above a residual of 6.883286570759669e-08 (20 times 3.441643285379835e-09) | fix: space='full' |
| `TN_TRUNCATION` | INVALID | no | a run whose summed discarded weight passed 1e-6 | fix: space='full' |
| `PL_UNVERIFIED` | MISUSE | no | an unverified Emulator given to the PennyLane device |  |
| `GE_UNVERIFIED` | MISUSE | no | an unverified Emulator given to cq.gradients.estimate |  |
| `DIGITAL_SIZE` | LIMIT | no | a digital circuit or register of 17 or more qubits | fix: a register of at most 16 atoms |
| `DIGITAL_MIDCIRCUIT` | NOT_IMPLEMENTED | no | mid-circuit measurement, a second measurement, reset or control flow | fix: measure each qubit once, after its last gate |
| `DIGITAL_GATE` | NOT_IMPLEMENTED | no | an instruction outside cz, r, rz, measure and barrier | fix: transpile with cosmiq.qiskit.target(device, register) |
| `DIGITAL_RANGE` | INVALID | no | a CZ out of range, a qubit outside the register, a duplicate operand | fix: transpile with cosmiq.qiskit.target(device, register) |
| `DIGITAL_PARAM_EXPR` | NOT_IMPLEMENTED | no | a parameter expression that isn't affine | fix: write the angle as Σ aₖθₖ + b, or bind the parameters first |
| `DIGITAL_DEVICE` | NOT_IMPLEMENTED | no | a device with no digital profile, such as cosmiq-ref-1-future | fix: device='cosmiq-ref-1' or 'cosmiq-ref-1-ideal' |
| `DIGITAL_TARGET` | NOT_IMPLEMENTED | no | a remote digital job on an emu:* session | fix: cq.remote.session('vqpu:cosmiq-ref-1') or cq.remote.local() |
| `LIB_MARGIN` | INVALID | no | a library graph whose edges or non-edges miss the 2.5 Ω / 0.5 Ω margins | fix: a spacing where every edge has V >= 2.5 Ω and every non-edge V <= 0.5 Ω |
| `LIB_SIZE` | LIMIT | no | exact MIS sizes or set counts above 24 vertices | fix: a graph of at most 24 vertices |
| `LIB_CZ_GRAPH` | NOT_IMPLEMENTED | no | an IQP interaction outside the register's CZ pairs | fix: interactions on the register's CZ pairs only |
| `QEC_CODE` | NOT_IMPLEMENTED | no | a QEC code that isn't built in or registered | fix: code='surface' or 'repetition', or qec.register_code(name, factory) |
| `QEC_DISTANCE` | LIMIT | no | a built-in QEC code at d other than 3 or 5, or rounds other than d | fix: d=3 or d=5, with rounds = d |
| `QEC_CALIBRATION` | NOT_IMPLEMENTED | no | noise_from_device on a device missing a calibration key it maps | fix: build qec.Noise(...) yourself |

<!-- end refusal table -->

#### The memory guard

In `space="blockade"`, a call that bypassed a refusal meets a memory limit of its own (N1,
`_blockade_memory`; the full space's is `ENG_MEMORY`, above); a tested call, strict or through
an unverified emulator, doesn't meet it and runs as in 6b (D75).
Before anything of the subspace's size is allocated, the guard counts the subspace exactly (the
independent sets of the blockade graph, and from them every size the build makes) without
building a key, and estimates the call's bytes as a sum of bounds: the persistent structure,
the build's temporaries, one cell's Chebyshev vectors and coefficients, the frame series and
the distribution (always complex128), the readout per observable (`probabilities()`' dense
rows composed by phase: the building row with the earlier rows' results, or the rows'
concatenation at the end), and with a gradient the frame series' graph, one saved state per
cell, the backward pass's recompute of the costliest cell and the checkpointed cells' autograd
graph, plus 256 MiB for the runtime. A cell's Chebyshev terms are bounded from that cell's own
$|\Omega|$ and $|\Delta_\mathrm{eff}|$, at the last term `chebyshev` takes at the bounding $z$, plus a margin of one.

**The graph term is fitted, not derived.** torch's non-reentrant checkpoint keeps every
operation's node of every cell until the backward pass, which the first derivation missed: at
the gate's first head the estimate was below the measured peak in 4 of exit 7c's 6 gradient
cells (chain 16, tri 4x6 and kings 4x6 at batches 1 and 8; for example 0.64 GiB against
3.27 GiB at chain 16, batch 8). The bytes per operation (`NODE_BYTES`, 4096) were then fitted
on those 6 gradient cells, from the 1.4 to 1.9 KB the gate box measured per operation (torch
2.14.1, CPU), and checked against the same peaks. The checks on cells it wasn't fitted on are
exit 7c's chain 24 gradient and the held-out cells below.

Above the budget (`max_memory=`, else on the CPU half the machine's total RAM or, on Linux, the
memory available now, whichever is less, and on CUDA 80% of the free memory) the call is
refused with `BLK_MEMORY`, naming $D_P$, the estimate and the budget. Off Linux free memory isn't
checked: the default is half the total RAM. `max_memory=` is taken by an unverified emulator
only; a strict one refuses it (`BLK_OPTIONS`), and a tested call through an unverified one
notes "max_memory= not applied: the guard is for bypassing calls only". More than 63 atoms is refused first
(`BLK_ATOMS_63`: the keys are int64).

The Chebyshev bound assumes every Schrieffer-Wolff denominator is at least $\kappa\,\Omega w$, which the
regime check enforces for the first order only; near a third-order (two-photon) resonance a
gradient run can need more memory than estimated, in its backward pass and in its graph.

#### Checked against the measured peak (exit 7c)

The 6c-1 gate ran each fixed cell in a fresh process on a rented CPU box (AMD Ryzen Threadripper
2970WX, 48 CPUs, 125.8 GiB RAM, torch 2.14.1+cpu; two cells at a time, 4 threads each) and compared
its peak RSS, less the RSS just before the call, with the guard's estimate for the same call. The
estimates below are this release's (with the two tightenings of the 6c-1 code audit: each cell's
Chebyshev terms from its own drive, and the readout composed by phase); the engine the peaks were
measured on is this release's. Forward runs are class a (kings: its class d sweep) and gradient
runs the class f layout; densities only, so the readout term R isn't checked here. The rule is
estimate $\ge$ peak; the ratio is reported, not a rule. All 14 measured cells hold: forward estimates
are 1.94 to 9.79 times the peak, gradient estimates 3.59 to 6.97 times. The gradient cells but
chain 24 are the ones the graph term was fitted on (above), so they don't test it. The 8 cells
marked "not run (box time)" didn't fit the gate's box time and claim nothing. The 2 cells marked
"refused, peak not measured" have estimates over that box's budget (half its RAM), so the guard
would refuse them there; they weren't started.

| Cell | Run | Batch | $D_P$ | Estimate (GiB) | Peak RSS (GiB) | Estimate/peak | Holds | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain 16 | forward | 1 | 2584 | 0.278 | 0.030 | 9.19 | yes | 2.8 |
| chain 16 | forward | 8 | 2584 | 0.278 | 0.028 | 9.79 | yes | 22.4 |
| chain 16 | gradient | 1 | 2584 | 1.845 | 0.514 | 3.59 | yes | 27.3 |
| chain 16 | gradient | 8 | 2584 | 12.665 | 3.267 | 3.88 | yes | 196.4 |
| chain 24 | forward | 1 | 121393 | 2.362 | 1.219 | 1.94 | yes | 298.8 |
| chain 24 | forward | 8 | 121393 | | not run (box time); estimate 2.362 GiB | | | |
| chain 24 | gradient | 1 | 121393 | 8.925 | 2.105 | 4.24 | yes | 2416.5 |
| chain 24 | gradient | 8 | 121393 | | not run (box time); estimate 46.226 GiB | | | |
| chain 28 | forward | 1 | 832040 | | not run (box time); estimate 14.649 GiB | | | |
| chain 28 | forward | 8 | 832040 | | not run (box time); estimate 14.649 GiB | | | |
| chain 28 | gradient | 1 | 832040 | | not run (box time); estimate 49.178 GiB | | | |
| chain 28 | gradient | 8 | 832040 | 222.636 | refused, peak not measured (estimate over the budget, 62.884 GiB) | | | |
| tri 4x6 | forward | 1 | 9945 | 0.564 | 0.217 | 2.60 | yes | 13.1 |
| tri 4x6 | forward | 8 | 9945 | 0.564 | 0.217 | 2.60 | yes | 119.2 |
| tri 4x6 | gradient | 1 | 9945 | 4.063 | 0.696 | 5.84 | yes | 85.8 |
| tri 4x6 | gradient | 8 | 9945 | 27.289 | 3.918 | 6.97 | yes | 1936.0 |
| tri 4x8 | forward | 1 | 178193 | | not run (box time); estimate 8.116 GiB | | | |
| tri 4x8 | forward | 8 | 178193 | | not run (box time); estimate 8.116 GiB | | | |
| tri 4x8 | gradient | 1 | 178193 | | not run (box time); estimate 24.895 GiB | | | |
| tri 4x8 | gradient | 8 | 178193 | 112.152 | refused, peak not measured (estimate over the budget, 62.884 GiB) | | | |
| kings 4x6 at (4.8, 3.4) | forward | 1 | 4375 | 0.363 | 0.079 | 4.60 | yes | 3.8 |
| kings 4x6 at (4.8, 3.4) | forward | 8 | 4375 | 0.363 | 0.088 | 4.14 | yes | 31.4 |
| kings 4x6 at (4.8, 3.4) | gradient | 1 | 4375 | 2.488 | 0.436 | 5.70 | yes | 30.0 |
| kings 4x6 at (4.8, 3.4) | gradient | 8 | 4375 | 16.977 | 2.594 | 6.55 | yes | 357.2 |

**The held-out check (D75).** The graph term was then checked on cells it wasn't fitted on, with
the rule fixed before they ran: estimate $\ge$ measured peak RSS on chain 20 gradient at batches 1 and
4, tri 4x5 gradient at batch 4, square 4x5 gradient at batch 1 and kings 4x5 forward at batch 8
(tested cells run with the guard switched on, to read the estimate a call through the hatch would
get), on the same box type (2970WX, 125.8 GiB RAM, torch 2.14.1+cpu). All 5 hold, at 4.53 to 10.20
times the peak.

| Cell | Run | Batch | $D_P$ | Estimate (GiB) | Peak RSS (GiB) | Estimate/peak | Holds | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain 20 | gradient | 1 | 17711 | 3.020 | 0.667 | 4.53 | yes | 87.2 |
| chain 20 | gradient | 4 | 17711 | 10.131 | 1.949 | 5.20 | yes | 324.1 |
| tri 4x5 | gradient | 4 | 2347 | 10.123 | 1.446 | 7.00 | yes | 99.0 |
| square 4x5 | gradient | 1 | 6743 | 3.774 | 0.602 | 6.27 | yes | 92.1 |
| kings 4x5 at (4.8, 3.4) | forward | 8 | 1213 | 0.275 | 0.027 | 10.20 | yes | 13.4 |

## `space="tensor"`: an MPS by two-site TDVP (Stage 8.2)

```python
emu = cq.Emulator(space="tensor")  # the cell's chi (32, or 64 at N = 16), CPU, complex128
res = emu.run(program(), observables=[density(), correlation()], dt=0.02)
res.expectations["density"]  # [B, N], differentiable in the gradient cells
emu.last_report.tensor  # bond_dim, max_bond_used, n_sub, discarded_weight, cells, ...
```

**The method.** The state is an MPS with open boundaries, complex128 on the CPU. The
Hamiltonian is an exact MPO holding every pair, $V_{ij} = C_6/|r_i - r_j|^6$ from the actual positions
($r_c = N - 1$, so nothing is dropped). Time runs on the emulator's 20 ns cells with H at each
cell's midpoint, one symmetric two-site TDVP sweep pair per cell. Local exponentials are Lanczos
to a residual of 1e-12 (at most 40 vectors). A stop at 40 vectors above 1e-12 warns and is
recorded in the report. Above 6.883286570759669e-08, 20 times the worst recorded passing stop
(20 $\times$ 3.441643285379835e-09, class B at $N = 16$), the run is refused (`TN_LANCZOS`). That is a convergence guard: the accuracy
claims rest on E2 and E3 at the tested programs, not on the residual. Truncation keeps $s_i/s_1 \ge 10^{-10}$, at most $\chi = 32$.
Gradients are reverse-mode autograd through this discrete map, checkpointed cell by cell; the
SVD's backward is the exact derivative of the truncated forward, for complex matrices,
Lorentzian-broadened only at degenerate values. A run whose summed discarded weight passes
1e-6 is refused (`TN_TRUNCATION`). The discarded weight is reported as a diagnostic, not an
error bound or estimate. No error estimate is shown.

**Why $r_c = N - 1$.** The contract had $r_c = 8$. The probe found the dropped tail off the full
space by 6.8e-6 at $N = 10$ and 2.0e-4 at $N = 16$; with every pair, 1.1e-10 and 4.4e-9. The MPO
now holds every pair (the lead's rule R1, before any exit ran).

#### The allowed cells

The register is `Register.chain(N, 4.8)`, every atom within 0.01 µm after a translation, on
cosmiq-ref-1's $C_6$. Class A is round 4 Q1's layout ($\Omega$ knots at 0, 0.5, 2, 3.5 and 4 µs, 0 at
both ends; $\Delta$ knots at 0, 2 and 4 µs; $\varphi = 0$; 4 µs). Its tested programs are `sweep` (blockade
class a) and Q1's `r1`, `r2` and `r3`; its envelope is those plus any knots in $\Omega$
$[6.2127201606066995, 15.079644737231007]$, $\Delta$ $[-89.59489001081295, 113.0]$ rad/µs. Class B is the constant drive ($\Omega_\mathrm{max}$, $\Delta = 0$, 4 µs).

| Cell | N | Programs | Values | Evidence |
| --- | --- | --- | --- | --- |
| class A forward | 8, 12 ($\chi = 32$); 16 ($\chi = 64$) | the envelope | densities, the full correlation matrix | E1 ($N = 8$), E2 ($N = 12$, 16), E3 |
| class B forward | 12 ($\chi = 32$); 16 ($\chi = 64$) | the constant drive | densities, correlations | E2, E3 |
| class A gradients | 8, 12 ($\chi = 32$); 16 ($\chi = 64$) | the envelope (tested on `sweep` and `r1`) | $\partial(\text{densities})/\partial(\text{6 knots})$ | E4 |

**Not claimed (refused), with why:**
- $N = 20$, 28 and 32, and $N = 16$ at $\chi = 32$: at each, a $\chi = 32$ run tripped the truncation guard.
  $N = 16$ then passed at $\chi = 64$ (revision 2, D95, below); 20 and 28 weren't retested. The summed
  discarded weights were 1.032718607733083e-06 (r1), 1.014180541033958e-06 (r2) and
  1.0164479911115988e-06 (class B) at $N = 16$; 1.0084276173051503e-06 (class B) and
  1.0009871714249896e-06 (r1, gradient run) at $N = 20$; 1.0035946700895294e-06 (sweep) at 28;
  and 1.0002644498714979e-06 (r1, gradient run) at 32, all against 1e-6. A miss fails the cell.
- Class B at $N = 8$: E1 missed its 1e-6 rule, at 3.2458225981413236e-06 (densities and
  correlations). Class A at $N = 8$ passed at 1.4378858381736137e-09 or below. Class B is
  claimed at $N = 12$ with a similar difference (1.78e-6) because E2's rule there is 1e-4: E1
  holds $N \le 10$ to 1e-6. At both sizes the difference comes from 2TDVP's projection while the
  bonds are still rank-deficient after the sudden drive from $|g\ldots g\rangle$.
- $N = 10$: tested (E1), but not a cell.
- $N = 24$ and 48: their full-space references cost too much to run.

Everything else is refused by a `TN_*` code (the refusal table above). None can be bypassed
through `unverified=` in v0.1. Remote sessions, `cq.remote.local()`, the virtual QPU,
PennyLane and `vjp` refuse a tensor emulator (`TN_PATH`). Local use as `emulator=` for
`cq.gradients.estimate` is allowed.

#### The evidence

All runs are complex128 on the CPU at $\chi = 32$ and $n_\mathrm{sub} = 1$, on box 60628013 (AMD EPYC 7B13,
2 threads per process, torch 2.14.1+cpu), 14 Nov 2026. SV is cosmiq's full-space emulator on
the same program, tol 1e-10 at $N \le 10$ and 1e-8 above. Every value is the largest absolute
difference over the atoms (and pairs).

| Exit | Rule | N | sweep | r1 | r2 | r3 | class B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1, densities (correlations) against SV on the same 20 ns cells | 1e-6 | 8 | 2.4531232600821795e-10 (4.175636503234159e-10) | 1.4378858381736137e-09 (same) | 1.1166423341535392e-10 (1.1678511629975574e-10) | 7.982936534034479e-11 (2.135010224169065e-10) | **3.2458225981413236e-06 (same): fail** |
| E1 | 1e-6 | 10 | 1.059556604780798e-10 (1.5249246310133913e-10) | 8.707229104398806e-10 (same) | 1.5257309304850253e-10 (same) | 8.577893950700854e-11 (1.8871805507192363e-10) | **1.5154961448271553e-06 (2.193011794660027e-06): fail** |
| E2, against SV on the same cells | 1e-4 | 12 | 2.7004914970873983e-10 (6.01183547388473e-10) | 6.312264322350103e-10 (same) | 6.596197199559839e-11 (7.732086498846158e-11) | 8.694395203789895e-11 (1.9090135028321242e-10) | 1.7815916200092374e-06 (2.0687627320936652e-06) |
| E3, densities against SV on the 4 ns clock | 1e-3 | 8 | 0.00026634526561919447 | 0.0001628740326078265 | 0.00035695272168354 | 0.0003038691767500712 | 3.2458009573410607e-06 |
| E3 | 1e-3 | 12 | 5.407525366529775e-05 | 9.917739453488283e-05 | 0.00017070773333308087 | 0.0003037261527227275 | 1.781568853997939e-06 |

E4, gradients of $L = \sum w_i \langle n_i \rangle$ ($w$ = `default_rng(8208).uniform(-1, 1, N)`) with respect to the
six knots, against the full space's on the same cells, $\lVert g - g_\mathrm{SV} \rVert_\infty$:
- $N = 8$, rule 1e-6: sweep 5.2472809151590805e-08, r1 1.1354353377651671e-08;
- $N = 12$, rule $10^{-3} \cdot \max(\lVert g_\mathrm{SV} \rVert_\infty, 1) = 10^{-3}$: sweep 7.38792385155014e-08, r1 1.484336730438185e-08.

E7: every `TN_*` code is raised at its site (tests/emulator/test_tensor_api.py), and the two
injected $\chi = 4$ runs at $N = 20$ on class B trip `TN_TRUNCATION`. The guard also tripped in the
seven runs named above, so "no E1-E6 run trips the guard" doesn't hold: those cells are refused.

E8, wall time and peak RSS per claimed cell's runs (one process each, 2 threads):

| Run | Seconds | Peak RSS (KiB) | Largest bond |
| --- | --- | --- | --- |
| $N = 8$ forward, sweep / r1 / r2 / r3 | 32.6 / 38.7 / 33.1 / 34.8 | 259436 / 259328 / 259740 / 260292 | 15 / 16 / 15 / 15 |
| $N = 8$ gradient, sweep / r1 | 238.2 / 230.6 | 3102068 / 3190588 | 15 / 16 |
| $N = 12$ forward, sweep / r1 / r2 / r3 / class B | 131.3 / 144.9 / 128.2 / 86.9 / 166.4 | 274552 / 272556 / 270984 / 271708 / 272960 | 32 |
| $N = 12$ gradient, sweep / r1 | 677.3 / 737.4 | 5803476 / 6107804 | 32 |

Anything else, including other machines and thread counts: not measured. In the $N = 12$ class B and r3 runs (and r3 at $N = 10$), a Lanczos
step reached $m = 40$ above the 1e-12 residual (worst 4.38368553219427e-11). The run warned, and
its report records the worst residual. Their exits passed as shown.

**$N = 16$ at $\chi = 64$** (revision 2, D95; box 60734414, AMD Ryzen 9 3900X, 2026-11-15; SV tol 1e-7):
- E2 (1e-4), densities (correlations): sweep 3.9959591191518484e-10 (9.697663783114763e-10),
  r1 1.0239332437489423e-09 (1.0239349923502061e-09), r2 5.874772890379631e-10
  (5.874791209059538e-10), r3 3.094640377288016e-09 (6.781714814718676e-09), class B
  7.161967560675997e-07 (1.6369877079425166e-06);
- E3 (1e-3), densities: sweep 8.536629129951567e-05, r1 0.00024128273133572353, r2
  0.0001750778463211755, r3 0.0003037291525843644, class B 7.161628761132022e-07;
- E4, rule 1e-3: sweep 5.714325378787695e-07, r1 1.288231992330191e-07;
- E8, seconds / peak RSS (KiB) / threads: forward sweep 968.6 / 319484 / 2, r1 1191.4 / 327732 /
  2, r2 814.4 / 321024 / 2, r3 460.5 / 323572 / 3, class B 1137.3 / 321000 / 3; gradient sweep
  3183.6 / 10926880 / 9, r1 3474.3 / 11697888 / 9. Not measured on other machines;
- the r3 and class B runs ran with the Lanczos refusal at 7e-8 (the lead's ruling), since the
  code's limit then was 1e-9; the limit is now 20 times their worst stop.

These are code-against-code checks: the tensor space agrees with cosmiq's full-space emulator
within the numbers above, at the claimed sizes only. Nothing beyond $N = 16$ is claimed. E5, E6
and E10 ($\chi = 64$, finite differences and TeNPy at $N = 28$ and 32) weren't run, because those
sizes were refused first.


## Shots

`shots=` returns one `Shots` per batch row: labels 0 (ground), 1 (Rydberg), 2 (lost), and the
`pre` and `post` images. An empty site has `pre = 0` and reads 0. Sampling inverts a float64
cumulative sum, so it's exact for any N.

**Samples-only mode** (`cq.Emulator(samples_only=True)`) reads like the analog hardware, which
can't tell a lost atom from a Rydberg atom (both are dark): a lost atom reads 1, and `pre` and
`post` are what the machine would record. It returns shots only: no state, no expectation, no
gradient. The virtual QPU builds on it, with `noise="hardware"`.

## Precision, devices and memory

- `cq.Emulator(device="cuda")` runs on a GPU; `None` uses the schedule's own device. `"mps"` is
  refused (it has no complex128).
- `precision="auto"` is complex128 on the CPU and complex64 on CUDA, with float64 phases, norms
  and reductions; `"single"` and `"double"` override it.
- In complex64, `split`'s error estimate adds a rounding term, $\kappa \sqrt{N} \cdot \mathrm{eps}$ per rotation layer. $\kappa$
  is measured on `torch-kron`: 0.1 for Strang, 0.05 for the fourth-order scheme. `torch-ref`
  applies each atom's complex64 factor in turn and rounds more: 0.3 and 0.2. Triton's forward
  pass does the same, so it takes `torch-ref`'s $\kappa$ until it's measured on a GPU. With the larger
  $\kappa$, a run reports a missed `tol` sooner; under `precision="auto"` on CUDA it moves sooner to
  complex128, or to `krylov` in complex64 from 20 atoms, and `method="auto"` may move to `krylov`
  sooner. In complex128 the term is negligible whatever $\kappa$ is.
- A gradient run on `backend="triton"` also runs the backward sweep's reductions in Triton,
  after a one-time self-test: float64 in complex128; in complex64, float32 runs added in
  float64, as `torch-kron` does. Under `backend="auto"` they stay `torch-kron`'s until a GPU
  session measures them faster.
- The batch (rows $\times$ trajectories) is cut into chunks that fit the memory budget
  (`max_memory=`, in bytes; by default 80% of the free GPU memory, or half the RAM). A gradient
  run in more than one chunk checkpoints each one, so it never holds every chunk at once.

## What it doesn't do yet

- Krylov gradients, and exact gradients through T2 above 10 atoms
  (`method="density_matrix"` takes them up to 10, and `gradient="trajectory"` estimates them
  on `split`): Stage 6;
- non-diagonal observables, trainable positions, several GPUs;
- `space="tensor"` beyond its cells ($N = 8$ and 12 at $\chi = 32$, $N = 16$ at $\chi = 64$, CPU): larger chains, 2D, local
  detuning and phase, noise, shots, CUDA and complex64, other bond dimensions and spacings,
  the remote paths, and an escape hatch for its `TN_*` codes.
