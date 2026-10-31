# The emulator

`cosmiq.emulator` runs a program on a simulated device and returns its final state,
expectation values and shots. It's a full state-vector emulator (2^N amplitudes per row) in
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
| `density()`                      | [N]                   | ⟨nᵢ⟩, the Rydberg probability of each atom       |
| `correlation()`                  | [N, N]                | ⟨nᵢnⱼ⟩, with ⟨nᵢ⟩ on the diagonal                |
| `probabilities()`                | [2^N]                 | the bitstring distribution, in the state order   |
| `projector(["0101", "1010"])`    | []                    | the probability of any of these bitstrings       |
| `diagonal(weights, name="cost")` | []                    | Σ_b w_b·P(b); `weights` is a [2^N] vector or a function of the bits |

A bitstring is atom 0 first: `"0110"`, `"grrg"` or `[0, 1, 1, 0]`. `diagonal` with a function
calls it once with the bits, a [2^N, N] int64 tensor, so a cost such as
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
- `state`: ψ(T), [B, 2^N] complex, with `keep_state=True` (noiseless runs only);
- `probabilities()`: the `probabilities()` observable when the run asked for it, else |ψ|² of the
  kept state, computed when you call it;
- `shots`: one `cosmiq.results.Shots` per batch row, with `shots=`;
- `report`: an `EmulationReport`.

**The report** says what the result rests on:

- the method, backend, dtype, cells (`n_cells`, `dt`) and substeps (`n_sub`);
- the engine's error estimate, and the time the error control took (`estimate_seconds`: the
  probe runs other than the one kept, about half a forward pass);
- after `backward()`, the adjoint's `certificate` (‖ψ₀^rebuilt − ψ₀‖₂) and the `gradient_mode`;
- the noise used and the noise left out (with why), and the standard error over the
  trajectories;
- the calibration id, the seed and the device ref;
- the wall time, the peak memory, and every automatic choice in `all_notes`.

## Gradients

Gradients come from the engine's reversible adjoint, which keeps only ψ(T) and rebuilds the
states on the way back, so their memory doesn't grow with the pulse length. When its
certificate is too large (above 1e-8 in complex128, 1e-4 in complex64) the engine recomputes
the gradient by √n_t checkpointing, and the report says so.

- `cq.Emulator(gradient="adjoint" | "checkpoint" | "none")` forces a mode; `"none"` runs without
  gradients (the inputs are detached).
- `method="auto"` always uses `split` when a gradient may be needed. `krylov` is forward-only in
  this version, and `dense` (12 atoms at most) is the exact reference.
- **In `nn.Sequential`:** `cq.Emulator(observable=density())` makes `forward(schedule)` return that
  observable's value, so `torch.nn.Sequential(program, emulator)(x)` is a tensor.

### Server-side gradients: `vjp`

`cq.Emulator.vjp(data, observables, cotangents)` takes a loaded document and the cotangents of its
observables, and returns ∂L/∂slots, [B, n_slots], for L = Σ cotangent·value. The client
multiplies it by the document's Jacobian (`formats.dumps(schedule, jacobian_wrt=...)`):

```python
text = cq.formats.dumps(schedule, jacobian_wrt=dict(program.named_parameters()))
slots = emulator.vjp(cq.formats.loads(text), [density()], {"density": cotangent})
# the parameters' gradient: Σ_b slots[b] @ J_b, with J_b the document's per-row Jacobian
```

This is how a remote job will return gradients (Stage 4).

## Noise

`noise=None` is ideal. `noise="device"` uses every Stage 2 mechanism the target's calibration
has a value for; `NoiseModel` lets you choose:

```python
from cosmiq.emulator import NoiseModel

model = NoiseModel.from_spec(spec)  # every mechanism
model = NoiseModel.from_spec(spec, include={"spam", "laser"})
model = model.without("thermal").scaled(0.5)  # half the errors, no thermal
model = NoiseModel({"laser.amplitude_sigma": 0.02})  # by hand, in NoiseModel.KEYS's units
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
| `laser.amplitude_sigma`                      | T1   | Ω·(1 + σξ) per trajectory                                                  |
| `laser.waist`                                | T1   | **our model:** the beam propagates along y, so Ωᵢ = Ω·exp(−xᵢ²/w²)          |
| `laser.detuning_sigma`                       | T1   | a global Δ jitter per trajectory                                           |
| `laser.detuning_offset_sigma`                | T1   | one global Δ offset per calibration snapshot, seeded by its id             |
| `thermal.doppler_sigma`                      | T1   | a Δ offset per atom per trajectory                                         |
| `thermal.position_sigma`                     | T1   | position jitter per atom per trajectory (so V per trajectory)              |
| `local.weight_sigma`                         | T1   | each local weight cᵢ·(1 + σξ) per trajectory                               |
| `local.crosstalk`                            | T1   | an atom within 1.5× the nearest-neighbour distance of an addressed atom gets that fraction of its δ |
| `spam.false_positive`, `spam.false_negative` | T3   | g read as r with ε, r read as g with ε′, on shots and exactly on expectations |
| `coherence.*`, `ramp.*`                      | –    | not modelled yet (Stage 6 and Stage 5); the report lists them as unused. cosmiq-ref-1's ramp corrections, at 52, 100 and 200 ns, are cosmiq's model, not a measurement: Ω reached = 1 − exp(−t/τ) at the ramp time t, with τ = 25 ns |

**Two modes:**

- **Expectation mode** (no `shots`): the observables are averaged over K trajectories (100 by
  default, `trajectories=` to change it), with the readout map applied exactly. It's
  differentiable: the T1 noise is reparameterised, value + σξ with ξ fixed, so gradients pass to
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

## Shots

`shots=` returns one `Shots` per batch row: labels 0 (ground), 1 (Rydberg), 2 (lost), and the
`pre` and `post` images. An empty site has `pre = 0` and reads 0. Sampling inverts a float64
cumulative sum, so it's exact for any N.

**Samples-only mode** (`cq.Emulator(samples_only=True)`) reads like the analog hardware, which
can't tell a lost atom from a Rydberg atom (both are dark): a lost atom reads 1, and `pre` and
`post` are what the machine would record. It returns shots only: no state, no expectation, no
gradient. The virtual QPU (Stage 5) builds on it.

## Precision, devices and memory

- `cq.Emulator(device="cuda")` runs on a GPU; `None` uses the schedule's own device. `"mps"` is
  refused (it has no complex128).
- `precision="auto"` is complex128 on the CPU and complex64 on CUDA, with float64 phases, norms
  and reductions; `"single"` and `"double"` override it.
- In complex64, `split`'s error estimate adds a rounding term, κ·√N·eps per rotation layer. κ
  is measured on `torch-kron`: 0.1 for Strang, 0.05 for the fourth-order scheme. `torch-ref`
  applies each atom's complex64 factor in turn and rounds more: 0.3 and 0.2. Triton's forward
  pass does the same, so it takes `torch-ref`'s κ until it's measured on a GPU. With the larger
  κ, a run reports a missed `tol` sooner; under `precision="auto"` on CUDA it moves sooner to
  complex128, or to `krylov` in complex64 from 20 atoms, and `method="auto"` may move to `krylov`
  sooner. In complex128 the term is negligible whatever κ is.
- The batch (rows × trajectories) is cut into chunks that fit the memory budget
  (`max_memory=`, in bytes; by default 80% of the free GPU memory, or half the RAM). A gradient
  run in more than one chunk checkpoints each one, so it never holds every chunk at once.

## What it doesn't do yet

- the blockade subspace, Krylov gradients, and Markovian (T2) noise: Stage 6;
- finite-ramp Rabi corrections and loss during the sequence: Stage 5;
- non-diagonal observables, trainable positions, several GPUs, MPS.
