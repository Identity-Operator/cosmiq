# PennyLane

cosmiq's PennyLane plugin puts a neutral-atom drive inside a QNode, between single-qubit
gates, and trains it: exact gradients from cosmiq's adjoint in analytic mode, SPSA from shots.
It's the device `cosmiq.emulator` and the operation `cosmiq.pennylane.RydbergEvolution`, and
the device `cosmiq.remote`, which runs the same circuits on your own box
([below](#on-your-own-box-cosmiqremote)).

## Install

```bash
pip install "cosmiq[pennylane]"   # PennyLane 0.45 or 0.46
```

The extra needs NumPy 2, so it isn't available on Intel macOS, where PyTorch stops at 2.2.
PennyLane finds the device through its plugin entry point; `import cosmiq` never imports
PennyLane.

## A first circuit

```python
import pennylane as qml
import torch

import cosmiq as cq
from cosmiq.pennylane import RydbergEvolution
from cosmiq.units import MHz

register = cq.Register.chain(4, spacing=6.1)
t = [0.0, 0.248, 2.752, 3.0]


def drive(p):  # cosmiq's named parameters, as cq.program's functions take them
    return cq.GlobalDrive(
        cq.pwl(t, [0.0, p["omega"], p["omega"], 0.0]),
        cq.pwl(t, [p["d0"], p["d0"], p["d1"], p["d1"]]),
    )


dev = qml.device("cosmiq.emulator", wires=4)  # target="cosmiq-ref-1" by default


@qml.qnode(dev, interface="torch", diff_method="device", device_vjp=True)
def circuit(theta):
    qml.Hadamard(wires=0)
    RydbergEvolution(
        theta, register=register, drive_fn=drive, names=("omega", "d0", "d1"), wires=range(4)
    )
    return [qml.expval(qml.Projector([1], wires=w)) for w in range(4)]  # nᵢ, the densities


theta = torch.tensor([1.5 * MHz, -3 * MHz, 3 * MHz], dtype=torch.float64, requires_grad=True)
sum(circuit(theta)).backward()  # exact: cosmiq's adjoint, through the gate and the block
print(theta.grad)
```

## The device

```python
qml.device("cosmiq.emulator", wires=4, target="cosmiq-ref-1", seed=None, emulator=None)
```

- `wires`: the atoms, in register order. A block's wires must be these, in this order (wire i
  is atom i). Without `wires`, the first block's wires set the order.
- `target`: a bundled device's id or a `DeviceSpec`. Every block is targeted at it, as
  `program.to_target` would: its register is checked, its values are rounded onto the
  device's grids, and its limits are checked, with a `ConstraintError` that names the
  parameter behind a broken rule. The device's C6 and clock come from it too.
- `seed`: the root of every shot and every SPSA direction, so a seeded device repeats its
  results; `None` draws one.
- `emulator`: a `cq.Emulator`, for the torch device and precision, e.g.
  `cq.Emulator(device="cuda")`. The default, `Emulator()`, runs on the CPU in complex128.
- `shots` is accepted but deprecated, as on every PennyLane device: give the QNode its shots
  (`qml.set_shots`). The tape's shots are what count.

**How a tape runs:** on one state vector, from every atom in g. The gates RX, RY, RZ,
Hadamard, PhaseShift, Rot, Identity and GlobalPhase are ideal 2x2 matrices (or a phase),
applied in torch; other single-qubit gates (PauliX, S, T, SX, a one-qubit `QubitUnitary`, a
`BasisState`, ...) are decomposed into them. A block runs on the current state, through
`Emulator.run(schedule, initial=state, keep_state=True)`. The whole tape is one torch graph.

The gates are emulator-only: cosmiq-ref-1 has no local Rabi drive, so hardware couldn't play
them between blocks. The basis is cosmiq's state order, atom 0 first, which is PennyLane's
wire order, and 1 is the Rydberg state, so `qml.Projector([1], wires=i)` is $n_i$.

The analog drive in PennyLane's terms (cosmiq's convention D9, docs/conventions.md): with no
detuning and atoms far apart, a resonant pulse of area $\theta = \int \Omega\, dt$ at phase $\varphi = 0$ is $\mathrm{RX}(\theta)$ on
every atom, and at $\varphi = \pi/2$ it's $\mathrm{RY}(\theta)$. The device's tests pin this.

## RydbergEvolution

```python
RydbergEvolution(params, *, register, drive_fn, names, wires, dt=None)
```

- `params`: one 1-D tensor of values, in `names` order. PennyLane owns them: they're the
  trainable parameters. A `[B, P]` tensor broadcasts over B rows.
- `drive_fn(params)`: the drive, from a mapping of name to value (0-d float64 tensors). Any
  torch arithmetic works inside, e.g. a sigmoid that keeps $\Omega$ below the device's maximum.
- `register`, `wires`: one wire per atom.
- `dt`: the cell length in µs; the target's clock by default.

Its hyperparameters' keys are the constructor's keyword arguments, so
`RydbergEvolution(theta, wires=op.wires, **op.hyperparameters)` makes a copy with new values.
It passes `qml.ops.functions.assert_valid` (differentiation skipped: see below).

**From a program:** `RydbergEvolution.from_program(program, wires)` takes a `cq.program` or any
`AnalogProgram`: its register, its parameters' current values as data, and a drive_fn that
evaluates `program.drive()` with given values in their place. Names are the parameters'
`named_parameters()` names (`"params.omega"`, `"omega.raw"` for a `bounded` value); a
parameter of several values gets one name each (`"w[0]"`, `"w[1]"`, ...).

**Limits:** `op.limits()` gives each value's closed limits, `(low, high)`, [P] float64 each
($\pm\infty$ for none). A `from_program` block keeps its clamp-mode `bounded` values' limits, and the
device refuses a value outside them. `cq.project_` can't help there, since PennyLane trains its
own tensor, so clamp that after each optimiser step:

```python
op = RydbergEvolution.from_program(program, wires=range(4))  # outside the QNode: a template
theta = op.data[0].clone().requires_grad_(True)
...
optimizer.step()
with torch.no_grad():
    theta.clamp_(*op.limits())
```

A block has no matrix, decomposition, generator or shift rule (decision D5): only
`cosmiq.emulator` runs it, and every other device refuses it ("not supported ... and does not
provide a decomposition").

## Measurements

| Measurement | Analytic | With shots |
| --- | --- | --- |
| `qml.expval`, `qml.var` | exact, from the state | from samples |
| `qml.probs` | exact | from samples |
| `qml.sample`, `qml.counts` | not supported | yes |

- **Observables:** PauliX, PauliY, PauliZ, Identity and `Projector`, and products, sums and
  scalar multiples of those. $n_i$ = `qml.Projector([1], wires=i)`, and $n_i n_j$ is the product
  `qml.Projector([1], wires=i) @ qml.Projector([1], wires=j)`.
- **Sums:** an `expval` of a sum is measured whole, in float64. With shots it's split into its
  terms (`split_to_single_terms`), each sampled in its own basis. A `var`, `probs`, `sample` or
  `counts` of a sum is refused: measure its terms.
- **Shots:** measurements that read every wire they share in the same basis share their
  shots, as one execution would; each other group gets shots of its own. Shot vectors work.

## Gradients

Use `diff_method="device", device_vjp=True` (or `"best"`): the device then computes the
vector-Jacobian product itself.

- **Analytic mode:** exact, from cosmiq's adjoint: one more run of the tape, then a reverse
  pass through the gates and every block. `compute_derivatives` gives the full Jacobian from
  one run of the tape, then a reverse pass per output.
- **With shots:** SPSA (`cosmiq.gradients.spsa`), as hardware would need: each direction
  perturbs every trainable parameter at once, two runs per direction. Set it with the
  QNode's `gradient_kwargs={"samples": 30, "step": 0.1}`; the device's `seed` draws the
  directions and the shots. A clamp-mode value's steps stay inside its limits (one-sided at
  a limit).
  - **The step and the device's grid:** each difference divides by the step asked for, but
    the device plays the values rounded onto its grids ($\Omega$ to 0.001 rad/µs on cosmiq-ref-1). A
    step that isn't a multiple of the grid so adds a random error of up to about half a grid
    step over the step: about 0.5% per difference at `step=0.1`. Keep the step a multiple of
    every grid the block's values are on (0.1 is, on cosmiq-ref-1; the values themselves
    should then sit on the grid too), or accept that error.

The configuration the device sets:

| diff_method | Shots | gradient_method | use_device_gradient | use_device_jacobian_product | grad_on_execution |
| --- | --- | --- | --- | --- | --- |
| `"device"` / `"best"` | none | `"device"` (adjoint) | True | as the QNode asks | False |
| `"device"` / `"best"` | yes | `"device"` (SPSA) | True | as the QNode asks | False |
| `"finite-diff"`, `"spsa"`, ... | any | PennyLane's | False | False | – |
| `"parameter-shift"` | any | PennyLane's for gates; refused for a trainable block | False | False | – |

**Why `device_vjp=True`:** a block's parameter is a vector, and PennyLane's own Jacobian
contraction handles scalar parameters only. So when a block's values are being
differentiated, the device refuses the paths that would give a wrong gradient or fail, with a
`DeviceError` ("... not supported ...") that says how to fix it:

- `diff_method="device"` (or `"best"`) without `device_vjp=True`;
- PennyLane's gradient transforms: `"parameter-shift"` (a block has no shift rule, and
  PennyLane would fall back to its finite differences), `"finite-diff"`, `"spsa"`,
  `"hadamard"`. They shift a parameter as one number, which for a vector gives a directional
  derivative.

Gate angles alone can still use any of them, with constant blocks. A forward pass that takes
no gradient (under `torch.no_grad()`, or a plain call outside `qml.grad`) is never refused.
While `qml.grad` traces any argument, PennyLane differentiates every PennyLane numpy array
that requires grad (their default), so give a fixed block `requires_grad=False`.

**Interfaces:** torch and autograd (PennyLane's numpy). JAX and TensorFlow are refused.

**The emulator's own gradient:** exact gradients through a block need the emulator to keep
them, so `Emulator(gradient="none")` is refused for them (they would all be 0). It's fine
for forward passes, and with shots, where SPSA needs no gradient from the emulator.

## What it doesn't do

Each of these raises `DeviceError` with "not supported":

- multi-qubit gates (CNOT, CZ, IsingZZ, ...): atoms interact only through a block's drive;
- noise channels: the v0.1 device is noise-free (`Emulator.run`'s noise models don't start
  from a given state);
- mid-circuit measurements: an analog device reads every atom once, at the end;
- other measurements (`qml.state()`, `qml.density_matrix`, entropies, ...) and other
  observables (`Hermitian`, `Hadamard`, `SparseHamiltonian`, ...);
- higher-order derivatives, and gradients of `sample` or `counts`.

PennyLane's own device suite runs against the device in CI, analytically and at 10,000 shots
(`ci/pl-device-test.sh`); the few tests it deselects are listed, each with its reason, in
`ci/pl-device-test-deselect.txt`.

## On your own box: cosmiq.remote

`cosmiq.remote` runs the same circuits on your own rented box, through a `cq.remote` session
([remote jobs](remote.md)), with the same numbers as `cosmiq.emulator` on this machine:

```python
import cosmiq as cq

with cq.remote.session("emu:gpu", max_minutes=30) as box:
    dev = qml.device("cosmiq.remote", wires=4, session=box)

    @qml.qnode(dev, interface="torch", diff_method="device", device_vjp=True)
    def circuit(theta):  # as for cosmiq.emulator
        qml.Hadamard(wires=0)
        RydbergEvolution(theta, register=register, drive_fn=drive, names=names, wires=range(4))
        return qml.expval(qml.Projector([1], wires=0))

    for step in range(100):
        optimizer.zero_grad()
        circuit(theta).backward()  # one request to the site per step
        optimizer.step()
```

```python
qml.device("cosmiq.remote", wires=4, session=box, target="cosmiq-ref-1", emulator=None)
```

- `session`: a `cq.remote.session(...)` (your box), or `cq.remote.local()` (this process, for
  tests and offline work, with no account).
- `target`, `wires`: as on `cosmiq.emulator`. A `DeviceSpec` target travels with each job.
- `emulator`: the options the box runs blocks with (precision, method, tolerance, ...); by
  default the session's `emulator`. Its torch device means nothing remotely: the session's
  target decides (`emu:gpu` runs on the box's GPU).
- **Analytic mode only.** Shots are refused (`DeviceError`): the device's shot mode is a
  planned follow-up, since sampling remotely needs a seed protocol of its own. For shots, use
  `cosmiq.emulator` on this machine. `gradient_kwargs` (shot mode's SPSA) are refused too.

**What travels.** Each tape goes as data, never as code: its gates with their angles; each
block as a one-row `cosmiq.schedule/1` that your laptop builds from its `drive_fn` at the
tape's values, targeted and checked here as `cosmiq.emulator` does (so a `ConstraintError`
names the parameter behind a broken rule before anything is sent); and its measurements and
observables. The box checks each block against its device again, rounding nothing, rebuilds
the circuit and runs it with `cosmiq.emulator`'s own executor. In the same image, the values
are the local device's bit for bit, and the gradients agree to about 1e-15.

**One request per training step.** PennyLane calls the device twice per step, for the forward
pass and for the backward pass. So the forward job asks the box for the Jacobian too, whenever
a tape has trainable parameters: every measurement with respect to every trainable gate angle
and every slot of every trainable block. The device keeps it, and the backward pass contracts
it on your laptop: a gate angle's column directly, a block's slots through its `drive_fn` by
autograd, so any torch code in `drive_fn` (and the device's rounding) is differentiated exactly
as locally. Every tape of one call (a broadcast, several QNodes in one `qml.execute`) goes in
one job; past a job's 64 circuits or 1 MiB, in as few jobs as hold them, all sent before any
is waited for (each more job is one more round trip, logged at INFO on `cosmiq.remote`).

- A forward pass that takes no gradient (under `torch.no_grad()`, a plain autograd call, the
  numpy interface) asks for none. **A forward pass with gradients on asks for the Jacobian
  even when no backward pass follows**, which costs the box a second, gradient run and a
  reverse pass per output: evaluate under `torch.no_grad()` when you don't need gradients
  (validation, logging, plotting).
- The box takes one reverse pass per scalar output, so measure an `expval` of a sum rather than
  each term: a sum is measured whole (one output).
- A Jacobian stays until the device's next forward pass after it was used (autograd's
  `qml.jacobian` asks for one product per output of the same tapes); at most 64 unused ones
  are kept. A backward pass whose Jacobian isn't held (it was dropped, the forward pass wasn't
  this device's, or the device's emulator options changed since) costs one more job, logged at
  INFO on `cosmiq.remote`; its Jacobian is kept for the next product.

**Limits** (each is refused before anything is sent, saying what to cut): 10,000 operations and
64 measurements per tape, 30 wires, an observable of at most 1,024 terms and factors and 16
levels deep, a circuit that fits a 1 MiB job, and a result of 8 MiB per job (the Jacobian's
size grows with outputs $\times$ trainable values). A `Projector` onto a state vector
isn't carried (basis states are), nor are complex scalar factors. Everything `cosmiq.emulator`
refuses, `cosmiq.remote` refuses alike.

## Tutorials

- [Tutorial 2](tutorials/02_pennylane_variational.py): rotations around a block, trained with
  torch, and the same gradient by SPSA from shots.
- [Tutorial 3](tutorials/03_pennylane_mis.py): a maximum independent set on a unit-disk
  graph, with $n_i$ and $n_i n_j$.
