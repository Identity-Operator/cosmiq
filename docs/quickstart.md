# Quickstart

cosmiq describes analog programs for neutral atoms: where the atoms are, what the lasers do
over time, and which numbers are trainable. It checks a program against a device, and saves
or exports it. A program is a PyTorch module, so its parameters train like any other.

```bash
pip install cosmiq
```

Plain numbers mean µs, µm and rad/µs. The multipliers in `cosmiq.units` convert into them:
`1.5 * MHz` is $2\pi \cdot 1.5\,\mathrm{rad/\mu s}$. [Conventions](conventions.md) has the Hamiltonian, the signs and
the units in full.

## A first program

```python
import torch
import cosmiq as cq
from cosmiq.units import us, um, MHz


class Sweep(cq.AnalogProgram):  # an nn.Module
    def __init__(self) -> None:
        super().__init__(register=cq.Register.chain(6, spacing=6.1 * um))
        self.omega = torch.nn.Parameter(torch.tensor(1.5 * MHz, dtype=torch.float64))
        self.delta = torch.nn.Parameter(torch.tensor([-3.0, 3.0], dtype=torch.float64) * MHz)

    def drive(self) -> cq.GlobalDrive:
        t = [0.0, 0.248 * us, 2.752 * us, 3.0 * us]  # on the 4 ns grid
        return cq.GlobalDrive(
            amplitude=cq.pwl(t, [0.0, self.omega, self.omega, 0.0]),
            detuning=cq.pwl(t, [self.delta[0], self.delta[0], self.delta[1], self.delta[1]]),
        )


program = Sweep().to_target("cosmiq-ref-1")  # checked now; ConstraintError if not
schedule = program()  # forward(): concrete float64 tensors
print(schedule)  # a readable table of breakpoints
cq.formats.dumps(schedule)  # cosmiq.schedule/1 JSON
cq.export.to_pulser(schedule)  # Pulser abstract repr (JSON str)
cq.export.to_braket_ahs(schedule)  # Braket AHS program (dict, SI units)
```

What each step does:

- **`cq.Register.chain(6, spacing=6.1 * um)`**: six atoms in a line, centred on the beam axis.
- **`drive()`** builds the laser drive from the parameters. It's plain Python and runs on every
  call, so a debugger can stop inside it.
- **`cq.pwl(times, values)`** is piecewise-linear through its breakpoints. Times are fixed
  numbers starting at 0; values may be numbers or tensors.
- **`to_target("cosmiq-ref-1")`** binds the device; `program.target` is its spec. It rounds the
  register onto the device's 0.05 µm position grid and checks it at once (atom count, field of
  view, spacing). Because `drive()` takes no inputs, it also runs one trial evaluation and
  checks the drive.
- **`program()`** evaluates the drive into a `Schedule`. A targeted program also rounds it onto
  the device's grid (4 ns clock, value resolutions) and checks every rule. Rounding keeps
  gradients: it's straight-through.

`print(schedule)` shows the register and each channel's breakpoints. A `*` marks values that
depend on parameters or inputs:

```text
Schedule for cosmiq-ref-1: 6 atoms, 3 µs, batch size 1
register (µm):
  q0  (-15.250, 0.000)
  q1  (-9.150, 0.000)
  q2  (-3.050, 0.000)
  q3  (3.050, 0.000)
  q4  (9.150, 0.000)
  q5  (15.250, 0.000)
amplitude (pwl, rad/µs):
    t = 0.0000  0.000 rad/µs (2π·0.000 MHz)
  * t = 0.2480  9.425 rad/µs (2π·1.500 MHz)
  * t = 2.7520  9.425 rad/µs (2π·1.500 MHz)
    t = 3.0000  0.000 rad/µs (2π·0.000 MHz)
detuning (pwl, rad/µs):
  * t = 0.0000  -18.850 rad/µs (-2π·3.000 MHz)
  * t = 0.2480  -18.850 rad/µs (-2π·3.000 MHz)
  * t = 2.7520  18.850 rad/µs (2π·3.000 MHz)
  * t = 3.0000  18.850 rad/µs (2π·3.000 MHz)
phase (pwc, rad):
    [0.0000, 3.0000)  0 rad
* depends on parameters or inputs
```

## When a program breaks a rule

Nothing is clipped or fixed silently. A program that breaks a device rule raises
`cq.ConstraintError`, which lists every violation: the rule, the device field that sets the
limit, where it happened, the value and the limit (in rad/µs and MHz), and a fix. It also names
the parameters behind the bad value:

```python
too_strong = Sweep()
with torch.no_grad():
    too_strong.omega.fill_(3.0 * MHz)  # above cosmiq-ref-1's 2π·2.4 MHz
try:
    too_strong.to_target("cosmiq-ref-1")
except cq.ConstraintError as error:
    print(error)
    print(error.violations[0].parameters)  # ('omega',)
```

The names come from autograd. Under `torch.no_grad()`, or with frozen parameters, they read
"unknown (evaluated without autograd)".

## Gradients

Schedule values are float64 tensors, shaped [B, K] per channel. Gradients flow from them back
to the parameters, so any differentiable function of the schedule trains the program:

```python
samples = schedule.sample()  # the midpoint of every 4 ns cell of the device's clock
loss = samples.amplitude.mean()
loss.backward()
print(program.omega.grad)
```

## Data inputs and batches

`drive()` may take inputs. The batch axis then comes from the data, and `program(x)` works in
`nn.Sequential` and with `torch.func.functional_call`:

```python
class Encode(cq.AnalogProgram):
    def __init__(self) -> None:
        super().__init__(register=cq.Register.chain(2, spacing=6.1 * um))
        self.gain = torch.nn.Parameter(torch.tensor(1.0 * MHz, dtype=torch.float64))

    def drive(self, x: torch.Tensor) -> cq.GlobalDrive:  # x: [B] features
        t = [0.0, 0.248 * us, 0.752 * us, 1.0 * us]
        omega = self.gain * x
        return cq.GlobalDrive(
            amplitude=cq.pwl(t, [0.0, omega, omega, 0.0]),
            detuning=cq.constant(1.0 * us, 0.0),
        )


encode = Encode().to_target("cosmiq-ref-1")  # no trial run: drive() needs x
batch = encode(torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64))
print(batch.batch_size)  # 3
```

## Keeping a parameter inside the device's limits

`cq.bounded` keeps a value inside its limits with a sigmoid. A `"device"` limit is read from the
target when the program is targeted, and moved onto the device's grid, so rounding the value can
never push it over the limit:

```python
class Safe(cq.AnalogProgram):
    def __init__(self) -> None:
        super().__init__(register=cq.Register.chain(6, spacing=6.1 * um))
        self.omega = cq.bounded(
            1.5 * MHz, low=0.0, high="device", field="analog.rydberg_global.amplitude.max"
        )

    def drive(self) -> cq.GlobalDrive:
        t = [0.0, 0.248 * us, 2.752 * us, 3.0 * us]
        omega = self.omega()  # always inside (0, max)
        return cq.GlobalDrive(
            amplitude=cq.pwl(t, [0.0, omega, omega, 0.0]),
            detuning=cq.constant(3.0 * us, 0.0),
        )


safe = Safe().to_target("cosmiq-ref-1")
print(safe.omega.high)  # 15.079: the largest 1e-3 step inside 2π·2.4 MHz
```

Without `bounded`, a value very close to a limit can still cross it when it's rounded to the
device's resolution. That's reported as a violation caused by rounding, never clamped. The limit
itself can be such a value: `2.4 * MHz`, exactly cosmiq-ref-1's $\Omega$ maximum, rounds to 15.080 and
fails R6, so the largest $\Omega$ to play there is 15.079.

## Without a device

An untargeted program runs the structural checks only: shapes, finite values, times that start
at 0 and increase, waveform classes, and channels that end together. Use `cq.pad_to` to extend
a shorter channel:

```python
short = cq.constant(2.0 * us, 0.0)
padded = cq.pad_to(short, 3.0 * us)  # holds the last value until 3 µs
```

## Emulating a program

`cosmiq.emulator` runs a targeted program on a simulated device and measures it. Expectation
values are float64 tensors, differentiable back to the program's parameters:

```python
from cosmiq.emulator import correlation, density

triple = cq.program(
    cq.Register.chain(3, spacing=8.0 * um),
    lambda p: cq.GlobalDrive(
        amplitude=cq.pwl([0.0, 0.1 * us, 0.9 * us, 1.0 * us], [0.0, p["omega"], p["omega"], 0.0]),
        detuning=cq.pwl([0.0, 1.0 * us], [-2.0 * MHz, 2.0 * MHz]),
    ),
    {"omega": 1.5 * MHz},
).to_target("cosmiq-ref-1")

emulator = cq.Emulator()  # the CPU, complex128
result = emulator.run(triple(), observables=[density(), correlation()])
rho = result.expectations["density"]  # [1, 3]: ⟨nᵢ⟩ per atom
rho.sum().backward()  # the reversible adjoint, back to omega
print(triple.params["omega"].grad)

noisy = emulator.run(triple(), observables=[density()], noise="device", trajectories=20, seed=1)
print(noisy.report.standard_error["density"])  # over the 20 noise trajectories
shots = emulator.run(triple(), shots=100, seed=7).shots  # one cq.results.Shots per batch row
print(shots[0].labels.shape)  # (100, 3)
```

- **`noise="device"`** draws the target's calibrated noise: empty sites, preparation and readout
  errors, laser and thermal fluctuations. `noise=None`, the default, is ideal.
- **`result.report`** says how the run was done: the method, the error estimate, the noise used
  and left out, the seed, and after `backward()` the adjoint's certificate.
- [The emulator](emulator.md) has the rest: shots and samples-only mode, `nn.Sequential`,
  server-side gradients (`vjp`), the noise model, devices and memory.
