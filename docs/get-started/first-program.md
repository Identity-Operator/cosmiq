---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Your first program

A chain of three atoms, a global drive whose amplitude and detuning sweep are trainable, checked
against the reference device `cosmiq-ref-1`, and trained to raise the Rydberg population. This is
the README's example: the site runs it at every build, so the output below is the code's own.

Plain numbers mean µs, µm and rad/µs; the multipliers in `cosmiq.units` convert into them, so
`1.5 * MHz` is $2\pi \cdot 1.5\,\mathrm{rad/\mu s}$ ([Conventions](../conventions.md)).

```{code-cell} python
import torch
import cosmiq as cq
from cosmiq.emulator import density
from cosmiq.units import MHz, us

t = [0.0, 0.2 * us, 0.8 * us, 1.0 * us]  # on the device's 4 ns clock
program = cq.program(
    cq.Register.chain(3, spacing=6.1),  # µm
    lambda p: cq.GlobalDrive(
        amplitude=cq.pwl(t, [0.0, p["omega"], p["omega"], 0.0]),
        detuning=cq.pwl(t, [p["start"], p["start"], p["stop"], p["stop"]]),
    ),
    {"omega": 1.5 * MHz, "start": -2.0 * MHz, "stop": 2.0 * MHz},
).to_target("cosmiq-ref-1")  # checked against the device; ConstraintError if not

emulator = cq.Emulator(observable=density())  # the CPU, complex128
optimizer = torch.optim.Adam(program.parameters(), lr=0.1)
for _ in range(5):
    optimizer.zero_grad()
    loss = -emulator(program())[0].sum()  # maximise the Rydberg population
    loss.backward()  # exact gradients, through the device's rounding
    optimizer.step()
```

- `cq.program(register, drive_fn, parameters)` makes a `torch.nn.Module`: its parameters are the
  dict's values, and `program()` returns the schedule.
- `.to_target("cosmiq-ref-1")` checks the program against the device now, and rounds it onto
  the device's grid when it runs. A value outside a limit raises `ConstraintError`, naming the
  parameter ([Quickstart](../quickstart.md)).
- `cq.Emulator(observable=density())` returns $\langle n_i \rangle$ for each atom, differentiable: the gradient
  comes from the emulator's reversible adjoint ([The emulator](../emulator.md)).

## The same gradient from shots

Hardware gives only shots, so there the gradient has to be estimated. SPSA perturbs every
parameter at once, two runs per direction, and reports a standard error:

```{code-cell} python
# The same gradient from shots, as the hardware would have to estimate it:
shots_only = cq.Emulator(samples_only=True)
g = cq.gradients.estimate(
    program,
    lambda result: float(result.shots[0].rydberg_density.sum()),
    emulator=shots_only,
    shots=500,
    samples=10,  # SPSA directions, two runs each
    seed=1,
)
print(g.method, g.shots)  # spsa 10000
for name, value in g.value.items():
    print(name, float(value), "±", float(g.stderr[name]))
```

`seed=1` fixes every direction and every shot, so the numbers above are the same at each build
on the same versions. Next: [check your install](check-install.md), or the
[tutorials](../tutorials/index.md).
