# cosmiq

```bash
pip install cosmiq   # cosmiq, with a q
```

**cosmiq** is an open-source Python SDK for hybrid quantum-classical algorithms on neutral
atoms, built on PyTorch. An analog Rydberg program is a `torch.nn.Module`: its pulse
parameters train like any network's, checked against a device's limits, on a state-vector
emulator that runs on a laptop CPU or a CUDA GPU.

> **Status: alpha (v0.1).** The API may still change between minor releases, always with a
> deprecation first ([CONTRIBUTING.md](CONTRIBUTING.md)). `cosmic` (with a c) on PyPI is a
> different, unrelated package.

## What's in v0.1

- **Programs:** registers, waveforms and global or local drives, as PyTorch modules, checked
  and rounded onto a device's grid, with errors that name the parameter behind each bad value.
- **The emulator:** exact expectation values, shots and calibrated noise, with gradients by a
  reversible adjoint whose memory doesn't grow with the pulse.
- **One gradient selector,** `cq.gradients.estimate`: exact (adjoint, checkpointing), or
  sampled as hardware would need (SPSA, central finite differences), with standard errors.
- **Limits you can train against:** `cq.bounded(..., mode="clamp")` reaches an optimum that
  sits on a device limit, where a sigmoid would only approach it.
- **Exports** to Pulser and Amazon Braket, and a versioned JSON format.
- **PennyLane devices,** `cosmiq.emulator`, and `cosmiq.remote` on your own box, with the
  extra below.

## A first program

```python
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

## PennyLane

```bash
pip install "cosmiq[pennylane]"   # PennyLane 0.45 or 0.46
```

The extra adds the PennyLane device `cosmiq.emulator`, which runs cosmiq's analog blocks
(`cosmiq.pennylane.RydbergEvolution`) between single-qubit gates, with device-side
gradients. It needs NumPy 2, so it isn't available on Intel macOS, where PyTorch stops at
2.2.

```python
import pennylane as qml

device = qml.device("cosmiq.emulator", wires=2)
```

## Learn more

- [Quickstart](docs/quickstart.md): programs, devices, rounding and the checks.
- [The emulator](docs/emulator.md): observables, shots, noise, gradients and memory.
- [Conventions](docs/conventions.md): the Hamiltonian, the signs, the units and the state
  order.
- [PennyLane](docs/pennylane.md): the devices and `RydbergEvolution`.
- [Remote jobs](docs/remote.md): sessions on your own box, `local()`, and gradients through
  them.
- [Tutorials](docs/tutorials/): plain scripts, from a detuning sweep onwards.

## Contributing

Contributions are welcome. Every commit needs a DCO sign-off (`git commit -s`); see
[CONTRIBUTING.md](CONTRIBUTING.md) for that, the release-note and deprecation rules, and how
to run the checks. Report security issues privately: [SECURITY.md](SECURITY.md).

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Made by [Identity Quantum Computing](https://identityoperator.com).
