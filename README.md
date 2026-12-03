<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://identityoperator.com/logo-dark.png">
    <img src="https://identityoperator.com/logo.png" alt="Identity Quantum Computing" width="360">
  </picture>
</p>

<h3 align="center">cosmiq: train neutral-atom quantum programs like neural networks</h3>

<p align="center">
  <a href="https://pypi.org/project/cosmiq/"><img src="https://img.shields.io/pypi/v/cosmiq?style=flat-square" alt="PyPI"></a>
  <a href="https://pypi.org/project/cosmiq/"><img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue?style=flat-square" alt="Python 3.11 to 3.13"></a>
  <a href="https://github.com/Identity-Operator/cosmiq/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Identity-Operator/cosmiq/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://docs.identityoperator.com/cosmiq/"><img src="https://img.shields.io/badge/docs-docs.identityoperator.com-red?style=flat-square" alt="Documentation"></a>
  <a href="https://github.com/Identity-Operator/cosmiq/blob/main/LICENSE"><img src="https://img.shields.io/badge/licence-Apache%202.0-green?style=flat-square" alt="Apache-2.0"></a>
</p>

**cosmiq** is an open-source Python library for building and training programs for
neutral-atom quantum computers.

It is for researchers and engineers working on quantum machine learning and hybrid
quantum-classical algorithms. You describe how lasers drive a group of atoms, choose which
settings should be learned, and train them with PyTorch, the same way you would train a neural
network.

cosmiq simulates the atoms on a laptop or a GPU, computes the gradients that training needs,
and checks every program against what the device can actually do, so what you train stays
within the hardware's limits. It works inside PennyLane and Qiskit, and exports programs to
Pulser and Amazon Braket.

> [!IMPORTANT]
> **Status: alpha (v0.1).** The API may still change between minor releases, always with a
> deprecation first ([CONTRIBUTING.md](https://github.com/Identity-Operator/cosmiq/blob/main/CONTRIBUTING.md)). `cosmic` (with a c) on PyPI is a
> different, unrelated package.

## Installation

```bash
pip install cosmiq                 # cosmiq, with a q
pip install "cosmiq[pennylane]"    # with the PennyLane devices (PennyLane 0.45 or 0.46)
```

cosmiq needs Python 3.11 or later and PyTorch. The PennyLane extra needs NumPy 2, so it
isn't available on Intel macOS, where PyTorch stops at 2.2. See
[Install](https://docs.identityoperator.com/cosmiq/get-started/install.html) for the other
extras and for checking an install.

## Key features

- **Neutral-atom programs in PyTorch.** Programs are ordinary PyTorch modules, checked against
  the device as you build them, with clear errors when something is out of range.
- **Gradients for training.** Exact gradients in simulation, and the sampled estimates that real
  hardware would need.
- **Simulators from laptop to GPU.** From a few atoms on a laptop to larger systems on a GPU,
  with or without noise.
- **Realistic devices.** A bundled reference device with calibrated noise and atom loss.
- **Works with the tools you use.** PennyLane and Qiskit, and exports to Pulser and Amazon
  Braket.
- **Long runs, safely.** Checkpoints, stop and resume, and runs on remote GPU boxes.
- **Honest about its limits.** Every claim is backed by a test, and anything untested is refused
  rather than guessed. See [Claims and limits](https://docs.identityoperator.com/cosmiq/claims/index.html).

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

With the PennyLane extra, cosmiq's analog blocks (`cosmiq.pennylane.RydbergEvolution`) run
between single-qubit gates on the device `cosmiq.emulator`, with device-side gradients:

```python
import pennylane as qml

device = qml.device("cosmiq.emulator", wires=2)
```

## Documentation

The full documentation is at **[docs.identityoperator.com/cosmiq](https://docs.identityoperator.com/cosmiq/)**:

- [Quickstart](https://docs.identityoperator.com/cosmiq/quickstart.html): programs, devices,
  rounding and the checks.
- [The emulator](https://docs.identityoperator.com/cosmiq/emulator.html): observables, shots,
  noise, gradients and memory.
- [Conventions](https://docs.identityoperator.com/cosmiq/conventions.html): the Hamiltonian,
  the signs, the units and the state order.
- [PennyLane](https://docs.identityoperator.com/cosmiq/pennylane.html) and
  [Qiskit](https://docs.identityoperator.com/cosmiq/qiskit.html): the plugins.
- [Remote jobs](https://docs.identityoperator.com/cosmiq/remote.html): sessions on your own
  box, `local()`, and gradients through them.
- [Tutorials](https://docs.identityoperator.com/cosmiq/tutorials/index.html): seven executed
  tutorials, each with "Open in Code Studio" and "Open in Colab".
- [API reference](https://docs.identityoperator.com/cosmiq/api/index.html), generated from the
  code.

## Citing cosmiq

If cosmiq helps your work, please cite the software and the version you used
(`cosmiq.__version__`). GitHub's **Cite this repository** button gives the entry from
[CITATION.cff](https://github.com/Identity-Operator/cosmiq/blob/main/CITATION.cff); BibTeX is on
[How to cite cosmiq](https://docs.identityoperator.com/cosmiq/project/cite.html).

## Contributing

Contributions are welcome. Every commit needs a DCO sign-off (`git commit -s`); see
[CONTRIBUTING.md](https://github.com/Identity-Operator/cosmiq/blob/main/CONTRIBUTING.md) for that, the release-note and deprecation rules, and how
to run the checks. Everyone taking part follows our [Code of Conduct](https://github.com/Identity-Operator/cosmiq/blob/main/CODE_OF_CONDUCT.md).

## Support

- **Questions and bugs:** [open an issue](https://github.com/Identity-Operator/cosmiq/issues/new/choose).
- **Security issues:** report them privately, as [SECURITY.md](https://github.com/Identity-Operator/cosmiq/blob/main/SECURITY.md) explains. Please
  don't open a public issue.
- **Anything else:** contact@identityoperator.com.

## Licence

Apache-2.0. See [LICENSE](https://github.com/Identity-Operator/cosmiq/blob/main/LICENSE) and [NOTICE](https://github.com/Identity-Operator/cosmiq/blob/main/NOTICE).

Made by [Identity Quantum Computing](https://identityoperator.com).
