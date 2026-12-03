# cosmiq

**Train neutral-atom quantum programs like neural networks.**

cosmiq is an open-source Python library for building and training programs for neutral-atom
quantum computers.

It is for researchers and engineers working on quantum machine learning and hybrid
quantum-classical algorithms. You describe how lasers drive a group of atoms, choose which
settings should be learned, and train them with PyTorch, the same way you would train a neural
network.

cosmiq simulates the atoms on a laptop or a GPU, computes the gradients that training needs,
and checks every program against what the device can actually do, so what you train stays
within the hardware's limits. It works inside PennyLane and Qiskit, and exports programs to
Pulser and Amazon Braket.

`pip install cosmiq` · Apache-2.0 · Python 3.11–3.13 · Status: alpha (v0.1)

```{cosmiq-buttons}
```

## Key features

- **One place to write neutral-atom QML.** Registers, waveforms and drives as PyTorch modules,
  in one unit system, checked and rounded onto a device's grid, with errors that name the
  parameter behind each bad value.
- **Exact gradients that don't run out of memory.** A reversible adjoint whose memory doesn't
  grow with the pulse length, or sampled gradients the way hardware would have to estimate them
  (SPSA, central finite differences), with standard errors.
- **Emulators for each job.** The full state vector; the blockade subspace on its tested cells
  (chains up to 28 atoms, triangular patches up to 35); exact noise by the density matrix up to
  12 atoms (10 with gradients); and a tensor-network emulator for 4.8 µm chains at $N = 8$ and 12
  ($\chi = 32$) and $N = 16$ ($\chi = 64$).
- **Devices with calibrated noise.** Atom loss is a real outcome of a shot, next to ground and
  Rydberg. `cosmiq-ref-1` is a bundled reference device: no claim is made about any real QPU.
- **Bridges.** PennyLane devices; Qiskit's `SamplerV2` and `EstimatorV2` on the digital path (up
  to 16 qubits); and exports to Braket and Pulser, checked on their own simulators over a corpus
  of 12 programs.
- **Runs that survive.** Checkpoints, stop and resume, and remote runs on GPU boxes. A resumed
  CPU run continues bit for bit, on the same machine, thread count and versions, with the seeds
  set.
- **Honest by design.** Every claim names the test behind it, and what isn't tested is refused
  by name. See [Claims and limits](claims/index.md).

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
```

[Your first program](get-started/first-program.md) runs this, and the same gradient from shots,
at every build of this site.

Made by [Identity Quantum Computing](https://identityoperator.com).

```{toctree}
:hidden:

get-started/index
using
tutorials/index
claims/index
api/index
release/index
project/index
```
