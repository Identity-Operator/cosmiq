# Using cosmiq

What each part of cosmiq does and how to use it, one guide per topic. Each guide links into the
[API reference](api/index.md); tested limits are on [Claims and limits](claims/index.md).

| Guide | What it covers |
| --- | --- |
| [Quickstart](quickstart.md) | building a program, checking it against a device, saving and exporting it |
| [Conventions](conventions.md) | the Hamiltonian, the signs, the units, positions and the bit order |
| [The emulator](emulator.md) | simulating programs: measurements, shots, noise, gradients, and faster methods for larger systems |
| [The digital path](digital.md) | gate-based circuits on a device's atoms: the gates, how long they take and the noise they add |
| [Qiskit on cosmiq](qiskit.md) | Qiskit circuits on a cosmiq device, with `SamplerV2` and `EstimatorV2` |
| [PennyLane](pennylane.md) | laser pulses inside PennyLane circuits, trained with PyTorch |
| [The algorithm library](library.md) | graphs, maximum independent sets, the reservoir, IQP circuits and kernels |
| [QEC with atom loss](qec.md) | error-correcting codes, their noise, and decoders that use atom loss |
| [Exporting to Braket and Pulser](export.md) | exporting programs to Amazon Braket and Pulser, and how the exports are checked |
| [Remote jobs](remote.md) | running jobs remotely, `cq.remote.local()`, the virtual QPU and receipts |
| [The runtime](runtime.md) | long training runs: checkpoints and resume, rehearsals and parameter sweeps |

```{toctree}
:hidden:

quickstart
conventions
emulator
digital
qiskit
pennylane
library
qec
export
remote
runtime
```

For people building a box, a site or another client: [the remote protocol](reference/remote-protocol.md)
and [the runtime in detail](reference/runtime.md).

```{toctree}
:hidden:

reference/remote-protocol
reference/runtime
```
