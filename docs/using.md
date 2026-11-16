# Using cosmiq

One guide per topic: what each part does, how to use it, what it refuses, and what was tested.
Each links into the [API reference](api/index.md).

| Guide | What it covers |
| --- | --- |
| [Quickstart](quickstart.md) | programs, devices, rounding onto the device's grid, and the checks |
| [Conventions](conventions.md) | the Hamiltonian, the signs, the units, positions and the bit order |
| [The emulator](emulator.md) | observables, shots, noise, gradients, the blockade and tensor spaces, unverified mode, memory |
| [The digital path](digital.md) | the digital profile, gates and timing, noise, sizes and refusals |
| [Qiskit on cosmiq](qiskit.md) | `target`, `SamplerV2` and `EstimatorV2`, locally and remotely |
| [PennyLane](pennylane.md) | the devices and `RydbergEvolution`, gradients, what the device refuses |
| [The algorithm library](library.md) | graphs, maximum independent sets, the reservoir, IQP circuits and kernels |
| [QEC with atom loss](qec.md) | codes, noise, the decoders, plug-ins, and what was tested |
| [Export conformance](export.md) | the Braket and Pulser exports, checked on their own simulators |
| [Remote jobs](remote.md) | sessions, `local()`, the virtual QPU, receipts, limits and formats |
| [The runtime](runtime.md) | runs, checkpoints and resume, rehearsals, remote runs and sweeps |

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
