# Qiskit on cosmiq (`cosmiq.qiskit`)

Write circuits in Qiskit, transpile them to a cosmiq device's digital profile, and run them with
local `SamplerV2` and `EstimatorV2` primitives on [the digital path](digital.md). Install the
extra: `pip install "cosmiq[qiskit]"` (Qiskit 2.6, Apache-2.0; not on Intel Macs, where Qiskit's
numpy 2 can't sit beside torch 2.2).

```python
from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import EstimatorV2, SamplerV2, target

reg = cq.Register.chain(4, 5.0)  # qubit q is atom q
tgt = target("cosmiq-ref-1", reg)  # cz in range, r and rz everywhere, measure

qc = QuantumCircuit(4)
qc.h(0)
for q in range(3):
    qc.cx(q, q + 1)
qc.measure_all()
qc_t = transpile(qc, target=tgt, optimization_level=2)

sampler = SamplerV2(device="cosmiq-ref-1", register=reg, noise=True, seed=7)
counts = sampler.run([qc_t], shots=2000).result()[0].data.meas.get_counts()
```

## `target(device, register)`

A Qiskit `Target` with `cz` on every ordered pair of atoms within the profile's `cz_range_um`,
`r(θ, φ)` and `rz(λ)` on every atom, and `measure`. Atoms with no partner in range get no `cz`.
With no moves, the coupling is fixed by the register. Refuses a device with no profile
(`DIGITAL_DEVICE`) and 17 or more atoms (`DIGITAL_SIZE`).

## `SamplerV2`

```python
SamplerV2(
    device="cosmiq-ref-1",
    register=reg,
    noise=True,
    seed=7,
    trajectories=None,
    default_shots=1024,
    max_memory=2 * 1024**3,
)
```

- Results have `StatevectorSampler`'s shapes: per classical register a `BitArray` of the pub's
  shape × shots (exit A3), with Qiskit's bit order (exit A4).
- `noise=True`: each shot comes from a Pauli trajectory of the device's profile, with its readout
  errors. `trajectories=None` gives one trajectory per shot; an integer T gives at most T per
  parameter point, shot j using trajectory j mod T. `noise=False`: the ideal state.
- `seed`: every draw's root; the same seed gives the same counts whatever the chunking (exit A7).
  `None` draws a fresh root per pub, recorded in its metadata (`"seed"`).
- `max_memory`: a planning budget for the states that run together, from a model of their
  memory, not a bound on the process (see [digital.md](digital.md#sizes-memory-and-the-simulator)).
- The metadata also records the device, `profile_version`, `noise`, the trajectories and the
  number of chunks.

## `EstimatorV2`

```python
EstimatorV2(
    device="cosmiq-ref-1",
    register=reg,
    noise=False,
    seed=7,
    trajectories=4096,
    default_precision=0.0,
    max_memory=2 * 1024**3,
)
```

- Results have `StatevectorEstimator`'s shapes: `evs` and `stds` of the pub's broadcast shape.
- `noise=False`: exact expectation values (within 1e-10 of `StatevectorEstimator`, exit A3);
  `stds` are 0.
- `noise=True`: the mean over `trajectories` Pauli trajectories (at least 2) per parameter point,
  and `stds` its standard error (standard deviation, ddof 1, over √T). Readout errors don't enter.
  Exit A9 checked it against an independent density matrix at N ≤ 5 at 10× the profile's rates.
- No shot noise: a pub's `precision` is recorded in the metadata (`"target_precision"`), never
  applied.
- Observables are Pauli sums (I, X, Y, Z); a projector term raises `ValueError`, as
  `StatevectorEstimator` can't take one either. Map observables through a transpiled circuit's
  layout yourself (`SparsePauliOp.apply_layout`), as with any Qiskit backend.

## Circuits the primitives take

- Only the native instructions `cz`, `r`, `rz`, `measure` and `barrier`: transpile with
  `target()` first. Anything else is refused (`DIGITAL_GATE`).
- Measurement at the end only: a gate on a measured qubit, a second measurement of a qubit, a
  reset or control flow is refused (`DIGITAL_MIDCIRCUIT`). A clbit written twice keeps its last
  write, as `StatevectorSampler` does.
- Parameters stay unbound until the simulator, each angle a real affine expression Σ aₖθₖ + b
  (Qiskit's transpiler keeps them so). Anything else is refused (`DIGITAL_PARAM_EXPR`).
- Up to 16 qubits, no wider than the register; CZs within range (`DIGITAL_RANGE`). Every refusal
  raises at `run()`, before any simulation.
- The circuit's global phase is dropped: it changes no probability and no expectation value.

## Not claimed

No gradients through the primitives (qiskit-machine-learning's gradients are deferred), no
mitigation, no mid-circuit measurement, no moves or zones, no remote runs yet, and no CUDA. See
[digital.md](digital.md) for the noise model, the limits and every exit.
