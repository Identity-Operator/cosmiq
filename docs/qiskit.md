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
  shape $\times$ shots (exit A3), with Qiskit's bit order (exit A4).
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
  and `stds` its standard error (standard deviation, ddof 1, over $\sqrt{T}$). Readout errors don't enter.
  Exit A9 checked it against an independent density matrix at $N \le 5$ at $10\times$ the profile's rates.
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
- Parameters stay unbound until the simulator, each angle a real affine expression $\sum a_k \theta_k + b$
  (Qiskit's transpiler keeps them so). Anything else is refused (`DIGITAL_PARAM_EXPR`).
- Up to 16 qubits, no wider than the register; CZs within range (`DIGITAL_RANGE`). Every refusal
  raises at `run()`, before any simulation.
- The circuit's global phase is dropped: it changes no probability and no expectation value.

## Remote

Stage 8.1b. `SamplerV2(session=...)` and `EstimatorV2(session=...)` send the circuit to the
virtual QPU's box path:

```python
with cq.remote.session("vqpu:cosmiq-ref-1") as qpu:
    res = SamplerV2(session=qpu, register=reg).run([(qc_t, theta_1000x8)], shots=100).result()
    # 4 jobs of 256, 256, 256 and 232 rows, the circuit once in each
```

- **Tested against `cq.remote.local()` and the in-process box path, not on the virtual QPU's
  boxes.** The site keeps digital vQPU jobs switched off until a real-box run passes: such a job
  is refused with `RemoteError(code="VQPU_DIGITAL_DISABLED")`.
- **Sessions:** a `vqpu:*` session (the device is its target's), or `cq.remote.local()` with
  `device=` (`"cosmiq-ref-1"` or `"cosmiq-ref-1-ideal"`), which runs the same box path in this
  process. An `emu:*` session is refused (`DIGITAL_TARGET`), and so is a device with no digital
  profile (`DIGITAL_DEVICE`). `register=` is required: the box checks each CZ's range on its
  atoms.
- **Jobs:** each job carries the native circuit once, with at most min(256, ⌊100,000 / shots⌋)
  of the pub's parameter rows (the site's caps: 256 rows, and 100,000 shots $\times$ rows). So 1,000
  rows are 4 jobs at 100 shots, and 10 jobs of 100 rows at 1,000 (exit B1). Parameters stay
  unbound on the wire, and the box binds each row itself, without Qiskit.
- **Physics:** the box's own. That is the profile's full noise with its readout errors, one
  trajectory per shot, at 1 to 1,000 shots a row.
- **Run time:** a job inside every cap can still need hours of CPU near them (16 qubits, many
  gates, 100,000 shots $\times$ rows), past a vQPU job's `limits.max_seconds` (at most 3,600 s). The
  box stops it at that limit, and the job ends failed with the code `timeout`.
- **Shots:** the remote `SamplerV2`'s `default_shots` is the target's maximum, 1,000 a row, not
  Qiskit's 1,024. So `run()` without `shots=` is accepted, and `shots=` (or `default_shots=`)
  above 1,000 is refused with a `FormatError` naming the limit. `noise`, `trajectories`, `max_memory` and, on
  a vQPU session, `seed` aren't taken.
- **Seeds:** on the virtual QPU the site draws each job's seed and keeps it. In `local()`, `seed=`
  is the root (`None`: a fresh one per pub, in the metadata). A pub's first job runs on the seed
  itself and job k on `child_seed(seed, "digital-job", k)`. So a pub of one job gives exactly the
  counts of the local `SamplerV2(..., noise=True, seed=seed)` (exit B2: 10 pubs, bit for bit,
  through `execute`, the vQPU session on the fake site, `local()` and the local sampler).
- **The remote `EstimatorV2`** (`default_precision=0.05`) measures each pub's Pauli terms in
  qubit-wise commuting groups, formed greedily in the order the terms come. Each group runs as
  sampler jobs at $\text{shots} = \lceil 1/\text{precision}^2 \rceil$, and a precision below about 0.0317 (over 1,000 shots)
  is refused. It computes `evs` $= \sum_i c_i \langle P_i \rangle$ and `stds` $= \sqrt{\sum_i c_i^2 (1 - \langle P_i \rangle^2)/\text{shots}}$, the method
  of Qiskit's `BackendEstimatorV2`. Readout errors enter, as on hardware. This describes the
  method: unit tests check the grouping, the basis changes (GHZ, within $5 \times \text{precision}$) and the
  shots, but no exit compares its statistics with a reference.
- **Results** have the local primitives' shapes. The metadata gives the target, the
  `profile_version` the box ran, the seed (`None` on the virtual QPU) and the number of jobs.
  The box's result names its `profile_version`, and `cq.remote.verify` checks that a digital
  job's receipt signs it.
- **Rehearsals** (`train.local(cfg, rehearse=...)`) refuse a digital job before booking it
  (`REHEARSAL_DIGITAL`): rehearsing digital jobs is deferred.
- **Not offered:** `emu:*` digital jobs, loss flags in results, mitigation and receipts from
  the primitives (`verify` takes a digital job's view).

## Not claimed

No gradients through the primitives (qiskit-machine-learning's gradients are deferred), no
mitigation, no mid-circuit measurement, no moves or zones, no remote runs on the virtual QPU's
boxes (see [Remote](#remote)), and no CUDA. See [digital.md](digital.md) for the noise model, the
limits and every exit.
