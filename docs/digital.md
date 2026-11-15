# The digital path (`cosmiq.digital`)

Gate-model circuits on the register's atoms, simulated on this machine's CPU with a torch state
vector. You write Qiskit and run it through [`cosmiq.qiskit`](qiskit.md); this page says what
the simulator does, what each device's digital profile holds, and what was tested. It agrees with
Qiskit's own simulator and with an independent noise reference within the rules below: that is
verification, code against code, not validation against hardware.

## The digital profile

Each device's native gates, their timing and its noise live in a **digital profile**,
`cosmiq.digital.profile(device)`, frozen and read-only:

```python
import cosmiq as cq

ref = cq.digital.profile("cosmiq-ref-1")
ref.depol_cz, ref.sources["rates.depol_cz"]
```

The profile is separate from the device spec: cosmiq-ref-1 stays at capabilities 2.0.0, and its
analog spec (`devices/data/cosmiq-ref-1.json`, `schemas/device-1.json`) is byte for byte what it
was (exit A12). Each profile has its own `profile_version`, 1.0.0.

| | Value (cosmiq-ref-1) | Meaning |
| --- | --- | --- |
| `cz_range_um` | 6.0 µm | CZ between atoms at most this far apart |
| `spectator_range_um` | 8.0 µm | the atoms a CZ's spectator Z reaches |
| `rabi_global`, `rabi_local` | $2\pi \cdot 1\,\mathrm{MHz}$, $2\pi \cdot 0.5\,\mathrm{MHz}$ | the r gate's rate, global or local (rad/µs) |
| `rz_rate` | $2\pi \cdot 1\,\mathrm{MHz}$ | the local rz's rate (rad/µs) |
| `t_cz`, `t_readout` | 0.25 µs, 500 µs | a CZ's duration; the terminal readout's |
| `depol_1q_global`, `depol_1q_local` | 1e-4, 1e-3 | depolarising, per qubit of a global r; per local r or rz |
| `depol_cz` | 5e-3 | two-qubit depolarising per CZ |
| `spectator_z` | 1e-3 | Z per CZ on each other atom within `spectator_range_um` |
| `idle_dephasing` | 1e-3 /µs | 1/T2 (T2 = 1 ms) |
| `loss_sequence` | 5e-3 | an atom lost per shot |
| `spam_preparation`, `spam_false_01`, `spam_false_10` | 2e-3, 5e-3, 1e-2 | prepared in 1; 0 read as 1; 1 read as 0 |

Every number is labelled in `sources`: all are design choices, the CZ rate at the scale of the
99.5% CZ fidelity reported by Evered et al., Nature 622, 268 (2023), and the loss equal to the
device's own `loss.sequence_probability`. The profile models no vendor's machine.
**cosmiq-ref-1-ideal** has the same gates and timing with every rate 0. **cosmiq-ref-1-future**
and every other device have no profile, and are refused (`DIGITAL_DEVICE`).

## Gates and timing

- **Native gates:** `cz` between atoms within `cz_range_um`; `r(θ, φ)`
  $= \exp\!\left(-\frac{i\theta}{2}(\cos\varphi\, X + \sin\varphi\, Y)\right)$, global or local; `rz(λ)` $= \mathrm{diag}(e^{-i\lambda/2}, e^{i\lambda/2})$, local.
  Measurements are terminal, one per qubit. Qubit $q$ of a circuit is atom $q$ of the register.
- **Layers:** each gate goes, as soon as possible, in the first layer after the last one that
  holds any of its qubits; a barrier holds its qubits back to the latest of them.
- **Global or local, chosen per layer:** a layer whose gates are all `r` with the same angles on
  every qubit of the *circuit* is one global pulse, with the global rate and noise; any other r
  is local. The register's atoms beyond the circuit's qubits don't count (they aren't
  simulated), so a register with more atoms than the circuit can still get a global pulse. Put a
  barrier before a pulse you mean as global, so its gates share a layer.
- **Durations:** a gate's angle reduced to $[-\pi, \pi]$ (the IEEE remainder by $2\pi$), in absolute
  value, over its rate; `t_cz` for a CZ. A layer lasts as long as its longest gate, and each qubit
  idles for the rest of it. Durations drive idle dephasing only.

## Noise: Pauli trajectories

`noise=True` runs Pauli trajectories, each with its own draws, seeded per (parameter row,
trajectory) from one root seed, so the results don't depend on chunking or on the rows around a
row (exit A7). The channels, each after the gates of its layer:

- each local r or rz: X, Y or Z, each with `depol_1q_local`/3; each qubit of a global r: each with
  `depol_1q_global`/3;
- each CZ: one of the 15 non-identity two-qubit Paulis, each with `depol_cz`/15; then Z with
  `spectator_z` on each other atom within `spectator_range_um` of either of its atoms;
- each qubit, every layer: Z with probability $(1 - \exp(-t \cdot \texttt{idle\_dephasing}))/2$ for its idle time $t$;
- before the first layer, per atom: prepared in 1 with `spam_preparation`, and lost with
  `loss_sequence`. **A lost atom idles:** it's held in 1, and no gate and no channel acts on it.
  A CZ with a lost atom acts as the identity, but its channels still act on its other atom and
  its spectators;
- the readout (the sampler): 0 read as 1 with `spam_false_01`, 1 read as 0 with `spam_false_10`.
  **A lost atom reads as 1** (pushed out, dark), with no readout error.

The noisy estimator gives the mean over trajectories of each trajectory's exact expectation
value; readout errors don't enter it.

## Sizes, memory and the simulator

- **$N \le 16$ qubits, every $N$ from 1 to 16 tested** (exit A1). 17 or more are refused
  (`DIGITAL_SIZE`), at `target()`, at a primitive's construction and at a run.
- A complex128 state vector of shape [rows $\times$ trajectories, $2^N$]; every parameter point of a pub
  runs from one compile, its angles affine in the parameters.
- **Memory:** `max_memory=` (default 2 GiB) is a **planning budget, not a bound**. The states run
  in chunks planned from a model: five state vectors per state (the state and its gate
  temporaries; an unmeasured choice) and its draws. Exit A10 checks the plan's arithmetic, not
  the process's peak memory, which wasn't measured. The shot arrays of a sampler (rows $\times$ shots $\times$ $N$
  bits) are outside the plan. A state that alone doesn't fit the budget raises `ValueError`.
- Gates are ideal unitaries plus channels. No CUDA claim: the simulator runs on the CPU.

## What is refused, and why

| Code | When |
| --- | --- |
| `DIGITAL_SIZE` | 17 or more qubits or atoms |
| `DIGITAL_MIDCIRCUIT` | a gate on a measured qubit, a second measurement of a qubit (readout is destructive), a reset, or control flow |
| `DIGITAL_GATE` | an instruction outside cz, r, rz, measure and barrier (a `delay` included) |
| `DIGITAL_RANGE` | a CZ between atoms beyond `cz_range_um`; a qubit outside the circuit or register; an op naming one atom twice (Qiskit itself blocks this; the check catches it in the IR). The message says which |
| `DIGITAL_PARAM_EXPR` | an angle that isn't a real affine function $\sum a_k \theta_k + b$ of the parameters |
| `DIGITAL_DEVICE` | a device with no digital profile, such as cosmiq-ref-1-future |

A classical bit written by two measurements keeps the last one, as Qiskit's
`StatevectorSampler` does (pinned by a test against it).

## Named limits (not built, not claimed)

- no moves (deferred), so the coupling is fixed by the register;
- no zones, no pulse-level CZ;
- terminal measurement only;
- no gradients through the primitives;
- no error mitigation;
- no shot noise in the estimator;
- no CUDA claim;
- the register's geometry is checked only through the CZ range: its spacing and window aren't
  checked against the device's analog limits.

## What was tested (exits A1-A12, Stage 8.1a)

Measured on cosmiq 0.1.0.dev5 (Stage 8.1a), Linux, CPU, complex128, 14 Nov 2026, with Qiskit
2.6.2 and Stim 1.16.0. Numbers are unrounded; "agrees with" means code against code, not
hardware.

| Exit | What | Rule | Measured |
| --- | --- | --- | --- |
| A1 | 20 seeded random native circuits (depth 20) for each $N$ from 1 to 16 | fidelity with Qiskit's `Statevector` $\ge 1 - 10^{-10}$ on 320/320 | 320/320; worst fidelity 0.99999999999999 |
| A2 | 60 standard-gate circuits (2-8 qubits) $\times$ chain, square, triangular $\times$ levels 0-3 | only Target-legal ops, `Operator.equiv` with the layout, 720/720 | 720/720 |
| A3 | 30 pubs | shapes of `StatevectorSampler` and `StatevectorEstimator`; noise-free evs within 1e-10 | 30/30; worst \|evs - StatevectorEstimator\| 2.220446049250313e-16 |
| A4 | 12 circuits at $N = 5$ (permuted measures, two registers, a partial measure, two level-3 layouts), $2 \times 10^5$ shots; 20 basis states | $\mathrm{TVD} \le 0.01$ against Qiskit's probabilities through the measure map; every shot exact | 12/12; worst TVD 0.004613468386647469; 20/20 exact |
| A5(a) | every rate $\times 10$, 12 circuits at $N \le 5$ (3 idle-heavy, 3 readout-heavy), $\text{trajectories} = \text{shots} = 2 \times 10^5$ | $\mathrm{TVD} \le 0.01$ against a density matrix written from the channels above; each $\times 1.5$ control (CZ, 1q, T2, readout) fails on $\ge 1$ circuit | 12/12; worst TVD 0.00609258301391892; the controls fail on 7, 6, 3 and 12 circuits (largest TVDs 0.05043535606223815, 0.05478480034244016, 0.06969383569475301, 0.110353102943883) |
| A5(b) | the same rates, 12 Clifford circuits at $N \le 12$ (2 to 12 qubits), $10^5$ shots | every bit marginal and CZ-pair parity within $4\sigma$ of Stim's | 152 comparisons, none beyond $4\sigma$; worst $2.589380058594636\sigma$ |
| A6 | 30 legality cases | allowed, or refused with the right code | 30/30 |
| A7 | 10 cases | same seed: identical counts over 1, 2 and 4 chunks and reversed chunk order; another seed differs | 10/10 |
| A8 | every refusal code | raised by its case | 6/6 |
| A9 | the noisy estimator, 10 pubs at $N \le 5$, rates $\times 10$, $4 \times 10^4$ trajectories | within 4 stds of the density-matrix reference, $\text{stds} \le 0.005$; CZ $\times 1.5$ fails on $\ge 1$ pub | 10/10; worst $\lvert \texttt{evs} - \text{reference} \rvert$ 0.8949139832526929 stds; largest stds 0.0034541375765527477; the control fails on 8 |
| A10 | 100 chunk plans up to 256 rows $\times$ 200 trajectories at $N = 16$; a run at $N = 12$, $64 \times 64$ | within the budget; the run uses exactly the planned chunks | 100/100; the run used its 8 planned chunks |
| A11 | cosmiq-ref-1-ideal, 5 circuits | `noise=True` and `noise=False` give bitwise-identical counts | 5/5 |
| A12 | the analog device file and schema; an analog job | sha256 unchanged from before Stage 8.1a; passes the version check against 2.0.0 | both equal; passes |

- **The two noise references share one schedule.** A5(a)'s density matrix and A5(b)'s Stim
  circuits are written in the tests from the channel definitions above, and neither imports
  cosmiq's schedule (`_timing`). But they share one test-side schedule (its layering, global
  pulses and idle times), so they are independent of cosmiq's code, not of each other on timing.
- A5(b) made 152 comparisons at $4\sigma$; a single miss would have been a question, not noise.
- Stim documents a seed's samples as reproducible only on the same Stim version, machine
  architecture and SIMD width, so A5(b) is a statistical comparison only, and nothing here claims
  Stim's reproducibility.
