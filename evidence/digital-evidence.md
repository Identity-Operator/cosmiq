# Digital path, Qiskit and PennyLane: the evidence

The tests behind [the digital path](../docs/digital.md), [Qiskit on cosmiq](../docs/qiskit.md),
[PennyLane](../docs/pennylane.md) and the signs in [Conventions](../docs/conventions.md): what each test
did, the rule it had to meet, and what it measured. Measured numbers are copied as recorded.
"Agrees with" means code against code, never against hardware.

## The digital path

Gate-based circuits on the digital path were checked against Qiskit's own simulators, against
an independent density-matrix reference of the noise, and against Stim; every test met its
rule.

Measured on cosmiq 0.1.0.dev5, Linux, CPU, complex128, 14 Nov 2026, with Qiskit 2.6.2 and Stim
1.16.0. Tests marked "run once" ran a single time on a Linux CPU machine, outside the test suite.

| Test | What | Rule | Measured |
| --- | --- | --- | --- |
| A1 | 20 seeded random native circuits (depth 20) for each $N$ from 1 to 16 | fidelity with Qiskit's `Statevector` $\ge 1 - 10^{-10}$ on 320/320 | 320/320; worst fidelity 0.99999999999999 |
| A2 | 60 standard-gate circuits (2-8 qubits) $\times$ chain, square, triangular $\times$ optimisation levels 0-3 | only Target-legal operations, `Operator.equiv` with the layout, 720/720 | 720/720 |
| A3 | 30 pubs | the shapes of `StatevectorSampler` and `StatevectorEstimator`; noise-free values within 1e-10 | 30/30; worst \|evs - StatevectorEstimator\| 2.220446049250313e-16 |
| A4 | 12 circuits at $N = 5$ (permuted measures, two registers, a partial measure, two level-3 layouts), $2 \times 10^5$ shots; 20 basis states | $\mathrm{TVD} \le 0.01$ against Qiskit's probabilities through the measure map; every shot exact | 12/12; worst TVD 0.004613468386647469; 20/20 exact |
| A5(a), run once | every rate $\times 10$, 12 circuits at $N \le 5$ (3 idle-heavy, 3 readout-heavy), $\text{trajectories} = \text{shots} = 2 \times 10^5$ | $\mathrm{TVD} \le 0.01$ against a density matrix written from [the noise model](#the-noise-model-in-full); each $\times 1.5$ control (CZ, 1q, T2, readout) fails on $\ge 1$ circuit | 12/12; worst TVD 0.00609258301391892; the controls fail on 7, 6, 3 and 12 circuits (largest TVDs 0.05043535606223815, 0.05478480034244016, 0.06969383569475301, 0.110353102943883) |
| A5(b), run once | the same rates, 12 Clifford circuits at $N \le 12$ (2 to 12 qubits), $10^5$ shots | every bit marginal and CZ-pair parity within $4\sigma$ of Stim's | 152 comparisons, none beyond $4\sigma$; worst $2.589380058594636\sigma$ |
| A6 | 30 legality cases | allowed, or refused with the right code | 30/30 |
| A7 | 10 cases | the same seed gives identical counts over 1, 2 and 4 chunks and in reversed chunk order; another seed differs | 10/10 |
| A8 | every refusal code | raised by its case | 6/6 |
| A9, run once | the noisy estimator, 10 pubs at $N \le 5$, rates $\times 10$, $4 \times 10^4$ trajectories | within 4 stds of the density-matrix reference, $\text{stds} \le 0.005$; CZ $\times 1.5$ fails on $\ge 1$ pub | 10/10; worst $\lvert \texttt{evs} - \text{reference} \rvert$ 0.8949139832526929 stds; largest stds 0.0034541375765527477; the control fails on 8 |
| A10 | 100 memory plans up to 256 rows $\times$ 200 trajectories at $N = 16$; a run at $N = 12$, $64 \times 64$ | within the budget; the run uses exactly the planned chunks | 100/100; the run used its 8 planned chunks |
| A11 | cosmiq-ref-1-ideal, 5 circuits | `noise=True` and `noise=False` give bitwise-identical counts | 5/5 |
| A12 | the analog device file and schema; an analog job | unchanged (sha256) from before the digital path was added; passes the version check against capabilities 2.0.0 | both equal; passes |

- **Up to 16 qubits** is the tested size: A1 covers every $N$ from 1 to 16.
- **The two noise references share one schedule.** A5(a)'s density matrix and A5(b)'s Stim
  circuits are written in the tests from [the noise model](#the-noise-model-in-full), and
  neither imports cosmiq's scheduling code. But they share one test-side schedule (its layering, global pulses and idle
  times), so they are independent of cosmiq's code, not of each other on timing.
- A5(b) made 152 comparisons at $4\sigma$; a single miss would have been a question, not noise.
- Stim documents a seed's samples as reproducible only on the same Stim version, machine
  architecture and SIMD width, so A5(b) is a statistical comparison only, and nothing here
  claims Stim's reproducibility.
- The digital profile is kept apart from the device spec, so adding it changed nothing on the
  analog side (A12). Each profile has its own `profile_version`, 1.0.0.

## The noise model in full

These are the exact channels that `noise=True` applies, and that the references in A5 and A9
were written from. Gates are ideal unitaries; each channel acts after the gates of its layer.

- **Each local `r` or `rz`:** X, Y or Z, each with probability `depol_1q_local`/3. **Each qubit
  of a global `r`:** each with `depol_1q_global`/3.
- **Each CZ:** one of the 15 non-identity two-qubit Paulis, each with `depol_cz`/15; then Z
  with probability `spectator_z` on each other atom within `spectator_range_um` of either of
  its atoms.
- **Each qubit, every layer:** Z with probability $(1 - \exp(-t \cdot \texttt{idle\_dephasing}))/2$ for its idle time $t$.
- **Before the first layer, per atom:** prepared in 1 with `spam_preparation`, and lost with
  `loss_sequence`. A lost atom idles: it's held in 1, and no gate and no channel acts on it. A
  CZ with a lost atom acts as the identity, but its channels still act on its other atom and
  its spectators.
- **The readout (the sampler):** 0 read as 1 with `spam_false_01`, 1 read as 0 with
  `spam_false_10`. A lost atom reads as 1 (pushed out, dark), with no readout error.
- **Timing:** a gate's duration is its angle reduced to $[-\pi, \pi]$ (the IEEE remainder by $2\pi$), in
  absolute value, over its rate, and `t_cz` for a CZ. The register's atoms beyond the circuit's
  qubits aren't simulated and don't count when deciding whether a layer is global.
- **Seeds:** each (parameter row, trajectory) has its own draws, seeded from one root seed, so
  results don't depend on how the rows are chunked or on the rows around a row (A7).
- **The noisy estimator** gives the mean over trajectories of each trajectory's exact
  expectation value, so readout errors don't enter it. Its `stds` are the standard deviation
  over trajectories (ddof 1) divided by $\sqrt{T}$.

## The simulator's memory plan

`max_memory=` (2 GiB by default) is a planning budget, not a bound. States run in chunks
planned from a model: five state vectors per state (the state and its gate temporaries; an
unmeasured choice) and its draws. A10 checks the plan's arithmetic, not the process's peak
memory, which wasn't measured. A sampler's shot arrays (rows $\times$ shots $\times$ $N$ bits) are outside
the plan. A state that alone doesn't fit the budget raises `ValueError`.

## Qiskit

The local `SamplerV2` and `EstimatorV2` are the digital path's simulator behind Qiskit's
interfaces, so the tests above are theirs: shapes (A3), bit order (A4), seeds and chunking
(A7), noise-free values within 1e-10 of `StatevectorEstimator` (A3), and the noisy estimator
against an independent density matrix at $N \le 5$ and ten times the profile's rates (A9).

### Remote jobs

Remote digital jobs were tested on one machine, through `cq.remote.local()` and the in-process
path a remote machine runs, not on the virtual QPU's machines. The site keeps digital
virtual-QPU jobs switched off until such a run passes: a job is refused with
`RemoteError(code="VQPU_DIGITAL_DISABLED")`.

Splitting a sweep into jobs, and repeating the local results exactly, were tested as follows:

| Test | What | Measured |
| --- | --- | --- |
| B1 | how a pub's parameter rows are split into jobs | each job carries the circuit once, with at most min(256, ⌊100,000 / shots⌋) rows (the site's caps: 256 rows, and 100,000 shots $\times$ rows). So 1,000 rows are 4 jobs at 100 shots (256, 256, 256 and 232 rows), and 10 jobs of 100 rows at 1,000 shots |
| B2 | the same pub through `execute(job)`, the virtual-QPU session on a fake site, `local()` and the local `SamplerV2` | 10/10 pubs bitwise equal |

- **Seeds:** in `local()`, `seed=` is the root (`None`: a fresh one per pub, in the metadata). A
  pub's first job runs on the seed itself and job k on `child_seed(seed, "digital-job", k)`, so
  a pub of one job gives exactly the counts of the local `SamplerV2(..., noise=True, seed=seed)`
  (B2). On the virtual QPU the site draws each job's seed and keeps it.
- **Shots:** the remote `SamplerV2`'s `default_shots` is the target's maximum, 1,000 a row, not
  Qiskit's 1,024.
- **Run time:** a job inside every cap can still need hours of CPU near them (16 qubits, many
  gates, 100,000 shots $\times$ rows), past a virtual-QPU job's `limits.max_seconds` (at most
  3,600 s). The remote machine stops it at that limit, and the job ends failed with the code
  `timeout`.
- **The remote `EstimatorV2`** (`default_precision=0.05`) measures each pub's Pauli terms in
  qubit-wise commuting groups, formed greedily in the order the terms come. Each group runs as
  sampler jobs at $\text{shots} = \lceil 1/\text{precision}^2 \rceil$, and a precision below about 0.0317 (over 1,000
  shots) is refused. It computes `evs` $= \sum_i c_i \langle P_i \rangle$ and
  `stds` $= \sqrt{\sum_i c_i^2 (1 - \langle P_i \rangle^2)/\text{shots}}$, the method of Qiskit's `BackendEstimatorV2`. Unit
  tests check the grouping, the basis changes (GHZ, within $5 \times \text{precision}$) and the shots,
  but no test compares its statistics with a reference.

## PennyLane

PennyLane's own device test suite runs against `cosmiq.emulator` in CI, without shots and at
10,000 shots (`ci/pl-device-test.sh`); the few tests it deselects are listed, each with its
reason, in `ci/pl-device-test-deselect.txt`. `RydbergEvolution` passes
`qml.ops.functions.assert_valid`, with differentiation skipped (a block has no shift rule).
The device's tests also pin the analog drive in PennyLane's terms: with no detuning and atoms
far apart, a resonant pulse at phase 0 is $\mathrm{RX}(\theta)$ on every atom, and at $\pi/2$ it's
$\mathrm{RY}(\theta)$.

How the device sets PennyLane's gradient configuration for each `diff_method`:

| diff_method | Shots | gradient_method | use_device_gradient | use_device_jacobian_product | grad_on_execution |
| --- | --- | --- | --- | --- | --- |
| `"device"` / `"best"` | none | `"device"` (adjoint) | True | as the QNode asks | False |
| `"device"` / `"best"` | yes | `"device"` (SPSA) | True | as the QNode asks | False |
| `"finite-diff"`, `"spsa"`, ... | any | PennyLane's | False | False | – |
| `"parameter-shift"` | any | PennyLane's for gates; refused for a trainable block | False | False | – |

- **The SPSA step and the device's rounding:** each difference divides by the step asked for,
  but the device plays values rounded to its resolution ($\Omega$ to 0.001 rad/µs on cosmiq-ref-1).
  A step that isn't a multiple of it adds a random error of up to about half a resolution step
  over the step: about 0.5% per difference at `step=0.1`.
- **Exact gradients without shots** take one more run of the circuit, then a reverse pass
  through the gates and every block; `compute_derivatives` gives the full Jacobian from one run,
  then one reverse pass per output.

### `cosmiq.remote`

- **Same numbers:** in the same software image, the remote device's values equal the local
  device's bit for bit, and its gradients agree to about 1e-15. The remote machine checks each
  block against its device again, rounding nothing, and runs it with `cosmiq.emulator`'s own
  code.
- **Jobs:** every circuit of one call (a broadcast, several QNodes in one `qml.execute`) goes
  in one job; past a job's 64 circuits or 1 MiB, in as few jobs as hold them, all sent before
  any is waited for. Each extra job is one more round trip, logged at INFO on `cosmiq.remote`.
- **Jacobians:** a forward pass with gradients on asks for the Jacobian of every measurement
  with respect to every trainable gate angle and every slot of every trainable block, and the
  backward pass contracts it locally (a block's slots through its `drive_fn` by autograd). A
  Jacobian stays until the device's next forward pass after it was used; at most 64 unused ones
  are kept. A backward pass whose Jacobian isn't held costs one more job, logged at INFO.
- **Size limits,** each refused before anything is sent, with a message saying what to cut:
  10,000 operations and 64 measurements per circuit, 30 wires, an observable of at most 1,024
  terms and factors and 16 levels deep, a circuit that fits a 1 MiB job, and a result of 8 MiB
  per job (the Jacobian's size grows with outputs $\times$ trainable values). A `Projector` onto a
  state vector isn't carried (basis states are), nor are complex scalar factors.

## How the signs are tested

Two tests pin the signs in [Conventions](../docs/conventions.md), since neither is enough alone:

- **The pair resonance** pins the signs of $\Delta$ and $\delta$. Two atoms 8 µm apart interact with
  $V = C_6/r^6 \approx 20.7\,\mathrm{rad/\mu s}$. Under $-(\Delta + c_i \delta)\, n_i$, with $c = 1$ on both, $|rr\rangle$ has the energy
  $V - 2(\Delta + \delta)$, so it's resonant with $|gg\rangle$ at $\Delta + \delta = +V/2$. A weak drive ($\Omega = 4\,\mathrm{rad/\mu s}$) takes
  the pair to $|rr\rangle$ there ($P_{rr} \approx 0.995$), and not at $-V/2$ ($P_{rr} < 0.001$). $C_6 > 0$ is physics,
  not a convention, so a flipped $\Delta$ or $\delta$ shows up.
- **A Ramsey sequence** checks $\varphi$'s sign against $\delta$'s: one atom with $c = 1$ and one with $c = 0$,
  far apart; a global $\pi/2$ pulse at $\varphi = 0$, free evolution under $\delta$ for a time $T$, then a $\pi/2$
  pulse at phase $\varphi$. The Rydberg probability depends on $\cos(c\,\delta T - \varphi)$. A flipped $\varphi$ or a
  flipped $\delta$ shows up, but $\cos$ is even, so the test can't tell which one it was. Flipping $\varphi$, $\Delta$
  and $\delta$ together changes no population when $V \approx 0$, so on its own this test can't catch that.
  With $\delta$'s sign fixed by the pair resonance, it fixes $\varphi$'s.

Both run through a numpy reference and through the Braket export, evaluated under Braket's
convention, in both local-detuning modes; CI's upstream job also runs them on Braket's local
simulator. The Pulser export is checked against Pulser's definition of the local term.

## Conventions: two more details

Two details behind [Conventions](../docs/conventions.md#time):

- **Channel ends:** ends that differ by at most 1e-9 µs (as in $39 \times 0.1 = 3.9000000000000004$) are
  treated as equal and stored as one value.
- **The clock-tick staircase:** holding each value for one 4 ns tick differs from a continuous
  ramp at second order, about 1e-5 in densities on a typical 4 ns sweep. The emulator's
  substeps control only the integration error inside a tick, so they don't make a ramp
  continuous again.
