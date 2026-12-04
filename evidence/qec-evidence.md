# QEC with atom loss: the evidence

What was tested for [QEC with atom loss](../docs/qec.md), and how the package works underneath. The
decoder is checked against exact references, code against code: that is verification, not
validation against hardware. The claims are exactly the cells below; outside them, no accuracy
or advantage is claimed. Each named test (Q1 to Q7) had its pass rule written before it ran.

## What was tested

Every test passed; the list gives each rule and its result.

- **Q1, the matching is exact.** Grid: {surface, repetition} $\times$ $d$ {3, 5} $\times$ $p$
  {5e-4, 1e-3, 2e-3} $\times$ $p_\mathrm{loss}$ {0, 0.01}, 24 cells. At $d = 3$, 5,000 shots a
  cell against an exhaustive reference (every pairing of the fired detectors, over
  Floyd-Warshall distances). At $d = 5$, 2,000 shots a cell against scipy's `milp` (the
  minimum-weight edge set with the syndrome as its boundary). Both references parse the error
  model with their own parser. Both decoders were graded on the same syndromes, each against
  the reference with its own weights. **Result:** the total matching weight equals the
  reference's within 1e-9 relative on every shot of all 24 cells. At $d = 3$, the predicted
  observable flips equal the reference's on every shot where it proves the minimum unique. At
  $d = 5$, both logical error rates agree within $3\sigma$ in every cell; most of them are 0,
  so the per-shot weight equality is what carries Q1 there.
- **Q2, loss-aware beats loss-blind,** at $p = 10^{-3}$, both decoders on the same samples, by
  a one-sided exact McNemar test at 99%. **Result:** 8 of 8 graded cells pass: surface $d = 3$
  and $d = 5$ at $p_\mathrm{loss}$ 0.01 and 0.02 ($2 \times 10^4$ shots each), repetition
  $d = 3$ at 0.01 and 0.02 ($10^5$), repetition $d = 5$ at 0.04 and 0.06 ($2 \times 10^5$). A
  pilot of $10^4$ shots per repetition cell, run and recorded before the graded run, found every
  cell graded. $p_\mathrm{loss} = 0.005$ is reported only.
- **Q3, erasures up to the code's distance.** Code capacity, perfect measurement, the
  loss-aware decoder: every pattern of weight $\le 2$ on the surface code at $d = 3$ (46
  patterns, with every Pauli assignment: 613 cases), $10^4$ sampled patterns of weight $\le 4$
  at $d = 5$, and every pattern of weight $\le d - 1$ on the repetition code (61 and 2,101
  cases). **Result:** all decoded right.
- **Q4, heralds.** The herald count is within $4\sigma$ of $p_\mathrm{loss} \times$ the
  qubit-rounds, in each code at $d = 3$ and 5, at $p_\mathrm{loss}$ 0.01 and 0.02 (4,000 shots
  each).
- **Q5, the device map.** Each mapped field equals its source, for cosmiq-ref-1;
  cosmiq-ref-1-ideal's missing calibration is refused (`QEC_CALIBRATION`).
- **Q6, reproducibility.** The same seed gives identical detection events and decisions on the
  same Stim version, machine architecture and SIMD width, the condition under which Stim
  documents its seeds. Nothing is claimed across machines.
- **Q7, the plug-ins.** The exhaustive reference, registered as a decoder, and a repetition
  code built by hand, registered as a code, give through `memory_experiment` exactly the shots
  and predictions of calling them directly. So does Stim's `color_code:memory_xyz` at $d = 3$,
  whose error model isn't graphlike, with a trivial registered decoder that reads the
  problem's undecomposed model and erasure map.

## How fast the decoder is

The decoder's mean CPU time per shot, measured in Q2's cells at $p = 10^{-3}$, one process per
core on a Linux server: 0.011-0.32 ms for the repetition code and 0.050-3.0 ms for the
surface code, the loss-aware decoder the slower. These means count every shot, most with few
or no detection events; a shot costs more as its detection events grow, so they are not a
per-shot bound.

## How loss is modelled

Each lost atom is a heralded erasure (Stim's `HERALDED_ERASE`): on the data qubits right after
the round's first `TICK`, on the ancillas just before their measurement. The erasures are in
the circuit even at $p_\mathrm{loss} = 0$, so the record's layout never depends on the noise,
and every `rec[-k]` after an erasure is re-pointed to the measurement it meant. At
$p_\mathrm{loss} = 0$ the error model is the generated circuit's own (a test).

The shots, the decoder's input and the herald count all come from one read of the circuit:

1. measurements from `circuit.compile_sampler(seed=...)`;
2. the herald columns, by the record indices kept in `erasure_locations()`;
3. detection events and observables from `compile_m2d_converter()` on the same record.

`compile_detector_sampler()` is never used, because it would drop the heralds. `qec.sample` is
this read.

**The decoders' weights** come from the detector error model, built with
`decompose_errors=True` and `approximate_disjoint_errors=True`. Stim needs the second to
analyse `HERALDED_ERASE`, whose four cases are disjoint; it averages the erasure over its herald.
That affects the weights only, never the sampled shots, which come from the circuit itself. The
evidence: `HERALDED_ERASE(0.1)` before a measurement gives `error(0.05)`, so the measurement
flips with probability p/2, as the averaged erasure should.

## How the decoders work

- **`"loss_blind"`:** minimum-weight perfect matching on the error model's graph. Each edge
  weighs $\log((1 - p)/p)$, with $p$ the independent combination of every error component on it.
- **`"loss_aware"`:** the same, except that in each shot the edges of every erased location
  weigh 0. Each location's edges are found once per code, from the error model of the circuit
  with only that erasure left, and checked at circuit level: each Pauli injected through Stim at
  each location (data and ancillas, every round) flips a mod-2 sum of that location's edges.
- The decoder never changes its cached graph, so it can decode from several threads.
- Shortest paths are networkx's Dijkstra. The matching is networkx's blossom algorithm, with
  every fired detector matched to another or to the boundary. The matching runs on integer
  weights, the path lengths times $2^{40}$, rounded, where the blossom algorithm is exact. The
  reported weight is the float sum of the matched paths.
- **The plug-in problem** (`qec.Problem`) is neutral: the circuit, its erasure locations, its
  detector error model without decomposition (`problem.dem`), and `problem.erasure_map`, each
  location's error mechanisms keyed by their detectors and observables. Nothing in it asks for
  a graphlike model: the matching decoder builds and caches its own graph from the problem.

## The device mapping's values

`qec.noise_from_device("cosmiq-ref-1")` gives these values:

| Field | Source | cosmiq-ref-1 |
| --- | --- | --- |
| `p` | digital profile `rates.depol_cz`, used as Stim's depolarising after every Clifford | 0.005 |
| `p_idle` | digital profile `rates.depol_1q_local` | 0.001 |
| `p_measure` | the mean of digital profile `rates.spam_false_01` and `rates.spam_false_10` | 0.0075 |
| `p_reset` | calibration `spam.preparation_error` | 0.005 |
| `p_loss` | calibration `loss.sequence_probability`, a per-sequence analog rate, used as a per-qubit, per-round erasure rate | 0.005 |

A QEC circuit is digital, so its readout comes from the digital profile (the same rates
`cosmiq.qiskit` samples with), not from the analog calibration's fluorescence readout errors
(`spam.false_positive` and `spam.false_negative`, mean 0.04).
