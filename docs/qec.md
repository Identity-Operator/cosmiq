# QEC with atom loss in decoding (`cosmiq.qec`)

Memory experiments on Stim's surface and repetition codes, with atom loss as a heralded erasure,
decoded by our own minimum-weight perfect matching decoder in two forms: one blind to the heralds
and one that uses them. Plug-in seams let other codes and decoders be added later. Install the
extra: `pip install "cosmiq[qec]"` (Stim, Apache-2.0, and networkx, BSD-3-Clause). The decoder
is checked against exact references, code against code. That is verification, not validation
against hardware.

```python
from cosmiq import qec

r = qec.memory_experiment(
    "surface", d=5, noise=qec.Noise(p=1e-3, p_loss=0.01), shots=20_000, decoder="loss_aware", seed=1
)
r.logical_error_rate, r.sigma, r.heralds_per_shot
```

`import cosmiq` never imports this package (or Stim).

## Codes

- **Built in:** Stim's generated `surface_code:rotated_memory_z` (`"surface"`) and
  `repetition_code:memory` (`"repetition"`), at **$d = 3$ or 5, with $\text{rounds} = d$**: the tested
  sizes. A code that isn't built in or registered is refused (`QEC_CODE`). Any other distance,
  or rounds other than $d$, is refused (`QEC_DISTANCE`).
- `qec.code(name, d)` gives the code object: `circuit(noise, rounds)` (a `stim.Circuit`),
  `erasure_locations()` and `distance`.

## Noise

`qec.Noise(p, p_loss=0, p_measure=p, p_reset=p, p_idle=p)`, each a probability in [0, 0.5):

| Field | Where it acts |
| --- | --- |
| `p` | depolarising after every Clifford gate (Stim's `after_clifford_depolarization`) |
| `p_idle` | depolarising on the data qubits at the start of each round |
| `p_measure` | a flip before each measurement |
| `p_reset` | a flip after each reset |
| `p_loss` | a heralded erasure (`HERALDED_ERASE`) on every qubit in every round: the data qubits right after the round's first `TICK`, the ancillas just before their measurement |

**Loss as a heralded erasure.** The atom is lost and replaced. Each erasure writes a herald bit
into the measurement record. When it fires, the qubit gets I, X, Y or Z, each with probability
1/4. The erasures are in the circuit even at `p_loss = 0`, so the record's layout never depends
on the noise. Every `rec[-k]` after an erasure is re-pointed to the measurement it meant. At
`p_loss = 0` the error model is the generated circuit's own (a test).

**The read, one code path for the decoder and the herald count:**
1. measurements from `circuit.compile_sampler(seed=...)`;
2. the herald columns, by the record indices kept in `erasure_locations()`;
3. detection events and observables from `compile_m2d_converter()` on the same record.

`compile_detector_sampler()` is never used, because it would drop the heralds. `qec.sample`
is this read.

**The decoders' weights** come from the detector error model, built with
`decompose_errors=True` and `approximate_disjoint_errors=True`. Stim needs the second to
analyse `HERALDED_ERASE`, whose four cases are disjoint. It averages the erasure over its herald
with an approximate disjoint decomposition. That affects the weights only, never the sampled
shots, which come from the circuit itself. The evidence: `HERALDED_ERASE(0.1)` before a
measurement gives `error(0.05)`, so the measurement flips with probability p/2, as the averaged
erasure should.

### From a device: a modelling choice

`qec.noise_from_device("cosmiq-ref-1")` maps the device's calibration and its digital profile
onto the noise (`qec.DEVICE_MAPPING` lists each mapping):

| Field | Source | cosmiq-ref-1 |
| --- | --- | --- |
| `p` | digital profile `rates.depol_cz`: Stim's depolarising after every Clifford | 0.005 |
| `p_idle` | digital profile `rates.depol_1q_local` | 0.001 |
| `p_measure` | the mean of digital profile `rates.spam_false_01` and `rates.spam_false_10` | 0.0075 |
| `p_reset` | calibration `spam.preparation_error` | 0.005 |
| `p_loss` | calibration `loss.sequence_probability`, a per-sequence analog rate, used as a per-qubit, per-round erasure rate | 0.005 |

This is a **modelling choice, not cosmiq-ref-1's QEC performance.** A QEC circuit is digital, so
its readout comes from 8.1a's digital profile (the same rates `cosmiq.qiskit` samples with), not
from the analog calibration's fluorescence SPAM (`spam.false_positive` and
`spam.false_negative`, mean 0.04), which describes the analog path's readout. A calibration key
the mapping reads but the device doesn't carry is refused by name (`QEC_CALIBRATION`), never
taken as 0: cosmiq-ref-1-ideal carries no calibration, so build `qec.Noise(0)` for no noise. A
device with no digital profile is refused (`DIGITAL_DEVICE`).

## Decoders

- **`"loss_blind"`:** minimum-weight perfect matching on the error model's graph. Each edge
  weighs log((1 - p)/p), with p the independent combination of every error component on it.
- **`"loss_aware"`:** the same, except that in each shot the edges of every erased location weigh
  0. Each location's edges are found once per code, from the error model of the circuit with only
  that erasure left, and checked at circuit level: each Pauli injected through Stim at each
  location (data and ancillas, every round) flips a mod-2 sum of that location's edges.
- The decoder never changes its cached graph (an erased edge's 0 comes from a weight function),
  so it can decode from several threads.
- Shortest paths are networkx's Dijkstra. The matching is networkx's blossom algorithm, with
  every fired detector matched to another or to the boundary. The matching runs on integer
  weights, the path lengths times $2^{40}$, rounded, where the blossom algorithm is exact. The
  reported weight is the float sum of the matched paths.
- **Pure Python, one core.** On the gate box (AMD EPYC 7713, one process per core), in exit Q2's
  cells at $p = 10^{-3}$, the **mean** CPU time a shot was 0.011-0.32 ms for the repetition code and
  0.050-3.0 ms for the surface code, the loss-aware decoder the slower. These means count every
  shot, most with few or no detection events; a shot costs more as its detection events grow, so
  they are not a per-shot bound.
- The basis: Dennis et al., J. Math. Phys. 43, 4452 (2002); Delfosse and Zémor, Phys. Rev.
  Research 2, 033042 (2020); Wu, Kolkowitz, Puri and Thompson, Nat. Commun. 13, 4657 (2022),
  erasure conversion in neutral atoms.

## Plug-ins

A code is any object with `distance`, `circuit(noise, rounds)` and `erasure_locations()`
(`qec.Code`). A decoder is any object with `decode(problem, detectors, erased)` and
`weight(problem, detectors, erased)` (`qec.Decoder`). The `qec.Problem` is neutral: the circuit,
its erasure locations, its detector error model **without decomposition** (`problem.dem`), and
`problem.erasure_map`, each location's error mechanisms keyed by their (detectors,
observables). Nothing in the seam asks for a graphlike model: our matching decoder builds and
caches its own graph from the problem.

```python
qec.register_code("mine", lambda d: MyCode(d))  # memory_experiment("mine", d=...)
qec.register_decoder("mine", MyDecoder)  # memory_experiment(..., decoder="mine")
```

`memory_experiment` builds `circuit(noise, rounds=distance)`, reads it as above, builds the
`Problem` and calls `decode`. A name that's taken is refused. This seam exists so that qLDPC
codes and decoders can come in later; a code whose error model isn't graphlike already runs
through it (exit Q7). None is used now: a cleared path to them is post-v0.1.

## What was tested

The claims are exactly these exits' cells. Outside them, no accuracy or advantage is claimed.

- **Q1, our matching is exact.** Grid: {surface, repetition} $\times$ $d$ {3, 5} $\times$ $p$ {5e-4, 1e-3, 2e-3}
  $\times$ $p_\mathrm{loss}$ {0, 0.01}, 24 cells. At $d = 3$, 5,000 shots a cell against an exhaustive reference
  (every pairing of the fired detectors, over Floyd-Warshall distances). At $d = 5$, 2,000 shots a
  cell against scipy's `milp` (the minimum-weight edge set with the syndrome as its boundary).
  Both references parse the error model with their own parser. Both of our decoders were graded
  on the same syndromes, each against the reference with its own weights. **Result:** our total
  matching weight equals the reference's within 1e-9 relative on every shot of all 24 cells.
  At $d = 3$, our predicted observable flips equal the reference's on every shot where it proves
  the minimum unique. At $d = 5$, both LERs agree within $3\sigma$ in every cell; most of those LERs are
  0, so the per-shot weight equality is what carries Q1 there.
- **Q2, loss-aware beats loss-blind,** at $p = 10^{-3}$, both decoders on the same samples, by a
  one-sided exact McNemar test at 99%. **Result:** 8 of 8 graded cells pass: surface $d = 3$ and
  $d = 5$ at $p_\mathrm{loss}$ 0.01 and 0.02 ($2 \times 10^4$ shots each), repetition $d = 3$ at 0.01 and 0.02 ($10^5$),
  repetition $d = 5$ at 0.04 and 0.06 ($2 \times 10^5$). A pilot of $10^4$ shots per repetition cell, run and
  recorded before the graded run, found every cell graded. $p_\mathrm{loss} = 0.005$ is reported only.
- **Q3, erasure distance.** Code capacity, perfect measurement, the loss-aware decoder: every
  pattern of weight $\le 2$ on the surface code at $d = 3$ (46 patterns, with every Pauli assignment:
  613 cases), $10^4$ sampled patterns of weight $\le 4$ at $d = 5$, and every pattern of weight $\le d - 1$ on
  the repetition code (61 and 2,101 cases). **Result:** all decoded right.
- **Q4, heralds.** The herald count is within $4\sigma$ of $p_\mathrm{loss} \times$ the qubit-rounds, in each code at
  $d = 3$ and 5, at $p_\mathrm{loss}$ 0.01 and 0.02 (4,000 shots each).
- **Q5, the device map.** Each mapped field equals its source, for cosmiq-ref-1;
  cosmiq-ref-1-ideal's missing calibration is refused (`QEC_CALIBRATION`).
- **Q6, reproducibility.** Below.
- **Q7, the plug-ins.** The exhaustive reference, registered as a decoder, and a repetition code
  built by hand, registered as a code, give through `memory_experiment` exactly the shots and
  predictions of calling them directly. So does Stim's `color_code:memory_xyz` at $d = 3$, whose
  error model isn't graphlike, with a trivial registered decoder that reads the problem's
  undecomposed model and erasure map.

## Reproducibility

The same seed gives identical detection events and decisions **on the same Stim version, machine
architecture and SIMD width**, the condition under which Stim documents its seeds (exit Q6).
Nothing is claimed across machines.

## Named limits (not built, not claimed)

- No persistent loss: a lost atom is replaced at once.
- No leakage.
- No qLDPC codes, and no BP or OSD decoders.
- A pure-Python decoder, slow next to compiled matchers.
- Not on the virtual QPU.
- No novelty claim: loss-aware matching on heralded erasures is published work (above).

**Deferred:** persistent loss, qLDPC codes and decoders through the plug-ins, and a faster
decoder.
