# The algorithm library (`cosmiq.library`)

Textbook methods built on cosmiq's programs: maximum independent sets on the unit-disk graph
of a register, a windowed reservoir with a ridge readout, and IQP circuits with the fidelity
kernel. Each claims only what its exit tests, and **no quantum benefit is claimed for any of
them**.

```python
import math

import numpy as np

import cosmiq as cq
from cosmiq.library import graphs, iqp, mis, reservoir

mask = np.array([[1, 1, 0, 1], [0, 1, 1, 1], [1, 0, 1, 1]], dtype=bool)
reg, g = graphs.kings(3, 4, filling=mask, device="cosmiq-ref-1", omega=2 * math.pi * 2.4)
res = cq.Emulator().run(mis.program(reg)(), shots=1000, seed=1)
rep = mis.report(mis.postprocess(res, g), g)  # fraction of shots reaching the MIS, and more

U = np.random.default_rng(0).uniform(0.0, 1.0, size=40)
F = reservoir.Reservoir(cq.Register.chain(8, 8.0), "cosmiq-ref-1", window=4, segment=0.5).features(
    U
)

X = np.random.default_rng(1).uniform(0.0, 1.0, size=(5, 4))
K = iqp.kernel(X, feature_map=iqp.zz_map(cq.Register.chain(4, 5.0), reps=2))  # needs [qiskit]
```

## Where the methods come from (D5)

Every method is either a textbook method or imported from an Apache-2.0 package:

| Method | Basis |
| --- | --- |
| MIS on the unit-disk graph | Pichler et al. 2018; Ebadi et al. 2022 |
| The reservoir | Fujii & Nakajima 2017; Bravo et al. 2022 |
| NARMA | Atiya & Parlos 2000 |
| IQP and the ZZ feature map | imported from Qiskit (Apache-2.0) |

Pasqal-authored methods (the quantum evolution kernel) are left out under D5.

## Graphs (`graphs`)

A pair of atoms is an **edge** when its interaction is strong, V = C₆/r⁶ ≥ 2.5 Ω, and a
**non-edge** when it is weak, V ≤ 0.5 Ω, at the drive's Ω. A register with a pair in between has
no clean unit-disk graph and is refused (`LIB_MARGIN`), naming the worst pair.

- `graphs.kings(rows, cols, *, spacing=None, filling=None, device="cosmiq-ref-1", omega=None)`:
  each site joined to its eight neighbours. `square` (four) and `triangular` (six, odd rows
  shifted by half a spacing) take the same arguments.
  - `filling`: a [rows, cols] mask of the occupied sites. Atom k is the k-th occupied site, row
    by row, and the lattice stays centred on the origin whatever the mask.
  - `omega`: rad/µs; by default the device's largest Ω on its grid (15.079 on cosmiq-ref-1).
  - `spacing`: µm; by default the middle of the window where the margins hold, on twice the
    position grid. Positions are rounded onto the device's grid, and the margins are checked
    there.
- `graphs.from_positions(positions, *, device, omega)`: the unit-disk graph of given positions.
- `Graph(n, edges)`: immutable; `edges`, `adjacency`, `degrees()`, `neighbours(i)`, and per shot
  `independent(bits)` and `maximal(bits)`.

There is **no embedder for arbitrary graphs**: a graph is a lattice family with a mask, or the
unit-disk graph of positions you give.

The windows at cosmiq-ref-1's Ω = 15.079 rad/µs, and the default spacings:

| Family | Longest edge | Shortest non-edge | Window (µm) | Default |
| --- | --- | --- | --- | --- |
| kings | √2 a | 2 a | 4.80 (the device's minimum; the margin gives 4.73) to 5.12 | 5.0 µm |
| square | a | √2 a | 6.69 to 7.24 | 7.0 µm |
| triangular | a | √3 a | 5.46 to 7.24 | 6.3 µm |

## Maximum independent sets (`mis`)

- `mis.program(register, *, device, duration=4.0, omega=None, delta_start=-2π·5 MHz,
  delta_end=2π·4.5 MHz, ramp=0.3)`: the standard sweep, targeted at the device. Ω ramps from 0
  to `omega` over `ramp`, Δ goes linearly from `delta_start` to `delta_end` while Ω holds, and Ω
  ramps back to 0. `delta_end` sits below a kings edge's V at the default spacing (43.4 rad/µs
  on a diagonal) and above the tails beyond it. `omega` and both detunings are the program's
  parameters.
- `mis.postprocess(bits, graph)`: every shot made a maximal independent set. **Repair:** while
  two chosen vertices share an edge, drop the chosen vertex with the most chosen neighbours (the
  lowest index on a tie). **Fill:** add each vertex with no chosen neighbour, lowest degree
  first. `bits` is an [S, N] array of 0, 1 and 2 (a lost atom, not in the set), a `Shots`, or
  an `EmulationResult` of one row run with `shots=`.
- `mis.exact_size(graph)`: exhaustive branching. `mis.count_sets(graph)`: every maximal
  independent set enumerated (Bron-Kerbosch with a pivot), giving the maximum size, the number
  of maximum sets and the number of maximal sets, with `p0 = maximum / maximal`. Both take up
  to 24 vertices (`LIB_SIZE`).
- `mis.report(bits, graph)`: the shots, the exact MIS size, the best size found, the fractions
  of shots that are independent, maximal and maximum, and the sizes found.

**The quality claim** covers only the default sweep at **4 µs**, on **kings** graphs of
**N = 8-12**, with **noise off** (exit L3). Other durations, families and sizes run, but they're
ungraded. Full-space emulator sizes only.

## The reservoir (`reservoir`)

A sample is a window of the last `window` inputs. Each input sets the global detuning for one
segment of `segment` µs, linearly from `input_range` onto `detuning`, under a constant Ω, ramped
up and down over `ramp` µs at the window's ends; between segments Δ moves over `ramp` µs. So a
window is one program of window x segment µs, within the device's 5 µs.

- `Reservoir(register, device, *, window, segment, omega=2π·1.5 MHz, detuning=(-2π·2 MHz,
  2π·2 MHz), input_range=(0, 1), ramp=0.1)`; `features(inputs, *, shots=None, seed=None)`:
  [B, N + N(N-1)/2], ⟨nᵢ⟩ then ⟨nᵢnⱼ⟩ for i < j, at the end of each window, exact or from
  `shots` shots. A [T] series gives its T - window + 1 sliding windows. Noise off, on the
  full-space emulator.
- `Ridge(alpha=1e-6)`: closed-form ridge regression in float64, the intercept unpenalised.
- `poly_features(window, degree)`: every monomial of each window of total degree 1 to `degree`,
  for the baselines. `windows(series, window)`, `nmse(prediction, target)` and
  `narma2(length, *, seed)` complete the task.

**Exit L6 (NARMA2)** used N = 8 (a chain at 8 µm), window 4, segments of 0.5 µs, inputs in
[0, 0.5) mapped onto Δ in [-2π·2, 2π·2] MHz, seed **20261114**, 50 washout steps, 300 training
and 100 test samples, and `Ridge(1e-6)` on every feature set. The test NMSE:

| Features | Test NMSE |
| --- | --- |
| the reservoir (36 features) | L6_RESERVOIR |
| ridge on the raw window (4) | L6_RAW |
| degree-2 polynomials of the window (14), reported | L6_POLY2 |
| degree-3 polynomials of the window (34), reported | L6_POLY3 |

The graded rule is the first row below the second. These numbers come from one seed and 100
test samples, so they may move with the draw. NARMA2 has y·y and u³ terms that no linear
readout of the raw window can fit, so beating that baseline shows only that the features are
nonlinear. L6_COMPARE **No quantum benefit is claimed.**

## IQP circuits and kernels (`iqp`, the `qiskit` extra)

- `iqp.zz_map(register, reps=2, *, device)`: Qiskit's `zz_feature_map`, one feature per atom,
  with its ZZ terms on the register's CZ pairs only.
- `iqp.iqp_map(register, interactions, *, device)`: Qiskit's `iqp(interactions)`. Off the
  diagonal, only CZ pairs may be non-zero (`LIB_CZ_GRAPH`).
- `iqp.random_map(register, *, seed, device)`: Qiskit's `random_iqp` draws couplings between
  every pair. On a register, this draws the same integers (0-7) on the diagonal and the CZ pairs
  only, and builds with Qiskit's `iqp`.
- `iqp.cz_pairs(register, device)`: the CZ graph, the pairs within the digital profile's
  `cz_range_um` (6 µm on cosmiq-ref-1).
- A `FeatureMap` holds the circuit, the register and the device. Its `transpiled` circuit is
  Qiskit's transpile to `cosmiq.qiskit.target`, with the trivial layout and
  `routing_method="none"`, which raises if a SWAP were needed.
- `iqp.probabilities(feature_map, values=None)`: the output distribution, [2ⁿ] in Qiskit's
  order, from the **digital path's own simulator** (Stage 8.1a), noise off.
- `iqp.kernel(x1, x2=None, *, feature_map, shots=None, seed=None)`: K[i, j] =
  |⟨φ(x1ᵢ)|φ(x2ⱼ)⟩|². It's exact from the simulator's states, or with `shots=` the fraction of
  all-zero outcomes of φ(x2ⱼ)†φ(x1ᵢ) through `cosmiq.qiskit.SamplerV2`, noise off.

## Refusals

| Code | Kind | Refuses |
| --- | --- | --- |
| `LIB_MARGIN` | INVALID | a lattice or positions with an edge below 2.5 Ω or a non-edge above 0.5 Ω |
| `LIB_SIZE` | LIMIT | `exact_size`, `count_sets` or `report` above 24 vertices |
| `LIB_CZ_GRAPH` | NOT_IMPLEMENTED | an IQP interaction outside the register's CZ pairs |

The digital path's own refusals (`DIGITAL_DEVICE`, `DIGITAL_SIZE` and the rest) apply to `iqp`.

## The exits

Run on a rented Linux CPU box inside check_all; the numbers are in
notes/stage-8-3-build-report.md.

| Exit | Rule | Result |
| --- | --- | --- |
| L1, lattices | 30 seeded fillings (N ≤ 16): the device check passes, the unit-disk graph is the intended one, the margins hold, 30/30; 5 infeasible spacings refused with `LIB_MARGIN` | L1_RESULT |
| L2, a valid MIS | `postprocess` on 10⁴ random bitstrings over 20 graphs: 100% independent and maximal | L2_RESULT |
| L3(a), against a random control | noise off, 10 kings graphs with N = 8-12, 4 µs, 1,000 shots: the post-processed fraction reaching the MIS beats that of 1,000 uniform random bitstrings put through the same `postprocess`, one-sided Fisher exact test at 99%, on ≥ 8/10 | L3A_RESULT |
| L3(b), against an exact baseline | p_emu, the fraction of raw shots that are maximum independent sets, above p0 = #maximum / #maximal by a one-sided exact binomial test at 99%, on ≥ 8/10 | L3B_RESULT |
| L3, ref-1's noise | the same, reported, not graded | L3N_RESULT |
| L4, the exact MIS | the brute force against networkx's maximum clique of the complement (test only), 50/50 | L4_RESULT |
| L5, reservoir wiring | the features equal a direct `Emulator.run` to 1e-12, 20/20 | L5_RESULT |
| L6, NARMA2 | the reservoir's test NMSE below ridge on the raw window | L6_RESULT |
| L7, IQP | (a) 10 maps transpile with no SWAPs; (b) the exact kernel is symmetric and PSD with a unit diagonal to 1e-10; (c) `probabilities` equals Qiskit's Statevector to 1e-12; (d) the kernel sampled through `SamplerV2` (10⁴ shots) is within 4σ per entry | L7_RESULT |

## Not claimed

No quantum benefit, for any method. Deferred: an embedder for arbitrary graphs, weighted MIS,
QAOA, graph kernels, the reservoir on the virtual QPU, and a remote batching helper. MIS
quality is graded only as above, and only on the dense, full-space emulator.
