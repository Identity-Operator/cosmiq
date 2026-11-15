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

A pair of atoms is an **edge** when its interaction is strong, $V = C_6/r^6 \ge 2.5\,\Omega$, and a
**non-edge** when it is weak, $V \le 0.5\,\Omega$, at the drive's $\Omega$. A register with a pair in between has
no clean unit-disk graph and is refused (`LIB_MARGIN`), naming the worst pair.

- `graphs.kings(rows, cols, *, spacing=None, filling=None, device="cosmiq-ref-1", omega=None)`:
  each site joined to its eight neighbours. `square` (four) and `triangular` (six, odd rows
  shifted by half a spacing) take the same arguments.
  - `filling`: a [rows, cols] mask of the occupied sites. Atom $k$ is the $k$-th occupied site, row
    by row, and the lattice stays centred on the origin whatever the mask.
  - `omega`: rad/µs; by default the device's largest $\Omega$ on its grid (15.079 on cosmiq-ref-1).
  - `spacing`: µm; by default the middle of the window where the margins hold, on twice the
    position grid. Positions are rounded onto the device's grid, and the margins are checked
    there.
- `graphs.from_positions(positions, *, device, omega)`: the unit-disk graph of given positions.
- `Graph(n, edges)`: immutable; `edges`, `adjacency`, `degrees()`, `neighbours(i)`, and per shot
  `independent(bits)` and `maximal(bits)`.

There is **no embedder for arbitrary graphs**: a graph is a lattice family with a mask, or the
unit-disk graph of positions you give.

The windows at cosmiq-ref-1's $\Omega = 15.079\,\mathrm{rad/\mu s}$, and the default spacings:

| Family | Longest edge | Shortest non-edge | Window (µm) | Default |
| --- | --- | --- | --- | --- |
| kings | $\sqrt{2}\,a$ | $2a$ | 4.80 (the device's minimum; the margin gives 4.73) to 5.12 | 5.0 µm |
| square | $a$ | $\sqrt{2}\,a$ | 6.69 to 7.24 | 7.0 µm |
| triangular | $a$ | $\sqrt{3}\,a$ | 5.46 to 7.24 | 6.3 µm |

## Maximum independent sets (`mis`)

- `mis.program(register, *, device, duration=4.0, omega=None, delta_start=-2π·5 MHz,
  delta_end=2π·4.5 MHz, ramp=0.3)`: the standard sweep, targeted at the device. $\Omega$ ramps from 0
  to `omega` over `ramp`, $\Delta$ goes linearly from `delta_start` to `delta_end` while $\Omega$ holds, and $\Omega$
  ramps back to 0. `delta_end` sits below a kings edge's V at the default spacing (43.4 rad/µs
  on a diagonal) and above the tails beyond it. `omega` and both detunings are the program's
  parameters. The register's margins are checked at the program's `omega`: a graph built at
  one $\Omega$ and driven at another, with a pair between $0.5\,\Omega$ and $2.5\,\Omega$ at the drive, is refused
  (`LIB_MARGIN`), so build the graph with the same `omega` as the program.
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
**$N = 8\text{-}12$**, with **noise off** (exit L3). Other durations, families and sizes run, but they're
ungraded. Full-space emulator sizes only.

## The reservoir (`reservoir`)

A sample is a window of the last `window` inputs. Each input sets the global detuning for one
segment of `segment` µs, linearly from `input_range` onto `detuning`, under a constant $\Omega$, ramped
up and down over `ramp` µs at the window's ends; between segments $\Delta$ moves over `ramp` µs. So a
window is one program of window $\times$ segment µs, within the device's 5 µs.

- `Reservoir(register, device, *, window, segment, omega=2π·1.5 MHz, detuning=(-2π·0.5 MHz,
  2π·0.5 MHz), input_range=(0, 1), ramp=0.1)`; `features(inputs, *, shots=None, seed=None)`:
  [B, $N + N(N-1)/2$], $\langle n_i \rangle$ then $\langle n_i n_j \rangle$ for $i < j$, at the end of each window, exact or from
  `shots` shots. A [T] series gives its $T - \texttt{window} + 1$ sliding windows. Noise off, on the
  full-space emulator.
- `Ridge(alpha=1e-6)`: closed-form ridge regression in float64, the intercept unpenalised.
- `poly_features(window, degree)`: every monomial of each window of total degree 1 to `degree`,
  for the baselines. `windows(series, window)`, `nmse(prediction, target)` and
  `narma2(length, *, seed)` complete the task.

**Exit L6 (NARMA2), as graded.** The setup was $N = 8$ atoms on an asymmetric chain (gaps of 7.5,
8.0, 8.5, 9.0, 7.0, 8.5 and 9.5 µm), window 4, segments of 0.5 µs, $\Omega = 2\pi \cdot 1.5\,\mathrm{MHz}$, and inputs in
$[0, 0.5)$ mapped onto $\Delta$ in $[-2\pi \cdot 0.5, 2\pi \cdot 0.5]\,\mathrm{MHz}$. The seed was **20261115**, with 50 washout
steps, 300 training and 100 test samples, and `Ridge(1e-6)` on every feature set. The test NMSE:

| Features | Test NMSE |
| --- | --- |
| the reservoir (36 features) | 0.11769537756622175 |
| ridge on the raw window (4) | 0.22886985194364656 |
| degree-2 polynomials of the window (14), reported | 0.031847004791233695 |
| degree-3 polynomials of the window (34), reported | 0.027530105189449205 |

- **The graded rule passed:** the reservoir is below ridge on the raw window.
- **The polynomial baselines beat the reservoir,** by about a factor of 4, on the same window.
  NARMA2 has $y \cdot y$ and $u^3$ terms that no linear readout of the raw window can fit, so beating that
  baseline shows only that the features are nonlinear. **No quantum benefit is claimed.**
- These numbers come from one seed and 100 test samples, so they may move with the draw.

**The first draw failed, and is kept on record.** It used seed 20261114, a uniform chain at
8 µm and $\Delta$ over $\pm 2\pi \cdot 2\,\mathrm{MHz}$. The reservoir scored 0.7663936873625421 against the raw window's
0.1668586442243447, with degree-2 polynomials at 0.03199987513450459 and degree-3 at
0.03280224806269694.

The likely cause was that this $\Delta$ range wrapped the phase several times across the inputs, and
the chain's mirror symmetry duplicated features. One fix was set before a second attempt
(principle 11): the narrower $\Delta$ range, now the default, and an asymmetric register, with a new
held-out seed and the same rule. There was one attempt only, and it is the table above.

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
- `iqp.probabilities(feature_map, values=None)`: the output distribution, [$2^n$] in Qiskit's
  order, from the **digital path's own simulator** (Stage 8.1a), noise off.
- `iqp.kernel(x1, x2=None, *, feature_map, shots=None, seed=None)`:
  $K[i, j] = |\langle \varphi(x1_i) | \varphi(x2_j) \rangle|^2$. It's exact from the simulator's states, or with `shots=` the fraction of
  all-zero outcomes of $\varphi(x2_j)^\dagger \varphi(x1_i)$ through `cosmiq.qiskit.SamplerV2`, noise off.

## Refusals

| Code | Kind | Refuses |
| --- | --- | --- |
| `LIB_MARGIN` | INVALID | a lattice or positions with an edge below $2.5\,\Omega$ or a non-edge above $0.5\,\Omega$; `mis.program` on a register with a pair between the two at the program's $\Omega$ (a graph built at another `omega`) |
| `LIB_SIZE` | LIMIT | `exact_size`, `count_sets` or `report` above 24 vertices |
| `LIB_CZ_GRAPH` | NOT_IMPLEMENTED | an IQP interaction outside the register's CZ pairs |

The digital path's own refusals (`DIGITAL_DEVICE`, `DIGITAL_SIZE` and the rest) apply to `iqp`.

## The exits

Run on a rented Linux CPU box inside check_all, the seeds fixed before the run (graphs 83003,
shots 83013-83022, control 83004 for L3).

| Exit | Rule | Result |
| --- | --- | --- |
| L1, lattices | 30 seeded fillings ($N \le 16$): the device check passes, the unit-disk graph is the intended one, the margins hold, 30/30; 5 infeasible spacings refused with `LIB_MARGIN` | passed: 30/30 ($N = 6\text{-}16$; smallest edge $V/\Omega$ 2.875606355859141, largest non-edge 0.3819101676197766); 5/5 refused |
| L2, a valid MIS | `postprocess` on $10^4$ random bitstrings over 20 graphs: 100% independent and maximal | passed: 20/20 graphs, every shot |
| L3(a), against a random control | noise off, 10 kings graphs with $N = 8\text{-}12$, 4 µs, 1,000 shots: the post-processed fraction reaching the MIS beats that of 1,000 uniform random bitstrings put through the same `postprocess`, one-sided Fisher exact test at 99%, on $\ge 8/10$ | passed: 8 of 8 testable graphs (2 untestable, $p_0 = 1$), which meets $\ge 8/10$. Graphs 3 and 6 have $p_0 = 1$ (every maximal set is maximum), so neither test can pass on them by construction |
| L3(b), against an exact baseline | $p_\mathrm{emu}$, the fraction of raw shots that are maximum independent sets, above $p_0 = \#\text{maximum} / \#\text{maximal}$ by a one-sided exact binomial test at 99%, on $\ge 8/10$ | passed: 8 of 8 testable graphs (2 untestable, $p_0 = 1$, the same two); $p_\mathrm{emu}$ 0.949-0.981 |
| L3, ref-1's noise | the same, reported, not graded | the 1,000 shots spread over 20 noise trajectories, 50 shots per draw: $p_\mathrm{emu}$ 0.586-0.721, raw shots independent 0.873-0.949, post-processed at the MIS 876-1000 of 1,000 (control 482-1000). No p-values: they are not a valid test here (shots correlated within trajectories) |
| L4, the exact MIS | the brute force against networkx's maximum clique of the complement (test only), 50/50 | passed: 50/50 (sizes and the counts of maximum and maximal sets) |
| L5, reservoir wiring | the features equal a direct `Emulator.run` to 1e-12, 20/20 | passed: 20/20, largest difference 0.0 |
| L6, NARMA2 | the reservoir's test NMSE below ridge on the raw window | passed on the second attempt (above); the first draw failed |
| L7, IQP | (a) 10 maps transpile with no SWAPs; (b) the exact kernel is symmetric and PSD with a unit diagonal to 1e-10; (c) `probabilities` equals Qiskit's Statevector to 1e-12; (d) the kernel sampled through `SamplerV2` ($10^4$ shots) is within $4\sigma$ per entry | passed: (a) 10/10; (b) smallest eigenvalue 0.646695619117164, diagonal within 5.773159728050814e-15; (c) within 4.996003610813204e-16; (d) largest off-diagonal $z$ 2.39665070833417 |

## Not claimed

No quantum benefit, for any method. Deferred: an embedder for arbitrary graphs, weighted MIS,
QAOA, graph kernels, the reservoir on the virtual QPU, and a remote batching helper. MIS
quality is graded only as above, and only on the dense, full-space emulator.
