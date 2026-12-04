# The algorithm library: the evidence

What was tested for [the algorithm library](../docs/library.md), with the numbers as recorded. Each
named test (L1 to L7) had its pass rule written before it ran, and its seeds fixed before the
run (graphs 83003, shots 83013-83022, the random control 83004). They ran on Linux, on the CPU.

## Graphs and margins

A pair of atoms counts as joined when its interaction is at least 2.5 times the drive's
strength, $V = C_6/r^6 \ge 2.5\,\Omega$, and as apart when it's at most half of it,
$V \le 0.5\,\Omega$; anything in between is refused (`LIB_MARGIN`).

The spacings where both margins hold, at cosmiq-ref-1's largest drive
($\Omega = 15.079\,\mathrm{rad/\mu s}$), and the default spacing of each lattice:

| Family | Longest edge | Shortest non-edge | Window (µm) | Default |
| --- | --- | --- | --- | --- |
| kings | $\sqrt{2}\,a$ | $2a$ | 4.80 (the device's minimum; the margin gives 4.73) to 5.12 | 5.0 µm |
| square | $a$ | $\sqrt{2}\,a$ | 6.69 to 7.24 | 7.0 µm |
| triangular | $a$ | $\sqrt{3}\,a$ | 5.46 to 7.24 | 6.3 µm |

Positions are rounded onto the device's grid, and the margins are checked there. The sweep's
final detuning sits below a kings edge's interaction at the default spacing (43.4 rad/µs on a
diagonal) and above the weaker interactions beyond it.

## Maximum independent sets

The quality claim covers only the default sweep at 4 µs, on kings graphs of 8 to 12 atoms,
without noise, on the full-space emulator. Other durations, families and sizes run, but aren't
graded.

Every test passed; the table gives each rule and its result.

| Test | Rule | Result |
| --- | --- | --- |
| L1, lattices | 30 seeded fillings ($N \le 16$): the device check passes, the graph is the intended one, the margins hold, 30/30; 5 infeasible spacings refused with `LIB_MARGIN` | passed: 30/30 ($N = 6\text{-}16$; smallest edge $V/\Omega$ 2.875606355859141, largest non-edge 0.3819101676197766); 5/5 refused |
| L2, a valid MIS | `postprocess` on $10^4$ random bitstrings over 20 graphs: 100% independent and maximal | passed: 20/20 graphs, every shot |
| L3(a), against a random control | noise off, 10 kings graphs with $N = 8\text{-}12$, 4 µs, 1,000 shots: the post-processed fraction reaching the MIS beats that of 1,000 uniform random bitstrings put through the same `postprocess`, one-sided Fisher exact test at 99%, on $\ge 8/10$ | passed: 8 of 8 testable graphs (2 untestable, $p_0 = 1$), which meets $\ge 8/10$. On graphs 3 and 6 every maximal set is maximum ($p_0 = 1$), so neither test can pass on them by construction |
| L3(b), against an exact baseline | $p_\mathrm{emu}$, the fraction of raw shots that are maximum independent sets, above $p_0 = \#\text{maximum} / \#\text{maximal}$ by a one-sided exact binomial test at 99%, on $\ge 8/10$ | passed: 8 of 8 testable graphs (the same 2 untestable); $p_\mathrm{emu}$ 0.949-0.981 |
| L3, with cosmiq-ref-1's noise | the same, reported, not graded | the 1,000 shots spread over 20 noise trajectories, 50 shots per draw: $p_\mathrm{emu}$ 0.586-0.721, raw shots independent 0.873-0.949, post-processed at the MIS 876-1000 of 1,000 (control 482-1000). No p-values: shots within a trajectory are correlated, so the test isn't valid here |
| L4, the exact MIS | the brute force against networkx's maximum clique of the complement (test only), 50/50 | passed: 50/50 (sizes and the counts of maximum and maximal sets) |

`mis.exact_size` searches exhaustively by branching; `mis.count_sets` enumerates every maximal
independent set (Bron-Kerbosch with a pivot).

## The reservoir

On NARMA2 the reservoir beat a plain linear model on the raw inputs, which was the rule, but
lost to polynomial features of the same inputs by about a factor of 4.

| Test | Rule | Result |
| --- | --- | --- |
| L5, reservoir wiring | the features equal a direct `Emulator.run` to 1e-12, 20/20 | passed: 20/20, largest difference 0.0 |
| L6, NARMA2 | the reservoir's test NMSE below ridge regression on the raw window | passed on the second attempt (below); the first draw failed |

**L6's setup.** $N = 8$ atoms on an uneven chain (gaps of 7.5, 8.0, 8.5, 9.0, 7.0, 8.5 and
9.5 µm), window 4, segments of 0.5 µs, $\Omega = 2\pi \cdot 1.5\,\mathrm{MHz}$, and inputs in
$[0, 0.5)$ mapped onto $\Delta$ in $[-2\pi \cdot 0.5, 2\pi \cdot 0.5]\,\mathrm{MHz}$. The seed
was 20261115, with 50 washout steps, 300 training and 100 test samples, and `Ridge(1e-6)` on
every feature set.

The test NMSE of each feature set, lower is better:

| Features | Test NMSE |
| --- | --- |
| the reservoir (36 features) | 0.11769537756622175 |
| ridge on the raw window (4) | 0.22886985194364656 |
| degree-2 polynomials of the window (14), reported | 0.031847004791233695 |
| degree-3 polynomials of the window (34), reported | 0.027530105189449205 |

NARMA2 has products of past outputs and the cube of an input, which no linear model of the raw
window can fit, so beating that baseline shows only that the features are nonlinear. These
numbers come from one seed and 100 test samples, so they may move with the draw.

**The first draw failed, and is kept on record.** It used seed 20261114, a uniform chain at
8 µm and $\Delta$ over $\pm 2\pi \cdot 2\,\mathrm{MHz}$. The reservoir scored
0.7663936873625421 against the raw window's 0.1668586442243447, with degree-2 polynomials at
0.03199987513450459 and degree-3 at 0.03280224806269694. The likely causes were that this
detuning range wrapped the phase several times across the inputs, and that the chain's mirror
symmetry duplicated features. One fix was set before a second attempt: the narrower range, now
the default, and an uneven register, with a new held-out seed and the same rule. There was one
second attempt, and it is the table above.

## IQP circuits and kernels

The IQP circuits transpile without SWAPs, and the kernel matches Qiskit's own simulator.

| Test | Rule | Result |
| --- | --- | --- |
| L7, IQP | (a) 10 maps transpile with no SWAPs; (b) the exact kernel is symmetric and positive semi-definite with a unit diagonal to 1e-10; (c) `probabilities` equals Qiskit's `Statevector` to 1e-12; (d) the kernel sampled through `SamplerV2` ($10^4$ shots) is within $4\sigma$ per entry | passed: (a) 10/10; (b) smallest eigenvalue 0.646695619117164, diagonal within 5.773159728050814e-15; (c) within 4.996003610813204e-16; (d) largest off-diagonal $z$ 2.39665070833417 |
