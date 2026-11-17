# Export conformance (Braket and Pulser)

cosmiq exports a schedule to Braket's analog IR (`cosmiq.export.to_braket_ahs`) and to
Pulser's abstract representation (`cosmiq.export.to_pulser`). This page states what is claimed
about those exports. On a fixed corpus of 12 programs, each export run on the exporter's own
offline simulator gives the same measurement statistics as cosmiq's emulator, within the
tolerances below. These are Braket's local AHS simulator and Pulser's QuTiP simulator, both
Apache-2.0, and neither needs an account. The tests are `tests_upstream/test_conformance_braket.py`
and `tests_upstream/test_conformance_pulser.py` (Stage 8.6, D87).

**No claim is made about any real QPU.** No neutral-atom QPU is reachable for us (D87). This
page claims only that the exports carry the same physics as cosmiq's emulator.

## The claim

For each corpus program, noise off:

- **Braket (X1).** The program is exported as a user would:
  `to_braket_ahs(schedule, local_detuning=mode, spec=get("cosmiq-ref-1"))`. With `spec=`,
  the local-detuning rewrite is re-checked against the device. The export is parsed as
  `braket.ir.ahs.Program`, then run on `RydbergAtomSimulator` from
  amazon-braket-default-simulator (the simulator `LocalSimulator("braket_ahs")` runs), with
  cosmiq-ref-1's $C_6$, at 0.5 ns steps, for $10^5$ shots. A G-test of the shot counts against
  cosmiq's probabilities gives **$p \ge 10^{-4}$** for every program.
- **Pulser (X2).** The program is exported with `to_pulser(schedule, spec=get("cosmiq-ref-1"))`
  and rebuilt by `Sequence.from_abstract_repr` on the device the export builds. It is run on
  `QutipEmulator` (atol 1e-12, rtol 1e-10, steps of at most 0.1 ns). The total variation
  distance between the probability vectors is **$\le 10^{-3}$** for every program. In the two
  Ramsey programs, every probability is also within **1e-3**.
- **The reference** is `cosmiq.Emulator` with noise off, on 1 ns cells.
- **Negative controls (X3).** Three corrupted exports must fail the same rules. Each is made
  by a test helper from the export's output; the exporter itself is never changed. The
  controls are checked on Braket under X1's rule and on Pulser under X2's rule, separately:
  - the global detuning $\times 1.02$ fails on at least half of the programs with $\Delta \ne 0$;
  - the phase sign flipped fails on at least one Ramsey program;
  - the local-detuning pattern reversed fails on at least one local program.

  The tests' sensitivity is shown by these controls: they would catch a wrong scale, a wrong
  phase sign or a mirrored local pattern. The detuning control differs slightly between the
  exporters. In Braket's rewrite mode, the exported global detuning is $\Delta' = \Delta + \delta$, so $\times 1.02$
  also scales $\delta$ there. Pulser's DMM is left untouched.

## The corpus

The corpus is `tests/reference/_corpus.py`, fixed before the first run. Every program passes
cosmiq-ref-1's check (`cosmiq.devices.check` finds nothing):
- every time is on the 4 ns clock;
- every segment lasts at least 52 ns;
- $\Omega$'s slew stays below $200\,\mathrm{rad/\mu s^2}$;
- every position is on the 0.05 µm grid, and atoms are at least 4.8 µm apart.

$\Omega$ and $\Delta$ are in rad/µs. "Mode" is Braket's `local_detuning=`.

| Program | $N$ | Register | What it covers | Mode |
| --- | --- | --- | --- | --- |
| `rabi-1` | 1 | one atom | a PWL $\Omega$ pulse ($\Omega = 10$), a constant $\Delta = 6$ | rewrite |
| `ramsey-1` | 1 | one atom | Ramsey: two pulses of area 1.584 rad, $\Delta = 4$, the phase steps to 1.1 while $\Omega = 0$ | rewrite |
| `ramsey-local-2` | 2 | 30 µm apart | Ramsey with $\delta = -8$ during the free evolution, on weights 1 and 0.25; the phase steps to -0.7 | rewrite |
| `pair-blockade` | 2 | 6 µm apart | a blockaded pair: $V = 116.2$ against $\Omega = 12$, $\Delta = 5$ | rewrite |
| `triangle-2d` | 3 | a triangle, sides 6.5 to 6.518 µm | 2D; a $\Delta$ ramp from -4 to 8; the phase steps to 0.6 while $\Omega = 10$ | rewrite |
| `sweep-chain-4` | 4 | chain, 7 µm | a $\Delta$ sweep from -10 to 12 | rewrite |
| `local-rewrite-3` | 3 | chain, 8 µm | a local $\delta$ down to -6 on weights 1, 0.5, 0 | rewrite |
| `local-direct-3` | 3 | chain, 7.5 µm | a local $\delta$ down to -10 on weights 0, 0.3, 1; a $\Delta$ ramp | direct |
| `local-rewrite-5` | 5 | chain, 9 µm | a local $\delta$ on weights 1, 0, 0.6, 0, 0.2; a phase step while $\Omega = 7$ | rewrite |
| `chain-6` | 6 | chain, 8.5 µm | a $\Delta$ sweep from -6 to 5 | rewrite |
| `constant-local-4` | 4 | $2 \times 2$ square, 7 µm | constant $\Delta = 5$, $\delta = -3$ and $\varphi = 0.3$ | direct |
| `phase-steps-2` | 2 | 10 µm apart | three phase steps while $\Omega = 8$; a $\Delta$ with a kink | rewrite |

## The tolerances, and why

- **Braket's G-test.**
  - The bins: every configuration whose expected count is below 5 is pooled into one bin
    (Cochran's rule). If that pool still expects fewer than 5, it joins the smallest other bin.
  - The statistic: $G = 2 \sum O \ln(O/E)$, with $\mathrm{df} = \mathrm{bins} - 1$ and $p$ = `chi2.sf(G, df)`.
  - At $10^5$ shots, the test resolves differences of about 3e-3 in a probability.
  - Braket holds the Hamiltonian at the left point of each step. Against a phase edge, that
    delays the drive by half a step. At 0.5 ns steps, this costs about 9e-4 at most, which is
    below what the shots resolve.
  - Each program's draws have a fixed seed (`seed` in the corpus).
- **Pulser's 1e-3.**
  - The interpolation differences measured between cosmiq and Pulser are 2e-6 to 8e-6 in the
    probabilities (`tests_upstream/test_emulator_pulser.py`).
  - A flipped phase sign costs 0.26 to 0.67.
  - Pulser plays one sample per nanosecond. `to_pulser` writes each sloped piece as the PWL's
    per-ns midpoint samples, cosmiq's own cell midpoints, so each segment's area is exact.
  - Before this, the export wrote Pulser ramps, which reach their end value 1 ns early. That
    encoding took up to 87% of the budget: chain-6's TVD was 8.731691422742046e-4 at cosmiq
    `ff0c0c1`. The results below are after the change.

## Results (14 Nov 2026)

These were measured on cosmiq `75b82c2`, whose code is this page's head; the commit after it
changes this page only. The upstream versions were amazon-braket-default-simulator 1.41.1,
amazon-braket-schemas 1.32.1.post0, pulser-core and pulser-simulation 1.9.1, and QuTiP 5.3.1,
on Linux (CPU). The numbers are as the tests wrote them, unrounded.

**X1 and X2 pass, 12/12 each.**

| Program | X1: G | X1: df | X1: p | X2: TVD | X2: share of 1e-3 |
| --- | --- | --- | --- | --- | --- |
| `rabi-1` | 0.634660039482597 | 1 | 0.4256511153579702 | 3.1049267656228785e-06 | 0.31% |
| `ramsey-1` | 0.49747150778659943 | 1 | 0.4806132315488455 | 8.199366523964358e-06 | 0.82% |
| `ramsey-local-2` | 0.16154097293230052 | 3 | 0.9835451733176652 | 4.0368675636830504e-07 | 0.04% |
| `pair-blockade` | 9.349251384515036 | 3 | 0.02499035061307077 | 1.5892289946763311e-06 | 0.16% |
| `triangle-2d` | 4.514981116295656 | 5 | 0.4778815218837802 | 9.052153763749316e-06 | 0.91% |
| `sweep-chain-4` | 8.713730978682687 | 12 | 0.7271675615733334 | 1.7463814183816377e-05 | 1.75% |
| `local-rewrite-3` | 7.1799919719384775 | 7 | 0.4103830224642104 | 7.486905398039218e-06 | 0.75% |
| `local-direct-3` | 10.183101812296059 | 7 | 0.17843254383845078 | 6.580806641257527e-06 | 0.66% |
| `local-rewrite-5` | 32.235421590219985 | 31 | 0.40540546056221793 | 7.327768468323595e-06 | 0.73% |
| `chain-6` | 58.01796396216951 | 59 | 0.511728845820014 | 1.0001031353739034e-05 | 1.00% |
| `constant-local-4` | 16.859392480176247 | 11 | 0.1121040754571482 | 5.520971151100304e-06 | 0.55% |
| `phase-steps-2` | 5.674366230399755 | 3 | 0.12857367269409622 | 6.4542670555473025e-06 | 0.65% |

- **X1's smallest $p$** is 0.02499035061307077 (`pair-blockade`), against the rule $p \ge 10^{-4}$.
  - At $10^5$ shots, X1 resolves differences of about 3e-3 to 5e-3 in a probability.
  - So Braket's conformance is checked several times more coarsely than Pulser's 1e-3.
- **X2's largest TVD** is 1.7463814183816377e-05 (`sweep-chain-4`): 1.75% of the 1e-3 budget.
  The Ramsey programs' largest probability differences are 8.19959868914033e-06 (`ramsey-1`)
  and 3.054254707510293e-07 (`ramsey-local-2`), against 1e-3.

**X3 passes on both exporters.**

| Control | Required | Braket (X1's rule) | Pulser (X2's rule) |
| --- | --- | --- | --- |
| (a) the global detuning $\times 1.02$ | $\ge 6$ of the 11 programs with $\Delta \ne 0$ | 8/11 | 11/11 |
| (b) the phase sign flipped | $\ge 1$ of the 2 Ramsey programs | 2/2 | 2/2 |
| (c) the local pattern reversed | $\ge 1$ of the 5 local programs | 5/5 | 5/5 |

**Braket's (a) is 8/11, against the 6 required.** Three programs don't fail:
- `local-rewrite-3`: $p = 0.2826497089234124$;
- `pair-blockade`: $p = 0.035349737977431565$;
- `triangle-2d`: $p = 0.027401784505851352$.

The corruption moves these three programs' probabilities too little for $10^5$ shots to reach
$p < 10^{-4}$.
- **The size of the effect.** Pulser measures the same corruption without shot noise:
  - `local-rewrite-3`: TVD 0.004824453768415475;
  - `pair-blockade`: TVD 0.002644535424782245;
  - `triangle-2d`: TVD 0.003100898832450165.
- **Why it's small.** In these programs, 2% of the exported global detuning is at most 0.06,
  0.1 and 0.16 rad/µs.
- **The eight that fail** have $p$ from 7.655076354847934e-05 to 8.878429262653042e-52.

**The reported 4 ns Braket extra** isn't graded.
- Eleven programs have $p$ from 0.09791053732689256 to 0.8020362206677827.
- `phase-steps-2` has $p = 4.00645100123431 \times 10^{-6}$. Braket reads its phase edge at 0.44 µs one
  4 ns step late (see Limits).

## Limits

- Noise off only.
- $N \le 6$.
- The corpus only: the claim covers these 12 programs, not every program the exporters accept.
- No claim about any real QPU (D87).
- On Braket's local simulator, a step edge can take effect one step late.
  - The AHS IR takes seconds, and Braket's own conversion to µs isn't exact. For example,
    the export writes a phase edge at 0.44 µs as 4.4e-07 s, which Braket reads back as
    0.44000000000000006 µs. So the grid point at 0.44 µs still reads the old phase.
  - At 4 ns steps, this fails `phase-steps-2` in the reported extra (below).
  - X1 runs at 0.5 ns steps, where the same late read lasts 0.5 ns, and it passes.
  - cosmiq can't remove this without moving its edges, which would misstate the program.
- The exporters' own limits still apply (their docstrings):
  - Pulser takes $C_6$ only from its Rydberg level, so `to_pulser` refuses any other $C_6$;
  - Pulser needs whole nanoseconds;
  - Braket's bits can't show an atom lost mid-sequence.

## Running the tests

```
uv sync --group upstream
COSMIQ_REQUIRE_UPSTREAM=1 uv run pytest tests_upstream/test_conformance_braket.py \
  tests_upstream/test_conformance_pulser.py
```

With `COSMIQ_REQUIRE_UPSTREAM=1`, a missing upstream package is an error rather than a skip.
With `COSMIQ_CONFORMANCE_OUT=<dir>` set, every number is also written there as JSON. The
Braket file also runs one reported-only extra, which is not graded: each program as its own
4 ns cells, at 4 ns steps.
