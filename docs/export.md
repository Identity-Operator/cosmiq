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
  cosmiq-ref-1's C6, at 0.5 ns steps, for 10⁵ shots. A G-test of the shot counts against
  cosmiq's probabilities gives **p ≥ 1e-4** for every program.
- **Pulser (X2).** The program is exported with `to_pulser(schedule, spec=get("cosmiq-ref-1"))`
  and rebuilt by `Sequence.from_abstract_repr` on the device the export builds. It is run on
  `QutipEmulator` (atol 1e-12, rtol 1e-10, steps of at most 0.1 ns). The total variation
  distance between the probability vectors is **≤ 1e-3** for every program. In the two
  Ramsey programs, every probability is also within **1e-3**.
- **The reference** is `cosmiq.Emulator` with noise off, on 1 ns cells.
- **Negative controls (X3).** Three corrupted exports must fail the same rules. Each is made
  by a test helper from the export's output; the exporter itself is never changed. The
  controls are checked on Braket under X1's rule and on Pulser under X2's rule, separately:
  - the global detuning × 1.02 fails on at least half of the programs with Δ ≠ 0;
  - the phase sign flipped fails on at least one Ramsey program;
  - the local-detuning pattern reversed fails on at least one local program.

  The tests' sensitivity is shown by these controls: they would catch a wrong scale, a wrong
  phase sign or a mirrored local pattern.

## The corpus

The corpus is `tests/reference/_corpus.py`, fixed before the first run. Every program passes
cosmiq-ref-1's check (`cosmiq.devices.check` finds nothing):
- every time is on the 4 ns clock;
- every segment lasts at least 52 ns;
- Ω's slew stays below 200 rad/µs²;
- every position is on the 0.05 µm grid, and atoms are at least 4.8 µm apart.

Ω and Δ are in rad/µs. "Mode" is Braket's `local_detuning=`.

| Program | N | Register | What it covers | Mode |
| --- | --- | --- | --- | --- |
| `rabi-1` | 1 | one atom | a PWL Ω pulse (Ω = 10), a constant Δ = 6 | rewrite |
| `ramsey-1` | 1 | one atom | Ramsey: two pulses of area 1.584 rad, Δ = 4, the phase steps to 1.1 while Ω = 0 | rewrite |
| `ramsey-local-2` | 2 | 30 µm apart | Ramsey with δ = -8 during the free evolution, on weights 1 and 0.25; the phase steps to -0.7 | rewrite |
| `pair-blockade` | 2 | 6 µm apart | a blockaded pair: V = 116.2 against Ω = 12, Δ = 5 | rewrite |
| `triangle-2d` | 3 | a triangle, sides 6.5 to 6.518 µm | 2D; a Δ ramp from -4 to 8; the phase steps to 0.6 while Ω = 10 | rewrite |
| `sweep-chain-4` | 4 | chain, 7 µm | a Δ sweep from -10 to 12 | rewrite |
| `local-rewrite-3` | 3 | chain, 8 µm | a local δ down to -6 on weights 1, 0.5, 0 | rewrite |
| `local-direct-3` | 3 | chain, 7.5 µm | a local δ down to -10 on weights 0, 0.3, 1; a Δ ramp | direct |
| `local-rewrite-5` | 5 | chain, 9 µm | a local δ on weights 1, 0, 0.6, 0, 0.2; a phase step while Ω = 7 | rewrite |
| `chain-6` | 6 | chain, 8.5 µm | a Δ sweep from -6 to 5 | rewrite |
| `constant-local-4` | 4 | 2 × 2 square, 7 µm | constant Δ = 5, δ = -3 and φ = 0.3 | direct |
| `phase-steps-2` | 2 | 10 µm apart | three phase steps while Ω = 8; a Δ with a kink | rewrite |

## The tolerances, and why

- **Braket's G-test.**
  - The bins: every configuration whose expected count is below 5 is pooled into one bin
    (Cochran's rule). If that pool still expects fewer than 5, it joins the smallest other bin.
  - The statistic: G = 2 Σ O ln(O/E), with df = bins - 1 and p = chi2.sf(G, df).
  - At 10⁵ shots, the test resolves differences of about 3e-3 in a probability.
  - Braket holds the Hamiltonian at the left point of each step. Against a phase edge, that
    delays the drive by half a step. At 0.5 ns steps, this costs about 9e-4 at most, which is
    below what the shots resolve.
  - Each program's draws have a fixed seed (`seed` in the corpus).
- **Pulser's 1e-3.** The interpolation differences measured between cosmiq and Pulser are
  2e-6 to 8e-6 in the probabilities (`tests_upstream/test_emulator_pulser.py`). A flipped
  phase sign costs 0.26 to 0.67. Pulser also samples every channel once per nanosecond:
  - the export's ramps are sampled as start + k·(stop - start)/(d - 1);
  - QuTiP interpolates those samples;
  - so a ramp is slightly compressed against the PWL.

  The tolerance covers this.

## Limits

- Noise off only.
- N ≤ 6.
- The corpus only: the claim covers these 12 programs, not every program the exporters accept.
- No claim about any real QPU (D87).
- The exporters' own limits still apply (their docstrings):
  - Pulser takes C6 only from its Rydberg level, so `to_pulser` refuses any other C6;
  - Pulser needs whole nanoseconds;
  - Braket's bits can't show an atom lost mid-sequence.

## Running the tests

```
uv sync --group upstream
COSMIQ_REQUIRE_UPSTREAM=1 uv run pytest tests_upstream/test_conformance_braket.py \
  tests_upstream/test_conformance_pulser.py
```

With `COSMIQ_REQUIRE_UPSTREAM=1`, a missing upstream package is an error rather than a skip.
With `COSMIQ_CONFORMANCE_OUT=<dir>` set, every number is also written there as JSON. Each test
file also runs one reported-only extra, which is not graded:
- **Braket:** each program as its own 4 ns cells, at 4 ns steps;
- **Pulser:** the exports with each ramp re-encoded through the PWL's midpoint samples.
