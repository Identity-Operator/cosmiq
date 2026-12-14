# Trims of the five slow examples

The website's versions took about 154, 120, 105, 90 and 59 s on a Mac; the target is about 30 s.
Each change is in both copies (`docs/algorithms/<slug>.py` and `tests/data/algorithms/<slug>.py`).
Times below are estimates from reading the code, not measurements: tune them on a box.

## quantum-gan

- Change: training steps `range(1, 101)` -> `range(1, 61)` (100 -> 60 steps; still prints every
  10th step).
- Where the time goes: one generator forward and one device VJP through the emulator per step; the
  discriminator's 5 inner steps are classical and cheap.
- Expected: about 154 s -> about 93 s. Trimmed less than the target on purpose.
- Risk: in the website's run the KL was 0.26-0.33 at steps 10-20, 0.07 at 50, 0.013 at 60 and
  0.0003 at 100. Fewer than about 60 steps at lr 0.05 would leave the generated distribution
  visibly off the target. Reaching ~30 s needs ~20 steps, which only a higher learning rate
  (e.g. lr 0.1 for both optimisers, 40 steps) might make meaningful: untested, try it on the box.

## quantum-svm

- Change: `make_moons(n_samples=36)` -> `n_samples=24`, and the train/test split 24/12 -> 16/8
  (`X[:24]` -> `X[:16]` twice, `X[:24], y[:24], X[24:], y[24:]` -> `16`).
- Where the time goes: one emulator circuit per kernel entry from shots (training: pairs above the
  diagonal; test: every test x train pair), plus one state per point for the exact kernels.
  Circuits 276 + 288 = 564 -> 120 + 128 = 248; exact states 60 -> 40.
- Expected: about 120 s -> about 55 s. Trimmed less than the target on purpose.
- Risk: different data points, so different accuracies and decision values; with 8 test points an
  accuracy moves in steps of 0.125. The next step, 18 samples (12/6), gives about 168 work units
  (~32 s) but only 6 test points and 12 training points: check on the box that it still beats
  chance clearly before going there.

## quantum-adiabatic

- Change: the noisy run's shots 1000 -> 200 (`shots=1000` -> `shots=200`, `/ 1000` -> `/ 200`,
  and the comment "1000 shots" -> "200 shots"). The seven ideal sweeps are unchanged.
- Where the time goes: shot mode with noise runs one trajectory per shot (up to 1,000), so the
  noisy 5 µs sweep is ~1000 trajectories against 7 single ideal runs.
- Expected: about 105 s -> about 25-30 s.
- Risk: the noisy fraction of r g r has a shot-noise error of about ±0.03 instead of ±0.013; the
  top readouts are counts out of 200.

## qec

- Change: `shots = round(10 / p)` -> `round(4 / p)` (per distance 21,111 -> 8,445 shots; e.g.
  10,000 -> 4,000 at p = 0.001, 833 -> 333 at p = 0.012).
- Where the time goes: the matching decoder runs per shot in Python (networkx), and the cost per
  shot grows with the number of detection events, so the d = 5 runs at the largest p dominate. A
  uniform cut of the shots cuts the time in proportion.
- Expected: about 90 s -> about 36 s. `round(3 / p)` would give about 27 s.
- Risk: every standard error grows by about 1.6x. At p = 0.001, d = 5 expects under one failure, so
  it will likely print 0.0000. The crossing between p = 0.004 and 0.006 sat within about 1.5
  sigma already, so it may move one point either way; the ends (d = 5 better at 0.001-0.002,
  worse at 0.009-0.012) should hold. A distance below 5 would make the comparison meaningless,
  so the distances are unchanged.

## quantum-pca

- Change: shots 1024 -> 512 (`shots=1024` and the four `/ 1024`).
- Where the time goes: the noisy sampler runs one trajectory per shot on a 7-qubit circuit; the
  ideal run is one trajectory, plus one transpile.
- Expected: about 59 s -> about 32 s. 256 shots would give about 18 s.
- Risk: each share has a shot-noise error of about ±0.02 instead of ±0.014; the ideal 0.9 / 0.1
  split and the noisy run's leakage into other outcomes stay clear.
