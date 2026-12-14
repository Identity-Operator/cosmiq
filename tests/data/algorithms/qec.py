"""Surface-code memory experiments with cosmiq.qec: below threshold, a bigger code helps."""

from cosmiq import qec

for p in [0.001, 0.002, 0.004, 0.006, 0.009, 0.012]:
    shots = round(10 / p)  # more shots where failures are rare; the +/- is one standard error
    for d in (3, 5):
        # d rounds of stabilizer measurements on a distance-d rotated surface code,
        # depolarising noise of strength p on every gate, reset, measurement and idle step
        r = qec.memory_experiment("surface", d=d, noise=qec.Noise(p=p), shots=shots, seed=7)
        print(
            f"p = {p:.3f}, d = {d}: logical error rate {r.logical_error_rate:.4f} "
            f"(+/- {r.sigma:.4f}, {shots} shots)"
        )
