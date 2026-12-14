# %% [markdown]
# # Surface-code error correction
#
# Quantum error correction spreads one logical qubit over many physical qubits, so that errors can
# be found and undone without measuring the stored state; below a threshold error rate, a bigger
# code makes the logical qubit more reliable. This script runs memory experiments on the rotated
# surface code at distances 3 and 5 with `cosmiq.qec`, at six physical error rates, and prints each
# logical error rate with its standard error, so the two distances can be compared on either side
# of the threshold.

# %%
"""Surface-code memory experiments with cosmiq.qec: below threshold, a bigger code helps."""

from cosmiq import qec

# %% [markdown]
# - A memory experiment: `qec.memory_experiment("surface", d=d, ...)` measures the stabilizers for
#   $d$ rounds and asks the decoder whether the logical value survived.
# - The noise model: `qec.Noise(p=p)`, depolarising noise of strength $p$ on every gate, reset,
#   measurement and idle step.
# - Sampling and decoding: Stim samples the circuit and a matching decoder reads the detection
#   events; `seed=7` makes the run repeatable.
# - Read the table: compare $d = 3$ and $d = 5$ at each $p$.

# %%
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

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("qec", "qec-surface-threshold")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/qec](https://identityoperator.com/en/quantum-algorithms/qec)
