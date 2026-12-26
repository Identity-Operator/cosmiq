# %% [markdown]
# # Quantum walk
#
# A quantum walk is the quantum analogue of a random walk: a coin qubit decides the direction of
# each step, and the walker's paths interfere instead of adding up as probabilities. This script
# runs four steps of a Hadamard walk on an 8-site cycle (three position qubits and a coin) on
# cosmiq's neutral-atom emulator, ideal and with its noise model, and compares where the walker
# ends up with the coherent and the classical walk.

# %%
"""A four-step Hadamard walk on an 8-site cycle, on cosmiq's neutral-atom emulator."""

from qiskit import QuantumCircuit, transpile

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

n, T = 3, 4  # position qubits 0..2 (8 sites), coin qubit 3, four steps
N = 2**n
COIN = n

# %% [markdown]
# ## The shift
#
# A circuit that adds one to the position; controlled on the coin, it steps right or, inverted,
# left.

# %%
add_one = QuantumCircuit(n, name="+1")  # x -> x + 1 (mod 8)
add_one.ccx(0, 1, 2)
add_one.cx(0, 1)
add_one.x(0)
step_right = add_one.to_gate().control(1, ctrl_state=0)
step_left = add_one.to_gate().inverse().control(1, ctrl_state=1)

# %% [markdown]
# ## The walk
#
# Each step tosses the coin with a Hadamard and moves the walker by the coin's value.

# %%
qc = QuantumCircuit(n + 1, n)
qc.h(COIN)
qc.s(COIN)  # coin (|0> + i|1>) / sqrt(2)
for _ in range(T):
    qc.h(COIN)
    qc.append(step_right, [COIN, 0, 1, 2])
    qc.append(step_left, [COIN, 0, 1, 2])
qc.measure(range(n), range(n))

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("quantum-walk")

# %% [markdown]
# ## The atoms
#
# The coin atom sits in the middle, 5 µm from each position atom.

# %%
# The coin atom in the middle, the three position atoms around it, 5 um away.
register = cq.Register.from_coordinates([[5.0, 0.0], [2.5, 4.33], [2.5, -4.33], [0.0, 0.0]])
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## Reading the result

# %%
# After 4 steps the walker is on an even site; on an 8-cycle x = +4 and x = -4 are the same site.
sites = [("x = -2", 6), ("x = 0", 0), ("x = +2", 2), ("x = +-4", 4)]
coherent = {6: 0.375, 0: 0.125, 2: 0.375, 4: 0.125}  # the coherent walk after 4 steps
classical = {6: 0.25, 0: 0.375, 2: 0.25, 4: 0.125}  # a classical random walk
for device, noise in [("cosmiq-ref-1-ideal", False), ("cosmiq-ref-1", True)]:
    sampler = SamplerV2(device=device, register=register, noise=noise, seed=7)
    counts = sampler.run([native], shots=1024).result()[0].data.c.get_counts()
    label = "noisy" if noise else "ideal"
    for name, site in sites:
        p = counts.get(format(site, f"0{n}b"), 0) / 1024
        print(
            f"{label}: P({name}) = {p:.3f} "
            f"(coherent {coherent[site]:.3f}, classical {classical[site]:.3f})"
        )
    odd = sum(c for k, c in counts.items() if int(k, 2) % 2) / 1024
    print(f"{label}: shots on odd sites (impossible after an even number of steps): {odd:.3f}")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/quantum-walk](https://identityoperator.com/en/quantum-algorithms/quantum-walk)
