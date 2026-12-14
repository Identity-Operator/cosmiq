# %% [markdown]
# # Quantum natural gradient
#
# The quantum natural gradient measures each optimisation step by how much the quantum state
# changes, using the Fubini-Study metric, rather than treating every angle alike. This script
# minimises $\langle X\rangle$ for one atom with $R_Y(\theta)$ then $R_Z(\phi)$ on cosmiq's
# neutral-atom emulator, measured the way hardware would: gradients by the parameter-shift rule,
# the metric from the variances of the gates' generators. It runs plain gradient descent and the
# natural gradient side by side from the same start.

# %%
"""Quantum natural gradient on cosmiq's neutral-atom emulator, measured the way hardware
would: gradients by the parameter-shift rule, the metric from the variances of the gates'
generators. One atom, RY(theta) then RZ(phi), minimising <X>."""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

import cosmiq as cq
from cosmiq.qiskit import EstimatorV2, target

# %% [markdown]
# ## Two circuits
#
# The full circuit, and the circuit up to the $R_Z$ layer, whose state the metric needs.

# %%
theta, phi = Parameter("theta"), Parameter("phi")
full = QuantumCircuit(1)
full.ry(theta, 0)  # layer 1: generator Y/2
full.rz(phi, 0)  # layer 2: generator Z/2
before_rz = QuantumCircuit(1)
before_rz.ry(theta, 0)  # the state the RZ layer acts on

register = cq.Register.from_coordinates([[0.0, 0.0]])  # one atom
tgt = target("cosmiq-ref-1", register)
circuits = {
    name: transpile(qc, target=tgt, seed_transpiler=7)
    for name, qc in [("full", full), ("before_rz", before_rz)]
}
estimator = EstimatorV2(device="cosmiq-ref-1", register=register)  # exact expectation values


# %% [markdown]
# ## Expectation values


# %%
def expect(name, pauli, rows):
    """<pauli> on circuit name, for each row of {parameter name: value}."""
    circ = circuits[name]
    values = [[row[p.name] for p in circ.parameters] for row in rows]
    obs = SparsePauliOp(pauli).apply_layout(circ.layout)
    return estimator.run([(circ, obs, values)]).result()[0].data.evs


# %% [markdown]
# ## Gradient by parameter shift
#
# Two shifted energies per parameter give the exact gradient.


# %%
def energy_and_gradient(t, f):
    """<X> and its exact gradient: two shifted energies per parameter (parameter-shift rule)."""
    s = np.pi / 2
    rows = [
        {"theta": t, "phi": f},
        {"theta": t + s, "phi": f},
        {"theta": t - s, "phi": f},
        {"theta": t, "phi": f + s},
        {"theta": t, "phi": f - s},
    ]
    e = expect("full", "X", rows)
    return e[0], np.array([(e[1] - e[2]) / 2, (e[3] - e[4]) / 2])


# %% [markdown]
# ## Metric from a variance
#
# Each block of the metric is the variance of a gate's generator in the state just before it.


# %%
def metric(t):
    """Block-diagonal Fubini-Study metric. Each layer has one gate, so each block is the
    variance of that gate's generator (P/2) in the state just before the layer:
    g_theta = Var(Y/2) in |0> = 1/4, g_phi = Var(Z/2) after RY(theta) = (1 - <Z>^2)/4."""
    z = expect("before_rz", "Z", [{"theta": t}])[0]
    return np.diag([0.25, (1 - z**2) / 4])


# %% [markdown]
# ## The race
#
# Same start, matched learning rates, one line per step.

# %%
# Same start, two optimisers, with matched learning rates: QNG divides the theta component
# by g_theta = 1/4, so its rate 0.1 moves theta as far as plain gradient descent at 0.4.
start = np.array([0.3, 1.2])
runs = {"gradient descent": start.copy(), "natural gradient": start.copy()}
for step in range(16):
    line = [f"step {step:2d}"]
    for name, x in runs.items():
        e, grad = energy_and_gradient(*x)
        line.append(f"{name} <X> = {e:+.4f}")
        if name == "gradient descent":
            runs[name] = x - 0.4 * grad
        else:
            # a tiny regulariser keeps g invertible at the poles
            g = metric(x[0]) + 1e-4 * np.eye(2)
            runs[name] = x - 0.1 * np.linalg.solve(g, grad)
    print("   ".join(line))

g0 = metric(start[0])
print(f"Metric at the start: g_theta = {g0[0, 0]:.4f}, g_phi = {g0[1, 1]:.4f}")
for name, x in runs.items():
    print(f"Final <X>, {name}: {energy_and_gradient(*x)[0]:.4f}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("quantum-natural-gradient", "qng-cosmiq-steps")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/quantum-natural-gradient](https://identityoperator.com/en/quantum-algorithms/quantum-natural-gradient)
