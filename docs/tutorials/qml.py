# %% [markdown]
# # Quantum machine learning
#
# Quantum machine learning uses a quantum circuit or an analog pulse with adjustable parameters as
# a model: data go in as gate angles or laser settings, measurements come out as predictions, and a
# classical optimiser tunes the parameters. This script trains an analog classifier on cosmiq's
# neutral-atom emulator: the two features of each point steer the detuning of a global pulse on
# three atoms, a linear readout turns the measured densities and correlations into a prediction,
# and PyTorch trains the pulse and the readout together through the emulator's exact gradients.

# %%
"""A trainable analog classifier on cosmiq's neutral-atom emulator: the data steer the laser."""

import torch
from sklearn.datasets import make_circles

import cosmiq as cq
from cosmiq.emulator import correlation, density
from cosmiq.units import MHz, um

torch.manual_seed(7)

# %% [markdown]
# ## The data
#
# Two concentric rings, which no straight line separates, split into training and test points.

# %%
# Two rings: inner = class 0, outer = class 1. No straight line separates them.
X, y = make_circles(n_samples=36, noise=0.05, factor=0.4, random_state=7)
X = (X - X.min(0)) / (X.max(0) - X.min(0))  # each feature scaled to [0, 1]
X = torch.tensor(X, dtype=torch.float64)
y = torch.tensor(y, dtype=torch.float64)
X_train, y_train, X_test, y_test = X[:24], y[:24], X[24:], y[24:]

# %% [markdown]
# ## The pulse as a model
#
# A `cq.AnalogProgram` whose detuning carries feature 1, a trained hold, then feature 2; the Rabi
# amplitude is trained too, within the device's limit.

# %%
# Breakpoints in microseconds: ramp up, feature 1, a trained hold, feature 2, ramp down.
T = [0.0, 0.08, 0.32, 0.4, 0.64, 0.72, 0.96, 1.04]


class AnalogLayer(cq.AnalogProgram):
    """Three atoms in a row. The global detuning carries feature 1, then a trained
    value, then feature 2; the Rabi amplitude is trained too."""

    def __init__(self) -> None:
        super().__init__(register=cq.Register.chain(3, spacing=7.0 * um))
        self.omega = cq.bounded(
            1.5 * MHz, low=0.0, high="device", field="analog.rydberg_global.amplitude.max"
        )
        self.gain = torch.nn.Parameter(torch.tensor([2.0, 2.0], dtype=torch.float64))  # in MHz
        self.hold = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))  # in MHz

    def drive(self, x: torch.Tensor) -> cq.GlobalDrive:  # x: [batch, 2]
        omega = self.omega()  # always inside the device's limits
        d1 = self.gain[0] * MHz * (2 * x[:, 0] - 1)  # feature 1 -> detuning, rad/us
        d2 = self.gain[1] * MHz * (2 * x[:, 1] - 1)  # feature 2 -> detuning
        hold = self.hold * MHz * torch.ones_like(d1)
        return cq.GlobalDrive(
            amplitude=cq.pwl(T, [0.0, omega, omega, omega, omega, omega, omega, 0.0]),
            detuning=cq.pwl(T, [d1, d1, d1, hold, hold, d2, d2, d2]),
        )


# %% [markdown]
# ## Atoms and device

# %%
layer = AnalogLayer().to_target("cosmiq-ref-1")  # checked against the device's rules
emulator = cq.Emulator()  # ideal state-vector emulator on the CPU, exact gradients
readout = torch.nn.Linear(6, 1, dtype=torch.float64)  # classical weights on the measurements
pairs = torch.triu_indices(3, 3, offset=1)


# %% [markdown]
# ## Measure and read out
#
# The densities and pair correlations of the three atoms feed a linear layer and a sigmoid.


# %%
def predict(x: torch.Tensor) -> torch.Tensor:
    """P(class 1) for each row of x: play the pulse, measure, apply the readout."""
    result = emulator.run(layer(x), observables=[density(), correlation()])
    n = result.expectations["density"]  # <n_i> per atom: [batch, 3]
    nn = result.expectations["correlation"][:, pairs[0], pairs[1]]  # <n_i n_j>, i < j: [batch, 3]
    return torch.sigmoid(readout(torch.cat([n, nn], dim=1)).squeeze(1))


# %% [markdown]
# ## Train

# %%
optimizer = torch.optim.Adam(list(layer.parameters()) + list(readout.parameters()), lr=0.2)
loss_fn = torch.nn.BCELoss()
for epoch in range(1, 16):
    optimizer.zero_grad()
    loss = loss_fn(predict(X_train), y_train)
    loss.backward()  # through the readout, the emulator and the pulse
    optimizer.step()
    print(f"epoch {epoch:2d}  loss {loss.item():.4f}")

with torch.no_grad():
    train_acc = ((predict(X_train) > 0.5) == (y_train > 0.5)).double().mean().item()
    test_acc = ((predict(X_test) > 0.5) == (y_test > 0.5)).double().mean().item()
print(f"Trained Omega: {layer.omega().item():.3f} rad/us")
print(f"Train accuracy: {train_acc:.3f}")
print(f"Test accuracy: {test_acc:.3f}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.schedule(layer(X_train[:1]))

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.chart("qml", "qml-cosmiq-loss")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/qml](https://identityoperator.com/en/quantum-algorithms/qml)
