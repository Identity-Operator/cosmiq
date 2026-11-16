---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Check your install

Run these in the environment you installed cosmiq into. The outputs shown are this site's build
environment's: Linux, CPU, with every extra.

## The versions

```{code-cell} python
import numpy
import torch

import cosmiq as cq

print("cosmiq", cq.__version__)
print("torch", torch.__version__, "numpy", numpy.__version__)
```

## A small run

A program checked against `cosmiq-ref-1`, emulated once. If this prints three densities, the core
works.

```{code-cell} python
from cosmiq.emulator import density
from cosmiq.units import MHz, us

t = [0.0, 0.2 * us, 0.8 * us, 1.0 * us]
program = cq.program(
    cq.Register.chain(3, spacing=6.1),
    lambda p: cq.GlobalDrive(
        amplitude=cq.pwl(t, [0.0, p["omega"], p["omega"], 0.0]),
        detuning=cq.pwl(t, [p["start"], p["start"], p["stop"], p["stop"]]),
    ),
    {"omega": 1.5 * MHz, "start": -2.0 * MHz, "stop": 2.0 * MHz},
).to_target("cosmiq-ref-1")

with torch.no_grad():
    print(cq.Emulator(observable=density())(program()))
```

## The extras

Which optional parts this environment can import:

```{code-cell} python
import importlib.util

for extra, module in [
    ("pennylane", "pennylane"),
    ("qiskit", "qiskit"),
    ("qec", "stim"),
    ("verify", "cryptography"),
]:
    found = importlib.util.find_spec(module) is not None
    print(f"{extra:10s} {'installed' if found else 'not installed'}")
```

With the `pennylane` extra, the device loads by name:

```{code-cell} python
import pennylane as qml

device = qml.device("cosmiq.emulator", wires=2)
print(type(device).__name__)
```

On an Intel Mac the `pennylane`, `qiskit` and `qec` extras install nothing
([Installation](install.md)), so the last cell fails there with `ModuleNotFoundError`.

## The tests

From a clone of the repository, the full suite is what CI runs: `tools/check_all.sh` (format,
lint, types, tests with 100% coverage, the API snapshot, the release notes and the package
build). See [Contributing](../project/contributing.md).
