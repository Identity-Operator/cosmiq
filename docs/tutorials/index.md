# Tutorials

Each tutorial is one Python script, `docs/tutorials/<name>.py` in cosmiq's repository, with
jupytext percent cells (`# %%`). The site runs every one at each build, so its outputs are the
code's own. On each page, **Open in Code Studio** opens the script in Identity Quantum Computing's IDE;
**Open in Colab** is the fallback, a notebook generated from the same script. You can also
download the script, or run it where you installed cosmiq:

```bash
python 01_detuning_sweep.py
COSMIQ_TUTORIAL_QUICK=1 python 01_detuning_sweep.py   # a few seconds: what CI runs
```

| Tutorial | What it does | Needs |
| --- | --- | --- |
| [1. A detuning sweep, trained](01_detuning_sweep.py) | prepares an ordered state, trains the sweep with exact gradients, estimates the same gradient from shots, and samples the result | cosmiq |
| [2. A variational circuit in PennyLane](02_pennylane_variational.py) | single-qubit gates around an analog block, trained with torch; the gradient from shots by SPSA | the `pennylane` extra |
| [3. Maximum independent set in PennyLane](03_pennylane_mis.py) | an MIS cost from PennyLane observables, an adiabatic sweep trained to minimise it, read with shots | the `pennylane` extra |
| [4. Remote jobs, offline](04_remote_offline.py) | `cq.remote.local()`: training through remote results, SPSA in one job, submit and collect | cosmiq |

```{toctree}
:hidden:

01_detuning_sweep
02_pennylane_variational
03_pennylane_mis
04_remote_offline
```
