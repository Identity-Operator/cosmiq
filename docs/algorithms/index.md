# Algorithms with cosmiq

Each page here is one of the cosmiq examples from Identity Quantum Computing's guide to quantum
algorithms, as a Python script you can run, open in Code Studio, or open in Colab. The site
runs every page in full each time it's built, so the outputs on each page are the code's own.
On each page, **Open in Code Studio** opens the script in Identity Quantum Computing's IDE, and
**Open in Colab** opens a notebook made from the same script, whose first cell installs what the
page needs. You can also download the script and run it where you installed cosmiq:

```bash
python grover.py
```

Each page shows the code and what it prints, with a short note on what it does. The full
explanation of each algorithm, its theory step by step, is on
[identityoperator.com/en/quantum-algorithms](https://identityoperator.com/en/quantum-algorithms).

## Basics

| Page | What it does | Needs |
| --- | --- | --- |
| [Deutsch-Jozsa algorithm](deutsch-jozsa.py) | tells a constant oracle from a balanced one with a single query, on atoms with cosmiq's noise model | the `qiskit` extra |
| [Bernstein-Vazirani algorithm](bernstein-vazirani.py) | finds a secret bit string with one query, the answer atom in the middle of a ring of input atoms, with noise | the `qiskit` extra |
| [Simon's algorithm](simons.py) | finds a hidden period on an ideal and a noisy emulator, and solves for it from the most common outcomes | the `qiskit` extra |
| [Swap test](swap-test.py) | estimates the overlap of two states from one ancilla, for several angles, ideal and with noise | the `qiskit` extra |
| [Hadamard test](hadamard-test.py) | measures phase kickback, the real and imaginary parts, for a phase gate on its eigenstate, ideal and with noise | the `qiskit` extra |

## Search and Fourier

| Page | What it does | Needs |
| --- | --- | --- |
| [Grover's search](grover.py) | a search for one marked item, compiled to a neutral-atom machine's native gates and run ideal, then with noise | the `qiskit` extra |
| [Quantum counting](quantum-counting.py) | counts the marked items with counting qubits, turning each shot into an estimate, ideal and with noise | the `qiskit` extra |
| [Quantum walk](quantum-walk.py) | a Hadamard walk on a cycle, ideal and noisy, against the exact coherent walk and a classical random walk | the `qiskit` extra |
| [Quantum Fourier transform](quantum-fourier-transform.py) | writes a number into the phases of a register and reads it back with the inverse QFT, ideal and with noise | the `qiskit` extra |
| [Quantum phase estimation](quantum-phase-estimation.py) | estimates the phase of the $T$ gate with counting qubits, ideal and with noise | the `qiskit` extra |
| [Shor's algorithm](shor.py) | the period-finding circuit for factoring 15 on atoms with noise; the classical post-processing finds the period | the `qiskit` extra |
| [HHL algorithm](hhl.py) | solves a small linear system on atoms, ideal and with noise, with post-selection on the ancilla | the `qiskit` extra |

## Simulation and optimisation

| Page | What it does | Needs |
| --- | --- | --- |
| [Quantum simulation](simulation.py) | analog simulation: the same resonant pulse on one, two and three atoms inside one blockade radius, which share one excitation | cosmiq |
| [Quantum adiabatic algorithm](quantum-adiabatic.py) | a detuning sweep and the blockade take a row of atoms to their ordered state, the maximum independent set of the row | cosmiq |
| [Quantum approximate optimisation](quantum-approximate-optimization.py) | depth-1 QAOA for a ring on atoms placed on a square: one estimator call scans the angles, then the best circuit is sampled | the `qiskit` extra |
| [Variational algorithms](variational.py) | a VQE for the $\mathrm{H}_2$ Hamiltonian, trained by parameter-shift gradient descent on the exact estimator, then re-run with noise | the `qiskit` extra |

## Machine learning

| Page | What it does | Needs |
| --- | --- | --- |
| [Quantum kernel estimation](quantum-kernel.py) | Qiskit's ZZ feature map built by `cosmiq.library.iqp`, its kernel computed exactly and estimated from shots, ideal and with noise | the `qiskit` extra |
| [Quantum natural gradient](quantum-natural-gradient.py) | gradient descent and natural gradient on one atom, with gradients and the metric measured as hardware would | the `qiskit` extra |
| [Quantum principal component analysis](quantum-pca.py) | phase estimation on a small data set's covariance as a density matrix: each shot gives an eigenvalue, ideal and with noise | the `qiskit` extra |
| [Quantum support vector machine](quantum-svm.py) | the moons data set, a ZZ feature map on atoms and scikit-learn's SVM, trained on the exact kernel and on one estimated from shots | the `qiskit` extra, scikit-learn |
| [Quantum machine learning](qml.py) | a model with no gates: a laser pulse carries each point's features, and its amplitude trains with a classical readout through exact gradients | scikit-learn |
| [Quantum generative adversarial network](quantum-gan.py) | rotations around a trained Rydberg pulse, through cosmiq's PennyLane device, against a classical PyTorch discriminator | the `pennylane` extra |

## Communication and error correction

| Page | What it does | Needs |
| --- | --- | --- |
| [Superdense coding](superdense-coding.py) | all four two-bit messages on two atoms, ideal and with noise | the `qiskit` extra |
| [Quantum teleportation](quantum-teleportation.py) | teleportation in deferred-measurement form on three atoms, ideal and with noise | the `qiskit` extra |
| [Error correction](qec.py) | surface-code memory experiments with `cosmiq.qec`: circuits built with Stim, sampled with noise and decoded by matching | the `qec` extra |

```{toctree}
:hidden:

deutsch-jozsa
bernstein-vazirani
simons
swap-test
hadamard-test
grover
quantum-counting
quantum-walk
quantum-fourier-transform
quantum-phase-estimation
shor
hhl
simulation
quantum-adiabatic
quantum-approximate-optimization
variational
quantum-kernel
quantum-natural-gradient
quantum-pca
quantum-svm
qml
quantum-gan
superdense-coding
quantum-teleportation
qec
```
