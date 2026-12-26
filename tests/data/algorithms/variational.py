"""VQE for the hydrogen molecule on cosmiq's neutral-atom emulator (2 atoms)."""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

import cosmiq as cq
from cosmiq.qiskit import EstimatorV2, target

# H2 at a bond length of 0.735 angstrom (STO-3G basis), reduced to 2 qubits by the
# parity mapping: the standard Hamiltonian of Qiskit's tutorials, in hartree.
# Labels read qubit 1, qubit 0 ("IZ" is Z on qubit 0).
H = SparsePauliOp.from_list(
    [
        ("II", -1.052373245772859),
        ("IZ", 0.39793742484318045),
        ("ZI", -0.39793742484318045),
        ("ZZ", -0.011280104256235324),
        ("XX", 0.18093119978423156),
    ]
)
NUCLEAR_REPULSION = 0.7199689944489797  # hartree, added at the end for the total energy

# One-parameter ansatz: cos(t/2)|01> + sin(t/2)|10>. At t = 0 it is |01>, the
# Hartree-Fock state; other t mix in the doubly excited configuration |10>.
t_param = Parameter("t")
ansatz = QuantumCircuit(2)
ansatz.ry(t_param, 0)
ansatz.cx(0, 1)
ansatz.x(0)

# Two atoms 5 micrometres apart (in range for a CZ); compile to the native r, rz, cz.
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0]])
native = transpile(
    ansatz, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)
H_native = H.apply_layout(native.layout)  # the observable follows the compiled qubits

ideal = EstimatorV2(device="cosmiq-ref-1", register=register)  # exact expectation values


def energies(values):
    """<H> for each value of t, in one call (the estimator broadcasts over the rows)."""
    rows = np.reshape(values, (-1, 1))
    return ideal.run([(native, H_native, rows)]).result()[0].data.evs


# Gradient descent with the parameter-shift rule: dE/dt = (E(t + pi/2) - E(t - pi/2)) / 2,
# exact for a rotation gate, and measured on hardware the same way as E itself.
t, learning_rate = 2.0, 0.5
for step in range(16):
    e_now, e_plus, e_minus = energies([t, t + np.pi / 2, t - np.pi / 2])
    gradient = (e_plus - e_minus) / 2
    print(f"step {step:2d}  t = {t:+.4f}  energy = {e_now:.6f} Ha")
    t -= learning_rate * gradient

e_vqe = float(energies([t])[0])
e_exact = float(np.linalg.eigvalsh(H.to_matrix()).min())  # exact, for checking only

# The optimised circuit again, now with the emulator's noise model (averaged over
# 4096 noisy runs): gate errors mix in other states and pull the energy up.
noisy = EstimatorV2(device="cosmiq-ref-1", register=register, noise=True, seed=7, trajectories=4096)
noisy_data = noisy.run([(native, H_native, [[t]])]).result()[0].data
e_noisy, e_noisy_std = float(noisy_data.evs[0]), float(noisy_data.stds[0])

print(f"Optimal angle t: {t:.4f}")
print(f"VQE energy (ideal emulator): {e_vqe:.6f}")
print(f"Exact ground-state energy: {e_exact:.6f}")
print(f"Error vs exact (mHa): {1000 * (e_vqe - e_exact):.4f}")
print(f"VQE energy (noisy emulator): {e_noisy:.6f}")
print(f"Noisy error vs exact (mHa): {1000 * (e_noisy - e_exact):.2f}")
print(f"Standard error of the noisy average (mHa): {1000 * e_noisy_std:.2f}")
print(f"Total energy with nuclear repulsion: {e_vqe + NUCLEAR_REPULSION:.6f}")
