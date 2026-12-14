# %% [markdown]
# # Shor's algorithm
#
# Shor's algorithm factors an integer by finding the period of $a^x \bmod N$ on a quantum computer,
# then turning the period into factors with a little classical number theory. This script factors
# $N = 15$ with $a = 7$: it builds the period-finding circuit, compiles it for a triangular lattice
# of atoms, samples it on cosmiq's neutral-atom emulator with its noise model, and recovers the
# period and the factors from the noisy counts.

# %%
"""Shor's algorithm for N = 15, a = 7 on cosmiq's neutral-atom emulator (7 atoms, noisy)."""

from fractions import Fraction
from math import gcd

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate

import cosmiq as cq
from cosmiq.qiskit import SamplerV2, target

N, a = 15, 7
t = 3  # counting qubits: phases are read as m / 2^t
work = list(range(t, t + 4))  # 4 qubits hold y, a number from 0 to 15


# %% [markdown]
# ## The multiplication circuit
#
# Multiplication by $a \bmod 15$ on four qubits, built from SWAPs and X gates.


# %%
def times_a_mod15(a: int):
    """A circuit for |y> -> |a*y mod 15> (for 1 <= y <= 14), built from SWAPs and Xs.

    Multiplying by 2 mod 15 is a cyclic shift of the 4 bits (2^4 = 16 = 1 mod 15),
    and multiplying by -1 mod 15 flips every bit (y -> 15 - y). 7 = -8 = -(2^3).
    """
    qc = QuantumCircuit(4, name=f"x{a} mod 15")
    if a in (2, 13):
        qc.swap(2, 3)
        qc.swap(1, 2)
        qc.swap(0, 1)  # times 2
    if a in (7, 8):
        qc.swap(0, 1)
        qc.swap(1, 2)
        qc.swap(2, 3)  # times 8
    if a in (4, 11):
        qc.swap(1, 3)
        qc.swap(0, 2)  # times 4
    if a in (7, 11, 13):
        qc.x(range(4))  # times -1
    return qc


# %% [markdown]
# ## The period-finding circuit
#
# Controlled powers of the multiplication, then the inverse QFT on the counting register.

# %%
qc = QuantumCircuit(t + 4, t)
qc.h(range(t))  # counting register: all x from 0 to 2^t - 1 at once
qc.x(work[0])  # work register starts at y = 1
qc.barrier()

# Controlled-U^(2^j): counting qubit j multiplies y by a^(2^j) mod 15.
for j in range(t):
    power = pow(a, 2**j, N)  # 7, 4, 1: the classical computer finds these
    if power != 1:
        qc.append(times_a_mod15(power).to_gate().control(1), [j, *work])
qc.barrier()

qc.append(QFTGate(t).inverse(), range(t))  # turn the period into a phase readout
qc.barrier()
qc.measure(range(t), range(t))

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.circuit("shor")

# %% [markdown]
# ## Atoms and compilation

# %%
# 8 atoms on a triangular lattice, 5 micrometres apart (qubit q on atom q;
# the 8th atom is spare): each atom has up to 6 neighbours close enough for CZ.
register = cq.Register.triangular(2, 4, spacing=5.0)
native = transpile(
    qc, target=target("cosmiq-ref-1", register), optimization_level=2, seed_transpiler=7
)
print(f"Native circuit: {dict(native.count_ops())}, depth {native.depth()}")

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.register(register)

# %% [markdown]
# ## Run with noise

# %%
sampler = SamplerV2(device="cosmiq-ref-1", register=register, noise=True, seed=7)
counts = sampler.run([native], shots=1024).result()[0].data.c.get_counts()
print("Counting register (m), noisy shots:", dict(sorted(counts.items())))

# %% tags=["docs-only", "remove-input"]
import cosmiq_figures as fig

fig.counts("shor")


# %% [markdown]
# ## Classical post-processing
#
# Continued fractions turn each phase into a guess for the period, and the guesses that pass
# $a^r = 1 \pmod N$ give the factors.


# %%
# Classical post-processing. The phase m / 2^t is close to s / r for a random s;
# continued fractions recover the fraction, and its denominator is a guess for r.
def period_guess(m: int) -> int | None:
    r = Fraction(m, 2**t).limit_denominator(N).denominator
    return r if pow(a, r, N) == 1 else None  # keep r only if a^r = 1 (mod N)


for bits, shots in sorted(counts.items()):
    m = int(bits, 2)
    r = period_guess(m)
    print(
        f"m = {m}: phase {Fraction(m, 2**t)} -> "
        + (f"period {r}" if r else "no period")
        + f" ({shots} shots)"
    )

# With noise every m shows up, but only m whose guess passes a^r = 1 (mod N) count.
r = min(r for bits in counts if (r := period_guess(int(bits, 2))))
assert r % 2 == 0, "unlucky a: try another"
assert pow(a, r // 2, N) != N - 1, "unlucky a: try another"
p, q = gcd(pow(a, r // 2) - 1, N), gcd(pow(a, r // 2) + 1, N)
print(f"Period of {a}^x mod {N}: {r}")
print(f"Factors: {N} = {p} x {q}")

# %% [markdown]
# The full explanation: [identityoperator.com/en/quantum-algorithms/shor](https://identityoperator.com/en/quantum-algorithms/shor)
