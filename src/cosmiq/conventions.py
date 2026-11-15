"""The conventions every cosmiq object follows, written once (D9, D10, D11).

Documents and results record `CONVENTIONS.version`, so a reader always knows what the bits
and signs mean. docs/conventions.md explains each field.
"""

from dataclasses import dataclass

__all__ = ["CONVENTIONS", "Conventions"]


@dataclass(frozen=True)
class Conventions:
    version: str
    """Bumped when a meaning below changes, which is always a breaking change. Adding a
    field that gives a new meaning, and changes none, keeps the version."""
    hamiltonian: str
    r""":math:`H/\hbar` in rad/µs, as LaTeX."""
    phase_sign: str
    local_detuning_sign: str
    bit_meaning: tuple[tuple[int, str], ...]
    atom_order: str
    state_order: str
    """How a state vector or probability vector is indexed (D32)."""
    units: tuple[tuple[str, str], ...]


CONVENTIONS = Conventions(
    version="1",
    hamiltonian=(
        r"\frac{H(t)}{\hbar} = \sum_i \frac{\Omega(t)}{2}"
        r"\left(e^{i\varphi(t)}|r_i\rangle\langle g_i|"
        r" + e^{-i\varphi(t)}|g_i\rangle\langle r_i|\right)"
        r" - \sum_i \left(\Delta(t) + c_i\,\delta(t)\right) n_i"
        r" + \sum_{i<j} \frac{C_6}{|\mathbf r_i - \mathbf r_j|^6} n_i n_j"
    ),
    phase_sign="+phi on |r><g|",
    local_detuning_sign="-(Delta + c_i * delta) n_i, with delta <= 0 and c_i in [0, 1]",
    bit_meaning=((0, "ground"), (1, "rydberg"), (2, "lost")),
    atom_order="register order, atom 0 first",
    state_order=(
        "index b = sum_i s_i * 2**(N - 1 - i), s_i = 0 for g and 1 for r:"
        " atom 0 is the most significant bit"
    ),
    units=(
        ("time", "us"),
        ("distance", "um"),
        ("frequency", "rad/us"),
        ("phase", "rad"),
        ("slew", "rad/us^2"),
        ("c6", "rad*um^6/us"),
    ),
)
