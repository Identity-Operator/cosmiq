"""The digital path (Stage 8.1a; docs/digital.md): native gates on the register's atoms (`cz` in
range, `r` global or local, `rz` local), a torch state-vector simulator for up to 16 qubits, and
each device's digital profile. Users write Qiskit, through `cosmiq.qiskit`; the IR here is
private.

    cosmiq.digital.profile("cosmiq-ref-1")   # the frozen profile, read-only
"""

from cosmiq.digital._profile import DigitalProfile, profile

__all__ = ["DigitalProfile", "profile"]
