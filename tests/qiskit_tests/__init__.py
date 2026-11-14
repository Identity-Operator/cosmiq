"""cosmiq.qiskit's tests and the digital path's exits against Qiskit and Stim (Stage 8.1a).

The directory is tests/qiskit_tests/, not tests/qiskit/: pytest puts tests/ on sys.path, so a
tests/qiskit/ would be found as `qiskit`, shadowing Qiskit (as tests/plugin/ isn't
tests/pennylane/)."""
