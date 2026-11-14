"""The upstream checks (E6-E8, and the emulator's cross-checks) need pulser-core,
pulser-simulation, QuTiP and the Braket packages (`uv sync --group upstream`). When one is
missing its tests skip, and the end of the run says so in red. With COSMIQ_REQUIRE_UPSTREAM=1
(for CI's upstream job) a missing package is an error instead, so the sign tests can't pass by
not running."""

import importlib.util
import os

import pytest

PACKAGES = {
    "pulser": "pulser-core",
    "pulser_simulation": "pulser-simulation",
    "qutip": "qutip",
    "braket.ir.ahs": "amazon-braket-schemas",
    "braket.analog_hamiltonian_simulator": "amazon-braket-default-simulator",
    "tenpy": "physics-tenpy",
}


def missing() -> list[str]:
    """The upstream distributions that aren't installed."""
    out = []
    for module, distribution in PACKAGES.items():
        try:
            found = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            found = False
        if not found:
            out.append(distribution)
    return out


def pytest_configure(config: pytest.Config) -> None:
    absent = missing()
    if os.environ.get("COSMIQ_REQUIRE_UPSTREAM") == "1" and absent:
        raise pytest.UsageError(
            f"COSMIQ_REQUIRE_UPSTREAM=1, but these aren't installed: {', '.join(absent)} "
            f"(uv sync --group upstream)"
        )


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    absent = missing()
    if absent:
        terminalreporter.write_sep(
            "!",
            f"upstream checks NOT run: {', '.join(absent)} not installed "
            f"(uv sync --group upstream)",
            red=True,
        )
