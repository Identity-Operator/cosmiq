"""The suite's own settings (8.2 audit m1): on Linux, where the gates run, COSMIQ_EXIT_M must be
set, 1 to run 6c-2's two N = 13 cells (tools/check_all.sh's default) or 0 to skip them by choice,
so a gate can't skip them silently."""

import os
import sys

import pytest


def pytest_configure(config: pytest.Config) -> None:
    if sys.platform.startswith("linux") and os.environ.get("COSMIQ_EXIT_M") not in ("0", "1"):
        raise pytest.UsageError(
            "COSMIQ_EXIT_M must be 1 (run 6c-2's N = 13 cells, as tools/check_all.sh does) or 0 "
            "(skip them by choice) on Linux"
        )
