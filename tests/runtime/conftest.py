"""The runtime tests' shared state."""

from collections.abc import Iterator

import pytest

import cosmiq._entry


@pytest.fixture(autouse=True)
def _no_early_sigint() -> Iterator[None]:
    """Each test starts and ends with no early SIGINT held. `cosmiq._entry.held_at` is process
    state: a test that sends a SIGINT through the real hold (`_hold`, `_on_sigint`) and clears only
    `held` used to leave its time behind, and a later box run on the same worker took the stop as
    asked then (`min(held_at)`), minutes before, with its end budget already spent: no commit wait,
    `final_commit` False (test_box_run's stop-before-takeover test, on fresh boxes only)."""
    cosmiq._entry.held.clear()
    cosmiq._entry.held_at.clear()
    yield
    cosmiq._entry.held.clear()
    cosmiq._entry.held_at.clear()
