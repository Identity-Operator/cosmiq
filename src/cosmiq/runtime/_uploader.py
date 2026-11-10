"""The uploader interface (contracts R2.4). 7a-1's implementation is `_store.LocalCommitter`,
which commits to local disk; 7b's sends each checkpoint to the site and commits it there.

The uploader runs on its own thread. The training thread calls only `submit` (which enqueues and
returns), plus `wait_committed` at a stop or at the end, so a slow or failing upload never
blocks a training step."""

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, Protocol


class CommitRecord(NamedTuple):
    """One committed checkpoint: its step, the sha256 of its bytes and their count."""

    step: int
    sha256: str
    nbytes: int


class Uploader(Protocol):
    """Commits the checkpoints the training thread saved, in the background."""

    def submit(self, step: int, path: Path, sha256: str, nbytes: int) -> None:
        """Enqueue a saved checkpoint for commit; returns at once."""

    def wait_committed(self, step: int, timeout: float) -> bool:
        """Wait up to `timeout` seconds for `step`'s commit; True once it's committed."""

    def committed(self) -> Sequence[CommitRecord]:
        """The committed checkpoints, in ascending step order."""

    def close(self, timeout: float) -> None:
        """Commit what's queued, waiting up to `timeout` seconds, then stop."""
