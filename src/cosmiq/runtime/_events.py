"""The runtime's event stream (contracts R4.4): one JSON object per line, `{"seq", "t", "type",
...}`, at most 4 KiB, on the child's original stdout (the parent copies each line to
`events.jsonl`).

Every writer (the training thread, the committer and the log flusher) takes one lock, gets its
`seq` under it, and writes its line with a single `os.write`, so lines never interleave and
`seq` follows the order of the lines. After 20,000 events the rest are dropped, with one
`events_dropped` event; the `status` event is always written, and counts them.

On a box (7b), a `sink` gets each line too, under the same lock: the remote run's spool, which
its poster sends to the site."""

import json
import os
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

MAX_LINE = 4096
"""The longest line, in bytes, newline included."""

MAX_EVENTS = 20_000
"""Events written before the rest are dropped."""

LOG_PERIOD = 1.0
"""`log` events are flushed at most once per this many seconds."""


def line(event: Mapping[str, Any]) -> bytes:
    """An event as its line: compact JSON, ASCII only, newline-terminated."""
    text = json.dumps(event, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode("ascii")


class Events:
    """The one writer of a runtime process's events, to `fd` (None: nowhere)."""

    def __init__(
        self,
        fd: int | None,
        *,
        clock: Callable[[], float] = time.time,
        sink: Callable[[bytes], None] | None = None,
    ) -> None:
        self._fd = fd
        self._clock = clock
        self._sink = sink
        self._lock = threading.Lock()
        self._seq = 0
        self._dropped = 0
        self._pending: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._flusher: threading.Thread | None = None

    @property
    def dropped(self) -> int:
        """Events dropped after the cap."""
        return self._dropped

    def emit(
        self, kind: str, fields: Mapping[str, Any], *, before: Callable[[], None] | None = None
    ) -> int | None:
        """Write one event now; its `seq`, or None when it was dropped. `before` runs first,
        under the writers' lock, so no other writer's event can come between them (a save's
        `submit` and its `checkpoint_saved`: the commit's event can't come first)."""
        with self._lock:
            if before is not None:
                before()
            return self._write(kind, fields)

    def log(self, fields: dict[str, Any]) -> None:
        """Queue one `log` event for the flusher (already checked by `cq.runtime.log`)."""
        with self._lock:
            if self._fd is not None:
                self._pending.append(fields)

    def flush_logs(self) -> None:
        """Write the queued `log` events."""
        with self._lock:
            pending, self._pending = self._pending, []
            for fields in pending:
                self._write("log", {"fields": fields})

    def start_flusher(self) -> None:
        """Flush `log` events once a second on a thread of their own, until `stop_flusher`."""
        self._stop.clear()
        self._flusher = threading.Thread(target=self._flush_loop, name="cosmiq-log", daemon=True)
        self._flusher.start()

    def stop_flusher(self) -> None:
        """Stop the flusher and write what's queued."""
        self._stop.set()
        if self._flusher is not None:
            self._flusher.join()
            self._flusher = None
        self.flush_logs()

    def _flush_loop(self) -> None:
        while not self._stop.wait(LOG_PERIOD):
            self.flush_logs()

    def _write(self, kind: str, fields: Mapping[str, Any]) -> int | None:
        if self._seq >= MAX_EVENTS and kind != "status":
            if self._dropped == 0:
                self._put("events_dropped", {"after": MAX_EVENTS})
            self._dropped += 1
            return None
        return self._put(kind, fields)

    def _put(self, kind: str, fields: Mapping[str, Any]) -> int:
        self._seq += 1
        data = line({"seq": self._seq, "t": round(self._clock(), 6), "type": kind, **fields})
        if len(data) > MAX_LINE:
            raise ValueError(f"internal: a {kind} event of {len(data)} bytes")
        if self._sink is not None:
            self._sink(data)
        if self._fd is None:
            return self._seq
        try:
            written = os.write(self._fd, data)
            while written < len(data):  # a pipe write of <= 4 KiB is whole; this is a guard
                written += os.write(self._fd, data[written:])
        except BrokenPipeError:  # the parent is gone: the run goes on, unseen
            self._fd = None
        return self._seq
