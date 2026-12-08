"""CPU intra-op threads chosen per call (0.2.0 C1-e, contracts §2.6). The lead's stub holds the
frozen data; `choose` and `applied` are agent 3's."""

TABLE: tuple[tuple[int, int], ...] = ((10, 1), (11, 2), (12, 8))
"""(largest log2(2^N·B), threads), ascending: a call with S = 2^N·B amplitude-rows takes the
first entry whose bound is ≥ log2(S); beyond the last entry, torch's count is left as it is.
Provisional (the lead's decision, 8 Dec): from the thread-only box (EPYC 7552,
bench/v0.2.0/calib/CALIB.md "Thread table, second box"), worst 1.002x torch's default under it.
The 2^11 and 2^12 entries rest on one B = 64 cell each, timed once or twice; the 18 Dec
mid-build box re-times them, and if any cell is slower than torch's default by more than
1.02x, the table falls back to ((10, 1),)."""
ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS")
"""A count set through any of these turns "auto" off (torch's count is left as it is)."""
