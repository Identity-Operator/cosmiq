"""The runtime's refusals (contracts R0): one type, `RefusedError`, with a code and a detail.

Every refusal is named. Its message is `[CODE] <detail>`, so a log line or a status event says
which rule refused and why."""

from cosmiq._errors import CosmiqError

CODES = frozenset(
    {
        "NOT_A_MODULE",
        "NOT_JSON",
        "TOO_LARGE",
        "NO_DEPS_IN_V1",
        "NOT_IN_V1",
        "ALREADY_ON_A_BOX",
        "RUNTIME_LOCAL_ONLY",
        "NOT_IN_IMAGE",
        "NOT_IN_PACKAGE",
        "PACK_SYNTAX",
        "NOT_REGULAR",
        "BAD_PATH",
        "PACK_TOO_LARGE",
        "PACK_TOO_MANY_FILES",
        "VERSION_SKEW",
        "CHECKPOINT_TYPE",
        "CHECKPOINT_TOO_LARGE",
        "CHECKPOINT_TRUNCATED",
        "CHECKPOINT_MAGIC",
        "CHECKPOINT_VERSION",
        "CHECKPOINT_SHA256",
        "CHECKPOINT_HEADER",
        "CHECKPOINT_LEAF",
        "CHECKPOINT_RNG_DEVICES",
        "CHECKPOINT_NONE",
        "RESUME_COMPLETED",
        "RESUME_MISMATCH",
        "STEPS_ONCE",
        # The remote runtime (7b): the site's refusals cosmiq surfaces (7b contracts, section
        # 3), and cosmiq's own.
        "PLAN_LIMIT",
        "SESSION_TOO_SHORT",
        "LINEAGE_BUSY",
        "CODE_MISMATCH",
        "QUOTA",
        "NOTHING_TO_RESUME",
        "IMAGE_UNPINNED",
        "IMAGE_CHANGED",
        "RUNTIME_ACCESS",
        "RUN_NOT_FOUND",
        "RUN_ENDED_WITHOUT_RESULT",
        "CHECKPOINT_UNREACHABLE",
        # Rehearsal (7a-2): `train.local(cfg, rehearse=...)`.
        "REHEARSAL_TARGET",
        "REHEARSAL_SNAPSHOT",
        "REHEARSAL_UNVERIFIED",
        "REHEARSAL_NO_SITE",
        # Stage 8.1b: a digital job in a rehearsal (rehearsing one is deferred).
        "REHEARSAL_DIGITAL",
        # Stage 8.5: sweeps, `cq.runtime.sweep(train, cfgs, boxes=k)`.
        "SWEEP_SIZE",
        "SWEEP_BOXES",
        "SWEEP_TARGET",
        "SWEEP_SESSION",
        "SWEEP_CHANGED",
    }
)
"""The codes the runtime raises: 7a-1's, the remote runtime's (7b), rehearsal's (7a-2) and
sweeps' (8.5)."""

RESERVED: frozenset[str] = frozenset()
"""Codes named before anything raises them: none now."""


class RefusedError(CosmiqError):
    """A request the runtime refuses, by name: `code` (one of `CODES`) and `detail`."""

    def __init__(self, code: str, detail: str) -> None:
        if code not in CODES and code not in RESERVED:
            raise ValueError(f"not a runtime refusal code: {code!r}")
        super().__init__(f"[{code}] {detail}")
        self.code = code
        self.detail = detail
