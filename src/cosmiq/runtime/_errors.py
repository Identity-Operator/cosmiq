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
        "SECRETS_MODULE",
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
    }
)
"""The codes 7a-1 raises."""

RESERVED = frozenset(
    {
        "PLAN_LIMIT",
        "SESSION_TOO_SHORT",
        "LINEAGE_BUSY",
        "CODE_MISMATCH",
        "QUOTA",
        "REHEARSAL_UNVERIFIED",
    }
)
"""Named for the remote runtime and rehearsal (7a-2, 7b); nothing raises them yet."""


class RefusedError(CosmiqError):
    """A request the runtime refuses, by name: `code` (one of `CODES`) and `detail`."""

    def __init__(self, code: str, detail: str) -> None:
        if code not in CODES and code not in RESERVED:
            raise ValueError(f"not a runtime refusal code: {code!r}")
        super().__init__(f"[{code}] {detail}")
        self.code = code
        self.detail = detail
