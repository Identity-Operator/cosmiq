"""The client's errors: `RemoteError` for everything the site or the box refused, except a
device-check refusal, which is cosmiq's own `ConstraintError` (docs/remote.md).

Neither ever holds the API key: messages come from the server's user-facing text or from
cosmiq's own, and requests aren't attached."""

from cosmiq._errors import CosmiqError


class RemoteError(CosmiqError):
    """A remote request or job that failed.

    - `code`: the server's code: a job's (`invalid_job`, `run_error`, `timeout`, ...; the remote
      protocol reference lists them all) or an HTTP error's (`NO_SESSION`, `RATE_LIMITED`,
      ...), or the client's own (`network`, `tls`, `bad_response`, `session_failed`,
      `cancelled`, `expired`, ...);
    - `job_id`: the job's id, when a job failed;
    - `status`: the job's status ("failed", "cancelled", "expired") when a job failed, the
      HTTP status for a refused request, else None.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        job_id: str | None = None,
        status: int | str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.job_id = job_id
        self.status = status

    def __str__(self) -> str:
        where = f", job {self.job_id}" if self.job_id else ""
        return f"{self.message} ({self.code}{where})"
