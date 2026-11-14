"""The fake site for digital vQPU jobs (Stage 8.1b): `_fake.FakeSite`, wrapped without editing it.

- `DigitalSite.digital_enabled` is the site's `SDK_VQPU_DIGITAL_ENABLED`: while it's off, a
  digital vQPU job's POST answers 400 `VQPU_DIGITAL_DISABLED` before anything is created, as
  validateDigital.ts does.
- A digital job's receipt also signs the result's `profile_version`, as the site's receipt.ts
  does for digital jobs only (B5); an analog receipt is `_fake.receipt`'s, unchanged.
- `posted()` lists the digital jobs as they were sent, in order (B1).
"""

import base64
import json
from typing import Any

from cosmiq.formats import _canonical

from ._fake import FakeSite, _error

DISABLED = "Digital jobs on the virtual QPU are switched off on this site."


def is_digital(body: object) -> bool:
    payload = body.get("payload") if isinstance(body, dict) else None
    return isinstance(payload, dict) and "digital" in payload


class DigitalSite(FakeSite):
    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.digital_enabled = True
        site = self
        base: Any = self.server.RequestHandlerClass

        class Handler(base):  # type: ignore[misc, valid-type]
            def _create_job(self, raw: bytes) -> tuple[int, dict[str, Any], Any]:
                if not site.digital_enabled and is_digital(json.loads(raw)):
                    found = _error("VQPU_DIGITAL_DISABLED", DISABLED, {"field": "payload.digital"})
                    return 400, found, None
                created: tuple[int, dict[str, Any], Any] = super()._create_job(raw)
                return created

        self.server.RequestHandlerClass = Handler

    def posted(self) -> list[dict[str, Any]]:
        """The digital jobs' bodies, in the order they were created."""
        with self.condition:
            return [j["_body"] for j in self.jobs.values() if is_digital(j["_body"])]

    def _execute(self, job: dict[str, Any]) -> None:
        with self.condition:  # re-entrant: the receipt is re-signed before anyone reads the job
            super()._execute(job)
            if job.get("receipt") is None or not is_digital(job["_body"]):
                return
            written = dict(job["receipt"])
            written["profile_version"] = job["result"]["vqpu"]["profile_version"]
            signed = self.signer[1].sign(_canonical.encode(written).encode("utf-8"))
            job["receipt"], job["signature"] = written, base64.b64encode(signed).decode()
