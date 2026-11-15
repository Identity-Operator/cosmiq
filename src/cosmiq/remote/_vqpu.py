"""The virtual QPU on the client (Stage 5 contracts §A7): its targets' status, its jobs, and the
site's signed receipts.

- **A vQPU session** (`cq.remote.session("vqpu:cosmiq-ref-1")`) starts nothing: its runs take
  `shots` and `clock` only, since the box owns every option that changes the physics (gaps/C
  §5.10). Anything else is refused before it's sent (`vqpu_arguments`).
- **`GET /v1/targets`** lists each target's status, queue, next window, calibration, shot clock,
  emulated-atom cap and signing keys (`TargetStatus`).
- **A receipt** is the site's signed statement beside a vQPU job's result: an ed25519 signature
  over the RFC 8785 canonical JSON of `{"domain": "cosmiq.vqpu-receipt/1", ...}`. It proves that
  the site accepted this result for this job from one of its pool boxes, not the computation
  itself (pool boxes run on third-party hosts). `verify` checks it with the optional
  `cosmiq[verify]` extra (`cryptography`).
"""

import base64
import binascii
import hashlib
import importlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any

from cosmiq._errors import FormatError
from cosmiq._version import __version__
from cosmiq._wire import ScheduleData
from cosmiq.formats import _canonical, _document, _jobs
from cosmiq.remote._errors import RemoteError

DOMAIN = "cosmiq.vqpu-receipt/1"
"""The receipt's domain: what its signature is for."""
RECEIPT_FIELDS = (
    "domain",
    "key_id",
    "job_id",
    "target",
    "device_id",
    "capabilities_version",
    "calibration_id",
    "emulator",
    "job_digest",
    "result_digest",
    "queued_at",
    "started_at",
    "released_at",
    "projected_seconds",
    "clock",
)
CLOCKS = ("fast", "realistic")
MAX_SECONDS = _jobs.VQPU_MAX_SECONDS
"""A vQPU job's `limits.max_seconds`: the site's cap on one (contracts §A9)."""
HONESTY = (
    "the virtual QPU behaves like hardware and owns its physics (gaps/C §5.10): a run takes "
    "shots= and clock= only"
)


@dataclass(frozen=True)
class TargetStatus:
    """A vQPU target as `GET /v1/targets` lists it. `status` is `online`, `calibrating`,
    `maintenance` or `offline`; `next_window` is a maintenance window's (start, end), ISO 8601
    UTC; `keys` are the site's receipt-signing keys, each `{"key_id", "public_key"` (base64 of
    32 raw ed25519 bytes)`, "valid_from", "valid_until"}`, for `verify`."""

    id: str
    status: str
    queue_depth: int
    next_window: tuple[str, str] | None
    calibration_id: str | None
    shot_rate_hz: float
    job_overhead_s: float
    max_atoms: int
    keys: tuple[Mapping[str, Any], ...]

    @classmethod
    def _from_view(cls, view: Mapping[str, Any]) -> "TargetStatus":
        """The entry, checked strictly (types, the status's values, finite numbers, bounded
        integers): RemoteError("bad_response") otherwise."""
        window = view.get("next_window")
        if window is not None and not (
            isinstance(window, Mapping) and _text(window.get("start")) and _text(window.get("end"))
        ):
            raise _malformed("next_window")
        keys = view.get("keys", [])
        if keys is None:
            keys = []
        if not isinstance(keys, list) or not all(_key_entry(key) for key in keys):
            raise _malformed("keys")
        if view.get("status") not in STATUSES:
            raise _malformed("status")
        calibration = view.get("calibration_id")
        if calibration is not None and not _text(calibration):
            raise _malformed("calibration_id")
        if not _text(view.get("id")):
            raise _malformed("id")
        return cls(
            id=str(view["id"]),
            status=str(view["status"]),
            queue_depth=_count(view, "queue_depth", 0),
            next_window=None if window is None else (str(window["start"]), str(window["end"])),
            calibration_id=None if calibration is None else str(calibration),
            shot_rate_hz=_rate(view, "shot_rate_hz"),
            job_overhead_s=_rate(view, "job_overhead_s"),
            max_atoms=_count(view, "max_atoms", 1),
            keys=tuple(MappingProxyType(dict(key)) for key in keys),
        )


STATUSES = ("online", "calibrating", "maintenance", "offline")
"""A target's statuses (contracts §A7)."""
MAX_COUNT = 2**53


def _malformed(field: str) -> RemoteError:
    return RemoteError(f"the site's /v1/targets entry has a malformed {field}", code="bad_response")


def _text(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 1024


def _key_entry(key: object) -> bool:
    if not isinstance(key, Mapping):
        return False
    until = key.get("valid_until")
    return all(_text(key.get(name)) for name in ("key_id", "public_key", "valid_from")) and (
        until is None or _text(until)
    )


def _count(view: Mapping[str, Any], field: str, least: int) -> int:
    value = view.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= MAX_COUNT:
        raise _malformed(field)
    return value


def _rate(view: Mapping[str, Any], field: str) -> float:
    value = view.get(field)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _malformed(field)
    number = float(value)
    if not (math.isfinite(number) and number >= 0):
        raise _malformed(field)
    return number


def target_entry(answer: object, target: str) -> TargetStatus:
    """The entry of `target` in a `GET /v1/targets` answer (RemoteError("bad_response") when
    the answer isn't one, or doesn't list it)."""
    targets = answer.get("targets") if isinstance(answer, Mapping) else None
    if not isinstance(targets, list):
        raise RemoteError("the site's /v1/targets answer has no target list", code="bad_response")
    for entry in targets:
        if isinstance(entry, Mapping) and entry.get("id") == target:
            return TargetStatus._from_view(entry)
    raise RemoteError(f"the site doesn't list {target} in /v1/targets", code="bad_response")


def vqpu_arguments(arguments: Mapping[str, Any], session_emulator: object) -> tuple[int, str]:
    """A vQPU run's (shots, clock), refusing everything else before it's sent: observables,
    gradients, `initial`, `keep_state`, `noise`, `trajectories`, `dt`, `spec`, `emulator` and
    `seed`. `cq.gradients.estimate` may pass the session's own emulator and no gradient."""
    for name in ("observables", "seed", "noise", "trajectories", "dt", "spec", "initial"):
        value = arguments.get(name)
        empty = name == "observables" and isinstance(value, list | tuple) and not value
        if value is not None and not empty:
            raise FormatError(f"{name}= isn't taken by a vQPU run: {HONESTY}")
    if arguments.get("keep_state", False) is not False:
        raise FormatError(f"keep_state= isn't taken by a vQPU run: {HONESTY}")
    if arguments.get("gradient", "auto") not in ("auto", "none"):
        raise FormatError(f"gradient= isn't taken by a vQPU run (shots only): {HONESTY}")
    emulator = arguments.get("emulator")
    if emulator is not None and emulator is not session_emulator:
        raise FormatError(f"emulator= isn't taken by a vQPU run: {HONESTY}")
    shots = arguments.get("shots")
    if (
        isinstance(shots, bool)
        or not isinstance(shots, int)
        or not 1 <= shots <= (_jobs.MAX_VQPU_SHOTS)
    ):
        raise FormatError(
            f"a vQPU run needs shots=, a whole number from 1 to {_jobs.MAX_VQPU_SHOTS} per row "
            f"(each shot its own trajectory), not {shots!r}"
        )
    clock = arguments.get("clock")
    clock = "fast" if clock is None else clock
    if clock not in CLOCKS:
        raise FormatError(f"clock is 'fast' or 'realistic', not {clock!r}")
    return shots, clock


def vqpu_job(
    data: ScheduleData,
    *,
    target: str,
    shots: int,
    clock: str,
    groups: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """A vQPU `cosmiq.job/1` (contracts §A5): the schedule, null seeds, the box's fixed
    emulator and run, and the clock."""
    device = target.removeprefix("vqpu:")
    if data.device != device:
        raise FormatError(
            f"this schedule targets {data.device!r}, but the session is {target}; fix: target "
            f"the program at {device!r} (program.to_target), which rounds and checks it"
        )
    return {
        "format": _jobs.JOB_FORMAT,
        "client": {"cosmiq": __version__, "frontend": "cosmiq"},
        "target": target,
        "session_id": None,
        "payload": {"schedule": _document.document(data)},
        "spec": None,
        "groups": [{"start": start, "stop": stop, "seed": None} for start, stop in groups],
        "observables": [],
        "shots": shots,
        "emulator": dict(_jobs.VQPU_EMULATOR),
        "run": dict(_jobs.VQPU_RUN),
        "gradient": None,
        "limits": {"max_seconds": MAX_SECONDS},
        "metadata": {},
        "vqpu": {"clock": clock},
    }


# --- receipts ---------------------------------------------------------------------------------


def verify(
    view: Mapping[str, Any],
    keys: Sequence[Mapping[str, Any]] | TargetStatus,
    *,
    job: Mapping[str, Any] | str | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """The receipt of a vQPU job's view (`GET /v1/jobs/{id}`), checked, in order: its domain;
    that it names this job (its `job_id` is the view's `id`, and `job_id` when given) and, given
    the `job` sent, that job's target; that its `key_id` is one of `keys` (a target's
    `TargetStatus.keys`, or the list itself) and valid at its `released_at`; the ed25519
    signature over its canonical JSON (needs `cosmiq[verify]`: an ImportError naming it
    otherwise); that its `result_digest` is the view's result's; for a digital job (Stage 8.1b:
    the `job` sent is digital, or the result's `vqpu` block names a `profile_version`), that it
    names the result's `profile_version`; and, given the `job` (its document or
    canonical text), that its `job_digest` is that job's. Returns the receipt; any
    failure, on any input, raises RemoteError("bad_receipt")."""
    try:
        return _verify(view, keys, job, job_id)
    except (
        AttributeError,
        KeyError,
        LookupError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
    ) as error:
        # UnicodeError and binascii.Error are ValueErrors: whatever a hostile view holds.
        raise _bad(f"the receipt or its view is malformed ({type(error).__name__})") from None


def _verify(
    view: Mapping[str, Any],
    keys: Sequence[Mapping[str, Any]] | TargetStatus,
    job: Mapping[str, Any] | str | None,
    job_id: str | None,
) -> dict[str, Any]:
    receipt = view.get("receipt")
    if not isinstance(receipt, Mapping):
        raise _bad("the job view has no receipt (only a vQPU job's has one)")
    receipt = dict(receipt)
    if receipt.get("domain") != DOMAIN:
        raise _bad(f"the receipt's domain isn't {DOMAIN!r}")
    missing = [name for name in RECEIPT_FIELDS if name not in receipt]
    if missing:
        raise _bad(f"the receipt has no {missing[0]}")
    if receipt["job_id"] != view.get("id") or (job_id is not None and receipt["job_id"] != job_id):
        raise _bad("the receipt names another job: it isn't this job's")
    sent = None if job is None else (json.loads(job) if isinstance(job, str) else dict(job))
    if sent is not None and receipt["target"] != sent.get("target"):
        raise _bad("the receipt names another target than the job sent")
    listed = keys.keys if isinstance(keys, TargetStatus) else keys
    key = next(
        (k for k in listed if isinstance(k, Mapping) and k.get("key_id") == receipt["key_id"]),
        None,
    )
    if key is None:
        raise _bad(f"the receipt's key {str(receipt['key_id'])[:64]!r} isn't among the site's keys")
    released = _instant(receipt["released_at"], "released_at")
    since = _instant(key.get("valid_from"), "the key's valid_from")
    until = key.get("valid_until")
    if released < since or (until is not None and released >= _instant(until, "valid_until")):
        raise _bad(
            f"the key {str(receipt['key_id'])[:64]!r} wasn't valid when the result was released"
        )
    _signature(receipt, view.get("signature"), key.get("public_key"))
    result = view.get("result")
    if not isinstance(result, Mapping) or _canonical.sha256(
        dict(result), signed=True
    ) != receipt.get("result_digest"):
        raise _bad("the receipt's result_digest isn't the digest of the view's result")
    payload = None if sent is None else sent.get("payload")
    block = result.get("vqpu")
    ran = block.get("profile_version") if isinstance(block, Mapping) else None
    # Stage 8.1b (B5): a digital job's profile. Without the job, a result that names a profile
    # marks the job digital too (8.1b audit m1).
    digital = (isinstance(payload, Mapping) and "digital" in payload) or ran is not None
    named = isinstance(ran, str) and receipt.get("profile_version") == ran
    if (digital or "profile_version" in receipt) and not named:
        raise _bad("a digital job's receipt names the profile_version its result ran")
    if job is not None:
        text = job if isinstance(job, str) else _canonical.encode(dict(job), signed=True)
        digest = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
        if receipt.get("job_digest") != digest:
            raise _bad("the receipt's job_digest isn't the digest of the job sent")
    return receipt


def _signature(receipt: Mapping[str, Any], signature: object, public_key: object) -> None:
    try:
        ed25519 = importlib.import_module("cryptography.hazmat.primitives.asymmetric.ed25519")
        exceptions = importlib.import_module("cryptography.exceptions")
    except ImportError:
        raise ImportError(
            "checking a receipt's signature needs the cosmiq[verify] extra (cryptography): "
            "pip install 'cosmiq[verify]'"
        ) from None
    try:
        raw = base64.b64decode(str(public_key), validate=True)
        signed = base64.b64decode(str(signature), validate=True)
        key = ed25519.Ed25519PublicKey.from_public_bytes(raw)
    except (binascii.Error, ValueError):
        raise _bad("the receipt's signature or the site's key isn't base64 ed25519") from None
    data = _canonical.encode(dict(receipt), signed=True).encode("utf-8")
    try:
        key.verify(signed, data)
    except exceptions.InvalidSignature:
        raise _bad("the receipt's signature doesn't verify with the site's key") from None


def _instant(value: object, name: str) -> datetime:
    """An ISO 8601 time with a zone (a trailing Z included), as an aware datetime."""
    try:
        found = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        raise _bad(f"the receipt's {name} isn't an ISO 8601 time") from None
    if found.utcoffset() is None:
        raise _bad(f"the receipt's {name} has no time zone")
    return found.astimezone(UTC)


def _bad(message: str) -> RemoteError:
    return RemoteError(message, code="bad_receipt")
