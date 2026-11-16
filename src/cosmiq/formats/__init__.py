r"""Versioned JSON formats (WP7, agent B): `cosmiq.schedule/1` and `cosmiq.device/1` (D24), and
Stage 4's `cosmiq.job/1` and `cosmiq.result/1` (docs/remote.md).

`cosmiq.schedule/1` is a skeleton (register, device, channels with kinds and breakpoint
times, fixed values, a slot table with stable ids such as "amplitude.v[1]") plus `rows`
[B, n_slots] float64, an optional `jacobian`
(:math:`\partial\,\mathrm{slots}/\partial\,\mathrm{parameters}`, sparse per row, or one
shared J with `affine: true` when the writer asks for it), and a sha256 digest of the
canonical skeleton. Slots are the `free` values, in CHANNEL_ORDER then index order.

`cosmiq.job/1` and `cosmiq.result/1` are plain JSON objects (dicts): `dumps` checks one
against its model and writes it canonically, and `loads` returns it checked. A job forbids
unknown fields, a result ignores them (a newer box's result still reads), and each has its
size cap: 1 MiB for a job, 8 MiB for a result.
"""

import json
import warnings
from collections.abc import Mapping
from typing import Any, Literal, cast

import torch

from cosmiq._errors import FormatError
from cosmiq._schedule import Schedule
from cosmiq._wire import ScheduleData
from cosmiq.devices._spec import DeviceSpec
from cosmiq.formats import _canonical, _document, _jacobian, _jobs
from cosmiq.formats._models import (
    DEVICE_FORMAT,
    MAX_DOCUMENT_CHARS,
    SCHEDULE_FORMAT,
    ScheduleDocument,
)

__all__ = ["digest", "dumps", "loads", "schema"]


def dumps(
    obj: Schedule | ScheduleData | DeviceSpec | Mapping[str, Any],
    *,
    jacobian_wrt: Mapping[str, torch.Tensor] | None = None,
    assume_affine: bool = False,
    indent: int | None = None,
) -> str:
    r"""Canonical JSON. With `jacobian_wrt` (a Schedule only, e.g.
    `dict(program.named_parameters())`), adds the Jacobian of the slots with respect to those
    tensors, computed with autograd: one matrix per batch row (`affine: false`), exact at
    these parameter values.

    `assume_affine=True` is your promise that drive() has no value-dependent control flow (no
    `min(w, cap)`, no `if` on a value), so that :math:`\mathrm{slots} = s_0 + J\theta` for every
    :math:`\theta`. Autograd sees one evaluation and can't verify that. cosmiq checks what it can
    see (the graph is affine, :math:`J` and :math:`s_0` are the same in every row, rounding moved no
    free slot), and writes one shared J with `affine: true` only when all of that holds; otherwise
    `affine: false`.

    A mapping is a `cosmiq.job/1` or `cosmiq.result/1` document (by its "format"): checked
    against its model and its size cap (1 MiB, 8 MiB) and written as given, canonically.
    Raises FormatError."""
    if not isinstance(assume_affine, bool):
        raise TypeError(f"assume_affine must be True or False, not {type(assume_affine).__name__}")
    if assume_affine and jacobian_wrt is None:
        raise TypeError("assume_affine applies to a Jacobian: pass jacobian_wrt too")
    if isinstance(obj, DeviceSpec):
        if jacobian_wrt is not None:
            raise TypeError("jacobian_wrt applies to a Schedule, not a DeviceSpec")
        return _canonical.encode(obj.model_dump(mode="json"), indent)
    if isinstance(obj, Mapping):
        if jacobian_wrt is not None:
            raise TypeError("jacobian_wrt applies to a Schedule, not a job or a result")
        return _dump_document(obj, indent)
    if isinstance(obj, Schedule):
        data = obj.to_data()
        section = None
        if jacobian_wrt is not None:
            index = _document.slot_index(data)
            section = _jacobian.jacobian(obj, jacobian_wrt, index, assume_affine=assume_affine)
        return _canonical.encode(_document.document(data, section), indent)
    if isinstance(obj, ScheduleData):
        if jacobian_wrt is not None:
            raise TypeError("jacobian_wrt needs the Schedule (with its autograd graph)")
        return _canonical.encode(_document.document(obj), indent)
    raise TypeError(f"can't write a {type(obj).__name__}; expected a Schedule or a DeviceSpec")


def _dump_document(doc: Mapping[str, Any], indent: int | None) -> str:
    kind = _jobs.kind_of(doc)
    if kind is None:
        raise TypeError(
            f"can't write a {type(doc).__name__}; expected a Schedule or a DeviceSpec, or a "
            f"{_jobs.JOB_FORMAT} or {_jobs.RESULT_FORMAT} document (by its format)"
        )
    plain = dict(doc)
    try:
        text = _canonical.encode(plain)
    except (TypeError, ValueError) as error:
        raise FormatError(f"this document isn't plain JSON: {error}") from None
    _jobs.check_size(len(text.encode("utf-8")), kind)
    if kind == "job":
        _jobs.job(plain)
    else:
        _jobs.result(plain)
    return text if indent is None else _canonical.encode(plain, indent)


def _reject_constant(name: str) -> None:
    raise FormatError(f"{name} is not valid JSON (NaN and infinities aren't allowed)")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise FormatError(f"the key {key!r} appears twice in one object")
        out[key] = value
    return out


def loads(text: str) -> ScheduleData | DeviceSpec | dict[str, Any]:
    """Parse any cosmiq format (by its "format" field). Raises FormatError: unknown fields in
    physics content, NaN or inf, size limits, a digest mismatch, a bundled device named
    without its capabilities version.

    A `cosmiq.job/1` or `cosmiq.result/1` document comes back as the parsed dict, checked
    against its model (a job's unknown field, or a newer version of either, is refused with
    what to upgrade). Its size cap (1 MiB, 8 MiB of UTF-8) is checked before the JSON is
    parsed, from its top-level "format" (`_jobs.sniff`), and again after.

    A schedule keeps the device's `capabilities_version` it was written with
    (`ScheduleData.capabilities_version`), so the digest always survives a round trip, and
    `dumps(loads(text)) == text` for a document written without a Jacobian (which `loads`
    doesn't return) and without indentation. When it names a bundled device whose version
    here differs, `loads` still returns it (a re-check against the limits in force is the
    point of loading it) and warns with a UserWarning: check it again before running it
    (N-8).

    `cosmiq.device/1` documents carry their format as "spec_format" (the DeviceSpec field)."""
    if not isinstance(text, str):
        raise FormatError(f"expected a JSON string, got {type(text).__name__}")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise FormatError(f"the document is longer than {MAX_DOCUMENT_CHARS} characters")
    sniffed = _jobs.sniff(text)
    if sniffed is not None:  # a job's or a result's cap, before the JSON is parsed
        _jobs.check_size(len(text.encode("utf-8")), sniffed)
    doc = _parse(text)
    kind = _jobs.kind_of(doc)
    if kind is not None:
        _jobs.check_size(len(text.encode("utf-8")), kind)
        if kind == "job":
            _jobs.job(doc)
        else:
            _jobs.result(doc)
        return doc
    try:
        if doc.get("format") == SCHEDULE_FORMAT:
            data = _document.from_document(ScheduleDocument.model_validate(doc))
            _warn_on_another_version(data)
            return data
        if doc.get("spec_format") == DEVICE_FORMAT:
            return DeviceSpec.model_validate(doc)
    except ValueError as error:
        if isinstance(error, FormatError):
            raise
        raise FormatError(f"not a valid document: {error}") from None
    found = doc.get("format", doc.get("spec_format"))
    raise FormatError(
        f"unknown format {found!r}; this cosmiq reads {SCHEDULE_FORMAT}, {DEVICE_FORMAT}, "
        f"{_jobs.JOB_FORMAT} and {_jobs.RESULT_FORMAT}"
    )


def _parse(text: str) -> dict[str, Any]:
    """Strict JSON to a dict: no NaN or infinities, no key twice in one object."""
    try:
        doc = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError) as error:
        if isinstance(error, FormatError):
            raise
        raise FormatError(f"not valid JSON: {error}") from None
    if not isinstance(doc, dict):
        raise FormatError("a cosmiq document is a JSON object")
    return cast(dict[str, Any], doc)


def _warn_on_another_version(data: ScheduleData) -> None:
    if data.device is None or data.capabilities_version is None:
        return
    local = _document.bundled_version(data.device)
    if local is not None and local != data.capabilities_version:
        warnings.warn(
            f"this document was written for {data.device}@{data.capabilities_version}, but "
            f"this cosmiq's {data.device} is {local}: its limits may differ; check it again "
            f"before running it (cosmiq.devices.check)",
            UserWarning,
            stacklevel=3,
        )


def schema(kind: Literal["schedule", "device", "job", "result"]) -> dict[str, Any]:
    """The JSON Schema, as committed under schemas/."""
    if kind == "schedule":
        return ScheduleDocument.model_json_schema()
    if kind == "device":
        return DeviceSpec.model_json_schema()
    if kind == "job":
        return _jobs.JobDocument.model_json_schema()
    if kind == "result":
        return _jobs.ResultDocument.model_json_schema()
    raise ValueError(f"kind must be 'schedule', 'device', 'job' or 'result', not {kind!r}")


def digest(obj: Schedule | ScheduleData) -> str:
    """The sha256 of the canonical skeleton, as "sha256:<hex>" (row values don't change it)."""
    data = obj.to_data() if isinstance(obj, Schedule) else obj
    if not isinstance(data, ScheduleData):
        raise TypeError(f"can't digest a {type(obj).__name__}; expected a Schedule")
    return _canonical.sha256(_document.skeleton(data))
