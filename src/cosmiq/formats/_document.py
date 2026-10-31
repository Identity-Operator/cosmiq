"""ScheduleData to and from the `cosmiq.schedule/1` document."""

from typing import Any

import numpy as np

from cosmiq._errors import FormatError
from cosmiq._structure import validate
from cosmiq._wire import CHANNEL_ORDER, ChannelData, ChannelName, ScheduleData
from cosmiq.conventions import CONVENTIONS
from cosmiq.formats import _canonical
from cosmiq.formats._models import MAX_ROW_VALUES, SCHEDULE_FORMAT, Jacobian, ScheduleDocument

SlotIndex = list[tuple[ChannelName, int]]


def slot_index(data: ScheduleData) -> SlotIndex:
    """(channel, value index) of every slot, in wire order."""
    return [
        (name, k)
        for name in CHANNEL_ORDER
        if name in data.channels
        for k, free in enumerate(data.channels[name].free)
        if free
    ]


def bundled_version(device_id: str) -> str | None:
    """The capabilities version of the bundled device `device_id`, or None if it isn't one."""
    from cosmiq.devices._registry import available, cached

    return cached(device_id).device.capabilities_version if device_id in available() else None


def _device(data: ScheduleData) -> dict[str, Any] | None:
    """The device section: the schedule's own capabilities version (a loaded document's), or
    else the bundled device's (N-8)."""
    if data.device is None:
        return None
    version = data.capabilities_version
    if version is None:
        version = bundled_version(data.device)
    return {"id": data.device, "capabilities_version": version}


def skeleton(data: ScheduleData) -> dict[str, Any]:
    """The skeleton as plain JSON values (see _models.Skeleton), after the structural checks
    (cosmiq._structure: what `loads` checks too)."""
    data = validate(data)
    channels = []
    for name in CHANNEL_ORDER:
        if name not in data.channels:
            continue
        channel = data.channels[name]
        fixed: list[float | None] = []
        for k, free in enumerate(channel.free):
            column = channel.values[:, k]
            if free:
                fixed.append(None)
            elif (column == column[0]).all():
                fixed.append(float(column[0]))
            else:
                raise FormatError(f"{name}.v[{k}] is fixed (not free) but differs between rows")
        channels.append(
            {
                "name": name,
                "kind": channel.kind,
                "times": [float(t) for t in channel.times],
                "values": fixed,
            }
        )
    return {
        "conventions": CONVENTIONS.version,
        "register": {
            "positions": data.positions.tolist(),
            "labels": list(data.labels),
        },
        "device": _device(data),
        "channels": channels,
        "local_weights": None if data.local_weights is None else data.local_weights.tolist(),
        "slots": [f"{name}.v[{k}]" for name, k in slot_index(data)],
    }


def rows(data: ScheduleData) -> list[list[float]]:
    index = slot_index(data)
    columns = [np.asarray(data.channels[name].values, dtype=np.float64)[:, k] for name, k in index]
    if not columns:
        return [[] for _ in range(data.batch_size)]
    table: list[list[float]] = np.stack(columns, axis=1).tolist()
    return table


def document(data: ScheduleData, jacobian: dict[str, Any] | None = None) -> dict[str, Any]:
    """The full document as plain JSON values, validated against the model."""
    shape = skeleton(data)
    doc = {
        "format": SCHEDULE_FORMAT,
        "skeleton": shape,
        "rows": rows(data),
        "jacobian": jacobian,
        "digest": _canonical.sha256(shape),
    }
    try:
        _canonical.encode(doc)  # ValueError for NaN or inf
        ScheduleDocument.model_validate(doc)
    except ValueError as error:
        raise FormatError(f"this schedule can't be written as {SCHEDULE_FORMAT}: {error}") from None
    return doc


def from_document(doc: ScheduleDocument) -> ScheduleData:
    """Back to ScheduleData, with every cross-field rule the model can't express and the
    structural checks a Schedule keeps (cosmiq._structure: RD, RF, RT, R15, R16, labels,
    distinct atoms). Device limits are left to cosmiq.devices.check."""
    shape = doc.skeleton
    if shape.conventions != CONVENTIONS.version:
        raise FormatError(
            f"conventions {shape.conventions!r}, but this cosmiq reads {CONVENTIONS.version!r}"
        )
    names = [c.name for c in shape.channels]
    if names != [name for name in CHANNEL_ORDER if name in names]:
        raise FormatError(f"channels must appear once each, in the order {CHANNEL_ORDER}")
    if (shape.local_weights is not None) != ("local_detuning" in names):
        raise FormatError("local_weights is present exactly when local_detuning is")
    expected_slots = [
        f"{c.name}.v[{k}]" for c in shape.channels for k, v in enumerate(c.values) if v is None
    ]
    if shape.slots != expected_slots:
        raise FormatError("the slot table must list the null values in channel and index order")
    if len(shape.register_.positions) != len(shape.register_.labels):
        raise FormatError("the register needs one label per position")
    width = len(shape.slots)
    if any(len(row) != width for row in doc.rows):
        raise FormatError(f"every row must have {width} values, one per slot")
    if len(doc.rows) * width > MAX_ROW_VALUES:
        raise FormatError(f"rows x slots is above the limit of {MAX_ROW_VALUES}")
    if doc.digest != _canonical.sha256(shape.model_dump(mode="json", by_alias=True)):
        raise FormatError("the digest doesn't match the skeleton")
    if doc.jacobian is not None:
        _check_jacobian(doc.jacobian, len(doc.rows), width)
    device = shape.device
    if device is not None and device.capabilities_version is None:
        local = bundled_version(device.id)
        if local is not None:
            raise FormatError(
                f"the document names the bundled device {device.id!r} without its "
                f"capabilities_version, so the limits it was checked against are unknown; "
                f"fix: add the version it was written for (this cosmiq's is {local!r})"
            )

    table = np.asarray(doc.rows, dtype=np.float64).reshape(len(doc.rows), width)
    channels: dict[ChannelName, ChannelData] = {}
    column = 0
    for channel in shape.channels:
        values = np.empty((len(doc.rows), len(channel.values)), dtype=np.float64)
        for k, value in enumerate(channel.values):
            if value is None:
                values[:, k] = table[:, column]
                column += 1
            else:
                values[:, k] = value
        free = tuple(value is None for value in channel.values)
        channels[channel.name] = ChannelData(
            channel.name, channel.kind, tuple(channel.times), values, free
        )
    data = ScheduleData(
        positions=np.asarray(shape.register_.positions, dtype=np.float64),
        labels=tuple(shape.register_.labels),
        channels=channels,
        local_weights=None
        if shape.local_weights is None
        else np.asarray(shape.local_weights, dtype=np.float64),
        device=None if device is None else device.id,
        batch_size=len(doc.rows),
        capabilities_version=None if device is None else device.capabilities_version,
    )
    validate(data)
    return data


def _check_jacobian(jacobian: Jacobian, batch: int, width: int) -> None:
    """The shapes, and no entry given twice: a parameter name, or a (slot, parameter) pair in
    one sparse matrix, would be ambiguous."""
    count = len(jacobian.parameters)
    if len(set(jacobian.parameters)) != count:
        raise FormatError("a Jacobian parameter is named twice")
    if jacobian.affine:
        if jacobian.matrix is None or jacobian.intercept is None or jacobian.values is None:
            raise FormatError("an affine Jacobian needs matrix, intercept and values")
        if jacobian.per_row is not None:
            raise FormatError("an affine Jacobian has one matrix, not per_row")
        if len(jacobian.intercept) != width or len(jacobian.values) != count:
            raise FormatError("the intercept needs one value per slot, values one per parameter")
        matrices = [jacobian.matrix]
    else:
        if jacobian.per_row is None or jacobian.matrix is not None:
            raise FormatError("a non-affine Jacobian has per_row matrices only")
        if len(jacobian.per_row) != batch:
            raise FormatError("per_row needs one matrix per row")
        matrices = jacobian.per_row
    for matrix in matrices:
        sizes = {len(matrix.rows), len(matrix.columns), len(matrix.values)}
        if len(sizes) != 1:
            raise FormatError("a sparse matrix needs as many rows, columns and values")
        if any(r >= width for r in matrix.rows) or any(c >= count for c in matrix.columns):
            raise FormatError("a sparse matrix entry is outside [n_slots x n_parameters]")
        cells = np.asarray(matrix.rows, dtype=np.int64) * count + np.asarray(matrix.columns)
        if np.unique(cells).size != cells.size:
            raise FormatError("a sparse matrix gives one (slot, parameter) entry twice")
