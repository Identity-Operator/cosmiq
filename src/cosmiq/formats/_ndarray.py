"""The `ndarray` encoding of large numeric outputs (Stage 4 contracts §0):

    {"dtype": "f8" | "u1", "shape": [...], "b64": "<base64 of the raw buffer>"}

The buffer is the array's values in C order, little-endian, so any reader (Node's `Buffer`,
NumPy's `frombuffer`) gets them back exactly, NaN included, which JSON numbers can't hold.
"""

import base64
import binascii
import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from cosmiq._errors import FormatError

DType = Literal["f8", "u1"]
DTYPES: dict[str, np.dtype[Any]] = {"f8": np.dtype("<f8"), "u1": np.dtype("u1")}


def encode(array: npt.ArrayLike, dtype: DType) -> dict[str, Any]:
    """`array` as an ndarray object of `dtype` ("f8": float64, "u1": uint8). A 0-d array keeps
    its shape, [] (`np.ascontiguousarray` would make it [1])."""
    values = np.asarray(array, dtype=DTYPES[dtype])
    return {
        "dtype": dtype,
        "shape": [int(size) for size in values.shape],
        "b64": base64.b64encode(values.tobytes(order="C")).decode("ascii"),
    }


def raw(obj: Mapping[str, Any]) -> bytes:
    """The decoded buffer, checked: valid base64, and exactly the bytes the shape needs."""
    dtype = DTYPES[obj["dtype"]]
    shape = [int(size) for size in obj["shape"]]
    try:
        data = base64.b64decode(obj["b64"], validate=True)
    except (binascii.Error, ValueError):
        raise FormatError("an ndarray's b64 isn't valid base64") from None
    expected = math.prod(shape) * dtype.itemsize
    if len(data) != expected:
        raise FormatError(
            f"an ndarray of shape {shape} and dtype {obj['dtype']} needs {expected} bytes, "
            f"its b64 holds {len(data)}"
        )
    return data


def decode(obj: Mapping[str, Any]) -> npt.NDArray[Any]:
    """The array, in native byte order and writable."""
    dtype = DTYPES[obj["dtype"]]
    shape = tuple(int(size) for size in obj["shape"])
    values = np.frombuffer(raw(obj), dtype=dtype).reshape(shape)
    return values.astype(dtype.newbyteorder("="), copy=True)
