"""Canonical JSON, the bytes cosmiq's digests are computed over.

The encoding follows RFC 8785 (JSON Canonicalization Scheme): object keys sorted by their
UTF-16 code units (as JavaScript sorts strings), no insignificant whitespace, strings escaped as
JSON.stringify does, and numbers written the way ECMAScript writes them (shortest round-trip
digits; 1e-06 is "0.000001", 1.0 is "1"). So a JavaScript server (the job API is Next.js) gets
the same bytes and the same digest. Integers are written as integers, which is ECMAScript's
form within ±2^53; every float is finite (NaN and inf are not JSON).

`signed=True`, for what is signed or digested across the client and the site (a vQPU receipt,
the result and the job it names): an integer beyond ±2^53, which a JavaScript number can't hold
exactly, and a string that isn't valid Unicode (a lone surrogate) are refused (ValueError).
"""

import hashlib
import json
from decimal import Decimal
from typing import Any


def number(value: float) -> str:
    """An ECMAScript Number::toString of a finite float."""
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{value} is not a JSON number")
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    _, digit_tuple, exponent = Decimal(repr(abs(value))).as_tuple()
    digits = "".join(map(str, digit_tuple)).rstrip("0")
    exponent = int(exponent) + len("".join(map(str, digit_tuple))) - len(digits)
    k = len(digits)
    n = k + exponent  # the value is 0.digits * 10**n
    if k <= n <= 21:
        text = digits + "0" * (n - k)
    elif 0 < n <= 21:
        text = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        text = f"0.{'0' * -n}{digits}"
    else:
        mantissa = digits[0] + (f".{digits[1:]}" if k > 1 else "")
        text = f"{mantissa}e{'+' if n - 1 >= 0 else '-'}{abs(n - 1)}"
    return sign + text


SAFE_INTEGER = 2**53
"""An integer beyond ±this isn't a JavaScript number exactly: refused when `signed`."""


def encode(value: Any, indent: int | None = None, *, signed: bool = False) -> str:
    """Canonical JSON (or, with `indent`, the same tokens pretty-printed). `signed`: the
    stricter rules of the module docstring."""
    return _encode(value, indent, 0, signed)


def _key(text: str) -> bytes:
    """RFC 8785's order: by UTF-16 code units (big-endian bytes sort the same way)."""
    return text.encode("utf-16-be", "surrogatepass")


def _encode(value: Any, indent: int | None, depth: int, signed: bool = False) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        if signed and abs(value) > SAFE_INTEGER:
            raise ValueError(f"the integer {value} is beyond ±2^53, which JavaScript can't hold")
        return str(value)
    if isinstance(value, float):
        return number(value)
    if isinstance(value, str):
        if signed:
            value.encode("utf-8")  # a lone surrogate isn't Unicode: UnicodeEncodeError
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        items = [
            f"{_encode(key, None, 0, signed)}:{_space(indent)}"
            f"{_encode(value[key], indent, depth + 1, signed)}"
            for key in sorted(value, key=_key)
        ]
        return _wrap("{", "}", items, indent, depth)
    if isinstance(value, list | tuple):
        items = [_encode(item, indent, depth + 1, signed) for item in value]
        return _wrap("[", "]", items, indent, depth)
    raise TypeError(f"can't encode {type(value).__name__} as JSON")


def _space(indent: int | None) -> str:
    return "" if indent is None else " "


def _wrap(open_: str, close: str, items: list[str], indent: int | None, depth: int) -> str:
    if indent is None or not items:
        return open_ + ",".join(items) + close
    inner = "\n" + " " * (indent * (depth + 1))
    outer = "\n" + " " * (indent * depth)
    return open_ + inner + f",{inner}".join(items) + outer + close


def sha256(value: Any, *, signed: bool = False) -> str:
    """The digest of the canonical encoding, as "sha256:<hex>"."""
    return "sha256:" + hashlib.sha256(encode(value, signed=signed).encode("utf-8")).hexdigest()
