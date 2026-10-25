"""Canonical JSON, the bytes cosmiq's digests are computed over.

The encoding follows RFC 8785 (JSON Canonicalization Scheme): object keys sorted, no
insignificant whitespace, strings escaped as JSON.stringify does, and numbers written the
way ECMAScript writes them (shortest round-trip digits; 1e-06 is "0.000001", 1.0 is "1").
So a JavaScript server (the job API is Next.js) gets the same bytes and the same digest.
Integers are written as integers; every float is finite (NaN and inf are not JSON).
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


def encode(value: Any, indent: int | None = None) -> str:
    """Canonical JSON (or, with `indent`, the same tokens pretty-printed)."""
    return _encode(value, indent, 0)


def _encode(value: Any, indent: int | None, depth: int) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        items = [
            f"{json.dumps(key, ensure_ascii=False)}:{_space(indent)}"
            f"{_encode(value[key], indent, depth + 1)}"
            for key in sorted(value)
        ]
        return _wrap("{", "}", items, indent, depth)
    if isinstance(value, list | tuple):
        return _wrap("[", "]", [_encode(item, indent, depth + 1) for item in value], indent, depth)
    raise TypeError(f"can't encode {type(value).__name__} as JSON")


def _space(indent: int | None) -> str:
    return "" if indent is None else " "


def _wrap(open_: str, close: str, items: list[str], indent: int | None, depth: int) -> str:
    if indent is None or not items:
        return open_ + ",".join(items) + close
    inner = "\n" + " " * (indent * (depth + 1))
    outer = "\n" + " " * (indent * depth)
    return open_ + inner + f",{inner}".join(items) + outer + close


def sha256(value: Any) -> str:
    """The digest of the canonical encoding, as "sha256:<hex>"."""
    return "sha256:" + hashlib.sha256(encode(value).encode("utf-8")).hexdigest()
