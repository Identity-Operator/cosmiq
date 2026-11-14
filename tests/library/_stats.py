"""The exits' statistics, exact: integers and fractions, no normal approximation."""

import json
import os
from fractions import Fraction
from math import comb
from pathlib import Path


def binomial_upper(k: int, n: int, p: Fraction) -> float:
    """P(X >= k) for X ~ Binomial(n, p): exit L3(b)'s one-sided exact p-value."""
    q = 1 - p
    return float(sum(comb(n, i) * p**i * q ** (n - i) for i in range(k, n + 1)))


def fisher_greater(k1: int, n1: int, k2: int, n2: int) -> float:
    """The one-sided Fisher exact p-value that k1/n1 is above k2/n2: P(X >= k1) for X
    hypergeometric (n1 + n2 balls, k1 + k2 of them successes, n1 drawn). Exit L3(a)'s."""
    total, successes = n1 + n2, k1 + k2
    top = min(successes, n1)
    hits = sum(comb(successes, x) * comb(total - successes, n1 - x) for x in range(k1, top + 1))
    return float(Fraction(hits, comb(total, n1)))


def write(name: str, data: object) -> None:
    """Saves an exit's numbers as JSON when COSMIQ_LIBRARY_OUT names a directory."""
    out = os.environ.get("COSMIQ_LIBRARY_OUT")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        text = json.dumps(data, indent=1, sort_keys=True, default=float)
        (Path(out) / f"{name}.json").write_text(text, encoding="utf-8")
