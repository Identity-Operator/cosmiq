"""E1: docs/quickstart.md runs as written, in a fresh interpreter, and its first example fits
in 25 lines on the 4 ns grid."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

QUICKSTART = Path(__file__).resolve().parent.parent / "docs" / "quickstart.md"


def python_blocks() -> list[str]:
    return re.findall(r"```python\n(.*?)```", QUICKSTART.read_text(encoding="utf-8"), re.S)


def test_the_first_example_fits_in_25_lines_on_the_4_ns_grid() -> None:
    first = python_blocks()[0]
    assert len(first.strip().splitlines()) <= 25
    (times,) = re.findall(r"t = (\[.*\])", first)
    for t in eval(times, {"us": 1.0}):  # noqa: S307 (our own document)
        assert round(t / 0.004) * 0.004 == pytest.approx(t, abs=1e-12)


def test_the_quickstart_runs(tmp_path: Path) -> None:
    code = "\n".join(python_blocks())
    result = subprocess.run(  # noqa: S603 (our own interpreter and document)
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    (table,) = re.findall(r"```text\n(.*?)```", QUICKSTART.read_text(encoding="utf-8"), re.S)
    assert result.stdout.startswith(table)  # the printed schedule, exactly as documented
    assert "('omega',)" in result.stdout
    assert "15.079\n" in result.stdout
