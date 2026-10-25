"""Fails unless every file in the package is 100% covered, line and branch.

The overall `fail_under = 100` in pyproject.toml already catches a gap somewhere. This
names the files, so a gap in one module can't hide behind the others.

    pytest --cov --cov-report=json && python -m tools.check_coverage coverage.json
"""

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path


def uncovered(report: Mapping[str, object]) -> list[str]:
    """Every file under 100%, as "path: percent (missing lines)"."""
    files = report.get("files", {})
    if not isinstance(files, dict):
        raise ValueError("not a coverage.py JSON report: 'files' is not an object")
    gaps = []
    for path, data in sorted(files.items()):
        percent = float(data["summary"]["percent_covered"])
        if percent < 100.0:
            missing = data.get("missing_lines", [])
            gaps.append(f"{path}: {percent:.1f}% (missing lines {missing})")
    return gaps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="coverage.json from coverage json")
    args = parser.parse_args(argv)
    gaps = uncovered(json.loads(args.report.read_text(encoding="utf-8")))
    for gap in gaps:
        print(gap, file=sys.stderr)
    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main())
