"""Blocks removing a public name that was not deprecated first (CONTRIBUTING.md).

Compares api/public_api.txt at a base git ref with the working tree. Every removed name
must have a line in api/deprecated.txt:

    cosmiq.module.name since=0.3.0 removal=0.5.0

with `since` older than the version being built and `removal` no newer than it. That is,
the name was deprecated in an earlier release, and its removal date has come.

    python -m tools.check_api_removals origin/main
"""

import argparse
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass

from tools.api_snapshot import SNAPSHOT, read_snapshot

ROOT = SNAPSHOT.parent.parent
DEPRECATED = ROOT / "api" / "deprecated.txt"
_ENTRY = re.compile(r"^(?P<name>\S+)\s+since=(?P<since>\S+)\s+removal=(?P<removal>\S+)$")


@dataclass(frozen=True)
class Deprecation:
    name: str
    since: str
    removal: str


def release(version: str) -> tuple[int, int, int]:
    """(major, minor, patch) of a version string, ignoring any .devN/rcN suffix."""
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", version)
    if not match:
        raise ValueError(f"not a version: {version!r}")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch or 0)


def parse_deprecated(text: str) -> dict[str, Deprecation]:
    """The entries of api/deprecated.txt, keyed by name."""
    entries: dict[str, Deprecation] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENTRY.match(line)
        if not match:
            raise ValueError(f"api/deprecated.txt line {number} is malformed: {raw!r}")
        entries[match["name"]] = Deprecation(match["name"], match["since"], match["removal"])
    return entries


def removal_problems(
    removed: set[str], deprecations: dict[str, Deprecation], current_version: str
) -> list[str]:
    """Why each removed name may not be removed yet; empty when every removal is allowed."""
    current = release(current_version)
    problems = []
    for name in sorted(removed):
        entry = deprecations.get(name)
        if entry is None:
            problems.append(f"{name}: removed without a deprecation in api/deprecated.txt")
        elif release(entry.since) >= current:
            problems.append(f"{name}: deprecated in {entry.since}, not before {current_version}")
        elif release(entry.removal) > current:
            problems.append(f"{name}: scheduled for removal in {entry.removal}, not yet")
    return problems


def snapshot_at(ref: str) -> set[str] | None:
    """The snapshot names at a git ref, or None when the file did not exist there."""
    relative = SNAPSHOT.relative_to(ROOT).as_posix()
    result = subprocess.run(
        ["git", "show", f"{ref}:{relative}"], cwd=ROOT, capture_output=True, text=True
    )
    if result.returncode != 0:
        return None
    return {
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip() and not line.startswith("#")
    }


def project_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as file:
        return str(tomllib.load(file)["project"]["version"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="the git ref to compare against, e.g. origin/main")
    args = parser.parse_args(argv)
    before = snapshot_at(args.base)
    if before is None:
        print(f"No api/public_api.txt at {args.base}: nothing to compare.")
        return 0
    removed = before - set(read_snapshot())
    deprecations = parse_deprecated(DEPRECATED.read_text(encoding="utf-8"))
    problems = removal_problems(removed, deprecations, project_version())
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
