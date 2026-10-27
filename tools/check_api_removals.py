"""Blocks a change that would break users' code, unless it was deprecated first
(CONTRIBUTING.md).

Compares the public API at a base git ref with the code under review, and flags:

- a removed name, member or field;
- a removed parameter;
- a moved positional parameter: a reorder, or a new one before it;
- a new required parameter, or required field: new without a default, or its default dropped;
- a changed kind: of a member (method, property, field, ...), or of a parameter. Widening one
  is fine: positional-only to positional-or-keyword, keyword-only to positional-or-keyword.

Each break needs a line in api/deprecated.txt, keyed by what it breaks:

    cosmiq.module.name since=0.3.0 removal=0.5.0               # a name, member or field
    cosmiq.module.Class.method(arg) since=0.3.0 removal=0.5.0  # one of its parameters

with `since` older than the base ref's version and `removal` no newer than it: the name was
deprecated in an earlier release, and its removal date has come. A key covers what's under it
too: a class its members, a method its parameters; never the bare package, `cosmiq`.

Nothing the pull request under review can edit decides the outcome:

- **before** is api/public_api.txt at the base ref;
- **after** is regenerated, not read from the pull request's api/public_api.txt: the base ref's
  tools/api_snapshot.py runs, by path, against the installed code (`--print`), and its output
  must be the full format (a name-only line is refused);
- **the deprecations and the version** come from the base ref's api/deprecated.txt and
  pyproject.toml, so a deprecation counts only once it has been merged.

CI runs this file as the base ref has it too. It imports nothing from the checkout:

    git show origin/main:tools/check_api_removals.py > /tmp/check_api_removals.py
    python /tmp/check_api_removals.py --root . origin/main

`--snapshot-tool PATH` regenerates `after` with another api_snapshot.py: only for a base ref
whose own tool predates `--print`.
"""

import argparse
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

FORMAT = 2
"""The snapshot format this checker reads (CI tells this checker from older ones by it).
Format 1, a name per line, is still read for a base ref's snapshot: names only, no
signatures. The snapshot it compares against must be format 2."""
ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = "api/public_api.txt"
DEPRECATED = "api/deprecated.txt"
TOOL = "tools/api_snapshot.py"


class CheckError(Exception):
    """The check can't be made (a missing file at the base ref, a failing snapshot tool)."""


_ENTRY = re.compile(r"^(?P<name>\S+)\s+since=(?P<since>\S+)\s+removal=(?P<removal>\S+)$")
_POSITIONAL = ("positional-only", "positional")
_WIDENING = {("positional-only", "positional"), ("keyword-only", "positional")}


@dataclass(frozen=True)
class Deprecation:
    name: str
    since: str
    removal: str


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: str
    """"positional-only", "positional", "keyword-only", "var-positional" or "var-keyword"."""
    default: bool


@dataclass(frozen=True)
class Entry:
    """One line of a snapshot."""

    name: str
    kind: str | None
    """"class", "method", "field", ...; None for a format-1 line (a name only)."""
    parameters: tuple[Parameter, ...] | None = None
    default: bool = False
    """A field's: whether it has a default."""


@dataclass(frozen=True)
class Break:
    key: str
    """The api/deprecated.txt key that would allow it."""
    message: str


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
        if "." not in match["name"].partition("(")[0]:
            raise ValueError(
                f"api/deprecated.txt line {number} names the whole package, {match['name']!r}; "
                "name what's deprecated"
            )
        entries[match["name"]] = Deprecation(match["name"], match["since"], match["removal"])
    return entries


def parse_snapshot(text: str, *, names_only: bool = True) -> dict[str, Entry]:
    """A snapshot's entries by name, in either format; with `names_only` False, a format-1
    line (a name without its kind) is refused (ValueError)."""
    entries = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if line and not line.startswith("#"):
            entry = parse_line(line)
            if entry.kind is None and not names_only:
                raise ValueError(
                    f"line {number} of the snapshot to compare against has no kind, {line!r}: "
                    "a name-only snapshot hides every signature"
                )
            entries[entry.name] = entry
    return entries


def parse_line(line: str) -> Entry:
    name, colon, rest = line.partition(": ")
    if not colon:
        return Entry(name, None)
    kind, paren, inside = rest.partition("(")
    if paren:
        return Entry(name, kind, _parameters(inside.removesuffix(")")))
    if kind.endswith("=..."):
        return Entry(name, kind.removesuffix("=..."), default=True)
    return Entry(name, kind)


def breaks(before: dict[str, Entry], after: dict[str, Entry]) -> list[Break]:
    """Every change from `before` to `after` that would break users' code, the topmost only:
    a removed class, not each of its members too."""
    found: list[Break] = []
    for name in sorted(before):
        if any(parent in before and parent not in after for parent in _parents(name)):
            continue
        old, new = before[name], after.get(name)
        if new is None:
            found.append(Break(name, f"{name}: removed"))
        elif old.kind is not None and new.kind is not None:
            found += _changes(old, new)
    for name, new in sorted(after.items()):
        parent = name.rpartition(".")[0]
        added = name not in before and parent in before and before[parent].kind is not None
        constructor = f"{parent}.__init__" in after  # a dataclass: its __init__ says it already
        if added and new.kind == "field" and not new.default and not constructor:
            found.append(Break(name, f"{name}: a new required field"))
    return found


def problems(found: list[Break], deprecations: dict[str, Deprecation], version: str) -> list[str]:
    """Why each break may not happen yet; empty when every one is allowed."""
    current = release(version)
    out = []
    for item in found:
        entry = next(
            (deprecations[key] for key in (item.key, *_parents(item.key)) if key in deprecations),
            None,
        )
        if entry is None:
            out.append(f"{item.message}, without a deprecation in api/deprecated.txt ({item.key})")
        elif release(entry.since) >= current:
            out.append(f"{item.message}: deprecated in {entry.since}, not before {version}")
        elif release(entry.removal) > current:
            out.append(f"{item.message}: scheduled for removal in {entry.removal}, not yet")
    return out


def at_ref(ref: str, path: str, root: Path = ROOT) -> str | None:
    """A file at a git ref, or None when it did not exist there."""
    result = subprocess.run(
        ["git", "show", f"{ref}:{path}"], cwd=root, capture_output=True, text=True
    )
    return result.stdout if result.returncode == 0 else None


def regenerate(base: str, root: Path = ROOT, tool: Path | None = None) -> str:
    """The snapshot of the installed code, from the base ref's tools/api_snapshot.py (or
    `tool`), run by path in a fresh, isolated interpreter."""
    with tempfile.TemporaryDirectory() as scratch:
        if tool is None:
            source = at_ref(base, TOOL, root)
            if source is None:
                raise CheckError(
                    f"{base} has no {TOOL} to take the snapshot with; pass --snapshot-tool"
                )
            tool = Path(scratch) / "api_snapshot.py"
            tool.write_text(source, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-I", str(tool.resolve()), "--print"],
            cwd=scratch,
            capture_output=True,
            text=True,
        )
    if result.returncode != 0:
        raise CheckError(f"the snapshot tool failed:\n{result.stderr.strip()}")
    return result.stdout


def version_at(base: str, root: Path = ROOT) -> str:
    text = at_ref(base, "pyproject.toml", root)
    if text is None:
        raise CheckError(f"{base} has no pyproject.toml to read the version from")
    return str(tomllib.loads(text)["project"]["version"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="the git ref to compare against, e.g. origin/main")
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="the checkout to check (default: this file's)"
    )
    parser.add_argument(
        "--snapshot-tool",
        type=Path,
        default=None,
        help="the api_snapshot.py to take the new snapshot with (default: the base ref's)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    before = at_ref(args.base, SNAPSHOT, root)
    if before is None:
        print(f"No {SNAPSHOT} at {args.base}: nothing to compare.")
        return 0
    try:
        after = parse_snapshot(regenerate(args.base, root, args.snapshot_tool), names_only=False)
        deprecations = parse_deprecated(at_ref(args.base, DEPRECATED, root) or "")
        version = version_at(args.base, root)
    except (CheckError, ValueError) as error:
        print(f"can't check the API: {error}", file=sys.stderr)
        return 1
    messages = problems(breaks(parse_snapshot(before), after), deprecations, version)
    for message in messages:
        print(message, file=sys.stderr)
    return 1 if messages else 0


def _changes(old: Entry, new: Entry) -> Iterator[Break]:
    name = old.name
    if old.kind != new.kind:
        yield Break(name, f"{name}: was a {old.kind}, now a {new.kind}")
        return
    if old.default and not new.default:
        yield Break(name, f"{name}: lost its default, so it's now required")
    if old.parameters is not None and new.parameters is not None:
        yield from _parameter_changes(name, old.parameters, new.parameters)


def _parameter_changes(
    name: str, old: tuple[Parameter, ...], new: tuple[Parameter, ...]
) -> Iterator[Break]:
    now = {p.name: p for p in new}
    old_positions = [p.name for p in old if p.kind in _POSITIONAL]
    new_positions = [p.name for p in new if p.kind in _POSITIONAL]
    for p in old:
        key = f"{name}({p.name})"
        q = now.get(p.name)
        if q is None:
            yield Break(key, f"{name}: parameter {p.name!r} removed")
        elif p.kind != q.kind and (p.kind, q.kind) not in _WIDENING:
            yield Break(key, f"{name}: parameter {p.name!r} was {p.kind}, now {q.kind}")
        elif p.kind in _POSITIONAL and old_positions.index(p.name) != new_positions.index(p.name):
            where, to = old_positions.index(p.name), new_positions.index(p.name)
            yield Break(key, f"{name}: parameter {p.name!r} moved from position {where} to {to}")
        elif p.default and not q.default:
            yield Break(key, f"{name}: parameter {p.name!r} lost its default")
    was = {p.name for p in old}
    for q in new:
        required = not q.default and q.kind not in ("var-positional", "var-keyword")
        if q.name not in was and required:
            yield Break(f"{name}({q.name})", f"{name}: new required parameter {q.name!r}")


def _parameters(text: str) -> tuple[Parameter, ...]:
    """Parameters from Python's notation, as tools/api_snapshot.py writes them."""
    tokens = [token for token in text.split(", ") if token]
    slash = tokens.index("/") if "/" in tokens else -1
    kind = "positional"
    out = []
    for index, token in enumerate(tokens):
        if token in ("/", "?"):
            continue
        if token == "*":  # noqa: S105 (a parameter marker, not a password)
            kind = "keyword-only"
        elif token.startswith("**"):
            out.append(Parameter(token[2:], "var-keyword", False))
        elif token.startswith("*"):
            out.append(Parameter(token[1:], "var-positional", False))
            kind = "keyword-only"
        else:
            name, equals, _ = token.partition("=")
            out.append(Parameter(name, "positional-only" if index < slash else kind, bool(equals)))
    return tuple(out)


def _parents(key: str) -> list[str]:
    """What a key sits under: "a.B.c(x)" is under "a.B.c" and "a.B"; never the bare package
    "a", which would cover everything."""
    name = key.partition("(")[0]
    parts = name.split(".")
    found = [name] if name != key else []
    return found + [".".join(parts[:i]) for i in range(len(parts) - 1, 1, -1)]


if __name__ == "__main__":
    sys.exit(main())
