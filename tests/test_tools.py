"""The repository checks themselves: a check that passes everything protects nothing."""

import importlib.util
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pydantic
import pytest
from tools import api_snapshot
from tools.check_api_removals import (
    Break,
    Deprecation,
    Entry,
    Parameter,
    breaks,
    main,
    parse_deprecated,
    parse_line,
    parse_snapshot,
    problems,
    release,
)
from tools.check_coverage import uncovered
from tools.check_dco import Commit, has_signoff
from tools.check_release_note import needs_note

CHECKER = Path(__file__).resolve().parent.parent / "tools" / "check_api_removals.py"


def test_release_ignores_dev_suffixes() -> None:
    assert release("0.1.0.dev0") == (0, 1, 0)
    assert release("1.2") == (1, 2, 0)
    with pytest.raises(ValueError, match="not a version"):
        release("next")


def test_parse_deprecated() -> None:
    entries = parse_deprecated(
        "# comment\n\ncosmiq.a.b since=0.3.0 removal=0.5.0\ncosmiq.A.f(x) since=0.3 removal=0.4\n"
    )
    assert entries == {
        "cosmiq.a.b": Deprecation("cosmiq.a.b", "0.3.0", "0.5.0"),
        "cosmiq.A.f(x)": Deprecation("cosmiq.A.f(x)", "0.3", "0.4"),
    }
    with pytest.raises(ValueError, match="line 1 is malformed"):
        parse_deprecated("cosmiq.a.b removal=0.5.0")


def test_a_break_needs_an_earlier_deprecation_whose_time_has_come() -> None:
    entries = {
        name: Deprecation(name, since, removal)
        for name, since, removal in (
            ("cosmiq.ready", "0.3.0", "0.5.0"),
            ("cosmiq.too_new", "0.5.0", "0.6.0"),
            ("cosmiq.too_early", "0.3.0", "0.6.0"),
            ("cosmiq.Old", "0.3.0", "0.5.0"),
            ("cosmiq.f(y)", "0.3.0", "0.5.0"),
        )
    }
    found = [
        Break(name, f"{name}: removed")
        for name in ("cosmiq.never", "cosmiq.ready", "cosmiq.too_early", "cosmiq.too_new")
    ]
    covered = [
        Break("cosmiq.Old.run(x)", "cosmiq.Old.run: parameter 'x' removed"),  # under its class
        Break("cosmiq.f(y)", "cosmiq.f: parameter 'y' removed"),  # its own key
    ]
    assert problems(found + covered, entries, "0.5.0.dev0") == [
        "cosmiq.never: removed, without a deprecation in api/deprecated.txt (cosmiq.never)",
        "cosmiq.too_early: removed: scheduled for removal in 0.6.0, not yet",
        "cosmiq.too_new: removed: deprecated in 0.5.0, not before 0.5.0.dev0",
    ]
    assert problems(found[1:2] + covered, entries, "0.5.0") == []


# The snapshot (tools/api_snapshot.py) and the checker read the same notation.


def every_kind(
    a: int, b: int = 1, /, c: int = 2, *args: int, d: int, e: int = 3, **kw: int
) -> None:
    """A function with a parameter of every kind."""


class Unsigned:
    """A callable whose signature `inspect` can't read (a TypeError, as for a builtin without
    one). A builtin can't stand in: Python 3.13 gave `object.__init_subclass__`, the one this
    used, a signature, `()`."""

    __signature__ = 0

    def __call__(self) -> None:
        """Never called."""


def test_parameters_are_written_with_their_kind_and_default_and_read_back() -> None:
    text = api_snapshot._parameters(every_kind, 0)
    assert text == "(a, b=..., /, c=..., *args, d, e=..., **kw)"
    entry = parse_line(f"cosmiq.f: function{text}")
    assert entry == Entry(
        "cosmiq.f",
        "function",
        (
            Parameter("a", "positional-only", False),
            Parameter("b", "positional-only", True),
            Parameter("c", "positional", True),
            Parameter("args", "var-positional", False),
            Parameter("d", "keyword-only", False),
            Parameter("e", "keyword-only", True),
            Parameter("kw", "var-keyword", False),
        ),
    )
    assert api_snapshot._parameters(lambda *, x: None, 0) == "(*, x)"
    assert api_snapshot._parameters(len, 0) == "(obj, /)"
    assert api_snapshot._parameters(Unsigned(), 0) == "(?)"  # no signature
    assert parse_line("cosmiq.g: function(?)").parameters == ()
    assert parse_line("cosmiq.A.x: field=...") == Entry("cosmiq.A.x", "field", default=True)
    assert parse_line("cosmiq.A") == Entry("cosmiq.A", None)  # format 1: a name only


class Model(pydantic.BaseModel):
    """A pydantic model, as cosmiq's own: its fields, and only its own members."""

    __module__ = "cosmiq.fake"
    model_config = pydantic.ConfigDict(frozen=True)
    name: str
    size: int = 1

    @property
    def area(self) -> int:
        return self.size**2


class Base:
    __module__ = "cosmiq.fake"

    def shared(self, x: int) -> None:
        """Inherited by Thing: recorded under Thing too."""


class Thing(Base):
    """A plain class with members of every kind."""

    __module__ = "cosmiq.fake"
    LIMIT = 3

    def __init__(self, value: int) -> None:
        self.value = value

    def __len__(self) -> int:
        return 1

    def __repr__(self) -> str:  # object has one: an override, not API
        return "Thing"

    def __post_init__(self) -> None:  # machinery
        """Not API."""

    def __iter__(self) -> Iterator[int]:
        return iter(())

    __match_args__ = ("value",)  # data dunders aren't API

    def _private(self) -> None:
        """Not API."""

    def run(self, data: int, *, fast: bool = False) -> None:
        """A method."""

    @classmethod
    def make(cls, value: int) -> "Thing":
        return cls(value)

    @staticmethod
    def helper(x: int, y: int = 0) -> int:
        return x + y

    class Inner:
        """A nested class."""


def test_a_class_is_recorded_with_its_own_members_and_fields() -> None:
    assert sorted(api_snapshot._describe("cosmiq.fake.Model", Model)) == [
        "cosmiq.fake.Model.area: property",
        "cosmiq.fake.Model.name: field",
        "cosmiq.fake.Model.size: field=...",
        "cosmiq.fake.Model: class",
    ]
    assert sorted(api_snapshot._describe("cosmiq.fake.Thing", Thing)) == [
        "cosmiq.fake.Thing.Inner: class",
        "cosmiq.fake.Thing.LIMIT: value",
        "cosmiq.fake.Thing.__init__: method(value)",
        "cosmiq.fake.Thing.__iter__: method()",
        "cosmiq.fake.Thing.__len__: method()",
        "cosmiq.fake.Thing.helper: staticmethod(x, y=...)",
        "cosmiq.fake.Thing.make: classmethod(value)",
        "cosmiq.fake.Thing.run: method(data, *, fast=...)",
        "cosmiq.fake.Thing.shared: method(x)",
        "cosmiq.fake.Thing: class",
    ]
    assert list(api_snapshot._describe("cosmiq.fake.every_kind", every_kind)) == [
        "cosmiq.fake.every_kind: function(a, b=..., /, c=..., *args, d, e=..., **kw)"
    ]
    assert list(api_snapshot._describe("cosmiq.fake.LIMIT", 3)) == ["cosmiq.fake.LIMIT: value"]


def test_a_cosmiq_module_exported_by_name_lists_its_own_names() -> None:
    # Stage 8.3: `cosmiq.library.mis` and the rest are modules in `cosmiq.library.__all__`.
    inner = types.ModuleType("cosmiq.fake._inner")
    inner.__all__ = ["run", "LIMIT"]  # type: ignore[attr-defined]
    inner.run = lambda graph, *, shots=None: None  # type: ignore[attr-defined]
    inner.LIMIT = 24  # type: ignore[attr-defined]
    assert list(api_snapshot._describe("cosmiq.fake.inner", inner)) == [
        "cosmiq.fake.inner: module",
        "cosmiq.fake.inner.run: function(graph, *, shots=...)",
        "cosmiq.fake.inner.LIMIT: value",
    ]
    assert list(api_snapshot._describe("cosmiq.fake.np", types)) == ["cosmiq.fake.np: value"]


def test_a_module_listing_itself_or_a_parent_is_recorded_once() -> None:
    parent = types.ModuleType("cosmiq.fake._parent")
    child = types.ModuleType("cosmiq.fake._child")
    parent.__all__ = ["me", "child"]  # type: ignore[attr-defined]
    parent.me, parent.child = parent, child  # type: ignore[attr-defined]
    child.__all__ = ["up"]  # type: ignore[attr-defined]
    child.up = parent  # type: ignore[attr-defined]
    assert list(api_snapshot._describe("cosmiq.fake.parent", parent)) == [
        "cosmiq.fake.parent: module",
        "cosmiq.fake.parent.me: module",
        "cosmiq.fake.parent.child: module",
        "cosmiq.fake.parent.child.up: module",
    ]


# What the guard catches (plan M8, exit criterion 5)

BEFORE = """\
# a comment
cosmiq.Thing: class
cosmiq.Thing.__init__: method(value, scale=...)
cosmiq.Thing.run: method(data, mode=..., *, fast=...)
cosmiq.Thing.stop: method()
cosmiq.Thing.size: property
cosmiq.Model: class
cosmiq.Model.name: field
cosmiq.Model.size: field=...
cosmiq.Gone: class
cosmiq.Gone.run: method()
cosmiq.f: function(a, b, /, c=..., *, d=...)
"""


def broken(after: str, before: str = BEFORE) -> list[str]:
    return [b.message for b in breaks(parse_snapshot(before), parse_snapshot(after))]


def edit(old: str, new: str) -> str:
    assert old in BEFORE
    return BEFORE.replace(old, new)


def test_an_unchanged_or_grown_api_breaks_nothing() -> None:
    grown = BEFORE + "cosmiq.Thing.extra: method(x)\ncosmiq.Model.note: field=...\n"
    grown = grown.replace(
        "run: method(data, mode=..., *, fast=...)",
        "run: method(data, mode=..., more=..., *, fast=..., quiet=...)",
    )
    assert broken(BEFORE) == []
    assert broken(grown) == []


def test_the_guard_catches_a_removed_method() -> None:
    assert broken(edit("cosmiq.Thing.stop: method()\n", "")) == ["cosmiq.Thing.stop: removed"]


def test_the_guard_catches_a_removed_argument() -> None:
    after = edit("run: method(data, mode=..., *, fast=...)", "run: method(data, *, fast=...)")
    assert broken(after) == ["cosmiq.Thing.run: parameter 'mode' removed"]
    assert breaks(parse_snapshot(BEFORE), parse_snapshot(after))[0].key == "cosmiq.Thing.run(mode)"


def test_the_guard_catches_a_removed_field() -> None:
    assert broken(edit("cosmiq.Model.size: field=...\n", "")) == ["cosmiq.Model.size: removed"]


def test_the_guard_catches_a_reordered_argument() -> None:
    after = edit("run: method(data, mode=...,", "run: method(mode=..., data,")
    assert broken(after) == [
        "cosmiq.Thing.run: parameter 'data' moved from position 0 to 1",
        "cosmiq.Thing.run: parameter 'mode' moved from position 1 to 0",
    ]
    inserted = edit("run: method(data, mode=...,", "run: method(data, extra=..., mode=...,")
    assert broken(inserted) == ["cosmiq.Thing.run: parameter 'mode' moved from position 1 to 2"]


def test_the_guard_catches_new_requirements() -> None:
    assert broken(edit("method(value, scale=...)", "method(value, scale)")) == [
        "cosmiq.Thing.__init__: parameter 'scale' lost its default"
    ]
    assert broken(edit("method(value, scale=...)", "method(value, scale=..., *, unit)")) == [
        "cosmiq.Thing.__init__: new required parameter 'unit'"
    ]
    assert broken(edit("cosmiq.Model.size: field=...", "cosmiq.Model.size: field")) == [
        "cosmiq.Model.size: lost its default, so it's now required"
    ]
    assert broken(BEFORE + "cosmiq.Model.colour: field\n") == [
        "cosmiq.Model.colour: a new required field"
    ]
    # A dataclass's new field shows in its __init__, which says it once.
    assert broken(BEFORE + "cosmiq.Thing.colour: field\n") == []


def test_the_guard_catches_changes_of_kind() -> None:
    assert broken(edit("cosmiq.Thing.size: property", "cosmiq.Thing.size: method()")) == [
        "cosmiq.Thing.size: was a property, now a method"
    ]
    assert broken(edit("run: method(data, mode=...,", "run: method(data, *, mode=...,")) == [
        "cosmiq.Thing.run: parameter 'mode' was positional, now keyword-only"
    ]
    assert broken(edit("function(a, b, /, c=...", "function(a, /, b, c=...")) == []  # widened
    assert broken(edit("c=..., *, d=...)", "c=..., d=...)")) == []  # keyword-only, widened


def test_a_removed_class_is_reported_once() -> None:
    assert broken(edit("cosmiq.Gone: class\ncosmiq.Gone.run: method()\n", "")) == [
        "cosmiq.Gone: removed"
    ]


def test_a_format_1_base_is_compared_by_name() -> None:
    old = "cosmiq.Thing\ncosmiq.Model\ncosmiq.f\ncosmiq.gone\n"
    assert broken(BEFORE, before=old) == ["cosmiq.gone: removed"]


def git(root: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 (our own test repository)
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],  # noqa: S607
        cwd=root,
        check=True,
        capture_output=True,
    )


FAKE_TOOL = """\
import os
import sys
import types

assert sys.argv[1:] == ["--print"], sys.argv
sys.stdout.write(open(os.environ["COSMIQ_TEST_AFTER"], encoding="utf-8").read())
"""
"""A stand-in for tools/api_snapshot.py --print: it prints the file COSMIQ_TEST_AFTER names, as
if that were the installed code's snapshot."""


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A git repository whose base commit has BEFORE as its snapshot, no deprecations, version
    0.2.0, and the stand-in snapshot tool; the code under review prints `after.txt`."""
    repo = tmp_path / "repo"
    (repo / "api").mkdir(parents=True)
    (repo / "tools").mkdir()
    (repo / "api" / "public_api.txt").write_text(BEFORE, encoding="utf-8")
    (repo / "api" / "deprecated.txt").write_text("# none\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nversion = "0.2.0"\n', encoding="utf-8")
    (repo / "tools" / "api_snapshot.py").write_text(FAKE_TOOL, encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "base")
    (tmp_path / "after.txt").write_text(BEFORE, encoding="utf-8")
    monkeypatch.setenv("COSMIQ_TEST_AFTER", str(tmp_path / "after.txt"))
    return repo


def run_checker(checkout: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 (our own interpreter and script)
        [sys.executable, "-I", str(CHECKER), "--root", str(checkout), *extra, "HEAD"],
        cwd=checkout.parent,
        capture_output=True,
        text=True,
        check=False,
    )


def review(checkout: Path, after: str) -> None:
    """The code under review now has the snapshot `after`."""
    (checkout.parent / "after.txt").write_text(after, encoding="utf-8")


STOP = "cosmiq.Thing.stop: method()\n"
STOP_REMOVED = (
    "cosmiq.Thing.stop: removed, without a deprecation in api/deprecated.txt (cosmiq.Thing.stop)\n"
)


def test_the_checker_runs_by_path_against_a_base_ref(checkout: Path) -> None:
    assert run_checker(checkout).returncode == 0
    review(checkout, BEFORE.replace(STOP, ""))
    failed = run_checker(checkout)
    assert (failed.returncode, failed.stderr) == (1, STOP_REMOVED)


def test_the_pull_requests_own_snapshot_file_decides_nothing(checkout: Path) -> None:
    # Audit M3 (a): a name-only snapshot in the PR would hide every signature; the checker
    # takes the snapshot of the code itself, with the base ref's tool.
    review(checkout, BEFORE.replace(STOP, ""))
    names = "".join(f"{line.partition(': ')[0]}\n" for line in BEFORE.splitlines())
    (checkout / "api" / "public_api.txt").write_text(names, encoding="utf-8")
    failed = run_checker(checkout)
    assert (failed.returncode, failed.stderr) == (1, STOP_REMOVED)
    # And the snapshot it compares against must be the full format.
    review(checkout, names)
    refused = run_checker(checkout)
    assert refused.returncode == 1
    assert "can't check the API: line 2 of the snapshot to compare against has no kind" in (
        refused.stderr
    )


def test_a_deprecation_counts_only_once_it_is_merged(checkout: Path) -> None:
    # Audit M3 (b): the PR can't excuse its own break, nor move the version it's judged by.
    review(checkout, BEFORE.replace(STOP, ""))
    line = "cosmiq.Thing.stop since=0.1.0 removal=0.2.0\n"
    (checkout / "api" / "deprecated.txt").write_text(line, encoding="utf-8")
    assert run_checker(checkout).stderr == STOP_REMOVED
    git(checkout, "commit", "-q", "-am", "deprecate stop")  # now it's in the base ref
    assert run_checker(checkout).returncode == 0
    late = "cosmiq.Thing.stop since=0.1.0 removal=0.3.0\n"
    (checkout / "api" / "deprecated.txt").write_text(late, encoding="utf-8")
    git(checkout, "commit", "-q", "-am", "postpone")
    (checkout / "pyproject.toml").write_text('[project]\nversion = "0.3.0"\n', encoding="utf-8")
    failed = run_checker(checkout)
    assert failed.stderr == "cosmiq.Thing.stop: removed: scheduled for removal in 0.3.0, not yet\n"


def test_the_package_root_covers_nothing() -> None:
    # Audit M3 (c): one line for `cosmiq` would allow every break.
    with pytest.raises(ValueError, match="line 1 names the whole package, 'cosmiq'"):
        parse_deprecated("cosmiq since=0.0.1 removal=0.0.1\n")
    with pytest.raises(ValueError, match="names the whole package"):
        parse_deprecated("cosmiq(x) since=0.0.1 removal=0.0.1\n")
    root = {"cosmiq": Deprecation("cosmiq", "0.0.1", "0.0.1")}
    found = [Break("cosmiq.Thing.stop", "cosmiq.Thing.stop: removed")]
    assert problems(found, root, "0.2.0") == [STOP_REMOVED.removesuffix("\n")]
    module = {"cosmiq.old": Deprecation("cosmiq.old", "0.0.1", "0.0.1")}  # a module is fine
    assert problems([Break("cosmiq.old.f(x)", "")], module, "0.2.0") == []


def test_the_bootstrap_takes_the_snapshot_with_a_given_tool(checkout: Path, tmp_path: Path) -> None:
    git(checkout, "rm", "-q", "tools/api_snapshot.py")  # a base ref older than --print
    git(checkout, "commit", "-q", "-m", "no tool")
    missing = run_checker(checkout)
    assert missing.returncode == 1
    assert "has no tools/api_snapshot.py to take the snapshot with; pass --snapshot-tool" in (
        missing.stderr
    )
    tool = tmp_path / "tool.py"
    tool.write_text(FAKE_TOOL, encoding="utf-8")
    assert run_checker(checkout, "--snapshot-tool", str(tool)).returncode == 0
    tool.write_text("import sys\nsys.exit('broken')\n", encoding="utf-8")
    broken = run_checker(checkout, "--snapshot-tool", str(tool))
    assert broken.returncode == 1
    assert "the snapshot tool failed:\nbroken" in broken.stderr


def test_the_checker_without_a_base_snapshot_or_version(
    checkout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git(checkout, "rm", "-q", "pyproject.toml")
    git(checkout, "commit", "-q", "-m", "no version")
    assert main(["--root", str(checkout), "HEAD"]) == 1
    assert "has no pyproject.toml to read the version from" in capsys.readouterr().err
    git(checkout, "rm", "-q", "api/public_api.txt")
    git(checkout, "commit", "-q", "-m", "no snapshot")
    assert main(["--root", str(checkout), "HEAD"]) == 0
    assert "nothing to compare" in capsys.readouterr().out


def test_the_snapshot_check_update_and_print(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = ["cosmiq.a: value", "cosmiq.pennylane.Device: class"]
    monkeypatch.setattr(api_snapshot, "collect", lambda: lines)
    monkeypatch.setattr(api_snapshot, "skipped", lambda: [])
    monkeypatch.setattr(api_snapshot, "SNAPSHOT", tmp_path / "public_api.txt")
    assert api_snapshot.main(["--update"]) == 0
    assert api_snapshot.read_snapshot(tmp_path / "public_api.txt") == lines
    assert api_snapshot.main(["--print"]) == 0
    assert capsys.readouterr().out == api_snapshot.render(lines)
    assert api_snapshot.main([]) == 0
    monkeypatch.setattr(api_snapshot, "collect", lambda: ["cosmiq.b: value"])
    assert api_snapshot.main([]) == 1
    err = capsys.readouterr().err
    assert "removed: cosmiq.a: value\n" in err
    assert "added:   cosmiq.b: value\n" in err
    # Without PennyLane, its lines are left out of the check, and it says so; no update and
    # no print, which would look like removals.
    monkeypatch.setattr(api_snapshot, "skipped", lambda: ["cosmiq.pennylane"])
    monkeypatch.setattr(api_snapshot, "collect", lambda: lines[:1])
    assert api_snapshot.main([]) == 0
    assert "cosmiq.pennylane left out of the check" in capsys.readouterr().out
    for mode in ("--update", "--print"):
        assert api_snapshot.main([mode]) == 1
        assert "tools/linux.sh" in capsys.readouterr().err


def test_an_optional_subpackage_is_skipped_only_when_its_extra_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_snapshot, "installed", lambda name: False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert api_snapshot.skipped() == [
        "cosmiq.library.iqp",
        "cosmiq.pennylane",
        "cosmiq.qec",
        "cosmiq.qiskit",
    ]
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert api_snapshot.skipped() == []  # no plugin package here at all
    monkeypatch.setattr(api_snapshot, "installed", lambda name: True)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert api_snapshot.skipped() == []
    monkeypatch.undo()
    assert api_snapshot.installed("pytest")
    assert not api_snapshot.installed("no-such-distribution-here")
    assert api_snapshot.expected(
        ["cosmiq.a: value", "cosmiq.pennylane: value"], ["cosmiq.pennylane"]
    ) == ["cosmiq.a: value"]


def test_signoff_must_match_the_author() -> None:
    signed = Commit(
        "a" * 40,
        "Ada Lovelace",
        "ada@example.com",
        "Fix\n\nSigned-off-by: Ada Lovelace <ada@example.com>",
    )
    assert has_signoff(signed)
    other = Commit(
        "b" * 40, "Ada Lovelace", "ada@example.com", "Fix\n\nSigned-off-by: Bob <bob@example.com>"
    )
    assert not has_signoff(other)
    assert not has_signoff(Commit("c" * 40, "Ada", "ada@example.com", "Fix"))


def test_release_note_rule() -> None:
    assert needs_note(["src/cosmiq/x.py"], [])
    assert not needs_note(["src/cosmiq/x.py"], ["releasenotes/notes/x-123.yaml"])
    assert not needs_note(["README.md"], [])


def test_uncovered_names_each_file_under_100() -> None:
    report = {
        "files": {
            "src/cosmiq/a.py": {"summary": {"percent_covered": 100.0}},
            "src/cosmiq/b.py": {"summary": {"percent_covered": 87.5}, "missing_lines": [4]},
        }
    }
    assert uncovered(report) == ["src/cosmiq/b.py: 87.5% (missing lines [4])"]
    with pytest.raises(ValueError, match=r"not a coverage\.py JSON report"):
        uncovered({"files": []})
