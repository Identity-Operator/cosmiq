"""The repository checks themselves: a check that passes everything protects nothing."""

import pytest
from tools.check_api_removals import Deprecation, parse_deprecated, release, removal_problems
from tools.check_coverage import uncovered
from tools.check_dco import Commit, has_signoff
from tools.check_release_note import needs_note


def test_release_ignores_dev_suffixes() -> None:
    assert release("0.1.0.dev0") == (0, 1, 0)
    assert release("1.2") == (1, 2, 0)
    with pytest.raises(ValueError, match="not a version"):
        release("next")


def test_parse_deprecated() -> None:
    entries = parse_deprecated("# comment\n\ncosmiq.a.b since=0.3.0 removal=0.5.0\n")
    assert entries == {"cosmiq.a.b": Deprecation("cosmiq.a.b", "0.3.0", "0.5.0")}
    with pytest.raises(ValueError, match="line 1 is malformed"):
        parse_deprecated("cosmiq.a.b removal=0.5.0")


def test_removal_needs_an_earlier_deprecation_whose_time_has_come() -> None:
    entries = {
        "cosmiq.ready": Deprecation("cosmiq.ready", "0.3.0", "0.5.0"),
        "cosmiq.too_new": Deprecation("cosmiq.too_new", "0.5.0", "0.6.0"),
        "cosmiq.too_early": Deprecation("cosmiq.too_early", "0.3.0", "0.6.0"),
    }
    removed = {"cosmiq.ready", "cosmiq.too_new", "cosmiq.too_early", "cosmiq.never"}
    problems = removal_problems(removed, entries, "0.5.0.dev0")
    assert problems == [
        "cosmiq.never: removed without a deprecation in api/deprecated.txt",
        "cosmiq.too_early: scheduled for removal in 0.6.0, not yet",
        "cosmiq.too_new: deprecated in 0.5.0, not before 0.5.0.dev0",
    ]
    assert removal_problems({"cosmiq.ready"}, entries, "0.5.0") == []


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
