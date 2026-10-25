"""A change to the package needs a release note (reno), unless it is marked as not needing one.

Fails when base..HEAD touches src/ but adds no file under releasenotes/notes/. CI skips the
check for pull requests labelled `no-release-note` (typos, internal refactors).

    python -m tools.check_release_note origin/main
"""

import argparse
import subprocess
import sys


def needs_note(changed: list[str], added: list[str]) -> bool:
    touches_package = any(path.startswith("src/") for path in changed)
    has_note = any(path.startswith("releasenotes/notes/") for path in added)
    return touches_package and not has_note


def diff_names(base: str, *extra: str) -> list[str]:
    result = subprocess.run(
        ["git", "diff", "--name-only", *extra, f"{base}...HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    args = parser.parse_args(argv)
    if needs_note(diff_names(args.base), diff_names(args.base, "--diff-filter=A")):
        print(
            "This change touches src/ but adds no release note. Add one with"
            " `reno new <slug>`, or label the pull request no-release-note.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
