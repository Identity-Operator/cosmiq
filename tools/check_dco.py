"""Every commit in a range must carry a Developer Certificate of Origin sign-off.

The sign-off line must match the commit author, as `git commit -s` writes it:

    Signed-off-by: Ada Lovelace <ada@example.com>

    python -m tools.check_dco origin/main HEAD
"""

import argparse
import subprocess
import sys
from dataclasses import dataclass

_FIELD, _RECORD = "\x1f", "\x1e"


@dataclass(frozen=True)
class Commit:
    sha: str
    author: str
    email: str
    message: str


def has_signoff(commit: Commit) -> bool:
    expected = f"signed-off-by: {commit.author} <{commit.email}>".lower()
    return any(line.strip().lower() == expected for line in commit.message.splitlines())


def commits(base: str, head: str) -> list[Commit]:
    """The non-merge commits in base..head."""
    log = subprocess.run(
        [
            "git",
            "log",
            "--no-merges",
            f"--format=%H{_FIELD}%an{_FIELD}%ae{_FIELD}%B{_RECORD}",
            f"{base}..{head}",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    found = []
    for record in log.split(_RECORD):
        if record.strip():
            sha, author, email, message = record.strip("\n").split(_FIELD, 3)
            found.append(Commit(sha, author, email, message))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head")
    args = parser.parse_args(argv)
    missing = [c for c in commits(args.base, args.head) if not has_signoff(c)]
    for commit in missing:
        print(
            f"{commit.sha[:12]} has no 'Signed-off-by: {commit.author} <{commit.email}>'"
            " line. Amend it with git commit --amend -s (or git rebase --signoff).",
            file=sys.stderr,
        )
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
