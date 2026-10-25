"""The public API of cosmiq as a sorted list of dotted names, kept in api/public_api.txt.

A name is public when it is listed in the `__all__` of cosmiq or of a module whose path has
no part starting with "_". tests/test_public_api.py fails when the list and the file
differ, so every change to the public API is a visible change to that file in review.

    python -m tools.api_snapshot            # check
    python -m tools.api_snapshot --update   # rewrite api/public_api.txt
"""

import argparse
import importlib
import pkgutil
import sys
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent.parent / "api" / "public_api.txt"


def collect() -> list[str]:
    """Every public name, as "module.name", sorted."""
    root = importlib.import_module("cosmiq")
    modules = [root.__name__]
    for info in pkgutil.walk_packages(root.__path__, prefix="cosmiq."):
        if not any(part.startswith("_") for part in info.name.split(".")):
            modules.append(info.name)
    names: set[str] = set()
    for module_name in modules:
        module = importlib.import_module(module_name)
        names.update(f"{module_name}.{name}" for name in getattr(module, "__all__", ()))
    return sorted(names)


def read_snapshot(path: Path = SNAPSHOT) -> list[str]:
    """The names recorded in the snapshot file, without blank lines or comments."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def render(names: list[str]) -> str:
    header = "# The public API of cosmiq (tools/api_snapshot.py). Regenerate with --update.\n"
    return header + "".join(f"{name}\n" for name in names)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="rewrite the snapshot file")
    args = parser.parse_args(argv)
    current = collect()
    if args.update:
        SNAPSHOT.write_text(render(current), encoding="utf-8")
        return 0
    recorded = read_snapshot()
    if current == recorded:
        return 0
    for name in sorted(set(recorded) - set(current)):
        print(f"removed: {name}", file=sys.stderr)
    for name in sorted(set(current) - set(recorded)):
        print(f"added:   {name}", file=sys.stderr)
    print("The public API changed: run python -m tools.api_snapshot --update", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
