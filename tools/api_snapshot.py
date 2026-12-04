"""The public API of cosmiq, kept in api/public_api.txt: every public name, and each public
class's own members, with every parameter's name, kind and default. tests/test_public_api.py
fails when the file and the code differ, so every API change is a visible change in review,
and tools/check_api_removals.py flags the ones that would break a user's code.

A name is public when it is listed in the `__all__` of cosmiq or of a module whose path has no
part starting with "_". Each line is `name: kind`, or `name: kind(parameters)`:

    cosmiq.Bounded: class
    cosmiq.Bounded.__init__: method(init, *, low=..., high=..., field=..., mode=...)
    cosmiq.Register.chain: classmethod(n, spacing, *, center=...)
    cosmiq.AnalogProgram.register: property
    cosmiq.Violation.device: field=...
    cosmiq.units.MHz: value
    cosmiq.runtime: callable(target=..., *, max_minutes, include=..., **more)

- **Members:** only those a cosmiq class defines (each class in the MRO, by `__module__`), and
  not the ones a base outside cosmiq defines (object, torch's Module, pydantic's BaseModel),
  which an override only implements; except `__init__`, `__call__` and `forward`.
- **Parameters,** in Python's notation: `/` ends the positional-only ones, `*` starts the
  keyword-only ones, `*args`, `**kwargs`, and `=...` for a default. Annotations and default
  values aren't recorded.
- **Fields:** pydantic's `model_fields` and dataclass fields, `=...` when they have a default.
- **A callable module** (`cq.runtime(...)`): its `__call__`'s parameters, as `callable(...)`.

One pinned environment writes the file: Linux, Python 3.12, with the pennylane extra (CI's
`api` job checks it there). Where PennyLane can't be imported (the Intel Mac), the check
leaves `cosmiq.pennylane` out, and says so.

    python -m tools.api_snapshot                         # check
    tools/linux.sh uv run python -m tools.api_snapshot --update   # rewrite the file
    python tools/api_snapshot.py --print                 # the installed cosmiq's, to stdout

It imports nothing from the checkout but cosmiq itself, so tools/check_api_removals.py can run
the base ref's copy of it by path against the code under review (`--print`).
"""

import argparse
import dataclasses
import functools
import importlib
import importlib.metadata
import importlib.util
import inspect
import pkgutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pydantic

SNAPSHOT = Path(__file__).resolve().parent.parent / "api" / "public_api.txt"
OPTIONAL = {
    "cosmiq.pennylane": "pennylane",
    "cosmiq.qiskit": "qiskit",
    "cosmiq.qec": "stim",
    "cosmiq.library.iqp": "qiskit",
}
"""Subpackages (and names) that need an extra, and the distribution each one needs. Asked of
the installed metadata, not the import system, which a directory named like it
(tests/pennylane/, with tests/ on sys.path under pytest) would fool."""
LAZY = {"cosmiq.library.iqp": "cosmiq.library._iqp"}
"""Public names loaded on first use (a module's `__getattr__`), and the module behind each:
the one whose presence says the name exists here."""
ALWAYS = ("__init__", "__call__", "forward")
"""Members recorded even when a base outside cosmiq defines them too."""
HOOKS = (
    "__post_init__",
    "__init_subclass__",
    "__class_getitem__",
    "__set_name__",
    "__copy__",
    "__deepcopy__",
    "__setstate__",
    "__replace__",  # copy.replace's: Python 3.13's dataclasses add it to every dataclass
)
"""Dunder methods that are Python's machinery, not API."""


def skipped() -> list[str]:
    """The optional subpackages that exist here but can't be imported: their extra is missing."""
    return sorted(
        package
        for package, needs in OPTIONAL.items()
        if not installed(needs) and importlib.util.find_spec(LAZY.get(package, package))
    )


def installed(distribution: str) -> bool:
    try:
        importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def public_modules() -> list[str]:
    """cosmiq and its public modules, without the ones `skipped` leaves out."""
    root = importlib.import_module("cosmiq")
    left_out = skipped()
    modules = [root.__name__]
    for info in pkgutil.walk_packages(root.__path__, prefix="cosmiq.", onerror=lambda _: None):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        if not any(_under(info.name, package) for package in left_out):
            modules.append(info.name)
    return modules


def collect() -> list[str]:
    """Every line of the snapshot, sorted by name (a class before its members), from what can
    be imported here."""
    lines: set[str] = set()
    left_out = skipped()
    for module_name in public_modules():
        module = importlib.import_module(module_name)
        call = vars(type(module)).get("__call__")  # a cosmiq module class's own, if any
        if call is not None:
            lines.add(f"{module_name}: callable{_parameters(call, 1)}")
        for name in getattr(module, "__all__", ()):
            if any(_under(f"{module_name}.{name}", package) for package in left_out):
                continue  # a lazily loaded name whose extra is missing: getattr would import it
            value = getattr(module, name)
            lines.update(_describe(f"{module_name}.{name}", value, frozenset({module_name})))
    return sorted(lines, key=lambda line: line.partition(": ")[0])


def expected(recorded: list[str], left_out: list[str]) -> list[str]:
    """The recorded lines a check here can compare: those outside `left_out`."""
    return [
        line
        for line in recorded
        if not any(_under(line.partition(": ")[0], package) for package in left_out)
    ]


def read_snapshot(path: Path | None = None) -> list[str]:
    """The lines recorded in the snapshot file, without blank lines or comments."""
    lines = (SNAPSHOT if path is None else path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def render(lines: list[str]) -> str:
    header = (
        "# The public API of cosmiq (tools/api_snapshot.py). Regenerate it in the pinned\n"
        "# environment: tools/linux.sh uv run python -m tools.api_snapshot --update\n"
    )
    return header + "".join(f"{line}\n" for line in lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--update", action="store_true", help="rewrite the snapshot file")
    action.add_argument(
        "--print",
        action="store_true",
        help="print the snapshot of the installed cosmiq (what check_api_removals compares)",
    )
    args = parser.parse_args(argv)
    left_out = skipped()
    if args.update or args.print:
        if left_out:
            print(
                f"can't take the whole snapshot here: {', '.join(left_out)} can't be imported; "
                "run it in the pinned environment: tools/linux.sh uv run python -m "
                "tools.api_snapshot --update",
                file=sys.stderr,
            )
            return 1
        if args.print:
            sys.stdout.write(render(collect()))
        else:
            SNAPSHOT.write_text(render(collect()), encoding="utf-8")
        return 0
    if left_out:
        print(f"{', '.join(left_out)} left out of the check: its extra isn't installed here")
    current = collect()
    recorded = expected(read_snapshot(), left_out)
    if current == recorded:
        return 0
    for line in sorted(set(recorded) - set(current)):
        print(f"removed: {line}", file=sys.stderr)
    for line in sorted(set(current) - set(recorded)):
        print(f"added:   {line}", file=sys.stderr)
    print(
        "The public API changed: run tools/linux.sh uv run python -m tools.api_snapshot --update",
        file=sys.stderr,
    )
    return 1


def _describe(name: str, value: object, within: frozenset[str] = frozenset()) -> Iterator[str]:
    """`within`: the modules being listed above this one; a module that lists itself or a
    parent is recorded, but not listed again (no endless recursion)."""
    if inspect.isclass(value):
        yield f"{name}: class"
        yield from _members(name, value)
    elif inspect.isroutine(value):
        yield f"{name}: function{_parameters(value, 0)}"
    elif inspect.ismodule(value) and value.__name__.startswith("cosmiq."):
        # A cosmiq module exported by name (Stage 8.3: `cosmiq.library.mis`): its own `__all__`.
        yield f"{name}: module"
        if value.__name__ in within:
            return
        for member in getattr(value, "__all__", ()):
            inner = within | {value.__name__}
            yield from _describe(f"{name}.{member}", getattr(value, member), inner)
    else:
        yield f"{name}: value"


def _members(name: str, cls: type) -> Iterator[str]:
    own = [k for k in cls.__mro__ if k.__module__.partition(".")[0] == "cosmiq"]
    foreign = set().union(*(vars(k) for k in cls.__mro__ if k not in own))
    fields = dict(_fields(cls))
    yield from (
        f"{name}.{field}: field{'=...' if default else ''}" for field, default in fields.items()
    )
    seen: set[str] = set(fields)
    for klass in own:  # in MRO order: the first definition is the one that counts
        for attribute, raw in vars(klass).items():
            if attribute in seen:
                continue
            seen.add(attribute)
            dunder = attribute.startswith("__") and attribute.endswith("__")
            if attribute.startswith("_") and not dunder:
                continue
            if attribute in HOOKS or (attribute in foreign and attribute not in ALWAYS):
                continue
            line = _member(f"{name}.{attribute}", raw)
            if line is not None and not (dunder and line.endswith((": value", ": class"))):
                yield line


def _member(name: str, raw: object) -> str | None:
    if isinstance(raw, staticmethod):
        return f"{name}: staticmethod{_parameters(raw.__func__, 0)}"
    if isinstance(raw, classmethod):
        return f"{name}: classmethod{_parameters(raw.__func__, 1)}"
    if isinstance(raw, property | functools.cached_property):
        return f"{name}: property"
    if inspect.isfunction(raw):
        return f"{name}: method{_parameters(raw, 1)}"
    if inspect.isclass(raw):
        return f"{name}: class"
    return f"{name}: value"


def _fields(cls: type) -> Iterator[tuple[str, bool]]:
    """(name, has a default) for a pydantic model's or a dataclass's fields."""
    if issubclass(cls, pydantic.BaseModel):
        for field, info in cls.model_fields.items():
            yield field, not info.is_required()
    elif dataclasses.is_dataclass(cls):
        for item in dataclasses.fields(cls):
            missing = dataclasses.MISSING
            yield item.name, item.default is not missing or item.default_factory is not missing


def _parameters(function: Any, drop: int) -> str:
    """The parameters in Python's notation, without the first `drop` (self, cls)."""
    try:
        parameters = list(inspect.signature(function).parameters.values())[drop:]
    except (TypeError, ValueError):  # a builtin without a signature
        return "(?)"
    out = []
    starred = False
    for index, p in enumerate(parameters):
        if p.kind is p.KEYWORD_ONLY and not starred:
            out.append("*")
        if p.kind is p.VAR_POSITIONAL:
            out.append(f"*{p.name}")
        elif p.kind is p.VAR_KEYWORD:
            out.append(f"**{p.name}")
        else:
            out.append(p.name + ("" if p.default is p.empty else "=..."))
        starred = starred or p.kind in (p.KEYWORD_ONLY, p.VAR_POSITIONAL)
        last = index + 1 == len(parameters) or parameters[index + 1].kind is not p.POSITIONAL_ONLY
        if p.kind is p.POSITIONAL_ONLY and last:
            out.append("/")
    return f"({', '.join(out)})"


def _under(name: str, package: str) -> bool:
    return name == package or name.startswith(f"{package}.")


if __name__ == "__main__":
    sys.exit(main())
