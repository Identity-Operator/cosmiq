"""The refusal registry's lint (Stage 6c-1, contracts C4, exit 1; Stage 6c-2, exit 2g): every
raise site in the emulator maps to a registered code through a helper, or is an argument check
on the MISUSE allowlist, and nothing outside the emulator object can switch `unverified=` on.

1. `cosmiq/emulator/*.py`: a raise of CapabilityError, FormatError, MemoryError, RuntimeError,
   TypeError, ValueError or NotImplementedError fails, unless the allowlist has its function
   with the exact count, or it's an abstract stub.
2. The same files: `raise <variable>` fails, except a bare `raise`.
3. `cosmiq/`: a `hit`/`fail`/`refuse` code that isn't a registered literal; a registered code
   with no site; a bypassable `refuse`; a `hit`/`fail` outside the pre-run functions (6c-2: the
   full space's gate sites too); any difference from refusal_sites.py; a `Checks.replay(...)`
   outside `Emulator._call` (`_trajectory.replay` is the trajectory gradient's, not this).
4. `cosmiq/emulator/`: a read of `.unverified` or `._unverified` outside `Emulator` and
   `_provenance.py`. 4b: `cosmiq/`: a read of `._unverified` outside those.
5. `cosmiq/`: a module-level assignment whose name holds "unverified" or "hatch" with a non-str
   value (but `_provenance._BYPASSES` and `_LOCK`); an environment read whose key holds
   UNVERIFIED or HATCH.
6. `cosmiq/` (6c-2; tests build `Accepted` too): `Accepted(` or `Accepted.of(` outside
   `_errors.py` (`STRICT`) and `emulator/_api.py` (from `Checks.close()`'s return); an import of
   `Checks` in the engine (`_engine.py`, `_density.py`, `_trajectory.py`).

`python -m tests.emulator.test_refusal_lint` (from the checkout) prints the current site list in
refusal_sites.py's format.
"""

import ast
import collections
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cosmiq
from cosmiq._errors import REFUSALS
from emulator import misuse_allowlist, refusal_sites

PACKAGE = Path(cosmiq.__file__).resolve().parent
TYPES = frozenset(
    {
        "CapabilityError",
        "FormatError",
        "MemoryError",
        "RuntimeError",
        "TypeError",
        "ValueError",
        "NotImplementedError",
    }
)
HELPERS = frozenset({"hit", "fail"})
"""`Checks`' methods that take a code; `refuse` is the module function."""
PRE_RUN = frozenset(
    {
        ("emulator._blockade_api", "run"),
        ("emulator._blockade_api", "_check_noise"),
        ("emulator._blockade_api", "_check_request"),
        ("emulator._blockade_envelope", "_recognise"),
        ("emulator._blockade_envelope", "_classify"),
        ("emulator._blockade_envelope", "_step"),
        ("emulator._blockade_envelope", "_check_knots"),
        ("emulator._blockade_envelope", "_allowed"),
        ("emulator._blockade_envelope", "_cuda_allowed"),
        ("emulator._blockade_envelope", "_check_gradient"),
        # 6c-2 (exit 2g): the full space's gate sites, each a `gate.hit` that the front end's
        # Checks records and the engine's Accepted re-checks.
        ("emulator._api", "Emulator.vjp"),
        ("emulator._api", "_trajectory_rules"),
        ("emulator._density", "check_size"),
        ("emulator._trajectory", "check"),
        ("emulator._trajectory", "check_options"),
        ("emulator._engine", "check_cpu"),
        # 0.2.0 B3: ENG_TOL_SINGLE's hit, in `_run`'s pre-run phase (before `checks.close()`).
        ("emulator._api", "Emulator._run"),
    }
)
"""The pre-run functions of contracts C1's phase table, where `Checks` collects, and the full
space's gate sites (6c-2)."""
REPLAY = ("emulator._api", "Emulator._call")
"""Where `Checks.replay` may be called (6c-2 m2): the construction's stored hits, into a call."""
BUILDERS = frozenset({"_errors", "emulator._api"})
"""Where `Accepted(` and `Accepted.of(` may appear (rule 6)."""
ENGINE = frozenset({"emulator._engine", "emulator._density", "emulator._trajectory"})
"""The engine modules, which never import `Checks` (rule 6)."""
READERS = frozenset({("emulator._api", "Emulator"), ("emulator._provenance", None)})
"""Where `.unverified` and `._unverified` may be read inside the emulator (rule 4): the
`Emulator` class (its construction and call setup), and `_provenance.py` anywhere."""
COUNTERS = frozenset({("emulator._provenance", "_BYPASSES"), ("emulator._provenance", "_LOCK")})
WORDS = ("unverified", "hatch")


@dataclass
class Scan:
    """What one module holds that the rules look at."""

    module: str
    raises: collections.Counter[tuple[str, str, str]] = field(default_factory=collections.Counter)
    variables: list[str] = field(default_factory=list)
    stubs: int = 0
    calls: list[tuple[str, str | None, str]] = field(default_factory=list)
    """(helper, code or None when not a literal, qualname)."""
    reads: list[tuple[str, str | None, str]] = field(default_factory=list)
    """(attribute, enclosing class, qualname)."""
    assigns: list[tuple[str, bool]] = field(default_factory=list)
    """(module-level name, its value is a str literal)."""
    environ: list[str] = field(default_factory=list)
    replays: list[tuple[str, str]] = field(default_factory=list)
    """(the receiver's source, qualname) of each `.replay(...)` call."""
    accepted: list[str] = field(default_factory=list)
    """The qualname of each `Accepted(...)` or `Accepted.of(...)` call."""
    imports: list[str] = field(default_factory=list)
    """The names imported from `cosmiq._errors`."""


class _Walker(ast.NodeVisitor):
    def __init__(self, scan: Scan, stubs: set[int]) -> None:
        self.scan = scan
        self.stubs = stubs
        self.names: list[str] = []
        self.classes: list[str] = []

    @property
    def qualname(self) -> str:
        return ".".join(self.names) or "<module>"

    def visit_Module(self, node: ast.Module) -> None:
        for statement in node.body:
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(statement, ast.Assign):
                targets, value = statement.targets, statement.value
            elif isinstance(statement, ast.AnnAssign | ast.AugAssign):
                targets, value = [statement.target], statement.value
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        literal = isinstance(value, ast.Constant) and isinstance(value.value, str)
                        self.scan.assigns.append((name.id, literal))
        self.generic_visit(node)

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.names.append(node.name)
        self.generic_visit(node)
        self.names.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names.append(node.name)
        self.classes.append(node.name)
        self.generic_visit(node)
        self.classes.pop()
        self.names.pop()

    def visit_Raise(self, node: ast.Raise) -> None:
        exc = node.exc
        if node.lineno in self.stubs:
            self.scan.stubs += 1
        elif isinstance(exc, ast.Call):
            func = exc.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "?")
            if name in TYPES:
                self.scan.raises[(self.scan.module, self.qualname, name)] += 1
        elif isinstance(exc, ast.Name) and exc.id in TYPES:
            self.scan.raises[(self.scan.module, self.qualname, exc.id)] += 1
        elif exc is not None:
            self.scan.variables.append(f"{self.scan.module}:{node.lineno} {ast.unparse(exc)}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        helper = None
        if isinstance(func, ast.Name) and func.id == "refuse":
            helper = "refuse"
        elif isinstance(func, ast.Attribute) and func.attr in HELPERS:
            helper = func.attr
        if helper is not None:
            first = node.args[0] if node.args else None
            code = (
                first.value
                if isinstance(first, ast.Constant) and isinstance(first.value, str)
                else None
            )
            self.scan.calls.append((helper, code, self.qualname))
        if isinstance(func, ast.Attribute) and func.attr == "replay":
            self.scan.replays.append((ast.unparse(func.value), self.qualname))
        built = isinstance(func, ast.Name) and func.id == "Accepted"
        if built or (
            isinstance(func, ast.Attribute)
            and func.attr == "of"
            and ast.unparse(func.value) == "Accepted"
        ):
            self.scan.accepted.append(self.qualname)
        key = None
        if isinstance(func, ast.Attribute) and node.args:
            owner = ast.unparse(func.value)
            if (owner, func.attr) in (("os", "getenv"), ("os.environ", "get")):
                key = node.args[0]
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            self.scan.environ.append(key.value)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "cosmiq._errors":
            self.scan.imports += [alias.name for alias in node.names]
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        key = node.slice
        environ = ast.unparse(node.value) == "os.environ"
        if environ and isinstance(key, ast.Constant) and isinstance(key.value, str):
            self.scan.environ.append(key.value)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in ("unverified", "_unverified") and isinstance(node.ctx, ast.Load):
            owner = self.classes[-1] if self.classes else None
            self.scan.reads.append((node.attr, owner, self.qualname))
        self.generic_visit(node)


def _stubs(tree: ast.Module) -> set[int]:
    """The line of each abstract stub's raise: a function whose body is a docstring and a bare
    `raise NotImplementedError` (contracts C2)."""
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                body = body[1:]
            if (
                len(body) == 1
                and isinstance(body[0], ast.Raise)
                and isinstance(body[0].exc, ast.Name)
                and body[0].exc.id == "NotImplementedError"
            ):
                lines.add(body[0].lineno)
    return lines


def scan_source(source: str, module: str) -> Scan:
    """One module's scan (`module` is its dotted path under cosmiq, "emulator._api")."""
    tree = ast.parse(source)
    scan = Scan(module)
    _Walker(scan, _stubs(tree)).visit(tree)
    return scan


def scan_package() -> list[Scan]:
    out = []
    for path in sorted(PACKAGE.rglob("*.py")):
        module = ".".join(path.relative_to(PACKAGE).with_suffix("").parts)
        out.append(scan_source(path.read_text(encoding="utf-8"), module))
    return out


SCANS = scan_package()
EMULATOR = [s for s in SCANS if s.module.startswith("emulator.")]
HELPED = [s for s in SCANS if s.module != "_errors"]


def sites(scans: list[Scan]) -> collections.Counter[tuple[str, str, str]]:
    found: collections.Counter[tuple[str, str, str]] = collections.Counter()
    for scan in scans:
        for _, code, qualname in scan.calls:
            if code is not None:
                found[(code, scan.module, qualname)] += 1
    return found


# --- the rules -------------------------------------------------------------------------------


def rule_1(scans: list[Scan], allowlist: dict[tuple[str, str, str], tuple[int, str]]) -> list[str]:
    raised: collections.Counter[tuple[str, str, str]] = collections.Counter()
    for scan in scans:
        raised.update(
            {
                (module.removeprefix("emulator."), q, n): c
                for (module, q, n), c in scan.raises.items()
            }
        )
    findings = []
    for key in sorted(set(raised) | set(allowlist)):
        listed = allowlist.get(key, (0, ""))[0]
        if raised[key] != listed:
            findings.append(f"{key}: {raised[key]} raise(s), the allowlist says {listed}")
    return findings


def rule_2(scans: list[Scan]) -> list[str]:
    return [variable for scan in scans for variable in scan.variables]


def rule_3(scans: list[Scan], listed: dict[tuple[str, str, str], int]) -> list[str]:
    findings = []
    for scan in scans:
        for helper, code, qualname in scan.calls:
            where = f"{scan.module}.{qualname}"
            if code is None or code not in REFUSALS:
                findings.append(f"{where}: {helper}() of {code!r}, not a registered literal")
                continue
            if helper == "refuse" and REFUSALS[code].bypassable:
                findings.append(f"{where}: refuse() of {code}, which unverified= bypasses")
            if helper in HELPERS and (scan.module, qualname) not in PRE_RUN:
                findings.append(f"{where}: {helper}() outside the pre-run functions")
        for owner, qualname in scan.replays:
            if owner != "_trajectory" and (scan.module, qualname) != REPLAY:
                findings.append(f"{scan.module}.{qualname}: {owner}.replay() outside {REPLAY[1]}")
    found = sites(scans)
    used = {code for code, _, _ in found}
    findings += [f"{code}: registered, no site" for code in sorted(set(REFUSALS) - used)]
    for key in sorted(set(found) | set(listed)):
        if found[key] != listed.get(key, 0):
            findings.append(
                f"{key}: {found[key]} site(s), refusal_sites.py says {listed.get(key, 0)}"
            )
    return findings


def rule_4(scans: list[Scan]) -> list[str]:
    findings = []
    for scan in scans:
        for attribute, owner, qualname in scan.reads:
            allowed = (scan.module, owner) in READERS or (scan.module, None) in READERS
            inside = scan.module.startswith("emulator.")
            if (inside or attribute == "_unverified") and not allowed:
                findings.append(f"{scan.module}.{qualname}: reads .{attribute}")
    return findings


def rule_5(scans: list[Scan]) -> list[str]:
    findings = []
    for scan in scans:
        for name, literal in scan.assigns:
            flagged = any(word in name.lower() for word in WORDS)
            if flagged and not literal and (scan.module, name) not in COUNTERS:
                findings.append(f"{scan.module}.{name}: a module-level {name} that isn't a str")
        for key in scan.environ:
            if any(word.upper() in key.upper() for word in WORDS):
                findings.append(f"{scan.module}: reads the environment's {key}")
    return findings


def rule_6(scans: list[Scan]) -> list[str]:
    findings = []
    for scan in scans:
        if scan.module not in BUILDERS:
            findings += [f"{scan.module}.{q}: builds an Accepted" for q in scan.accepted]
        if scan.module in ENGINE and "Checks" in scan.imports:
            findings.append(f"{scan.module}: imports Checks")
    return findings


def test_rule_1_every_raise_is_registered_or_on_the_allowlist() -> None:
    assert rule_1(EMULATOR, misuse_allowlist.MISUSE) == []
    assert sum(s.stubs for s in EMULATOR) == 2  # Observable.shape and .bind


def test_rule_2_no_raise_of_a_variable() -> None:
    assert rule_2(EMULATOR) == []


def test_rule_3_every_site_names_a_registered_code() -> None:
    assert rule_3(HELPED, refusal_sites.SITES) == []


def test_rule_4_only_the_emulator_reads_its_flag() -> None:
    assert rule_4(SCANS) == []


def test_rule_5_no_global_switch() -> None:
    assert rule_5(SCANS) == []


def test_rule_6_only_the_front_end_builds_the_engines_gate() -> None:
    assert rule_6(SCANS) == []
    assert any(s.module == "emulator._api" and s.accepted for s in SCANS)  # not vacuous
    assert any(s.module == "emulator._api" and s.replays for s in SCANS)


def test_every_allowlist_entry_names_its_wrong_argument() -> None:
    for key, (count, reason) in misuse_allowlist.MISUSE.items():
        assert count >= 1, key
        assert len(reason) > 10, key


# --- the lint catches what it should (it isn't vacuous) --------------------------------------

BAD = '''
import os
from cosmiq._errors import Checks, refuse

hatch_on = True
UNVERIFIED = os.getenv("COSMIQ_UNVERIFIED")
other = os.environ["HATCH"]
fine = os.environ.get("HOME")

class Emulator:
    def run(self, checks):
        return self._unverified

def engine(checks, code, error):
    if checks:
        raise FormatError("x")
    if code:
        raise NotImplementedError
    refuse("BLK_SIZE")
    refuse(code)
    checks.hit("BLK_DT")
    checks.fail("NOT_A_CODE")
    checks.replay(())
    _trajectory.replay(code, error)
    if error:
        raise error
    print(checks.unverified)
    return Accepted.of(()), Accepted()

def stub():
    """Abstract."""
    raise NotImplementedError
'''


def test_the_rules_flag_a_bad_module() -> None:
    bad = scan_source(BAD, "emulator._bad")
    assert rule_1([bad], {}) == [
        "('_bad', 'engine', 'FormatError'): 1 raise(s), the allowlist says 0",
        "('_bad', 'engine', 'NotImplementedError'): 1 raise(s), the allowlist says 0",
    ]
    assert bad.stubs == 1
    assert rule_2([bad]) == ["emulator._bad:26 error"]
    found = rule_3([bad], {})
    assert "emulator._bad.engine: refuse() of BLK_SIZE, which unverified= bypasses" in found
    assert "emulator._bad.engine: refuse() of None, not a registered literal" in found
    assert "emulator._bad.engine: hit() outside the pre-run functions" in found
    assert "emulator._bad.engine: fail() of 'NOT_A_CODE', not a registered literal" in found
    assert "BLK_MEMORY: registered, no site" in found
    assert any(
        line.startswith("('BLK_DT', 'emulator._bad', 'engine'): 1 site(s)") for line in found
    )
    assert rule_4([bad]) == [
        "emulator._bad.Emulator.run: reads ._unverified",
        "emulator._bad.engine: reads .unverified",
    ]
    outside = scan_source(BAD, "remote._bad")
    assert rule_4([outside]) == ["remote._bad.Emulator.run: reads ._unverified"]
    assert rule_5([bad]) == [
        "emulator._bad.hatch_on: a module-level hatch_on that isn't a str",
        "emulator._bad.UNVERIFIED: a module-level UNVERIFIED that isn't a str",
        "emulator._bad: reads the environment's COSMIQ_UNVERIFIED",
        "emulator._bad: reads the environment's HATCH",
    ]
    assert rule_1([bad], {("_bad", "gone", "FormatError"): (1, "x")})[0].startswith(
        "('_bad', 'engine', 'FormatError')"
    )
    assert "emulator._bad.engine: checks.replay() outside Emulator._call" in found
    assert not any("_trajectory.replay" in line for line in found)
    assert rule_6([bad]) == [
        "emulator._bad.engine: builds an Accepted",
        "emulator._bad.engine: builds an Accepted",
    ]
    engine = scan_source("from cosmiq._errors import STRICT, Checks\n", "emulator._engine")
    assert rule_6([engine]) == ["emulator._engine: imports Checks"]
    front = scan_source("from cosmiq._errors import Checks\nAccepted.of(())\n", "emulator._api")
    assert rule_6([front]) == []


def test_the_codes_unverified_names_are_strings() -> None:
    """Constants naming a code are exempt (contracts m11): UNVERIFIED_LOCAL_ONLY's value is
    its code."""
    scan = scan_source('UNVERIFIED_LOCAL_ONLY = "unverified_local_only"\n', "remote._build")
    assert rule_5([scan]) == []


def main() -> None:  # pragma: no cover (prints the site list for refusal_sites.py)
    for (code, module, qualname), count in sorted(sites(HELPED).items()):
        print(f"    ({code!r}, {module!r}, {qualname!r}): {count},")


if __name__ == "__main__":  # pragma: no cover
    main()
    sys.exit(0)
