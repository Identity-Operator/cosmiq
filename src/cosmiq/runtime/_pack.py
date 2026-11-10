"""The packer (contracts R3): a runtime's code, as source, in a reproducible tarball.

1. **The entry** is `module:qualname`; the root is the module's file less its dotted path.
2. **What's taken:** the entry file, the `.py` files under each `include` directory and the files
   `include` names (any extension), relative to the root. Excluded, and listed: a deny-list of
   secret-looking names, `__pycache__` and `*.pyc`, and what git ignores (in a work tree).
3. **The walk** follows no link: any symlink, device, FIFO or socket it meets is NOT_REGULAR.
4. **Caps:** 2,000 files, 64 MiB unpacked, 16 MiB compressed.
5. **Imports** are read with `ast` (nothing runs): each must come from the package or the image
   (NOT_IN_IMAGE), relative ones must resolve (NOT_IN_PACKAGE); those under `try` with an
   ImportError handler, or under `if TYPE_CHECKING:`, are optional. Dynamic imports
   (`importlib.import_module`, `__import__`) aren't seen.
6. **The tarball:** `.cosmiq/package.json` first, then the files sorted bytewise; PAX, mode
   0o644, uid and gid 0, no names, mtime 0; gzip level 9, mtime 0, no file name. The same tree
   gives the same sha256 whatever its files' times."""

import ast
import fnmatch
import gzip
import hashlib
import io
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

from cosmiq._errors import FormatError
from cosmiq._version import __version__
from cosmiq.runtime._errors import RefusedError
from cosmiq.runtime._manifest import ImageManifest

FORMAT = "cosmiq.package/1"
MANIFEST = ".cosmiq/package.json"
MAX_FILES = 2000
MAX_UNPACKED = 64 * 1024 * 1024
MAX_COMPRESSED = 16 * 1024 * 1024
MAX_NAME = 255
"""The longest path component, in UTF-8 bytes."""

DENY_NAMES = (
    ".env*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.ppk",
    "*.jks",
    "*.keystore",
    "*.tfvars",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "credentials*",
    "service-account*.json",
    "token.json",
    "local_settings.py",
    "secrets.py",
    "*_keys.py",
    ".netrc",
    ".pypirc",
    ".npmrc",
    ".pgpass",
    ".htpasswd",
    ".git-credentials",
    ".git",
    ".ssh",
    ".aws",
    ".kube",
    ".docker",
    ".gnupg",
)
"""Names never packed, matched without regard to case against every component of a path (so a
file named inside `.git`, `.ssh` or `.aws` is excluded too); the contract's list (R3.2), widened
after the code audit. Code that imports an excluded module is refused (NOT_IN_PACKAGE)."""

GIT_TIMEOUT = 60.0


@dataclass(frozen=True)
class Package:
    """A packed runtime: its entry (`module:qualname`), root, tarball and manifest."""

    entry: str
    root: Path
    data: bytes
    sha256: str
    manifest: dict[str, Any]


def _bad_path(path: str, why: str) -> RefusedError:
    return RefusedError("BAD_PATH", f"{path}: {why}")


def _check_name(path: str) -> None:
    """BAD_PATH for a component that isn't UTF-8 or is longer than 255 bytes."""
    for part in PurePosixPath(path).parts:
        try:
            size = len(part.encode("utf-8"))
        except UnicodeEncodeError:
            raise _bad_path(ascii(path), "its name isn't UTF-8") from None
        if size > MAX_NAME:
            raise _bad_path(path, f"a component of {size} bytes, over {MAX_NAME}")


def excluded_path(path: str) -> str | None:
    """The exclusion code of the first component of `path` that takes one, or None."""
    for part in PurePosixPath(path).parts:
        code = excluded_name(part)
        if code is not None:
            return code
    return None


def excluded_name(name: str) -> str | None:
    """The exclusion code a basename takes, or None."""
    lower = name.lower()
    if any(fnmatch.fnmatchcase(lower, pattern) for pattern in DENY_NAMES):
        return "EXCLUDED_DENYLIST"
    if name == "__pycache__" or lower.endswith(".pyc"):
        return "EXCLUDED_PYCACHE"
    return None


# --- the entry -------------------------------------------------------------------------------


def entry_of(function: object) -> tuple[str, Path, PurePosixPath]:
    """`module:qualname`, the root and the entry file (relative to the root) of a module-level
    function in a `.py` file. NOT_A_MODULE otherwise."""
    qualname = getattr(function, "__qualname__", None)
    module_name = getattr(function, "__module__", None)
    if not isinstance(qualname, str) or not isinstance(module_name, str):
        raise RefusedError("NOT_A_MODULE", f"{function!r} has no module and qualified name")
    if "<locals>" in qualname:
        raise RefusedError(
            "NOT_A_MODULE",
            f"{qualname} is defined inside a function: a runtime runs a module-level function",
        )
    module = sys.modules.get(module_name)
    file = getattr(module, "__file__", None)
    if not isinstance(file, str) or not file.endswith(".py"):
        raise RefusedError(
            "NOT_A_MODULE",
            f"{module_name}.{qualname} isn't in a .py file (a notebook or the REPL): a runtime "
            "ships source files",
        )
    if module_name == "__main__":
        spec = getattr(module, "__spec__", None)
        name = getattr(spec, "name", None)
        module_name = name if isinstance(name, str) and name != "__main__" else Path(file).stem
    found: object = module
    for part in qualname.split("."):
        found = getattr(found, part, None)
    if found is not function and getattr(found, "__wrapped__", None) is not function:
        raise RefusedError(
            "NOT_A_MODULE",
            f"{module_name}.{qualname} isn't that function: the runtime imports it by name",
        )
    path = Path(os.path.abspath(file))
    parts = module_name.split(".")
    if path.name == "__init__.py":
        expected = (*parts, "__init__.py")
    else:
        expected = (*parts[:-1], parts[-1] + ".py")
    if path.parts[-len(expected) :] != expected:
        raise RefusedError(
            "NOT_A_MODULE",
            f"{path} isn't at {module_name}'s dotted path, so the root can't be found",
        )
    root = Path(*path.parts[: -len(expected)])
    return f"{module_name}:{qualname}", root, PurePosixPath(*expected)


# --- selection -------------------------------------------------------------------------------


class _Ignored:
    """git's ignore rules for paths under the root, when git is on PATH and the root is in a
    work tree; else nothing is ignored, and the manifest says "not applied"."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.git = shutil.which("git")
        self.applied = self.git is not None and self._inside()

    def _inside(self) -> bool:
        try:
            done = subprocess.run(  # noqa: S603 (git, with fixed arguments)
                [str(self.git), "rev-parse", "--is-inside-work-tree"],
                cwd=self.root,
                capture_output=True,
                timeout=GIT_TIMEOUT,
                check=False,
            )
        except OSError:
            return False
        return done.returncode == 0 and done.stdout.strip() == b"true"

    def which(self, paths: Sequence[str]) -> set[str]:
        """The paths (relative to the root) git ignores; git looks at the disk to tell a
        directory from a file."""
        if not self.applied or not paths:
            return set()
        done = subprocess.run(  # noqa: S603 (git, with fixed arguments; paths on stdin)
            [str(self.git), "check-ignore", "-z", "--stdin"],
            cwd=self.root,
            input=b"".join(p.encode("utf-8") + b"\0" for p in paths),
            capture_output=True,
            timeout=GIT_TIMEOUT,
            check=False,
        )
        if done.returncode not in (0, 1):
            message = done.stderr.decode("utf-8", "replace").strip()
            raise FormatError(f"git check-ignore failed in {self.root}: {message}")
        return {p.decode("utf-8") for p in done.stdout.split(b"\0") if p}


@dataclass
class _Selection:
    files: dict[str, Path]
    excluded: dict[str, str]
    ignored: _Ignored


def _component_links(root: Path, relative: PurePosixPath) -> None:
    """NOT_REGULAR when a directory between the root and `relative` is a symlink."""
    here = root
    for part in relative.parts[:-1]:
        here = here / part
        if here.is_symlink():
            raise RefusedError("NOT_REGULAR", f"{relative}: {here.relative_to(root)} is a symlink")


def _kind(path: Path, relative: str) -> os.stat_result:
    """lstat a path the walk met: NOT_REGULAR unless it's a regular file or a directory."""
    info = os.lstat(path)
    if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
        what = "a symlink" if stat.S_ISLNK(info.st_mode) else "not a regular file or directory"
        raise RefusedError("NOT_REGULAR", f"{relative} is {what}; a package holds regular files")
    return info


def _raise(error: OSError) -> None:
    raise error


def _walk(root: Path, top: str, selection: _Selection) -> Iterator[str]:
    """The `.py` files under `top`, excluding as it goes; no directory is skipped silently."""
    for here, dirs, files in os.walk(root / top, followlinks=False, onerror=_raise):
        base = PurePosixPath(Path(here).relative_to(root).as_posix())
        entries = [(name, True) for name in sorted(dirs)]
        entries += [(name, False) for name in sorted(files)]
        keep: list[tuple[str, bool]] = []
        for name, is_dir in entries:
            relative = str(base / name)
            _check_name(relative)
            code = excluded_name(name)
            if code is not None:
                selection.excluded[relative + ("/" if is_dir else "")] = code
            else:
                keep.append((name, is_dir))
        ignored = selection.ignored.which([str(base / name) for name, _ in keep])
        dirs[:] = []
        for name, is_dir in keep:
            relative = str(base / name)
            if relative in ignored:
                selection.excluded[relative + ("/" if is_dir else "")] = "EXCLUDED_GITIGNORE"
                continue
            if stat.S_ISDIR(_kind(root / relative, relative).st_mode):
                dirs.append(name)
            elif name.endswith(".py"):
                yield relative


def _take_file(root: Path, relative: str, selection: _Selection) -> bool:
    """Take one named file (the entry, or a file in `include`) unless it's excluded."""
    code = excluded_path(relative)
    if code is None and relative in selection.ignored.which([relative]):
        code = "EXCLUDED_GITIGNORE"
    if code is not None:
        selection.excluded[relative] = code
        return False
    _kind(root / relative, relative)
    selection.files[relative] = root / relative
    return True


def _select(root: Path, entry: PurePosixPath, include: Sequence[str]) -> _Selection:
    selection = _Selection({}, {}, _Ignored(root))
    _component_links(root, entry)
    if not _take_file(root, str(entry), selection):
        raise RefusedError(
            "NOT_IN_PACKAGE",
            f"the entry file {entry} is excluded ({selection.excluded[str(entry)]}), so the "
            "package couldn't run it",
        )
    for item in include:
        _check_name(item)
        if os.path.isabs(item):
            raise _bad_path(item, "include paths are relative to the root")
        normal = os.path.normpath(item)
        if normal == ".." or normal.startswith(".." + os.sep):
            raise _bad_path(item, f"it escapes the root, {root}")
        relative = PurePosixPath(Path(normal).as_posix())
        _component_links(root, relative)
        target = root / relative
        if not os.path.lexists(target):
            raise FormatError(f"include {item!r}: there's no {target}")
        if relative.name and (code := excluded_path(str(relative))) is not None:
            selection.excluded[str(relative)] = code
            continue
        info = _kind(target, str(relative))
        if stat.S_ISDIR(info.st_mode):
            for found in _walk(root, str(relative), selection):
                selection.files[found] = root / found
                _cap_files(selection)
        else:
            _take_file(root, str(relative), selection)
        _cap_files(selection)
    return selection


def _cap_files(selection: _Selection) -> None:
    if len(selection.files) > MAX_FILES:
        raise RefusedError(
            "PACK_TOO_MANY_FILES",
            f"more than {MAX_FILES} files; narrow include (or ignore some in .gitignore)",
        )


# --- imports ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Import:
    line: int
    level: int
    module: str | None
    names: tuple[str, ...]
    optional: bool


def _catches_import_error(handler: ast.expr | None) -> bool:
    if isinstance(handler, ast.Tuple):
        return any(_catches_import_error(element) for element in handler.elts)
    if isinstance(handler, ast.Name):
        return handler.id in ("ImportError", "ModuleNotFoundError")
    if isinstance(handler, ast.Attribute):
        return handler.attr in ("ImportError", "ModuleNotFoundError")
    return False


def _is_type_checking(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _imports(tree: ast.AST, out: list[_Import]) -> None:
    """Every import in `tree`, marked optional under a guard (R3.5), walked with a stack, so a
    deep tree (a long generated expression) can't overflow Python's."""
    stack: list[tuple[ast.AST, bool]] = [(tree, False)]
    while stack:
        node, guarded = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append(_Import(node.lineno, 0, alias.name, (), guarded))
        elif isinstance(node, ast.ImportFrom):
            names = tuple(alias.name for alias in node.names)
            out.append(_Import(node.lineno, node.level, node.module, names, guarded))
        elif isinstance(node, ast.Try | ast.TryStar):
            catches = any(_catches_import_error(handler.type) for handler in node.handlers)
            stack.extend((statement, guarded or catches) for statement in node.body)
            stack.extend(
                (child, guarded) for child in [*node.handlers, *node.orelse, *node.finalbody]
            )
        elif isinstance(node, ast.If) and _is_type_checking(node.test):
            stack.extend((statement, True) for statement in node.body)
            stack.extend((statement, guarded) for statement in node.orelse)
        else:
            stack.extend((child, guarded) for child in ast.iter_child_nodes(node))


def _module_exists(parts: Sequence[str], files: set[str]) -> bool:
    """A module, a package or a namespace directory of the package at this dotted path."""
    stem = "/".join(parts)
    return (
        f"{stem}.py" in files
        or f"{stem}/__init__.py" in files
        or any(path.startswith(stem + "/") for path in files)
    )


def _resolves(file: PurePosixPath, found: _Import, files: set[str]) -> bool:
    """Whether a relative import in `file` resolves to a file of the package. `from . import x`
    does when x is a module there, or when the package has an `__init__.py` (x may be a name it
    defines; that's only known when it runs)."""
    package = list(file.parent.parts)
    keep = len(package) - (found.level - 1)
    if not package or keep < 1:
        return False
    base = package[:keep]
    if found.module:
        return _module_exists([*base, *found.module.split(".")], files)
    has_init = f"{'/'.join(base)}/__init__.py" in files
    return all(
        name == "*" or has_init or _module_exists([*base, name], files) for name in found.names
    )


@dataclass
class _Scan:
    package: set[str]
    image: set[str]
    optional: set[str]


def excluded_modules(excluded: dict[str, str], root: Path | None = None) -> dict[str, str]:
    """The dotted modules (and packages) whose files were excluded: name → "path, code". Given
    the `root`, an excluded directory counts only when it's a regular package (it holds an
    `__init__.py`): one without is at most a namespace portion, which an installed package of
    that name wins over at import, so a gitignored `wandb/`, `venv/` or `build/` doesn't make
    `import wandb` refused (7a code audit m22). A module that's missing is still NOT_IN_IMAGE."""
    out: dict[str, str] = {}
    for path, code in excluded.items():
        parts = list(PurePosixPath(path.rstrip("/")).parts)
        if not path.endswith("/"):
            if not parts[-1].endswith(".py"):
                continue
            parts[-1] = parts[-1].removesuffix(".py")
            if parts[-1] == "__init__":
                parts.pop()
        elif root is not None and not (root / path / "__init__.py").is_file():
            continue
        if parts and all(part.isidentifier() for part in parts):
            out[".".join(parts)] = f"{path}, {code}"
    return out


def _imported(file: PurePosixPath, found: _Import) -> list[str]:
    """The dotted modules an import would load: each prefix of its module, and each name it
    takes from it (a submodule, maybe), relative ones from the importing file's package."""
    if found.level:
        package = list(file.parent.parts)
        base = package[: max(0, len(package) - (found.level - 1))]
    else:
        base = []
    module = [*base, *(found.module.split(".") if found.module else [])]
    named = [[*module, name] for name in found.names if name != "*"]
    prefixes = [".".join(module[:n]) for n in range(1, len(module) + 1)]
    return prefixes + [".".join(parts) for parts in named]


def _scan(
    file: str,
    data: bytes,
    files: set[str],
    image: ImageManifest,
    scan: _Scan,
    excluded: dict[str, str],
) -> None:
    try:
        tree = ast.parse(data, filename=file)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        line = getattr(error, "lineno", None) or 0
        raise RefusedError("PACK_SYNTAX", f"{file}:{line}: {error!r}") from None
    found_imports: list[_Import] = []
    _imports(tree, found_imports)
    found_imports.sort(key=lambda found: found.line)
    tops = {PurePosixPath(p).parts[0].removesuffix(".py") for p in files if p.endswith(".py")}
    for found in found_imports:
        text = f"{file}:{found.line}: {'.' * found.level}{found.module or ''}"
        gone = [m for m in _imported(PurePosixPath(file), found) if m in excluded]
        if gone and not found.optional:
            raise RefusedError(
                "NOT_IN_PACKAGE",
                f"{text} imports {gone[0]}, whose file was excluded ({excluded[gone[0]]}): the "
                "run wouldn't have it (or would get another module of that name)",
            )
        if found.level:
            if _resolves(PurePosixPath(file), found, files):
                continue
            if found.optional:
                scan.optional.add("." * found.level + (found.module or ",".join(found.names)))
                continue
            raise RefusedError("NOT_IN_PACKAGE", f"{text} isn't a module of the package")
        top = (found.module or "").split(".")[0]
        if found.optional:
            scan.optional.add(top)
        elif top in tops:
            scan.package.add(top)
        elif image.has(top):
            scan.image.add(top)
        else:
            raise RefusedError(
                "NOT_IN_IMAGE",
                f"{text}: {top} is neither in the package nor installed in the image (add its "
                "directory to include; packages can't be installed in v1)",
            )


# --- the package -----------------------------------------------------------------------------


def pack(function: Callable[..., object], include: Sequence[str], image: ImageManifest) -> Package:
    """Pack a runtime's function and its `include` (R3) against an image's manifest."""
    if image.cosmiq != __version__:
        raise RefusedError(
            "VERSION_SKEW",
            f"this cosmiq is {__version__}, the image's is {image.cosmiq}: install the image's",
        )
    entry, root, entry_file = entry_of(function)
    selection = _select(root, entry_file, include)
    contents: dict[str, bytes] = {}
    unpacked = 0
    for relative in sorted(selection.files, key=lambda p: p.encode("utf-8")):
        data = _read(selection.files[relative], relative, MAX_UNPACKED - unpacked)
        unpacked += len(data)
        contents[relative] = data
    scan = _Scan(set(), set(), set())
    names = set(contents)
    gone = excluded_modules(selection.excluded, root)
    for relative, data in contents.items():
        if relative.endswith(".py"):
            _scan(relative, data, names, image, scan, gone)
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "entry": entry,
        "cosmiq": __version__,
        "python": platform.python_version(),
        "files": [
            {"path": p, "bytes": len(d), "sha256": hashlib.sha256(d).hexdigest()}
            for p, d in contents.items()
        ],
        "excluded": [
            {"path": p, "code": selection.excluded[p]}
            for p in sorted(selection.excluded, key=lambda p: p.encode("utf-8"))
        ],
        "imports": {
            "package": sorted(scan.package),
            "image": sorted(scan.image),
            "optional": sorted(scan.optional),
        },
        "gitignore": "applied" if selection.ignored.applied else "not applied",
    }
    text = json.dumps(manifest, ensure_ascii=True, separators=(",", ":")) + "\n"
    data = _tarball([(MANIFEST, text.encode("ascii")), *contents.items()])
    if len(data) > MAX_COMPRESSED:
        raise RefusedError("PACK_TOO_LARGE", f"{len(data)} bytes compressed, over {MAX_COMPRESSED}")
    return Package(entry, root, data, hashlib.sha256(data).hexdigest(), manifest)


def _read(path: Path, relative: str, room: int) -> bytes:
    """A file's bytes, PACK_TOO_LARGE once the package's unpacked bytes pass the cap."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as file:
        data = file.read(room + 1)
    if len(data) > room:
        raise RefusedError(
            "PACK_TOO_LARGE", f"{relative} takes the package past {MAX_UNPACKED} bytes unpacked"
        )
    return data


def _tarball(members: Sequence[tuple[str, bytes]]) -> bytes:
    raw = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=raw, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.type = tarfile.REGTYPE
            tar.addfile(info, io.BytesIO(data))
    return raw.getvalue()


def unpack(data: bytes, directory: Path) -> None:
    """Unpack a package into `directory`, with tarfile's "data" filter."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(directory, filter="data")


def listing(package: Package, out: IO[str]) -> None:
    """The file list and the exclusions, as `train.local` prints them before a run."""
    manifest = package.manifest
    files = manifest["files"]
    total = sum(f["bytes"] for f in files)
    print(
        f"cosmiq.runtime: {package.entry} from {package.root} ({len(files)} files, {total} bytes, "
        f"gitignore {manifest['gitignore']}):",
        file=out,
    )
    for f in files:
        print(f"  {f['path']} ({f['bytes']} bytes)", file=out)
    for f in manifest["excluded"]:
        print(f"  excluded: {f['path']} ({f['code']})", file=out)
