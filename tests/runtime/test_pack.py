"""The packer and the image manifest (contracts R3; exit E3's packer half): selection and every
exclusion, every packer refusal by its code, the import scan, and a reproducible tarball."""

import ast
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import types
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import cosmiq as cq
from cosmiq.runtime import RefusedError, _pack, runtime
from cosmiq.runtime._manifest import ImageManifest

IMAGE = ImageManifest.local()


class Project:
    """A project in a temporary directory, its package named uniquely, imported for real."""

    def __init__(self, base: Path) -> None:
        self.name = f"p{uuid.uuid4().hex[:10]}"
        self.root = base / "proj"
        self.root.mkdir()
        self.loaded: list[str] = []

    def write(self, files: dict[str, str]) -> None:
        for relative, text in files.items():
            path = self.root / relative.replace("PKG", self.name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text.replace("PKG", self.name))

    def load(self, module: str, attribute: str = "train") -> Callable[..., Any]:
        sys.path.insert(0, str(self.root))
        try:
            loaded = importlib.import_module(module.replace("PKG", self.name))
        finally:
            sys.path.remove(str(self.root))
        function: Callable[..., Any] = getattr(loaded, attribute)
        return function

    def pack(self, files: dict[str, str], module: str, include: list[str]) -> _pack.Package:
        self.write(files)
        return _pack.pack(self.load(module), [i.replace("PKG", self.name) for i in include], IMAGE)

    def clean(self) -> None:
        for module in list(sys.modules):
            if module.split(".")[0] == self.name or module.startswith("top_"):
                del sys.modules[module]


@pytest.fixture
def project(tmp_path: Path) -> Iterator[Project]:
    made = Project(tmp_path)
    yield made
    made.clean()


def refused(
    code: str, project: Project, files: dict[str, str], module: str, include: list[str]
) -> str:
    with pytest.raises(RefusedError) as caught:
        project.pack(files, module, include)
    assert caught.value.code == code, caught.value
    return caught.value.detail


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)  # noqa: S603, S607


TRAIN = "def train(cfg):\n    return cfg\n"
ENTRY = "import json\nimport torch\nfrom . import util\nfrom PKG.models import net\n\n" + TRAIN


def test_selection_exclusions_and_the_manifest(project: Project) -> None:
    files = {
        "PKG/__init__.py": "",
        "PKG/train.py": ENTRY,
        "PKG/util.py": "X = 1\n",
        "PKG/id_utils.py": "",  # a user module, not a key
        "PKG/models/net.py": "import math\n",
        "PKG/notes.txt": "not .py: not taken",
        "PKG/.env": "SECRET=1",
        "PKG/.env.local": "SECRET=1",
        "PKG/server.KEY": "k",
        "PKG/cert.pem": "c",
        "PKG/id_rsa": "k",
        "PKG/id_ed25519.pub": "k",
        "PKG/credentials.json": "{}",
        "PKG/.netrc": "",
        "PKG/.git/config": "",
        "PKG/.aws/config": "",
        "PKG/__pycache__/x.cpython-312.pyc": "",
        "PKG/stale.pyc": "",
        "data/config.yaml": "a: 1\n",
    }
    package = project.pack(files, "PKG.train", ["PKG", "data/config.yaml"])
    name = project.name
    manifest = package.manifest
    assert package.entry == f"{name}.train:train"
    assert package.root == project.root
    assert [f["path"] for f in manifest["files"]] == [
        "data/config.yaml",
        f"{name}/__init__.py",
        f"{name}/id_utils.py",
        f"{name}/models/net.py",
        f"{name}/train.py",
        f"{name}/util.py",
    ]
    excluded = {f["path"]: f["code"] for f in manifest["excluded"]}
    excluded.pop(f"{name}/models/__pycache__/", None)  # importing it may have written one
    assert excluded == {
        f"{name}/.aws/": "EXCLUDED_DENYLIST",
        f"{name}/.env": "EXCLUDED_DENYLIST",
        f"{name}/.env.local": "EXCLUDED_DENYLIST",
        f"{name}/.git/": "EXCLUDED_DENYLIST",
        f"{name}/.netrc": "EXCLUDED_DENYLIST",
        f"{name}/__pycache__/": "EXCLUDED_PYCACHE",
        f"{name}/cert.pem": "EXCLUDED_DENYLIST",
        f"{name}/credentials.json": "EXCLUDED_DENYLIST",
        f"{name}/id_ed25519.pub": "EXCLUDED_DENYLIST",
        f"{name}/id_rsa": "EXCLUDED_DENYLIST",
        f"{name}/server.KEY": "EXCLUDED_DENYLIST",
        f"{name}/stale.pyc": "EXCLUDED_PYCACHE",
    }
    assert manifest["imports"] == {
        "package": [name],
        "image": ["json", "math", "torch"],
        "optional": [],
    }
    assert manifest["gitignore"] == "not applied"
    assert list(manifest) == [
        "format",
        "entry",
        "cosmiq",
        "python",
        "files",
        "excluded",
        "imports",
        "gitignore",
    ]
    with tarfile.open(fileobj=io.BytesIO(package.data), mode="r:gz") as tar:
        members = tar.getmembers()
        names = [f["path"] for f in manifest["files"]]
        assert [m.name for m in members] == [".cosmiq/package.json", *names]
        for m in members:
            assert (m.mode, m.uid, m.gid, m.uname, m.gname, m.mtime) == (0o644, 0, 0, "", "", 0)
            assert m.isreg()
        first = tar.extractfile(members[0])
        assert first is not None
        assert json.loads(first.read()) == manifest
    assert package.data[4:8] == b"\0\0\0\0"  # gzip mtime 0
    assert package.data[3] & 0x08 == 0  # no file name
    out = io.StringIO()
    _pack.listing(package, out)
    assert f"{name}/train.py" in out.getvalue()
    assert "excluded: " in out.getvalue()


def test_the_same_tree_packs_to_the_same_bytes(project: Project, tmp_path: Path) -> None:
    files = {"PKG/__init__.py": "", "PKG/train.py": TRAIN, "PKG/b.py": ""}
    first = project.pack(files, "PKG.train", ["PKG"])
    for path in project.root.rglob("*"):
        os.utime(path, (1_000_000_000, 1_000_000_000))
    again = _pack.pack(project.load("PKG.train"), [project.name], IMAGE)
    assert again.sha256 == first.sha256
    assert again.data == first.data
    _pack.unpack(first.data, tmp_path / "code")
    code = tmp_path / "code"
    unpacked = sorted(str(p.relative_to(code)) for p in code.rglob("*.py"))
    name = project.name
    assert unpacked == [f"{name}/__init__.py", f"{name}/b.py", f"{name}/train.py"]


def test_git_ignored_files_are_excluded_in_a_work_tree(project: Project) -> None:
    git(project.root, "init", "-q")
    files = {
        ".gitignore": "ignored.py\nbuild/\nsecrets.py\n",
        "PKG/__init__.py": "",
        "PKG/train.py": TRAIN,
        "PKG/ignored.py": "",
        "PKG/secrets.py": "",  # on the deny-list too, which comes first
        "PKG/build/x.py": "",
        "PKG/build/link": "",
    }
    project.write(files)
    os.remove(project.root / project.name / "build" / "link")
    os.symlink("/etc/passwd", project.root / project.name / "build" / "link")  # never met
    package = _pack.pack(project.load("PKG.train"), [project.name], IMAGE)
    excluded = {f["path"]: f["code"] for f in package.manifest["excluded"]}
    excluded.pop(f"{project.name}/__pycache__/", None)  # importing it may have written one
    assert excluded == {
        f"{project.name}/build/": "EXCLUDED_GITIGNORE",
        f"{project.name}/ignored.py": "EXCLUDED_GITIGNORE",
        f"{project.name}/secrets.py": "EXCLUDED_DENYLIST",
    }
    assert package.manifest["gitignore"] == "applied"
    named = _pack.pack(project.load("PKG.train"), [f"{project.name}/ignored.py"], IMAGE)
    assert named.manifest["excluded"] == [
        {"path": f"{project.name}/ignored.py", "code": "EXCLUDED_GITIGNORE"}
    ]
    with pytest.raises(cq.FormatError, match="git check-ignore failed"):
        _pack._Ignored(project.root).which(["../outside.py"])
    assert _pack._Ignored(project.root).which([]) == set()


def test_gitignore_is_not_applied_without_git(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert not _pack._Ignored(project.root).applied
    monkeypatch.setattr(shutil, "which", lambda name: "/nonexistent/git")
    assert not _pack._Ignored(project.root).applied


def test_named_files_are_taken_whatever_their_extension_unless_excluded(project: Project) -> None:
    files = {
        "PKG/__init__.py": "",
        "PKG/train.py": TRAIN,
        "weights.bin": "w",
        ".env": "SECRET=1",
    }
    package = project.pack(files, "PKG.train", ["weights.bin", ".env", "./PKG/../weights.bin"])
    paths = [f["path"] for f in package.manifest["files"]]
    assert paths == [f"{project.name}/train.py", "weights.bin"]
    assert package.manifest["excluded"] == [{"path": ".env", "code": "EXCLUDED_DENYLIST"}]
    whole = _pack.pack(project.load("PKG.train"), ["."], IMAGE)
    assert f"{project.name}/__init__.py" in [f["path"] for f in whole.manifest["files"]]


def test_files_named_inside_a_denied_directory_are_excluded(project: Project) -> None:
    files = {
        "PKG/__init__.py": "",
        "PKG/train.py": TRAIN,
        ".git/config": "[remote] url = https://token@example.com",
        "sub/.aws/config": "x",
        "home/.ssh/config": "x",
    }
    named = [".git/config", "sub/.aws/config", "./home/.ssh/config", "sub/.aws"]
    package = project.pack(files, "PKG.train", named)
    assert [f["path"] for f in package.manifest["files"]] == [f"{project.name}/train.py"]
    assert {f["path"]: f["code"] for f in package.manifest["excluded"]} == {
        ".git/config": "EXCLUDED_DENYLIST",
        "sub/.aws/config": "EXCLUDED_DENYLIST",
        "home/.ssh/config": "EXCLUDED_DENYLIST",
        "sub/.aws": "EXCLUDED_DENYLIST",
    }


WIDENED = [
    ".git-credentials",
    "token.json",
    "service-account-prod.json",
    ".pgpass",
    ".htpasswd",
    "deploy.ppk",
    "release.jks",
    "app.keystore",
    "prod.tfvars",
    "local_settings.py",
    "secrets.py",
    "api_keys.py",
    ".kube/config",
    ".docker/config.json",
    ".gnupg/pubring.kbx",
]


def test_the_widened_deny_list(project: Project) -> None:
    files = {"PKG/__init__.py": "", "PKG/train.py": TRAIN, "PKG/sort_keys_util.py": ""}
    files.update({f"PKG/{name}": "x" for name in WIDENED})
    package = project.pack(files, "PKG.train", ["PKG"])
    name = project.name
    excluded = {f["path"]: f["code"] for f in package.manifest["excluded"]}
    excluded.pop(f"{name}/__pycache__/", None)
    expect = {
        f"{name}/{w.split('/')[0]}" + ("/" if "/" in w else ""): "EXCLUDED_DENYLIST"
        for w in WIDENED
    }
    assert excluded == expect
    assert f"{name}/sort_keys_util.py" in [f["path"] for f in package.manifest["files"]]


def test_denied_names_match_any_case_and_after_normalising(project: Project) -> None:
    """m21: an upper-case denied name, and a `..` path that normalises to one."""
    files = {
        "PKG/__init__.py": "",
        "PKG/train.py": TRAIN,
        "PKG/ID_RSA": "k",
        "PKG/Token.JSON": "{}",
        ".GIT/config": "x",
        ".git/config": "x",
    }
    package = project.pack(files, "PKG.train", ["PKG", ".GIT/config", "sub/../.git/config"])
    excluded = {f["path"]: f["code"] for f in package.manifest["excluded"]}
    excluded.pop(f"{project.name}/__pycache__/", None)
    assert excluded == {
        f"{project.name}/ID_RSA": "EXCLUDED_DENYLIST",
        f"{project.name}/Token.JSON": "EXCLUDED_DENYLIST",
        ".GIT/config": "EXCLUDED_DENYLIST",
        ".git/config": "EXCLUDED_DENYLIST",
    }


IMPORTS_OF_EXCLUDED = [
    ("import secrets", "secrets.py", "secrets"),  # the stdlib's name, and a local one excluded
    ("import PKG.secrets", "PKG/secrets.py", "PKG.secrets"),
    ("from PKG import secrets", "PKG/secrets.py", "PKG.secrets"),
    ("from . import secrets", "PKG/secrets.py", "PKG.secrets"),
    ("from .credentials import KEY", "PKG/credentials.py", "PKG.credentials"),
    ("import api_keys", "api_keys.py", "api_keys"),
]


@pytest.mark.parametrize(("line", "excluded", "module"), IMPORTS_OF_EXCLUDED)
def test_an_import_of_an_excluded_module_is_refused(
    project: Project, line: str, excluded: str, module: str
) -> None:
    files = {
        "PKG/__init__.py": "",
        "PKG/train.py": f"def train(cfg):\n    {line}\n",
        excluded: "KEY = 1\n",
    }
    include = ["PKG"] if "/" in excluded else ["PKG", excluded]
    detail = refused("NOT_IN_PACKAGE", project, files, "PKG.train", include)
    name = project.name
    assert f"imports {module.replace('PKG', name)}, whose file was excluded" in detail
    assert f"({excluded.replace('PKG', name)}, EXCLUDED_DENYLIST)" in detail


def test_which_excluded_paths_are_modules() -> None:
    excluded = {
        "a/__init__.py": "EXCLUDED_GITIGNORE",
        "b/": "EXCLUDED_DENYLIST",
        "c.txt": "EXCLUDED_DENYLIST",
        "d/.git/": "EXCLUDED_DENYLIST",
        "e/f.py": "EXCLUDED_DENYLIST",
    }
    assert _pack.excluded_modules(excluded) == {
        "a": "a/__init__.py, EXCLUDED_GITIGNORE",
        "b": "b/, EXCLUDED_DENYLIST",
        "e.f": "e/f.py, EXCLUDED_DENYLIST",
    }


def test_an_ignored_directory_is_a_module_only_with_an_init(
    project: Project, tmp_path: Path
) -> None:
    """7a code audit m22: a gitignored `venv/` (or `wandb/`, `build/`) with no `__init__.py` is
    at most a namespace portion, which the installed module of that name wins over at import:
    importing it isn't refused. An ignored regular package still is (NOT_IN_PACKAGE)."""
    git(project.root, "init", "-q")
    files = {
        ".gitignore": "venv/\nmylib/\n",
        "PKG/__init__.py": "",
        "PKG/train.py": "import venv\n" + TRAIN,
        "venv/bin.py": "",
        "mylib/__init__.py": "",
    }
    package = project.pack(files, "PKG.train", ["."])
    excluded = {f["path"]: f["code"] for f in package.manifest["excluded"]}
    assert excluded["venv/"] == excluded["mylib/"] == "EXCLUDED_GITIGNORE"
    assert "venv" in package.manifest["imports"]["image"]
    project.clean()
    files["PKG/train.py"] = "import mylib\n" + TRAIN
    detail = refused("NOT_IN_PACKAGE", project, files, "PKG.train", ["."])
    assert "imports mylib, whose file was excluded (mylib/, EXCLUDED_GITIGNORE)" in detail
    root = tmp_path / "root"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("")
    (root / "loose").mkdir()
    both = {"pkg/": "EXCLUDED_GITIGNORE", "loose/": "EXCLUDED_GITIGNORE"}
    assert _pack.excluded_modules(both, root) == {"pkg": "pkg/, EXCLUDED_GITIGNORE"}
    sys.modules.pop("mylib", None)


def test_the_stdlib_secrets_is_fine_and_a_guarded_import_isnt_refused(project: Project) -> None:
    body = "import secrets\ntry:\n    import local_settings\nexcept ImportError:\n    pass\n"
    files = {"PKG/__init__.py": "", "PKG/train.py": body + TRAIN, "local_settings.py": "X = 1\n"}
    package = project.pack(files, "PKG.train", ["local_settings.py"])
    assert package.manifest["imports"]["image"] == ["secrets"]
    assert package.manifest["imports"]["optional"] == ["local_settings"]


def test_a_deep_syntax_tree_is_scanned_or_refused_by_name(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    deep = "import json\nTABLE = " + " + ".join(["1"] * 3000) + "\n"
    files = {"PKG/__init__.py": "", "PKG/train.py": TRAIN, "PKG/deep.py": deep}
    try:
        ast.parse(deep)
    except RecursionError:  # this Python's parser can't hold it: a named refusal then
        refused("PACK_SYNTAX", project, files, "PKG.train", ["PKG"])
    else:  # it parses: the scan walks it without recursion
        package = project.pack(files, "PKG.train", ["PKG"])
        assert package.manifest["imports"]["image"] == ["json"]

    def too_deep(*args: object, **kwargs: object) -> ast.Module:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(ast, "parse", too_deep)
    with pytest.raises(RefusedError, match="PACK_SYNTAX"):
        _pack.pack(project.load("PKG.train"), [project.name], IMAGE)


def test_an_excluded_entry_file_is_refused(project: Project) -> None:
    files = {"PKG/__init__.py": "", "PKG/credentials_train.py": TRAIN}
    detail = refused("NOT_IN_PACKAGE", project, files, "PKG.credentials_train", [])
    assert "EXCLUDED_DENYLIST" in detail


def test_not_a_module(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    nested = "def make():\n    def inner(cfg):\n        return cfg\n    return inner\n\n"
    project.write({"PKG/__init__.py": "", "PKG/train.py": nested + TRAIN})
    inner = project.load("PKG.train", "make")()
    candidates: list[Any] = [inner, len, object(), print]
    for function in candidates:
        with pytest.raises(RefusedError, match="NOT_A_MODULE"):
            _pack.pack(function, [], IMAGE)
    with pytest.raises(RefusedError, match="NOT_A_MODULE"):
        runtime(max_minutes=1)(inner)
    renamed = project.load("PKG.train")
    module = sys.modules[f"{project.name}.train"]
    monkeypatch.setattr(module, "train", lambda cfg: cfg)  # the name is another function now
    with pytest.raises(RefusedError, match=r"NOT_A_MODULE.*isn't that function"):
        _pack.pack(renamed, [], IMAGE)
    stray = types.ModuleType("top_stray")
    stray.__file__ = str(project.root / "elsewhere.py")
    exec(TRAIN, stray.__dict__)  # noqa: S102 (a test module)
    monkeypatch.setitem(sys.modules, "top_stray", stray)
    with pytest.raises(RefusedError, match="dotted path"):
        _pack.pack(stray.train, [], IMAGE)
    nofile = types.ModuleType("top_nofile")
    exec(TRAIN, nofile.__dict__)  # noqa: S102 (a test module)
    monkeypatch.setitem(sys.modules, "top_nofile", nofile)
    with pytest.raises(RefusedError, match=r"NOT_A_MODULE.*\.py file"):
        runtime(max_minutes=1)(nofile.train)


def test_a_function_in_a_package_init_is_its_package(project: Project) -> None:
    package = project.pack({"PKG/__init__.py": TRAIN}, "PKG", [])
    assert package.entry == f"{project.name}:train"
    assert [f["path"] for f in package.manifest["files"]] == [f"{project.name}/__init__.py"]


def test_a_walk_error_is_raised_not_skipped() -> None:
    with pytest.raises(PermissionError):
        _pack._raise(PermissionError("a directory that can't be listed"))


def test_a_main_module_maps_to_its_file(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    project.write({"script.py": "", "PKG/__init__.py": "", "PKG/run.py": ""})
    name = project.name
    cases = [
        (None, "script.py", "script:train"),
        (types.SimpleNamespace(name=f"{name}.run"), f"{name}/run.py", f"{name}.run:train"),
    ]
    for spec, file, entry in cases:
        main = types.ModuleType("__main__")
        main.__file__ = str(project.root / file)
        main.__spec__ = spec  # type: ignore[assignment]
        exec(TRAIN, main.__dict__)  # noqa: S102 (a test module)
        monkeypatch.setitem(sys.modules, "__main__", main)
        assert _pack.pack(main.train, [], IMAGE).entry == entry


def test_imports_from_neither_the_package_nor_the_image_are_refused(project: Project) -> None:
    body = "import os\n\ndef train(cfg):\n    import not_installed_anywhere.sub\n"
    detail = refused(
        "NOT_IN_IMAGE", project, {"PKG/__init__.py": "", "PKG/train.py": body}, "PKG.train", []
    )
    assert "train.py:4" in detail
    assert "not_installed_anywhere" in detail


GUARDED = """
import builtins
import typing
from typing import TYPE_CHECKING
try:
    import missing_one
except ImportError:
    import json
try:
    from . import missing_two
except (ValueError, ImportError):
    pass
try:
    import missing_three
except builtins.ImportError:
    pass
try:
    import missing_four
except* ImportError:
    pass
if TYPE_CHECKING:
    import missing_five
elif False:
    import os
if typing.TYPE_CHECKING:
    import missing_six
try:
    import os
finally:
    pass
try:
    import os
except:  # a bare except doesn't make an import optional: os is checked
    pass

def train(cfg):
    return cfg
"""


def test_guarded_imports_are_optional(project: Project) -> None:
    package = project.pack({"PKG/__init__.py": "", "PKG/train.py": GUARDED}, "PKG.train", [])
    assert package.manifest["imports"] == {
        "package": [],
        "image": ["builtins", "json", "os", "typing"],
        "optional": [
            ".missing_two",
            "missing_five",
            "missing_four",
            "missing_one",
            "missing_six",
            "missing_three",
        ],
    }
    bare = "try:\n    import missing\nexcept Exception:\n    pass\n" + TRAIN
    assert "missing" in refused("NOT_IN_IMAGE", project, {"PKG/bare.py": bare}, "PKG.bare", [])


RELATIVE_OK = """
from . import util
from . import CONSTANT
from . import *
from .models import net
from .models.net import thing
from ..sub import util as again
def train(cfg):
    return cfg
"""


def test_relative_imports_must_resolve_in_the_package(project: Project) -> None:
    files = {
        "PKG/__init__.py": "",
        "PKG/sub/__init__.py": "CONSTANT = 1\n",
        "PKG/sub/train.py": RELATIVE_OK,
        "PKG/sub/util.py": "",
        "PKG/sub/models/net.py": "thing = 1\n",
    }
    project.pack(files, "PKG.sub.train", ["PKG"])
    for n, text in enumerate(
        ("from . import missing", "from .missing import x", "from ... import x")
    ):
        bad = {f"PKG/ns/bad{n}.py": f"def train(cfg):\n    {text}\n"}  # ns: no __init__.py
        refused("NOT_IN_PACKAGE", project, bad, f"PKG.ns.bad{n}", [])
    project.write({"top_level.py": TRAIN, "top_rel.py": "from . import x\n"})
    with pytest.raises(RefusedError, match="NOT_IN_PACKAGE"):
        _pack.pack(project.load("top_level"), ["top_rel.py"], IMAGE)


def test_a_syntax_error_is_refused_with_its_place(project: Project) -> None:
    files = {"PKG/__init__.py": "", "PKG/train.py": TRAIN, "PKG/broken.py": "x = (\n"}
    assert "broken.py:1" in refused("PACK_SYNTAX", project, files, "PKG.train", ["PKG"])
    (project.root / project.name / "broken.py").write_bytes(b"x = 1\0\n")
    with pytest.raises(RefusedError, match="PACK_SYNTAX"):
        _pack.pack(project.load("PKG.train"), [project.name], IMAGE)


def test_links_and_special_files_are_refused(project: Project) -> None:
    project.write({"PKG/__init__.py": "", "PKG/train.py": TRAIN, "real/a.py": ""})
    train = project.load("PKG.train")
    root, real = project.root, project.root / "real"
    package = root / project.name
    cases: list[tuple[Path, Path | None, list[str]]] = [
        (package / "linked_dir", real, [project.name]),  # a symlinked directory
        (package / "linked.py", real / "a.py", [project.name]),
        (package / "pipe.py", None, [project.name]),  # a FIFO
        (root / "alias", real, ["alias"]),
        (root / "alias", real, ["alias/a.py"]),
    ]
    for path, target, include in cases:
        if target is None:
            os.mkfifo(path)
        else:
            os.symlink(target, path)
        try:
            with pytest.raises(RefusedError, match="NOT_REGULAR"):
                _pack.pack(train, include, IMAGE)
        finally:
            os.remove(path)
    os.symlink(project.root / project.name, project.root / "linkpkg")
    sys.path.insert(0, str(project.root))
    try:
        through = importlib.import_module("linkpkg.train")
    finally:
        sys.path.remove(str(project.root))
        sys.modules.pop("linkpkg", None)
    try:
        with pytest.raises(RefusedError, match=r"NOT_REGULAR.*linkpkg is a symlink"):
            _pack.pack(through.train, [], IMAGE)
    finally:
        sys.modules.pop("linkpkg.train", None)


def test_bad_paths_are_refused(project: Project) -> None:
    project.write({"PKG/__init__.py": "", "PKG/train.py": TRAIN})
    train = project.load("PKG.train")
    for include in ("../outside", "/etc", "x" * 256, f"{project.name}/../../outside"):
        with pytest.raises(RefusedError, match="BAD_PATH"):
            _pack.pack(train, [include], IMAGE)
    with pytest.raises(cq.FormatError, match="there's no"):
        _pack.pack(train, ["missing"], IMAGE)
    # An include path that isn't UTF-8, as Python gives one (os.fsdecode's surrogate escape),
    # is refused before the filesystem is asked, so on every filesystem (APFS can't hold one).
    with pytest.raises(RefusedError, match=r"BAD_PATH.*UTF-8"):
        _pack.pack(train, [os.fsdecode(b"\xff.py")], IMAGE)
    try:
        name = os.fsencode(project.root / project.name) + b"/\xff.py"
        fd = os.open(name, os.O_CREAT | os.O_WRONLY)
    except OSError:
        pytest.skip("this filesystem refuses names that aren't UTF-8")
    os.close(fd)
    with pytest.raises(RefusedError, match=r"BAD_PATH.*UTF-8"):
        _pack.pack(train, [project.name], IMAGE)


def test_the_caps(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {"PKG/__init__.py": "", "PKG/train.py": TRAIN, "PKG/big.py": "#" * 300}
    project.write(files)
    train = project.load("PKG.train")
    monkeypatch.setattr(_pack, "MAX_FILES", 2)
    with pytest.raises(RefusedError, match="PACK_TOO_MANY_FILES"):
        _pack.pack(train, [project.name], IMAGE)
    with pytest.raises(RefusedError, match="PACK_TOO_MANY_FILES"):
        _pack.pack(train, [f"{project.name}/__init__.py", f"{project.name}/big.py"], IMAGE)
    monkeypatch.setattr(_pack, "MAX_FILES", 2000)
    monkeypatch.setattr(_pack, "MAX_UNPACKED", 200)
    with pytest.raises(RefusedError, match=r"PACK_TOO_LARGE.*unpacked"):
        _pack.pack(train, [project.name], IMAGE)
    monkeypatch.setattr(_pack, "MAX_UNPACKED", 10_000)
    monkeypatch.setattr(_pack, "MAX_COMPRESSED", 100)
    with pytest.raises(RefusedError, match=r"PACK_TOO_LARGE.*compressed"):
        _pack.pack(train, [project.name], IMAGE)


def test_a_cosmiq_unlike_the_images_is_refused(project: Project) -> None:
    project.write({"PKG/__init__.py": "", "PKG/train.py": TRAIN})
    other = ImageManifest.from_json({**IMAGE.to_json(), "cosmiq": "0.0.0"})
    with pytest.raises(RefusedError, match="VERSION_SKEW"):
        _pack.pack(project.load("PKG.train"), [], other)


def test_the_image_manifest() -> None:
    doc = IMAGE.to_json()
    assert list(doc) == ["format", "image_id", "python", "cosmiq", "torch", "modules", "stdlib"]
    assert doc["image_id"] is None
    assert doc["cosmiq"] == cq.__version__
    assert {"cosmiq", "torch", "numpy"} <= set(doc["modules"])
    assert "json" in doc["stdlib"]
    assert ImageManifest.from_json(doc) == IMAGE
    assert IMAGE.has("json")
    assert IMAGE.has("torch")
    assert not IMAGE.has("not_installed_anywhere")
    assert ImageManifest.from_json({**doc, "image_id": "sha256:abc"}).image_id == "sha256:abc"
    broken: list[Any] = [
        [],
        {**doc, "extra": 1},
        {**doc, "format": "x"},
        {**doc, "image_id": 1},
        {**doc, "torch": ""},
        {**doc, "modules": "torch"},
        {**doc, "stdlib": [1]},
    ]
    for bad in broken:
        with pytest.raises(cq.FormatError):
            ImageManifest.from_json(bad)
