"""Every tutorial, docs/tutorials/*.py, and the README's examples run as written: each in a
fresh interpreter, warnings as errors, the tutorials in their quick mode
(COSMIQ_TUTORIAL_QUICK=1, docs/dev/stage-3.md). One that imports an extra's package (PennyLane,
Qiskit, or cosmiq.qec) is skipped where that extra isn't installed (the Intel Mac)."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from tools.api_snapshot import installed

ROOT = Path(__file__).resolve().parent.parent
TUTORIALS = sorted((ROOT / "docs" / "tutorials").glob("*.py"))
README = ROOT / "README.md"
HAS_PENNYLANE = installed("pennylane")  # not find_spec: tests/pennylane/ would fool it
EXTRAS = {
    # extra: (an import that needs it, the distribution that says it's installed)
    "pennylane": (r"^\s*(import|from) pennylane\b", "pennylane"),
    "qiskit": (r"^\s*(import|from) qiskit\b", "qiskit"),
    "qec": (r"^\s*(from cosmiq import qec|(import|from) (stim|cosmiq\.qec))\b", "stim"),
}


def uses_pennylane(code: str) -> bool:
    return re.search(r"^\s*(import|from) pennylane\b", code, re.M) is not None


def extra(code: str) -> str | None:
    """The extra a tutorial needs (the first whose import it has), or None. docs/_ext/
    cosmiq_docs.py decides it the same way, for the Colab copy's install cell."""
    found = (name for name, (pattern, _) in EXTRAS.items() if re.search(pattern, code, re.M))
    return next(found, None)


def run(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 (our own interpreter and documents)
        [sys.executable, "-W", "error", "-c", code],
        cwd=cwd,
        env={**os.environ, "COSMIQ_TUTORIAL_QUICK": "1"},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def cases(paths: list[Path]) -> list[object]:
    params: list[object] = []
    for path in paths:
        name = extra(path.read_text("utf-8"))
        marks = [] if name is None else [getattr(pytest.mark, name)]
        params.append(pytest.param(path, id=path.name, marks=marks))
    return params


@pytest.mark.parametrize("path", cases(TUTORIALS))
def test_the_tutorial_runs(path: Path, tmp_path: Path) -> None:
    code = path.read_text(encoding="utf-8")
    name = extra(code)
    if name is not None and not installed(EXTRAS[name][1]):
        pytest.skip(f"{path.name} needs the {name} extra, which isn't installed here")
    result = run(code, tmp_path)
    assert result.returncode == 0, result.stderr


def test_the_first_tutorial_is_the_detuning_sweep() -> None:
    assert TUTORIALS[0].name == "01_detuning_sweep.py"
    assert not uses_pennylane(TUTORIALS[0].read_text(encoding="utf-8"))


def test_the_readme_examples_run(tmp_path: Path) -> None:
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
    plain = [block for block in blocks if not uses_pennylane(block)]
    assert plain, "the README has an example without PennyLane"
    result = run("\n".join(plain), tmp_path)
    assert result.returncode == 0, result.stderr
    for block in blocks:
        if uses_pennylane(block) and HAS_PENNYLANE:
            result = run("\n".join([*plain, block]), tmp_path)
            assert result.returncode == 0, result.stderr


def test_a_pennylane_import_is_recognised() -> None:
    assert uses_pennylane("import torch\nimport pennylane as qml\n")
    assert uses_pennylane("from pennylane import numpy as np")
    assert not uses_pennylane("import pennylane_lightning\n# see pennylane docs")


def test_each_extras_import_is_recognised() -> None:
    assert extra("import torch\nimport pennylane as qml\n") == "pennylane"
    assert extra("from qiskit import QuantumCircuit, transpile\n") == "qiskit"
    assert extra("import numpy as np\n\nfrom cosmiq import qec\n") == "qec"
    assert extra("import stim\n") == "qec"
    assert extra("import cosmiq as cq\nimport qiskit_aer\n# see qiskit's docs\n") is None
