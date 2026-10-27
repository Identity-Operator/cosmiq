"""Every tutorial, docs/tutorials/*.py, and the README's examples run as written: each in a
fresh interpreter, warnings as errors, the tutorials in their quick mode
(COSMIQ_TUTORIAL_QUICK=1, docs/dev/stage-3.md). One that imports PennyLane is skipped where
PennyLane isn't installed (the Intel Mac)."""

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


def uses_pennylane(code: str) -> bool:
    return re.search(r"^\s*(import|from) pennylane\b", code, re.M) is not None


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
    return [
        pytest.param(
            path,
            id=path.name,
            marks=[pytest.mark.pennylane] if uses_pennylane(path.read_text("utf-8")) else [],
        )
        for path in paths
    ]


@pytest.mark.parametrize("path", cases(TUTORIALS))
def test_the_tutorial_runs(path: Path, tmp_path: Path) -> None:
    code = path.read_text(encoding="utf-8")
    if uses_pennylane(code) and not HAS_PENNYLANE:
        pytest.skip(f"{path.name} imports pennylane, which isn't installed here")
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
