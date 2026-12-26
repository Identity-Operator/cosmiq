"""Every getting-started tutorial, docs/tutorials/0N_*.py, and the README's examples run as
written: each in a fresh interpreter, warnings as errors, the tutorials in their quick mode
(COSMIQ_TUTORIAL_QUICK=1). One that imports a requirement's package (PennyLane, Qiskit,
cosmiq.qec or scikit-learn) is skipped where that requirement isn't installed (the Intel Mac).
The algorithm pages, also in docs/tutorials/ but named by their slug, have no quick mode:
tests/test_algorithms.py runs them in full, and decides their requirements with `requirements`
too."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from tools.api_snapshot import installed

ROOT = Path(__file__).resolve().parent.parent
TUTORIALS = sorted((ROOT / "docs" / "tutorials").glob("[0-9][0-9]_*.py"))
"""The getting-started tutorials, 01_ to 07_: the folder's other scripts are the algorithm pages."""
README = ROOT / "README.md"
HAS_PENNYLANE = installed("pennylane")  # not find_spec: tests/pennylane/ would fool it
REQUIREMENTS = {
    # requirement: (the imports that need it, the distribution that says it's installed)
    "pennylane": (r"^\s*(import|from) pennylane\b", "pennylane"),
    "qiskit": (
        r"^\s*((import|from) (qiskit|cosmiq\.qiskit|cosmiq\.library\.iqp)\b"
        r"|from cosmiq import [^\n]*\bqiskit\b|from cosmiq\.library import [^\n]*\biqp\b)",
        "qiskit",
    ),
    "qec": (r"^\s*(from cosmiq import qec|(import|from) (stim|cosmiq\.qec))\b", "stim"),
    "scikit-learn": (r"^\s*(import|from) sklearn\b", "scikit-learn"),
}
"""docs/_ext/cosmiq_docs.py's REQUIREMENTS, mirrored exactly (the docs group isn't installed
here), with each one's distribution. pennylane, qiskit and qec are cosmiq's extras (and pytest
marks); scikit-learn is the examples group's."""
EXTRAS = ("pennylane", "qiskit", "qec")


def uses_pennylane(code: str) -> bool:
    return re.search(r"^\s*(import|from) pennylane\b", code, re.M) is not None


def requirements(code: str) -> list[str]:
    """Every requirement a script has (each whose import it has), in REQUIREMENTS' order. docs/
    _ext/cosmiq_docs.py decides it the same way, for the Colab copy's install cell."""
    return [name for name, (pattern, _) in REQUIREMENTS.items() if re.search(pattern, code, re.M)]


def missing(code: str) -> list[str]:
    """The requirements a script has that aren't installed here."""
    return [name for name in requirements(code) if not installed(REQUIREMENTS[name][1])]


def skip_if_missing(path: Path, code: str) -> None:
    absent = missing(code)
    if absent:
        pytest.skip(f"{path.name} needs {', '.join(absent)}, not installed here")


def marks(code: str) -> list[pytest.MarkDecorator]:
    """The pytest marks of a script's extras (scikit-learn has none)."""
    return [getattr(pytest.mark, name) for name in requirements(code) if name in EXTRAS]


def run(code: str, cwd: Path, quick: bool = True) -> subprocess.CompletedProcess[str]:
    """`code` in a fresh interpreter, warnings as errors; quick sets COSMIQ_TUTORIAL_QUICK=1, and
    without it the variable is unset (the algorithm pages run in full)."""
    env = {key: value for key, value in os.environ.items() if key != "COSMIQ_TUTORIAL_QUICK"}
    return subprocess.run(  # noqa: S603 (our own interpreter and documents)
        [sys.executable, "-W", "error", "-c", code],
        cwd=cwd,
        env={**env, "COSMIQ_TUTORIAL_QUICK": "1"} if quick else env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def cases(paths: list[Path]) -> list[object]:
    return [
        pytest.param(path, id=path.name, marks=marks(path.read_text("utf-8"))) for path in paths
    ]


@pytest.mark.parametrize("path", cases(TUTORIALS))
def test_the_tutorial_runs(path: Path, tmp_path: Path) -> None:
    code = path.read_text(encoding="utf-8")
    skip_if_missing(path, code)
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


def test_each_requirements_import_is_recognised() -> None:
    assert requirements("import torch\nimport pennylane as qml\n") == ["pennylane"]
    assert requirements("from qiskit import QuantumCircuit, transpile\n") == ["qiskit"]
    assert requirements("import numpy as np\n\nfrom cosmiq import qec\n") == ["qec"]
    assert requirements("import stim\n") == ["qec"]
    assert requirements("import cosmiq as cq\nimport qiskit_aer\n# see qiskit's docs\n") == []
    assert requirements("from cosmiq.qiskit import SamplerV2, target\n") == ["qiskit"]
    assert requirements("import cosmiq.qiskit\n") == ["qiskit"]
    assert requirements("from cosmiq import qec, qiskit\n") == ["qiskit", "qec"]
    assert requirements("from cosmiq.library import graphs, iqp\n") == ["qiskit"]
    assert requirements("from cosmiq.library import graphs, mis\n") == []
    assert requirements("from sklearn.svm import SVC\n") == ["scikit-learn"]
    assert requirements("import sklearn\n# see sklearn_extra\n") == ["scikit-learn"]
    both = "import numpy as np\nfrom sklearn.svm import SVC\n\nfrom cosmiq.library import iqp\n"
    assert requirements(both) == ["qiskit", "scikit-learn"]


def test_each_tutorials_requirements_are_its_extra() -> None:
    """The tutorials' Colab install cells are as before the algorithm pages: one extra or none."""
    found = {path.stem: requirements(path.read_text("utf-8")) for path in TUTORIALS}
    assert found == {
        "01_detuning_sweep": [],
        "02_pennylane_variational": ["pennylane"],
        "03_pennylane_mis": ["pennylane"],
        "04_remote_offline": [],
        "05_qiskit_digital": ["qiskit"],
        "06_qec_atom_loss": ["qec"],
        "07_practice_run": [],
    }
