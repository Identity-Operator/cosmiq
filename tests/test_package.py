import json
import subprocess
import sys
from importlib.metadata import version

import cosmiq


def test_version_matches_the_installed_metadata() -> None:
    assert cosmiq.__version__ == version("cosmiq")


def test_every_exported_name_exists() -> None:
    # The full list is guarded by api/public_api.txt (tests/test_public_api.py).
    assert {"__version__", "CosmiqDeprecationWarning", "AnalogProgram"} <= set(cosmiq.__all__)
    for name in cosmiq.__all__:
        assert hasattr(cosmiq, name), name


def test_importing_the_emulator_adds_no_sympy_triton_or_scipy() -> None:
    # What `import cosmiq.emulator` adds beyond `import torch` on this very torch, so that
    # torch's own imports don't count (v0.1.1 plan M2); in a fresh interpreter, since pytest's
    # sys.modules is shared. torch.utils.checkpoint pulled in sympy (about 0.6 s on torch 2.5.1)
    # until it was imported where a gradient run uses it.
    code = (
        "import json, sys, torch\nbefore = set(sys.modules)\nimport cosmiq.emulator\n"
        "print(json.dumps(sorted(set(sys.modules) - before)))\n"
    )
    result = subprocess.run(  # noqa: S603 (our own interpreter and code)
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False
    )
    assert result.returncode == 0, result.stderr
    added = json.loads(result.stdout.splitlines()[-1])
    assert "cosmiq.emulator._engine" in added  # it did import the emulator
    heavy = [m for m in added if m.split(".")[0] in ("sympy", "triton", "scipy")]
    assert heavy == []
