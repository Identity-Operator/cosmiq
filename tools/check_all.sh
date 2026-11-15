#!/usr/bin/env bash
# Runs the same checks as CI, locally: format, lint, types, tests with per-file coverage,
# the public-API snapshot, release-note lint and the package build.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run ruff format --check .
# No cache: ruff's import sorting reads first-party names from the directory tree, which its
# cache doesn't track (a renamed tests/ directory once hid an error until a clean checkout).
uv run ruff check --no-cache .
uv run mypy
# PennyLane can't be installed on the Intel Mac (numpy >= 2 against torch 2.2): its plugin's
# tests skip there, so its files leave coverage too; CI's jobs with the extra cover them.
if ! uv run python -c "import pennylane" >/dev/null 2>&1; then
  echo "no PennyLane here: cosmiq/pennylane/ is left out of coverage (docs/dev/stage-3.md)"
  export COSMIQ_COVERAGE_OMIT="*/cosmiq/pennylane/*"
fi
# Qiskit can't be installed there either (numpy >= 2): cosmiq/qiskit/ leaves coverage the same way.
if ! uv run python -c "import qiskit" >/dev/null 2>&1; then
  echo "no Qiskit here: cosmiq/qiskit/ and library/_iqp.py are left out of coverage (docs/qiskit.md)"
  export COSMIQ_COVERAGE_OMIT_QISKIT="*/cosmiq/qiskit/*"
  export COSMIQ_COVERAGE_OMIT_IQP="*/cosmiq/library/_iqp.py"
fi
# Nor the qec extra (Stim, networkx): cosmiq/qec/ leaves coverage the same way (docs/qec.md).
if ! uv run python -c "import stim, networkx" >/dev/null 2>&1; then
  echo "no Stim or networkx here: cosmiq/qec/ is left out of coverage (docs/qec.md)"
  export COSMIQ_COVERAGE_OMIT_QEC="*/cosmiq/qec/*"
fi
# 6c-2's two N = 13 cells run at every gate (8.2 audit m1): 0 skips them only when set by hand.
export COSMIQ_EXIT_M="${COSMIQ_EXIT_M-1}"
uv run pytest --cov --cov-report=term --cov-report=json
uv run python -m tools.check_coverage coverage.json
uv run python -m tools.api_snapshot
uv run reno lint
rm -rf dist && uv run python -m build --outdir dist >/dev/null && uv run twine check --strict dist/*
echo "all checks passed"
