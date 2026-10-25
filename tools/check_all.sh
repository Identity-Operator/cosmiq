#!/usr/bin/env bash
# Runs the same checks as CI, locally: format, lint, types, tests with per-file coverage,
# the public-API snapshot, release-note lint and the package build.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest --cov --cov-report=term --cov-report=json
uv run python -m tools.check_coverage coverage.json
uv run python -m tools.api_snapshot
uv run reno lint
rm -rf dist && uv run python -m build --outdir dist >/dev/null && uv run twine check --strict dist/*
echo "all checks passed"
