#!/usr/bin/env bash
# Sets up the project environment in CI: `ci/setup.sh <python> [uv sync args...]`.
# On Linux, torch comes from PyTorch's CPU-only index (no CUDA download); the lock keeps
# PyPI's torch, so GPU machines still get the CUDA build. Jobs then run with UV_NO_SYNC=1.
set -euo pipefail
py="$1"
shift
if [[ "$(uname -s)" == "Linux" ]]; then
  uv sync --python "$py" --no-install-package torch "$@"
  version=$(uv export --no-hashes --format requirements-txt "$@" | sed -n 's/^torch==\([^ ;]*\).*/\1/p' | head -1)
  uv pip install "torch==${version}" --index-url https://download.pytorch.org/whl/cpu
else
  uv sync --python "$py" "$@"
fi
