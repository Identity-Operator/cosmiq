#!/usr/bin/env bash
# Sets up the project environment in CI: `ci/setup.sh <python> [uv sync args...]`.
# On Linux, torch comes from PyTorch's CPU-only index (no CUDA download); the lock keeps
# PyPI's torch, so GPU machines still get the CUDA build. Jobs then run with UV_NO_SYNC=1.
set -euo pipefail
py="$1"
shift
if [[ "$(uname -s)" == "Linux" ]]; then
  uv sync --python "$py" --no-install-package torch "$@"
  # The lock holds two torch lines: Intel macOS's 2.2.x (its marker has
  # sys_platform == 'darwin') and everyone else's. Take the other one.
  version=$(uv export --no-hashes --format requirements-txt "$@" | grep '^torch==' \
    | grep -v "sys_platform == 'darwin'" | sed -n 's/^torch==\([^ ;]*\).*/\1/p' | head -1)
  echo "torch ${version} (CPU wheel)"
  uv pip install "torch==${version}" --index-url https://download.pytorch.org/whl/cpu
else
  uv sync --python "$py" "$@"
fi
