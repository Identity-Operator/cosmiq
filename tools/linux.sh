#!/usr/bin/env bash
# Runs a command in Linux with the pennylane extra installed, for what an Intel Mac can't run
# (docs/pennylane.md). Needs a docker daemon: on the Mac, `colima start`.
#
#   tools/linux.sh                                       # a shell
#   tools/linux.sh uv run pytest tests/plugin            # one command
#   tools/linux.sh bash tools/check_all.sh               # every check, on Linux
#
# The checkout is mounted at /work. Its environment lives in a docker volume of its own (one
# per checkout, so parallel worktrees don't share one), set up by ci/setup.sh as CI's jobs are
# (CPU-only torch) and set up again whenever uv.lock, pyproject.toml, ci/setup.sh or the extras
# and groups it syncs change.
set -euo pipefail
cd "$(dirname "$0")/.."
image=cosmiq-linux:$(shasum ci/linux.Dockerfile | cut -c1-10)  # rebuilt when it changes
if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker build -q -t "$image" -f ci/linux.Dockerfile ci >/dev/null
fi
key=$(printf %s "$PWD" | shasum | cut -c1-10)
tty=()
[ -t 0 ] && [ -t 1 ] && tty=(-it)
[ "$#" -eq 0 ] && set -- bash
exec docker run --rm ${tty[@]+"${tty[@]}"} \
  -v "$PWD":/work \
  -v "cosmiq-venv-$key":/opt/venv \
  -v cosmiq-uv-cache:/root/.cache/uv \
  -v "cosmiq-pycache-$key":/tmp/pycache \
  "$image" bash -c '
    set -euo pipefail
    sync=(--extra pennylane --extra qiskit --extra qec --group upstream --group plugin-test
      --group qiskit-check --group qec-check --group examples)
    want=$( (cat uv.lock pyproject.toml ci/setup.sh; echo "${sync[*]}") | sha256sum | cut -c1-16)
    if [ "$(cat /opt/venv/.cosmiq-setup 2>/dev/null)" != "$want" ]; then
      echo "setting up the Linux environment (ci/setup.sh) ..." >&2
      ci/setup.sh 3.12 "${sync[@]}" >&2
      echo "$want" > /opt/venv/.cosmiq-setup
    fi
    exec "$@"
  ' linux "$@"
