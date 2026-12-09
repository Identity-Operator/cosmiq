#!/usr/bin/env bash
# Builds one venv per SDK under venvs/, from the exact pins in requirements/ (Linux, Python 3.12).
#
#   bash setup.sh cpu     # cosmiq scipy bloqade braket pulser pennylane
#   bash setup.sh gpu     # cosmiq scipy pennylane-gpu (needs an NVIDIA GPU and driver)
#   PYTHON=/path/to/python3.12 bash setup.sh cpu
#
# cosmiq 0.1.0 comes from PyPI; its wheel's sha256 is checked before it is installed.
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:?cpu or gpu}
PY=${PYTHON:-python3.12}
WANT=a12d5d08f611433a1b2dbbc0c6050969cc02ef2d5726d86239530b430c4b488f

venv() {  # venv <name>: a fresh venv with an up-to-date pip
  rm -rf "venvs/$1"
  "$PY" -m venv "venvs/$1"
  "venvs/$1/bin/pip" install -q --upgrade pip
}

cosmiq() {
  venv cosmiq
  rm -rf .wheel
  venvs/cosmiq/bin/pip download -q --no-deps cosmiq==0.1.0 -d .wheel
  GOT=$(sha256sum .wheel/cosmiq-0.1.0-py3-none-any.whl | cut -d' ' -f1)
  [ "$GOT" = "$WANT" ] || { echo "cosmiq wheel sha256 $GOT is not $WANT" >&2; exit 1; }
  venvs/cosmiq/bin/pip install -q .wheel/cosmiq-0.1.0-py3-none-any.whl -r requirements/cosmiq.txt
}

plain() {  # plain <name>: requirements/<name>.txt into venvs/<name>
  venv "$1"
  "venvs/$1/bin/pip" install -q -r "requirements/$1.txt"
}

case "$WHAT" in
  cpu) cosmiq; for v in scipy bloqade braket pulser pennylane; do plain "$v"; done ;;
  gpu) cosmiq; plain scipy; plain pennylane-gpu ;;
  *) echo "usage: bash setup.sh cpu|gpu" >&2; exit 1 ;;
esac

for v in venvs/*/; do
  printf '%s: ' "$(basename "$v")"
  "$v/bin/python" -c 'import sys; print("Python", sys.version.split()[0])'
done
venvs/cosmiq/bin/python -c 'import cosmiq, torch; print("cosmiq", cosmiq.__version__, "torch", torch.__version__, "CUDA", torch.cuda.is_available())'
