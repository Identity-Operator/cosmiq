#!/usr/bin/env bash
# The GPU memory probe behind data/a1-gpu and data/gate-gpu: one exact gradient at 26, 27 and 28
# atoms on one NVIDIA card, its peak memory (torch.cuda.max_memory_allocated) and its time, on
# cosmiq 0.1.0 and 0.1.1 from PyPI (each wheel's sha256 checked) with torch 2.15.0.
#
#   bash run_gpu.sh              # every row below, appended to out/gpu.jsonl
#   bash run_gpu.sh 27           # only 0.1.1 at 27 atoms, with and without a gradient
#   PYTHON=/path/to/python3.12 bash run_gpu.sh
#
# Linux with an NVIDIA GPU and driver, Python 3.12.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3.12}
declare -A SHA=(
  [0.1.0]=a12d5d08f611433a1b2dbbc0c6050969cc02ef2d5726d86239530b430c4b488f
  [0.1.1]=4c53c36df6173c315672bd246f1f560dbd9fdb69a618b5c7eca79675247aed97
)
mkdir -p out/grads

venv() {  # venv <version>: venvs/cosmiq-<version> with that wheel and requirements-gpu.txt
  local v=$1 d=venvs/cosmiq-$1
  [ -x "$d/bin/python" ] && return
  "$PY" -m venv "$d"
  "$d/bin/pip" install -q --upgrade pip
  "$d/bin/pip" download -q --no-deps "cosmiq==$v" -d .wheel
  local got
  got=$(sha256sum ".wheel/cosmiq-$v-py3-none-any.whl" | cut -d' ' -f1)
  [ "$got" = "${SHA[$v]}" ] || { echo "cosmiq $v wheel sha256 $got is not ${SHA[$v]}" >&2; exit 1; }
  "$d/bin/pip" install -q ".wheel/cosmiq-$v-py3-none-any.whl" -r requirements-gpu.txt
}

probe() {  # probe <version> <config json>: one fresh process, one row
  "venvs/cosmiq-$1/bin/python" -B gpu_a1.py grad "$2" | tee -a out/gpu.jsonl
}

venv 0.1.1
if [ "${1:-all}" = 27 ]; then
  probe 0.1.1 '{"n": 27, "cells": 25, "grid": [3, 9], "grad": true, "tree": "0.1.1"}'
  probe 0.1.1 '{"n": 27, "cells": 25, "grid": [3, 9], "grad": false, "tree": "0.1.1"}'
  exit 0
fi
venv 0.1.0
probe 0.1.0 '{"n": 26, "cells": 25, "grid": [2, 13], "grad": true, "tree": "0.1.0", "save": "out/grads/g26-0.1.0.pt"}'
probe 0.1.1 '{"n": 26, "cells": 25, "grid": [2, 13], "grad": true, "tree": "0.1.1", "against": "out/grads/g26-0.1.0.pt"}'
probe 0.1.1 '{"n": 27, "cells": 25, "grid": [3, 9], "grad": true, "tree": "0.1.1"}'
probe 0.1.1 '{"n": 27, "cells": 25, "grid": [3, 9], "grad": false, "tree": "0.1.1"}'
probe 0.1.1 '{"n": 28, "cells": 25, "grid": [4, 7], "grad": true, "tree": "0.1.1"}'
probe 0.1.0 '{"n": 27, "cells": 25, "grid": [3, 9], "grad": true, "tree": "0.1.0"}'
