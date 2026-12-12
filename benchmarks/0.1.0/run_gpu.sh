#!/usr/bin/env bash
# GPU benchmark for cosmiq 0.1.0: one exact gradient (forward + backward) of a 25-step pulse at
# 20, 22, 24 and 26 atoms (section C), and the forward step time at 20, 22 and 24 atoms (E).
#
#   bash run_gpu.sh                 # sections C and E
#   SECTIONS=C27 bash run_gpu.sh    # 27 atoms, which runs out of memory on a 24 GB card in 0.1.0
#
# Linux with an NVIDIA GPU, Python 3.12. One JSON line per result, in gpu.jsonl.
set -euo pipefail
cd "$(dirname "$0")"

WANT=a12d5d08f611433a1b2dbbc0c6050969cc02ef2d5726d86239530b430c4b488f
python3 -m venv .venvs/gpu
.venvs/gpu/bin/pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venvs/gpu/bin/pip download -q --no-deps cosmiq==0.1.0 -d .wheel
GOT=$(sha256sum .wheel/cosmiq-0.1.0-py3-none-any.whl | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { echo "wheel sha256 $GOT is not $WANT"; exit 1; }
.venvs/gpu/bin/pip install -q .wheel/cosmiq-0.1.0-py3-none-any.whl

SECTIONS=${SECTIONS:-C,E} .venvs/gpu/bin/python -B gpu_stats.py | tee -a gpu.jsonl
