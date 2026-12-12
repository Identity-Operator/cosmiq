#!/usr/bin/env bash
# CPU accuracy check for cosmiq 0.1.0: every atom's final Rydberg density against a reference from
# SciPy's DOP853 integrator (results/numpy.json), at three cosmiq settings per size.
#
#   bash run_cpu.sh            # 10, 12, 14 and 16 atoms
#   bash run_cpu.sh 10 12      # chosen sizes
#   T=8 bash run_cpu.sh        # threads for cosmiq (default 15)
#
# Linux, Python 3.12. Results are appended to results-f8/pa_cosmiq.jsonl.
set -euo pipefail
cd "$(dirname "$0")"
NS=${*:-10 12 14 16}
T=${T:-15}
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T

# cosmiq 0.1.0 from PyPI, checked against the published wheel's sha256, on PyTorch 2.8.0 (CPU).
WANT=a12d5d08f611433a1b2dbbc0c6050969cc02ef2d5726d86239530b430c4b488f
python3 -m venv .venvs/cosmiq
.venvs/cosmiq/bin/pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venvs/cosmiq/bin/pip download -q --no-deps cosmiq==0.1.0 -d .wheel
GOT=$(sha256sum .wheel/cosmiq-0.1.0-py3-none-any.whl | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { echo "wheel sha256 $GOT is not $WANT"; exit 1; }
.venvs/cosmiq/bin/pip install -q .wheel/cosmiq-0.1.0-py3-none-any.whl

cd results-f8
# cosmiq tries its three settings (2 ns tol 1e-5, 2 ns tol 1e-6, 1 ns tol 1e-6) at each size.
../.venvs/cosmiq/bin/python -B -c 'import runpy, sys, torch
torch.set_num_threads(int(sys.argv[1])); sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")' "$T" f8_cosmiq.py pa $NS

