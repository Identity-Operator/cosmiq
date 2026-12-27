#!/bin/bash
# a-* (bench agent "a"), box side: a repeat of a-plan2.sh's cosmiq-only steps (t1c t1v t5c t5v) on
# the same machine, right after it, to measure run-to-run spread (0.2.0's T1 rows moved by up to
# 2x between the two AMD machines). Same harness, settings, threads. Out: ~/sb/out/a/rep/{main,v020}.
#   bash ~/sb/box/a-rep.sh
set -u
H=~/h; A=~/sb/out/a; R=$A/rep; mkdir -p $R/main/refs $R/v020/refs
unset VIRTUAL_ENV CONDA_PREFIX PYTHONPATH PYTHONHOME OMP_NUM_THREADS MKL_NUM_THREADS BENCH_PROGRESS
export BENCH_BOX=cpu BENCH_T=${BENCH_T:-$(nproc)} PYTHONDONTWRITEBYTECODE=1
PY=$H/venvs/scipy/bin/python
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a $A/logs/steps.txt; }
for d in $R/main $R/v020; do cp -n $H/results/cpu/refs/* $H/results/cpu3/refs/* $d/refs/ 2> /dev/null; done
c030() { BENCH_VENVS=$H/venvs-030 BENCH_OUT=$R/main $PY -B "$@"; }
c020() { BENCH_VENVS=$H/venvs-020 BENCH_OUT=$R/v020 $PY -B "$@"; }
cd $H || exit 1
stamp "BEGIN rep | $(uptime)"
c030 t1_tta.py --device cpu --sizes 8,10,12,14,16 --cap 1800 --sdks cosmiq
c020 t1_tta.py --device cpu --sizes 8,10,12,14,16 --cap 1800 --sdks cosmiq
c030 t5_batch.py --device cpu --n 12 --B 1,8,64 --cap 1800 --sdks cosmiq --settings-from $R/main/t1.jsonl
c020 t5_batch.py --device cpu --n 12 --B 1,8,64 --cap 1800 --sdks cosmiq --settings-from $R/v020/t1.jsonl
stamp "END rep | $(uptime)"
touch $A/rep.done
