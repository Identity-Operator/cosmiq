#!/bin/bash
# a-plan2.sh: a-plan.sh (whose first machine, rust5-a-amd8, was lost before its rows were pulled)
# with one change: F8 runs with torch.set_num_threads(T), as stats-0.1's session-2 resume did,
# because this torch wheel (2.14.1+cpu) leaves torch at the 4 physical cores under OMP_NUM_THREADS=8.
# a-* (bench agent "a"), box side: step 5's re-measurement of /cosmiq's CPU numbers with sdk-0.1's
# harness (~/h, unchanged), cosmiq 0.3.0 (~/w) and 0.2.0 (~/g/v020) on this one machine, and
# stats-0.1's F8 accuracy sweep (~/st/bench). One process at a time, BENCH_T threads for every
# SDK (default: all vCPUs), each worker pinned with taskset by the driver.
#   bash ~/sb/box/a-plan2.sh [steps]     steps: comma list, default all, in this order
# Steps (named after the website constants they feed):
#   t1c t1v   T1 cosmiq 0.3.0 / 0.2.0, P-a N = 8-16 (COSMIQ_CPU_TO_ACCURACY; T5's cosmiq settings)
#   t5c t5v   T5 cosmiq 0.3.0 / 0.2.0, N = 12, B = 1, 8, 64 (COSMIQ_BATCH_CPU, BATCH_CPU_64)
#   t7 t7v    T7 all six SDKs with cosmiq 0.3.0 / cosmiq 0.2.0 alone, N = 8, P = 3, 10, 30
#             (GRAD_TIME; FORWARD_8_CPU is the cosmiq calibration's forward warm time)
#   t5o t5bk  T5 SciPy, bloqade, Pulser (B = 1, 8) / Braket zvode-tight (B = 1, 8), N = 12
#   f8c f8v   stats-0.1 F8 sweep, cosmiq 0.3.0 / 0.2.0, P-a N = 10-16, every step setting (CPU_ACCURACY)
#   t1s       extra: T1 SciPy, P-a N = 8-16 (not a website constant; context for the T1 rows)
#   t5pl1 t5pl8  T5 PennyLane jax.vmap, B = 1 / B = 8, N = 12
# Settings for the other SDKs' T5 rows: the original runs' T1 selections at N = 12 (--settings-from,
# as phases 3 and 4b did): SciPy, bloqade, Pulser from results/cpu/t1.jsonl (phase 2); Braket
# zvode-tight and PennyLane sparse 1e-10 from results/cpu4b/box1/t1.jsonl (phase 4b). cosmiq's
# from its own T1 rows on this machine. References: the originals' (results/cpu*/refs, bundled P-a).
set -u
STEPS=${1:-t1c,t1v,t5c,t5v,t7,t7v,t5o,t5bk,f8c,f8v,t1s,t5pl1,t5pl8}
H=~/h; A=~/sb/out/a; M=$A/main; V=$A/v020; mkdir -p $A/logs $M/refs $V/refs
pgrep -f "killer[.]sh [0-9]" > /dev/null || { echo "killer.sh isn't running"; exit 1; }
unset VIRTUAL_ENV CONDA_PREFIX PYTHONPATH PYTHONHOME OMP_NUM_THREADS MKL_NUM_THREADS BENCH_PROGRESS
export BENCH_BOX=cpu BENCH_T=${BENCH_T:-$(nproc)} PYTHONDONTWRITEBYTECODE=1
PY=$H/venvs/scipy/bin/python  # the driver needs only the stdlib and NumPy
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a $A/logs/steps.txt; }
for d in $M $V; do cp -n $H/results/cpu/refs/* $H/results/cpu3/refs/* $d/refs/ 2> /dev/null; done
SEED=$A/seed-other-t1.jsonl
cat $H/results/cpu/t1.jsonl $H/results/cpu4b/box1/t1.jsonl > $SEED
c030() { BENCH_VENVS=$H/venvs-030 BENCH_OUT=$M $PY -B "$@"; }
c020() { BENCH_VENVS=$H/venvs-020 BENCH_OUT=$V $PY -B "$@"; }
step() {  # step <name> <command ...>
  local name=$1; shift
  case ",$STEPS," in *",$name,"*) ;; *) return ;; esac
  stamp "BEGIN $name: $* | $(uptime)"
  "$@"; local rc=$?
  stamp "END $name rc=$rc | $(uptime)"
}
f8() {  # f8 <tag> <python>: F8's cosmiq sweep in its own copy of the scripts (it appends to results-f8/pa_cosmiq.jsonl)
  local d=$A/f8-$1; rm -rf $d; mkdir -p $d; cp -r ~/st/bench $d/
  (cd $d/bench/results-f8 && OMP_NUM_THREADS=$BENCH_T MKL_NUM_THREADS=$BENCH_T OPENBLAS_NUM_THREADS=$BENCH_T \
    NUMBA_NUM_THREADS=$BENCH_T CUDA_VISIBLE_DEVICES= $2 -B -c 'import runpy, sys, torch; torch.set_num_threads(int(sys.argv[1])); sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name="__main__")' \
    $BENCH_T f8_cosmiq.py pa 10 12 14 16 > $d/f8.log 2>&1)
}
cd $H || exit 1
stamp "a-plan start: steps $STEPS, BENCH_T=$BENCH_T, cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), nproc=$(nproc)"
step t1c c030 t1_tta.py --device cpu --sizes 8,10,12,14,16 --cap 1800 --sdks cosmiq
step t1v c020 t1_tta.py --device cpu --sizes 8,10,12,14,16 --cap 1800 --sdks cosmiq
step t5c c030 t5_batch.py --device cpu --n 12 --B 1,8,64 --cap 1800 --sdks cosmiq --settings-from $M/t1.jsonl
step t5v c020 t5_batch.py --device cpu --n 12 --B 1,8,64 --cap 1800 --sdks cosmiq --settings-from $V/t1.jsonl
step t7 c030 t7_grad.py --device cpu --n 8 --P 3,10,30 --cap 900
step t7v c020 t7_grad.py --device cpu --n 8 --P 3,10,30 --cap 900 --sdks cosmiq
step t5o c030 t5_batch.py --device cpu --n 12 --B 1,8 --cap 1800 --sdks scipy,bloqade,pulser --settings-from $SEED
BENCH_BRAKET_TOL=1 step t5bk c030 t5_batch.py --device cpu --n 12 --B 1,8 --cap 3600 --sdks braket --settings-from $SEED
step f8c f8 030 ~/w/.venv/bin/python
step f8v f8 020 ~/g/v020/.venv/bin/python
step t1s c030 t1_tta.py --device cpu --sizes 8,10,12,14,16 --cap 1800 --sdks scipy
step t5pl1 c030 t5_batch.py --device cpu --n 12 --B 1 --cap 3600 --sdks pennylane --settings-from $SEED
step t5pl8 c030 t5_batch.py --device cpu --n 12 --B 8 --cap 10800 --sdks pennylane --settings-from $SEED
stamp "a-plan done"
touch $A/plan.done
