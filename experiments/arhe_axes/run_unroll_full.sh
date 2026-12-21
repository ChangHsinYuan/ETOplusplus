#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/ssd/zxy/miniforge3/envs/eto-py310/bin/python
mkdir -p unroll_full
date -Is
"$py" -u unroll_full.py ../arhe_unroll18 labels >unroll_full/labels.log 2>&1
date -Is
pids=()
for seed in 31 32 33;do
  for mode in fixed online;do
    nice -n 10 "$py" -u unroll_full.py ../arhe_unroll18 "$mode" "$seed" 12 >"unroll_full/${mode}${seed}.log" 2>&1 &
    pids+=("$!")
  done
done
for pid in "${pids[@]}";do wait "$pid";done
date -Is
pids=()
for seed in 31 32 33;do
  nice -n 10 "$py" -u unroll_full_eval.py ../arhe_unroll18 "$seed" >"unroll_full/eval${seed}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
date -Is
cd ../arhe_unroll18
export PYTHONPATH=$PWD
for seed in 31 32 33;do
  pids=()
  for rank in $(seq 0 7);do
    nice -n 10 "$py" -u ../arhe_axes/unroll_full_fine.py "$rank" 8 "$seed" >"../arhe_axes/unroll_full/fine${seed}_${rank}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}";do wait "$pid";done
done
date -Is
