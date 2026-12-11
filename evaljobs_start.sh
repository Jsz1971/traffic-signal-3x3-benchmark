#!/usr/bin/env bash
# evaljobs_start.sh — Entry point for T2 evaluation jobs (Max-Pressure / cross-scenario generalization / burst trace)
# Rename to start.sh at deployment and place it in the root of the evaljobs_v1 package.
set -uo pipefail

task_root="$(cd "$(dirname "$0")" && pwd)"
runtime_root=/apdcephfs_qy3/private_jaaxonli/traffic_3x3/runtime_v1
result_root=${RESULT_ROOT:-/apdcephfs_qy3/private_jaaxonli/traffic_3x3/evaljobs_v1}
ckpt_root=${CKPT_ROOT:-/apdcephfs_qy3/private_jaaxonli/traffic_3x3/formal_v6_ablationfix}

echo "EVALJOBS_TASK_START $(date -Is)"
echo "task_root=$task_root"
echo "result_root=$result_root"
echo "ckpt_root=$ckpt_root"
echo "MOUNTS"
cat /proc/mounts | grep -E 'cephfs|fuse' | head -5 || true

# ---- runtime deps (same as the formal jobs) ----
python -m pip install --no-index --find-links "$runtime_root/wheels" \
  eclipse-sumo==1.27.1 traci==1.27.0 sumolib==1.27.0 >/dev/null 2>&1 || true
export SUMO_HOME="$(python -c 'import os, sumo; print(os.path.dirname(sumo.__file__))')"
export PATH="$SUMO_HOME/bin:$PATH"
python -c "import torch; print('runtime_ok', torch.__version__)" || exit 1
sumo --version | head -2

mkdir -p "$result_root/_task" "$result_root/_jobs"

# ---- joblist ----
joblist="$result_root/_task/joblist.tsv"
{
  for sc in low medium high burst; do
    echo -e "mp\t$sc"
  done
  for sc in low medium high burst; do
    for m in dqn qmix mappo better_mappo no_priority no_dqn; do
      for s in 42 123 2024 3407 7777; do
        echo -e "xeval\t$sc\t$m\t$s"
      done
    done
  done
  for m in mappo better_mappo no_priority no_dqn; do
    echo -e "trace\t$m\t42"
  done
} > "$joblist"
n_jobs=$(wc -l < "$joblist")
echo "joblist: $n_jobs jobs"

# ---- workers ----
n_workers=${N_WORKERS:-2}
run_worker() {
  local wid=$1
  local n=$n_workers
  local idx=0
  while IFS=$'\t' read -r jtype a b c; do
    if (( idx % n == wid )); then
      bash "$task_root/run_evaljob.sh" "$jtype" "$a" "$b" "$c" \
        "$result_root" "$ckpt_root" "$task_root"
    fi
    idx=$((idx + 1))
  done < "$joblist"
  echo "WORKER_$wid FINISHED $(date -Is)"
}

for ((i = 0; i < n_workers; i++)); do
  ( run_worker "$i" ) > "$result_root/_task/worker_$i.log" 2>&1 &
done
wait

echo "EVALJOBS_TASK_DONE $(date -Is)"
