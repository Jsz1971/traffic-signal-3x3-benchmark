#!/usr/bin/env bash
set -euo pipefail

task_root=$(cd "$(dirname "$0")" && pwd)
scenario=${SCENARIO:-$(cat "$task_root/scenario.txt")}
runtime_root=${RUNTIME_ROOT:-/apdcephfs_qy3/private_jaaxonli/traffic_3x3/runtime_v1}
export LD_LIBRARY_PATH="$task_root/lib:$runtime_root/lib:${LD_LIBRARY_PATH:-}"
if [[ -d /apdcephfs_qy3/private_jaaxonli ]]; then
  result_root=${RESULT_ROOT:-/apdcephfs_qy3/private_jaaxonli/traffic_3x3/formal_v6_ablationfix}
else
  result_root=${RESULT_ROOT:-$task_root/results/formal_v6_ablationfix}
fi
workers=${WORKERS:-2}
export TRAIN_EPISODES=${TRAIN_EPISODES:-250}
if [[ -f "$task_root/smoke.flag" ]]; then
  # Note: SIM_STEPS is in SUMO seconds. The environment uses delta_t=5, i.e. each RL step = 5 seconds.
  # So SIM_STEPS>=200*5=1000 is required to trigger the first PPO update with UPDATE_INTERVAL=200.
  # 3600 matches formal training and triggers 3 updates per episode, enough to verify that the three variants' trajectories diverge.
  export TRAIN_EPISODES=3 SIM_STEPS=3600 EVAL_SEEDS=1001
  if [[ -d /apdcephfs_qy3/private_jaaxonli ]]; then
    result_root=${SMOKE_RESULT_ROOT:-/apdcephfs_qy3/private_jaaxonli/traffic_3x3/smoke_v9_ablationfix}
  else
    result_root="$task_root/results/smoke_v9_ablationfix"
  fi
  workers=1
fi
mkdir -p "$result_root/$scenario/_task"
exec > >(tee -a "$result_root/$scenario/_task/launcher.log") 2>&1

echo "FORMAL_TASK_START $(date -Is) scenario=$scenario workers=$workers host=$(hostname)"
echo "MOUNTS"; ls -ld /apdcephfs* /taijifs* 2>/dev/null || true; df -hT || true
test -r "$runtime_root/wheels/eclipse_sumo-1.27.1-py3-none-manylinux_2_28_x86_64.whl"
python -m pip install --no-index --find-links "$runtime_root/wheels" \
  eclipse-sumo==1.27.1 traci==1.27.0 sumolib==1.27.0
export SUMO_HOME="$(python -c 'import os, sumo; print(os.path.dirname(sumo.__file__))')"
export PATH="$SUMO_HOME/bin:$PATH"
python -c 'import traci, torch; print("runtime_ok", torch.__version__, torch.version.cuda)'
sumo --version | head -n 2
nvidia-smi

manifest="$result_root/$scenario/_task/manifest.tsv"
: > "$manifest"
if [[ -f "$task_root/smoke.flag" ]]; then
  # v6: smoke runs all three ablation variants to verify the switches
  # actually fork the training trajectories (bug-fix verification)
  for method in better_mappo no_priority no_dqn; do
    printf '%s\t%s\t42\n' "$scenario" "$method" >> "$manifest"
  done
elif [[ -f "$task_root/resume.flag" ]]; then
  for method in better_mappo no_priority no_dqn; do
    for seed in 42 123 2024 3407 7777; do
      printf '%s\t%s\t%s\n' "$scenario" "$method" "$seed" >> "$manifest"
    done
  done
  printf '%s\tfixed\t0\n' "$scenario" >> "$manifest"
else
  for method in dqn ippo qmix mappo better_mappo no_priority no_dqn; do
    for seed in 42 123 2024 3407 7777; do
      printf '%s\t%s\t%s\n' "$scenario" "$method" "$seed" >> "$manifest"
    done
  done
  printf '%s\tfixed\t0\n' "$scenario" >> "$manifest"
fi

run_worker() {
  local gpu=$1
  local line=0
  while IFS=$'\t' read -r sc method seed; do
    if (( line % workers == gpu )); then
      "$task_root/run_one.sh" "$sc" "$method" "$seed" "$gpu" "$task_root" "$result_root"
    fi
    line=$((line + 1))
  done < "$manifest"
}

pids=()
for ((gpu=0; gpu<workers; gpu++)); do
  run_worker "$gpu" > "$result_root/$scenario/_task/worker_${gpu}.log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if (( failed )); then
  echo "FORMAL_TASK_FAILED $(date -Is)"
  exit 1
fi
touch "$result_root/$scenario/_task/DONE"
echo "FORMAL_TASK_DONE $(date -Is) scenario=$scenario"
