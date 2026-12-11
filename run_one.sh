#!/usr/bin/env bash
set -euo pipefail

scenario=$1
method=$2
train_seed=$3
gpu_id=$4
task_root=$5
result_root=$6

export CUDA_VISIBLE_DEVICES="$gpu_id"
runtime_root=${RUNTIME_ROOT:-/apdcephfs_qy3/private_jaaxonli/traffic_3x3/runtime_v1}
export LD_LIBRARY_PATH="$task_root/lib:$runtime_root/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

run_id="${scenario}_${method}_seed${train_seed}"
work="/tmp/traffic_3x3_${run_id}_$$"
out="$result_root/$scenario/$method/train_seed_$train_seed"
# Resume guard: skip runs that already completed in a previous submission.
if [[ -f "$out/DONE" && -f "$out/manifest.json" ]]; then
  echo "SKIP_DONE $(date -Is) id=$run_id (previous completed run found)"
  exit 0
fi
mkdir -p "$work" "$out"
cp -a "$task_root/code/." "$work/"
cd "$work"
exec > >(tee -a "$out/run.log") 2>&1

echo "RUN_START $(date -Is) id=$run_id gpu=$gpu_id host=$(hostname)"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devices", torch.cuda.device_count())
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected exactly one visible CUDA device")
print("gpu", torch.cuda.get_device_name(0))
PY
sumo --version | head -n 2

episodes=${TRAIN_EPISODES:-2500}
sim_steps=${SIM_STEPS:-3600}
cfg="$work/sumo_net3/grid3x3.sumocfg"

if [[ "$method" != "fixed" ]]; then
  case "$method" in
    dqn|ippo|qmix|mappo)
      python train_3x3.py --scenario "$scenario" --algo "$method" \
        --episodes "$episodes" --sim-steps "$sim_steps" --seed "$train_seed" \
        --cfg "$cfg" --log-dir "$work/logs_3x3"
      ;;
    better_mappo|no_priority|no_dqn)
      python train_3x3_ablation.py --scenario "$scenario" --algo "$method" \
        --episodes "$episodes" --sim-steps "$sim_steps" --seed "$train_seed" \
        --cfg "$cfg"
      ;;
    *) echo "Unknown method: $method"; exit 2 ;;
  esac
fi

mkdir -p "$out/training"
cp -a checkpoints_3x3 "$out/training/" 2>/dev/null || true
cp -a logs_3x3 "$out/training/" 2>/dev/null || true

IFS=',' read -ra eval_seeds <<< "${EVAL_SEEDS:-1001,1002,1003,1004,1005,1006,1007,1008,1009,1010}"
for eval_seed in "${eval_seeds[@]}"; do
  eval_out="$out/evaluation/seed_$eval_seed"
  mkdir -p "$eval_out"
  if [[ "$method" == "fixed" ]]; then
    python unified_evaluator_3x3.py --scenario "$scenario" --algo fixed \
      --episodes 1 --sim-steps "$sim_steps" --seed "$eval_seed" \
      --cfg "$cfg" --save-seed-dir
    cp -a "evaluation_results/$scenario/seeds/seed_$eval_seed/." "$eval_out/"
  elif [[ "$method" =~ ^(dqn|ippo|qmix|mappo)$ ]]; then
    python unified_evaluator_3x3.py --scenario "$scenario" --algo "$method" \
      --episodes 1 --sim-steps "$sim_steps" --seed "$eval_seed" \
      --cfg "$cfg" --save-seed-dir --log-dir "$work/logs_3x3"
    cp -a "evaluation_results/$scenario/seeds/seed_$eval_seed/." "$eval_out/"
  else
    case "$method" in
      better_mappo) eval_method=better_mappo ;;
      no_priority) eval_method=better_mappo_no_priority ;;
      no_dqn) eval_method=better_mappo_no_dqn ;;
    esac
    python unified_evaluator_3x3_ablation.py --scenario "$scenario" \
      --algo "$eval_method" --episodes 1 --sim-steps "$sim_steps" \
      --seed "$eval_seed" --cfg "$cfg" --output-dir "$eval_out"
  fi
  echo "EVAL_DONE $(date -Is) seed=$eval_seed" | tee -a "$out/status.log"
done

python - <<PY
import json, os, platform, subprocess, time, torch
record = {
  "schema_version": "traffic-formal-run-v1",
  "scenario": "$scenario", "method": "$method", "train_seed": "$train_seed",
  "eval_seeds": os.environ.get("EVAL_SEEDS", "1001,1002,1003,1004,1005,1006,1007,1008,1009,1010").split(","),
  "train_episodes": int(os.environ.get("TRAIN_EPISODES", "2500")),
  "sim_steps": int(os.environ.get("SIM_STEPS", "3600")),
  "torch": torch.__version__, "cuda": torch.version.cuda,
  "gpu": torch.cuda.get_device_name(0), "host": platform.node(), "completed_unix": time.time(),
}
with open("$out/manifest.json", "w") as f: json.dump(record, f, indent=2)
PY
touch "$out/DONE"
echo "RUN_DONE $(date -Is) id=$run_id"
rm -rf "$work"
