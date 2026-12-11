#!/usr/bin/env bash
# run_evaljob.sh — Single evaluation job (with resume guard)
# Usage: run_evaljob.sh <type> <a> [b] [c] <result_root> <ckpt_root> <task_root>
set -uo pipefail

jtype=$1; a=$2; b=${3:-}; c=${4:-}
result_root=$5; ckpt_root=$6; task_root=$7
code="$task_root/code"

case "$jtype" in
  mp)     jobid="mp_${a}" ;;
  xeval)  jobid="xeval_${a}_${b}_s${c}" ;;
  trace)  jobid="trace_${a}_s${b}" ;;
  *)      echo "UNKNOWN_JOB $jtype"; exit 1 ;;
esac

marker="$result_root/_jobs/${jobid}.done"
if [[ -f "$marker" ]]; then
  echo "SKIP_DONE $(date -Is) $jobid"
  exit 0
fi

echo "RUN_START $(date -Is) $jobid"
cd "$code" || exit 1

case "$jtype" in
  mp)
    python maxpressure_eval_3x3.py --scenario "$a" \
      --out-dir "$result_root/maxpressure"
    ;;
  xeval)
    python cross_scenario_eval.py --train-scenario "$a" --method "$b" \
      --train-seed "$c" --ckpt-root "$ckpt_root" --out-dir "$result_root"
    ;;
  trace)
    python burst_trace_eval.py --method "$a" --train-seed "$b" \
      --ckpt-root "$ckpt_root" --out-dir "$result_root"
    ;;
esac
rc=$?

if [[ $rc -eq 0 ]]; then
  touch "$marker"
  echo "RUN_DONE $(date -Is) $jobid rc=0"
else
  echo "RUN_FAIL $(date -Is) $jobid rc=$rc"
fi
exit $rc
