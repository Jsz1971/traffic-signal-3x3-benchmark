"""burst_trace_eval.py — Per-timestep response trace under the burst scenario (T2-6)

Loads the checkpoint of a given method trained on the burst scenario, runs 1 evaluation episode,
and records network state step by step (waiting, queueing and throughput before/during/after the burst),
for plotting the time-series response.

Usage:
  python burst_trace_eval.py --method mappo --train-seed 42 \
      --ckpt-root <formal_root> --out-dir <dir>
Output: <out-dir>/burst_trace/<method>_seed<s>.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from config_3x3 import get_3x3_config
from env.sumo_env_3x3 import create_3x3_env
from cross_scenario_eval import CKPT_TEMPLATES, build_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(CKPT_TEMPLATES))
    ap.add_argument("--train-seed", default="42")
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-seed", type=int, default=1001)
    ap.add_argument("--sim-steps", type=int, default=3600)
    args = ap.parse_args()

    ckpt = os.path.join(
        args.ckpt_root,
        CKPT_TEMPLATES[args.method].format(sc="burst", s=args.train_seed))
    if not os.path.exists(ckpt):
        print(f"[Trace][ERR] checkpoint not found: {ckpt}")
        sys.exit(1)

    out_dir = os.path.join(args.out_dir, "burst_trace")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{args.method}_seed{args.train_seed}.csv")

    cfg = get_3x3_config("mappo")
    cfg.SIM_STEPS = args.sim_steps
    policy = build_policy(args.method, ckpt, cfg)

    torch.manual_seed(args.eval_seed)
    np.random.seed(args.eval_seed)
    env = create_3x3_env(gui=False, sim_steps=args.sim_steps,
                         config_file=os.path.join(
                             os.path.dirname(os.path.abspath(__file__)),
                             "sumo_net3", "grid3x3.sumocfg"),
                         traffic_scenario="burst", random_seed=args.eval_seed)

    obs_list, gs = env.reset()
    done = False
    rows = []
    step = 0
    while not done and step < args.sim_steps:
        actions = policy(obs_list, gs)
        obs_list, gs, rewards, done, info = env.step(actions)
        info = info if isinstance(info, dict) else {}
        rows.append({
            "step": step,
            "sim_time_s": info.get("sim_time_s", step),
            "method_key": args.method,
            "train_seed": args.train_seed,
            "waiting_sum_s": f"{info.get('active_vehicle_waiting_sum_s', 0.0):.2f}",
            "queue_total": info.get("total_queue_vehicles", 0),
            "active_vehicles": info.get("active_vehicle_count", 0),
            "arrived_cum": info.get("episode_arrived_vehicles", 0),
            "arrived_step": info.get("step_arrived_vehicles", 0),
            "reward_sum": f"{float(np.sum(rewards)):.4f}",
        })
        step += 1
    env.close()

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Trace] {args.method}/seed{args.train_seed}: wrote {csv_path} "
          f"({len(rows)} steps)")


if __name__ == "__main__":
    main()
