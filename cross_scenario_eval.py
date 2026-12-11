"""cross_scenario_eval.py — Cross-scenario generalization evaluation (T2-5)

Uses the checkpoints already trained in formal_v6_ablationfix and evaluates them on non-training scenarios:
  for each (train_scenario, method, train_seed) checkpoint,
  run 1 episode on each of the other 3 scenarios × 3 evaluation seeds.

Models are loaded exactly as in the unified evaluator (deterministic argmax).

Usage:
  python cross_scenario_eval.py --train-scenario medium --method mappo \
      --train-seed 42 --ckpt-root <formal_root> --out-dir <dir>
Output: <out-dir>/generalization/<train_sc>/<method>/seed<s>/episodes.csv + DONE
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
from unified_evaluator_3x3_ablation import _run_episode
from algo.mappo import MAPPO
from algo.dqn import DQNTrainer
from algo.qmix import QMIXTrainer

SCENARIOS = ["low", "medium", "high", "burst"]

# method_key -> (relative checkpoint path template, model family)
CKPT_TEMPLATES = {
    "dqn":           "{sc}/dqn/train_seed_{s}/training/checkpoints_3x3/{sc}/dqn_final.pth",
    "qmix":          "{sc}/qmix/train_seed_{s}/training/checkpoints_3x3/{sc}/qmix_final.pth",
    "mappo":         "{sc}/mappo/train_seed_{s}/training/checkpoints_3x3/{sc}/mappo_final.pth",
    "better_mappo":  "{sc}/better_mappo/train_seed_{s}/training/logs_3x3/{sc}/better_mappo/BetterMAPPO_best.pth",
    "no_priority":   "{sc}/no_priority/train_seed_{s}/training/logs_3x3/{sc}/better_mappo_no_priority/BetterMAPPO_NoPriority_best.pth",
    "no_dqn":        "{sc}/no_dqn/train_seed_{s}/training/logs_3x3/{sc}/better_mappo_no_dqn/BetterMAPPO_NoDQN_best.pth",
}


def build_policy(method, ckpt_path, cfg):
    if method == "mappo":
        model = MAPPO(num_agents=cfg.NUM_AGENTS, obs_dim=cfg.OBS_DIM,
                      act_dim=cfg.ACT_DIM, global_state_dim=cfg.GLOBAL_STATE_DIM,
                      hidden_dim=256)
        model.load(ckpt_path)
        return lambda obs, gs: model.select_actions(obs, gs, deterministic=True)[0]

    if method == "dqn":
        model = DQNTrainer(num_agents=cfg.NUM_AGENTS, state_dim=cfg.OBS_DIM,
                           action_dim=cfg.ACT_DIM)
        model.load_model(ckpt_path)

        def dqn_policy(obs, gs):
            res = model.select_actions(obs, deterministic=True)
            return list(res[0] if isinstance(res, tuple) else res)
        return dqn_policy

    if method == "qmix":
        cfg.HIDDEN_DIM = 128
        model = QMIXTrainer(config=cfg)
        model.load_model(ckpt_path)

        def qmix_policy(obs, gs):
            a = model.select_actions(obs, gs, training=False)
            return list(a[0] if isinstance(a, tuple) else a)
        return qmix_policy

    # BetterMAPPO family
    from algo.better_mappo import BetterMAPPO, BetterMAPPOConfig
    bm_cfg = BetterMAPPOConfig()
    bm_cfg.NUM_AGENTS = cfg.NUM_AGENTS
    bm_cfg.OBS_DIM = cfg.OBS_DIM
    bm_cfg.ACT_DIM = cfg.ACT_DIM
    bm_cfg.GLOBAL_STATE_DIM = cfg.GLOBAL_STATE_DIM
    bm_cfg.USE_DQN = ("no_dqn" not in method)
    bm_cfg.PRIORITIZED_REPLAY = ("no_priority" not in method)
    model = BetterMAPPO(bm_cfg)
    model.load_model(ckpt_path)
    return lambda obs, gs: model.select_actions(
        obs, gs, training=False, deterministic=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-scenario", required=True, choices=SCENARIOS)
    ap.add_argument("--method", required=True, choices=list(CKPT_TEMPLATES))
    ap.add_argument("--train-seed", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-seeds", type=int, nargs="+",
                    default=[1001, 1002, 1003])
    ap.add_argument("--sim-steps", type=int, default=3600)
    args = ap.parse_args()

    ckpt = os.path.join(
        args.ckpt_root,
        CKPT_TEMPLATES[args.method].format(sc=args.train_scenario, s=args.train_seed))
    if not os.path.exists(ckpt):
        print(f"[XEval][ERR] checkpoint not found: {ckpt}")
        sys.exit(1)

    out_dir = os.path.join(args.out_dir, "generalization", args.train_scenario,
                           args.method, f"seed{args.train_seed}")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "episodes.csv")

    cfg = get_3x3_config("mappo")
    cfg.SIM_STEPS = args.sim_steps
    policy = build_policy(args.method, ckpt, cfg)

    sumo_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "sumo_net3", "grid3x3.sumocfg")
    targets = [s for s in SCENARIOS if s != args.train_scenario]

    rows = []
    for target in targets:
        for es in args.eval_seeds:
            torch.manual_seed(es)
            np.random.seed(es)
            env = create_3x3_env(gui=False, sim_steps=args.sim_steps,
                                 config_file=sumo_cfg,
                                 traffic_scenario=target, random_seed=es)
            r = _run_episode(env, policy, cfg)
            env.close()
            rows.append({
                "train_scenario": args.train_scenario,
                "method_key": args.method,
                "train_seed": args.train_seed,
                "eval_scenario": target,
                "eval_seed": es,
                "waiting": f"{r['waiting_mean']:.4f}",
                "queue_per_int": f"{r['queue_mean']:.4f}",
                "throughput": f"{r['throughput']:.0f}",
                "reward_per_agent": f"{r['reward_mean']:.4f}",
            })
            with open(csv_path, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    with open(os.path.join(out_dir, "DONE"), "w", encoding="utf-8") as fh:
        fh.write(f"xeval {args.train_scenario}/{args.method}/seed{args.train_seed}\n")
    print(f"[XEval] {args.train_scenario}/{args.method}/seed{args.train_seed}: "
          f"wrote {csv_path}")


if __name__ == "__main__":
    main()
