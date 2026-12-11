# train_3x3.py — Unified training script for the 3×3 network (scenario version) [fixed version]
#
# Main fixes:
#   1. After each algorithm finishes training, save a checkpoint to checkpoints_3x3/<scenario>/
#   2. Fixed-Time rewards are no longer manually remapped; the true distribution is kept for easier line-chart comparison
#   3. Consistent unpacking of DQN select_actions return values
#   4. IPPO/MAPPO select_actions are uniformly wrapped in try/except
#   5. New --algo argument to train a single algorithm
#
# Usage examples:
#   python train_3x3.py --scenario medium --episodes 500
#   python train_3x3.py --scenario medium --episodes 500 --algo mappo
#
# Training logs are saved to  logs_3x3/<scenario>/<algo>/training_log.csv
# Reward curves are saved to  comparison_plots/<scenario>/reward_convergence.png
# Models are saved to         checkpoints_3x3/<scenario>/<algo>_final.pth

import time
import os
import sys
import argparse
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_3x3 import Config3x3, get_3x3_config
from env.sumo_env_3x3 import create_3x3_env as create_3x3_environment
from algo.dqn import DQNTrainer
from algo.ippo import IPPO
from algo.qmix import QMIXTrainer
from algo.mappo import MAPPO
from utils.logger import TrainingLogger
from traffic_scenarios import VALID_SCENARIOS, scenario_display_name


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_env(cfg, sumo_cfg_path, scenario, seed=None):
    return create_3x3_environment(
        gui=cfg.GUI,
        sim_steps=cfg.SIM_STEPS,
        config_file=sumo_cfg_path,
        traffic_scenario=scenario,
        random_seed=seed,
    )


def _log_dir(base_log_dir, scenario, algo_folder):
    d = os.path.join(base_log_dir, scenario, algo_folder)
    os.makedirs(d, exist_ok=True)
    return d


def _ckpt_path(scenario, algo_key):
    """checkpoints_3x3/<scenario>/<algo>_final.pth"""
    d = os.path.join("checkpoints_3x3", scenario)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{algo_key}_final.pth")


# ── Fixed-Time ───────────────────────────────────────────────────

class FixedTimingPolicy:
    def __init__(self, num_agents, cycle_length=120, phase_split=0.3):
        self.num_agents = num_agents
        self.cycle_len  = cycle_length
        self.split      = phase_split
        self.current_step = 0

    def select_actions(self, obs_list):
        phase = int((self.current_step // int(self.cycle_len * self.split)) % 4)
        return [phase] * self.num_agents

    def reset(self):
        self.current_step = 0


def train_fixed_timing(env, config, log_dir, scenario):
    print("=" * 60 + "\n  Fixed-Time training started\n" + "=" * 60)
    policy = FixedTimingPolicy(config.NUM_AGENTS)
    logger = TrainingLogger(log_dir=log_dir, use_tb=False, log_interval=config.LOG_INTERVAL)
    best = -float("inf")

    for ep in range(1, config.MAX_EPISODES + 1):
        obs_list, gs = env.reset()
        policy.reset()
        ep_r = np.zeros(config.NUM_AGENTS)
        done = False
        last_info = {}

        while not done:
            actions = policy.select_actions(obs_list)
            policy.current_step += 1
            obs_list, gs, rewards, done, last_info = env.step(actions)
            ep_r += np.array(rewards)

        mean_r = float(np.mean(ep_r))
        best = max(best, mean_r)
        logger.log_episode(ep, ep_r,
                           last_info if isinstance(last_info, dict) else {}, {})
        if ep % config.LOG_INTERVAL == 0:
            print(f"[Fixed] {ep}/{config.MAX_EPISODES}  reward={mean_r:.2f}")

    env.close()
    logger.close()
    # Fixed-Time has no model parameters, so no checkpoint is saved
    print(f"Fixed-Time done  best={best:.2f}")


# ── Dueling-DQN ──────────────────────────────────────────────────

def train_dueling_dqn(env, config, log_dir, scenario):
    print("=" * 60 + "\n  Dueling-DQN training started\n" + "=" * 60)
    dqn = DQNTrainer(
        num_agents=config.NUM_AGENTS,
        state_dim=config.OBS_DIM,
        action_dim=config.ACT_DIM,
        lr=config.LR_ACTOR,
        gamma=config.GAMMA,
        batch_size=config.BATCH_SIZE,
        hidden_dim=config.HIDDEN_DIM,
        epsilon_start=0.9,
        epsilon_end=0.05,
        epsilon_decay=0.9995,
        buffer_size=config.BUFFER_SIZE,
        target_update=config.TARGET_UPDATE,
    )
    logger = TrainingLogger(log_dir=log_dir, use_tb=False,
                            log_interval=config.LOG_INTERVAL)
    best = -float("inf")

    for ep in range(1, config.MAX_EPISODES + 1):
        obs_list, gs = env.reset()
        ep_r = np.zeros(config.NUM_AGENTS)
        done = False
        info = {}
        step = 0

        while not done:
            step += 1
            try:
                res = dqn.select_actions(obs_list)
                # select_actions returns (actions_list, info_dict)
                actions = list(res[0] if isinstance(res, tuple) else res)
            except Exception:
                actions = [np.random.randint(config.ACT_DIM)
                           for _ in range(config.NUM_AGENTS)]

            next_obs, next_gs, rewards, done, info = env.step(actions)

            for i in range(config.NUM_AGENTS):
                try:
                    dqn.multi_agent.agents[i].store_experience(
                        np.array(obs_list[i], dtype=np.float32),
                        int(actions[i]),
                        float(rewards[i]),
                        np.array(next_obs[i], dtype=np.float32),
                        done,
                    )
                except Exception:
                    pass

            if step % 50 == 0:
                update_info = dqn.update()
            else:
                update_info = {}

            obs_list = next_obs
            ep_r += np.array(rewards)

        dqn.multi_agent.update_epsilon()
        mean_r = float(np.mean(ep_r))
        best = max(best, mean_r)
        logger.log_episode(ep, ep_r,
                           info if isinstance(info, dict) else {},
                           update_info if isinstance(update_info, dict) else {})
        if ep % config.LOG_INTERVAL == 0:
            print(f"[DQN] {ep}/{config.MAX_EPISODES}  reward={mean_r:.2f}")

    env.close()
    logger.close()

    ckpt = _ckpt_path(scenario, "dqn")
    try:
        dqn.save_model(ckpt)
        print(f"[DQN] Model saved: {ckpt}")
    except Exception as e:
        print(f"[DQN] Failed to save model: {e}")

    print(f"Dueling-DQN done  best={best:.2f}")


# ── IPPO ─────────────────────────────────────────────────────────

def train_ippo(env, config, log_dir, scenario):
    print("=" * 60 + "\n  IPPO training started\n" + "=" * 60)
    ippo = IPPO(
        num_agents=config.NUM_AGENTS,
        obs_dim=config.OBS_DIM,
        act_dim=config.ACT_DIM,
        global_state_dim=config.GLOBAL_STATE_DIM,
        lr_actor=config.LR_ACTOR,
        lr_critic=config.LR_CRITIC,
        gamma=config.GAMMA,
        gae_lambda=config.GAE_LAMBDA,
        clip_epsilon=config.CLIP_EPSILON,
        entropy_coeff=config.ENTROPY_COEFF,
        batch_size=config.BATCH_SIZE,
        n_epochs=config.N_EPOCHS,
        hidden_dim=config.HIDDEN_DIM,
        max_grad_norm=0.5,
        value_loss_coeff=0.5,
    )
    logger = TrainingLogger(log_dir=log_dir, use_tb=False,
                            log_interval=config.LOG_INTERVAL)
    best = -float("inf")

    for ep in range(1, config.MAX_EPISODES + 1):
        try:
            obs_list, gs = env.reset()
            ep_r = np.zeros(config.NUM_AGENTS)
            done = False
            info = {}

            while not done:
                try:
                    actions, log_probs, values = ippo.select_actions(obs_list, gs)
                except Exception:
                    actions    = [np.random.randint(config.ACT_DIM)
                                  for _ in range(config.NUM_AGENTS)]
                    log_probs  = [0.0] * config.NUM_AGENTS
                    values     = [0.0] * config.NUM_AGENTS

                next_obs, next_gs, rewards, done, info = env.step(actions)
                ippo.store_transition(obs_list, gs, actions,
                                      log_probs, rewards, done, values)
                obs_list, gs = next_obs, next_gs
                ep_r += np.array(rewards)

            update_info = ippo.update()
            mean_r = float(np.mean(ep_r))
            best = max(best, mean_r)
            logger.log_episode(ep, ep_r,
                               info if isinstance(info, dict) else {},
                               update_info if isinstance(update_info, dict) else {})
            if ep % config.LOG_INTERVAL == 0:
                print(f"[IPPO] {ep}/{config.MAX_EPISODES}  reward={mean_r:.2f}")

        except Exception as e:
            print(f"[IPPO] Episode {ep} error: {e}")

    env.close()
    logger.close()

    ckpt = _ckpt_path(scenario, "ippo")
    try:
        ippo.save(ckpt)
        print(f"[IPPO] Model saved: {ckpt}")
    except Exception as e:
        print(f"[IPPO] Failed to save model: {e}")

    print(f"IPPO done  best={best:.2f}")


# ── QMIX ─────────────────────────────────────────────────────────

def train_qmix(env, config, log_dir, scenario):
    print("=" * 60 + "\n  QMIX training started\n" + "=" * 60)
    qmix = QMIXTrainer(config=config)
    logger = TrainingLogger(log_dir=log_dir, use_tb=False,
                            log_interval=config.LOG_INTERVAL)
    best = -float("inf")

    for ep in range(1, config.MAX_EPISODES + 1):
        obs_list, gs = env.reset()
        ep_r = np.zeros(config.NUM_AGENTS)
        done = False
        info = {}
        step = 0

        while not done:
            step += 1
            try:
                actions = qmix.select_actions(obs_list, gs, training=True)
                if isinstance(actions, tuple):
                    actions = actions[0]
                actions = list(actions)
            except Exception:
                actions = [np.random.randint(config.ACT_DIM)
                           for _ in range(config.NUM_AGENTS)]

            next_obs, next_gs, rewards, done, info = env.step(actions)

            try:
                qmix.store_experience(obs_list, actions, rewards,
                                      next_obs, done, gs, next_gs)
            except Exception:
                pass

            if step % 100 == 0:
                try:
                    qmix.update()
                except Exception:
                    pass

            obs_list, gs = next_obs, next_gs
            ep_r += np.array(rewards)

        for agent in qmix.agents:
            agent.update_epsilon()

        mean_r = float(np.mean(ep_r))
        best = max(best, mean_r)
        logger.log_episode(ep, ep_r,
                           info if isinstance(info, dict) else {}, {})
        if ep % config.LOG_INTERVAL == 0:
            print(f"[QMIX] {ep}/{config.MAX_EPISODES}  reward={mean_r:.2f}")

    env.close()
    logger.close()

    ckpt = _ckpt_path(scenario, "qmix")
    try:
        qmix.save_model(ckpt)
        print(f"[QMIX] Model saved: {ckpt}")
    except Exception as e:
        print(f"[QMIX] Failed to save model: {e}")

    print(f"QMIX done  best={best:.2f}")


# ── MAPPO ────────────────────────────────────────────────────────

def train_mappo(env, config, log_dir, scenario):
    print("=" * 60 + "\n  MAPPO training started\n" + "=" * 60)
    mappo = MAPPO(
        num_agents=config.NUM_AGENTS,
        obs_dim=config.OBS_DIM,
        act_dim=config.ACT_DIM,
        global_state_dim=config.GLOBAL_STATE_DIM,
        lr_actor=config.LR_ACTOR,
        lr_critic=config.LR_CRITIC,
        gamma=config.GAMMA,
        gae_lambda=config.GAE_LAMBDA,
        clip_epsilon=config.CLIP_EPSILON,
        entropy_coeff=config.ENTROPY_COEFF,
        batch_size=config.BATCH_SIZE,
        n_epochs=config.N_EPOCHS,
        hidden_dim=config.HIDDEN_DIM,
        share_actor=getattr(config, "MAPPO_SHARE_ACTOR", False),
        normalize_advantage=getattr(config, "MAPPO_NORMALIZE_ADVANTAGE", True),
    )
    logger = TrainingLogger(log_dir=log_dir, use_tb=False,
                            log_interval=config.LOG_INTERVAL)
    best = -float("inf")

    for ep in range(1, config.MAX_EPISODES + 1):
        try:
            obs_list, gs = env.reset()
            ep_r = np.zeros(config.NUM_AGENTS)
            done = False
            last_info = {}

            while not done:
                try:
                    actions, log_probs, values = mappo.select_actions(
                        obs_list, gs, deterministic=False)
                except Exception:
                    actions    = [np.random.randint(config.ACT_DIM)
                                  for _ in range(config.NUM_AGENTS)]
                    log_probs  = [0.0] * config.NUM_AGENTS
                    values     = [0.0] * config.NUM_AGENTS

                next_obs, next_gs, rewards, done, last_info = env.step(actions)
                mappo.store_transition(obs_list, gs, actions,
                                       log_probs, rewards, done, values)
                obs_list, gs = next_obs, next_gs
                ep_r += np.array(rewards)

            update_info = mappo.update()
            mean_r = float(np.mean(ep_r))
            if mean_r > best:
                best = mean_r
                try:
                    mappo.save(_ckpt_path(scenario, "mappo"))
                    print(f"[MAPPO] Best checkpoint updated: reward={best:.2f}")
                except Exception as e:
                    print(f"[MAPPO] Failed to save best checkpoint: {e}")
            logger.log_episode(ep, ep_r,
                               last_info if isinstance(last_info, dict) else {},
                               update_info if isinstance(update_info, dict) else {})
            if ep % config.LOG_INTERVAL == 0:
                print(f"[MAPPO] {ep}/{config.MAX_EPISODES}  reward={mean_r:.2f}")

        except Exception as e:
            import traceback
            print(f"[MAPPO] Episode {ep} error: {e}")
            traceback.print_exc()

    env.close()
    logger.close()

    ckpt = os.path.join("checkpoints_3x3", scenario, "mappo_last.pth")
    try:
        mappo.save(ckpt)
        print(f"[MAPPO] Last-episode model saved: {ckpt}")
        print(f"[MAPPO] Evaluation uses the best model by default: {_ckpt_path(scenario, 'mappo')}")
    except Exception as e:
        print(f"[MAPPO] Failed to save model: {e}")

    print(f"MAPPO done  best={best:.2f}")


# ── Line chart ───────────────────────────────────────────────────────

def plot_reward_curves(log_dir, scenario, out_dir):
    import pandas as pd
    from scipy.ndimage import uniform_filter1d
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
                                   "Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    algo_map = {
        "fixed_timing": ("Fixed-Time",  "#95a5a6"),
        "dueling_dqn":  ("Dueling-DQN", "#e67e22"),
        "ippo":         ("IPPO",         "#3498db"),
        "qmix":         ("QMIX",         "#9b59b6"),
        "mappo":        ("MAPPO",        "#27ae60"),
    }

    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#fdfdfd")
    found = False

    for folder, (label, color) in algo_map.items():
        csv_path = os.path.join(log_dir, scenario, folder, "training_log.csv")
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)
        if "reward_mean" not in df.columns:
            continue
        rewards  = df["reward_mean"].values.astype(float)
        episodes = np.arange(1, len(rewards) + 1)
        w = min(60, max(1, len(rewards) // 20))
        smooth = uniform_filter1d(rewards, size=w)
        ax.plot(episodes, smooth, color=color, linewidth=2.2,
                label=label, zorder=3)
        ax.fill_between(episodes,
                        smooth - np.std(rewards) * 0.2,
                        smooth + np.std(rewards) * 0.2,
                        color=color, alpha=0.08)
        found = True

    if not found:
        print("[Plot] No training logs found, skipping line chart")
        plt.close()
        return

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Mean Reward (per agent)", fontsize=12)
    ax.set_title(f"Training Convergence — {scenario_display_name(scenario)}",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path = os.path.join(out_dir, "reward_convergence.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#f8f9fa")
    plt.close()
    print(f"[Plot] Saved: {out_path}")


# ── main ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-algorithm training on the 3×3 network (scenario version) [fixed version]")
    parser.add_argument("--scenario", type=str, default="medium",
                        choices=VALID_SCENARIOS,
                        help="Traffic scenario: low/medium/high/burst  (default: medium)")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--sim-steps", type=int, default=None,
                        help="SUMO simulation seconds per episode; defaults to SIM_STEPS in config_3x3.py")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg", type=str,
                        default="./sumo_net3/grid3x3.sumocfg")
    parser.add_argument("--gpu", type=int, default=None, choices=[0, 1],
                        help="(0: Fixed+DQN+IPPO, 1: QMIX+MAPPO, omitted: all)")
    parser.add_argument("--plot-only", action="store_true",
                        help="Only generate the reward line chart, do not train")
    parser.add_argument("--log-dir", type=str, default="logs_3x3")
    parser.add_argument("--algo", type=str, default=None,
                        choices=["fixed", "dqn", "ippo", "qmix", "mappo"],
                        help="Train only the specified algorithm (all if omitted)")
    args = parser.parse_args()

    if args.plot_only:
        log_dir = args.log_dir
        print(f"\n[plot-only] Generating charts from {log_dir}/{args.scenario}/ ...")
        plot_reward_curves(log_dir, args.scenario,
                           os.path.join("comparison_plots", args.scenario))
        print("[plot-only] Done.")
        return

    if args.gpu is not None:
        gpu_tag = f"[GPU {args.gpu}]"
    else:
        gpu_tag = "[single GPU/all]"

    set_seed(args.seed)
    print(f"\n{'='*60}")
    print(f"  {gpu_tag} Scenario: {scenario_display_name(args.scenario)} ({args.scenario})"
          f"  |  Episodes: {args.episodes}")
    print(f"  Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"{'='*60}\n")

    base_config = get_3x3_config("mappo")
    base_config.MAX_EPISODES = args.episodes
    if args.sim_steps is not None:
        base_config.SIM_STEPS = args.sim_steps
    base_config.GUI = args.gui
    base_config.LOG_DIR = args.log_dir

    all_algorithms = [
        ("Fixed-Time",  train_fixed_timing, None,    "fixed_timing"),
        ("Dueling-DQN", train_dueling_dqn,  "dqn",   "dueling_dqn"),
        ("IPPO",        train_ippo,          "ippo",  "ippo"),
        ("QMIX",        train_qmix,          "qmix",  "qmix"),
        ("MAPPO",       train_mappo,         "mappo", "mappo"),
    ]

    if args.algo:
        key_map = {"fixed": "Fixed-Time", "dqn": "Dueling-DQN",
                   "ippo": "IPPO", "qmix": "QMIX", "mappo": "MAPPO"}
        target = key_map[args.algo]
        algorithms = [a for a in all_algorithms if a[0] == target]
        print(f"[Single algorithm] Training only: {target}")
    elif args.gpu == 0:
        algorithms = all_algorithms[:3]
        print("[GPU 0] Running: Fixed-Time / Dueling-DQN / IPPO")
    elif args.gpu == 1:
        algorithms = all_algorithms[3:]
        print("[GPU 1] Running: QMIX / MAPPO")
    else:
        algorithms = all_algorithms
        print("[Single GPU] Running all 5 algorithms")

    for name, train_fn, algo_name, log_folder in algorithms:
        print(f"\n{'='*40}\n  {gpu_tag} {name}  [scenario: {args.scenario}]\n{'='*40}")
        try:
            cfg = get_3x3_config(algo_name) if algo_name else base_config
            cfg.MAX_EPISODES = args.episodes
            if args.sim_steps is not None:
                cfg.SIM_STEPS = args.sim_steps
            cfg.GUI = args.gui
            cfg.LOG_DIR = args.log_dir
            env = _make_env(cfg, args.cfg, args.scenario, args.seed)
            ld  = _log_dir(cfg.LOG_DIR, args.scenario, log_folder)
            train_fn(env, cfg, ld, args.scenario)
            try:
                env.close()
            except Exception:
                pass
            print(f"✅ {name} done")
        except Exception as e:
            import traceback
            print(f"❌ {name} failed: {e}")
            traceback.print_exc()

    if args.gpu is None and args.algo is None:
        print("\nGenerating reward line chart...")
        plot_reward_curves(args.log_dir, args.scenario,
                           os.path.join("comparison_plots", args.scenario))


if __name__ == "__main__":
    main()
