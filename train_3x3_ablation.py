"""
=============================================================================
train_3x3_ablation.py — Ablation training script for the 3x3 network (4-algorithm version)
=============================================================================
Ablation design:
    1. BetterMAPPO (Full)         — full algorithm (DQN + prioritized replay + PPO)
    2. BetterMAPPO w/o Priority   — prioritized experience replay removed (ablation A)
    3. BetterMAPPO w/o DQN        — DQN value assistance removed (ablation B)
    4. MAPPO (Baseline)           — original MAPPO baseline

Usage examples:
    python train_3x3_ablation.py --scenario medium --episodes 2500
    python train_3x3_ablation.py --scenario high --episodes 500 --algo better_mappo
=============================================================================
"""

import os
import sys
import argparse
import torch
import numpy as np
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_3x3 import Config3x3, get_3x3_config
from env.sumo_env_3x3 import create_3x3_env as create_3x3_environment
from algo.mappo import MAPPO
from utils.logger import TrainingLogger
from traffic_scenarios import VALID_SCENARIOS, scenario_display_name


# ─────────────────────────────────────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────────────────────────────────────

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
    """Build the log directory: logs_3x3/<scenario>/<algo>/"""
    d = os.path.join(base_log_dir, scenario, algo_folder)
    os.makedirs(d, exist_ok=True)
    return d


# ─────────────────────────────────────────────────────────────────────────────
# BetterMAPPO ablation training function  (single entry point; ablation switches controlled by arguments)
# ─────────────────────────────────────────────────────────────────────────────

def train_better_mappo_variant(env, config, log_dir,
                               use_dqn=True, use_priority=True,
                               variant_name="BetterMAPPO",
                               dqn_loss_weight=None,
                               ppo_loss_weight=None,
                               priority_alpha=None):
    """
    BetterMAPPO variant training function — supports ablation configurations

    Args:
        env          : SUMO environment instance
        config       : training configuration (Config3x3)
        log_dir      : directory for saving logs
        use_dqn      : whether to enable the DQN auxiliary value network  [ablation B]
        use_priority : whether to enable prioritized experience replay     [ablation A]
        variant_name : display name, used for logs and saved file names
    """
    print("=" * 60)
    print(f"  {variant_name} training started")
    print(f"  use_dqn={use_dqn}  use_priority={use_priority}")
    print("=" * 60)

    # ── Initialize BetterMAPPO config and inject ablation switches ──
    from algo.better_mappo import BetterMAPPO, BetterMAPPOConfig
    bm_cfg = BetterMAPPOConfig()

    # Sync environment parameters from the external config
    bm_cfg.MAX_EPISODES      = config.MAX_EPISODES
    bm_cfg.SIM_STEPS         = config.SIM_STEPS
    bm_cfg.NUM_AGENTS        = config.NUM_AGENTS
    bm_cfg.OBS_DIM           = config.OBS_DIM
    bm_cfg.ACT_DIM           = config.ACT_DIM
    bm_cfg.GLOBAL_STATE_DIM  = config.GLOBAL_STATE_DIM

    # Inject ablation switches
    bm_cfg.USE_DQN           = use_dqn
    bm_cfg.PRIORITIZED_REPLAY = use_priority
    bm_cfg.DQN_LOSS_WEIGHT   = (dqn_loss_weight if dqn_loss_weight is not None else 0.2) if use_dqn else 0.0
    bm_cfg.PPO_LOSS_WEIGHT   = (ppo_loss_weight if ppo_loss_weight is not None else 0.8) if use_dqn else 1.0
    if priority_alpha is not None:
        bm_cfg.ALPHA = priority_alpha

    # ── Create the algorithm instance ──
    try:
        algorithm = BetterMAPPO(bm_cfg)
        print(f"[OK] {variant_name} initialized successfully")
    except Exception as e:
        print(f"[ERR] {variant_name} initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return None, []

    # ── Initialize the logger (standard TrainingLogger interface) ──
    logger = TrainingLogger(
        log_dir=log_dir,
        use_tb=False,
        log_interval=config.LOG_INTERVAL,
    )

    SAVE_INTERVAL = 500   # Save a checkpoint every 500 episodes
    best_reward   = -float('inf')
    episode_rewards = []

    # ── Main training loop ──
    for episode in range(1, config.MAX_EPISODES + 1):
        ep_start    = time.time()
        obs_list, global_state = env.reset()
        ep_reward   = np.zeros(config.NUM_AGENTS)
        done        = False
        step_count  = 0
        last_info   = {}

        total_actor_loss  = 0.0
        total_critic_loss = 0.0
        total_entropy     = 0.0
        update_count      = 0

        while not done and step_count < config.SIM_STEPS:
            # Action selection
            actions, log_probs, values = algorithm.select_actions(
                obs_list, global_state, training=True)

            # Environment step
            next_obs, next_gs, rewards, done, info = env.step(actions)
            last_info = info if isinstance(info, dict) else {}

            # ✅ Use exactly the same reward function as the environment
            traffic_rewards = []
            for tl_id in env.tl_ids:
                r = algorithm.compute_reward(env, tl_id)
                traffic_rewards.append(r)

            # Ensure the shape matches the number of agents
            traffic_rewards = np.array(traffic_rewards, dtype=np.float32)

            # Store experience (pass values for advantage computation)
            algorithm.store_experience(
                obs_list, global_state, actions, log_probs,
                traffic_rewards, next_obs, next_gs, done,
                values=values
            )

            # Periodically update the networks
            if step_count % bm_cfg.UPDATE_INTERVAL == 0 and step_count > 0:
                upd = algorithm.update(episode_done=False)
                if upd:
                    total_actor_loss  += upd.get('ppo_actor_loss', 0) \
                                       + upd.get('dqn_local_loss',  0)
                    total_critic_loss += upd.get('ppo_critic_loss', 0) \
                                       + upd.get('dqn_global_loss', 0)
                    total_entropy     += upd.get('entropy', 0)
                    update_count      += 1

            ep_reward += np.array(traffic_rewards)
            obs_list, global_state = next_obs, next_gs
            step_count += 1

        # ── Episode statistics ──
        n = max(update_count, 1)
        actor_loss  = total_actor_loss  / n
        critic_loss = total_critic_loss / n
        entropy     = total_entropy     / n
        mean_reward = float(np.mean(ep_reward))
        episode_rewards.append(mean_reward)

        # Write logs — standard TrainingLogger interface
        update_info = {
            'actor_loss':  actor_loss,
            'critic_loss': critic_loss,
            'entropy':     entropy,
        }
        logger.log_episode(episode, ep_reward.tolist(), last_info, update_info)

        # Save the best model
        if mean_reward > best_reward:
            best_reward = mean_reward
            best_path = os.path.join(log_dir, f"{variant_name}_best.pth")
            algorithm.save_model(best_path)
            print(f"[{variant_name}] New best model  ep={episode}  reward={best_reward:.2f}")

        # Periodic checkpoint
        if episode % SAVE_INTERVAL == 0:
            ckpt = os.path.join(log_dir, f"{variant_name}_ep{episode}.pth")
            algorithm.save_model(ckpt)

        if episode % config.LOG_INTERVAL == 0:
            print(f"[{variant_name}] {episode}/{config.MAX_EPISODES}  "
                  f"reward={mean_reward:.2f}  best={best_reward:.2f}")

    # ── Training finished ──
    try:
        env.close()
    except Exception:
        pass
    update_info = algorithm.update(episode_done=True)
    final_path = os.path.join(log_dir, f"{variant_name}_final.pth")
    algorithm.save_model(final_path)
    logger.close()
    print(f"\n[{variant_name}] Training finished  best_reward={best_reward:.2f}")
    print(f"[{variant_name}] Final model: {final_path}")
    return algorithm, episode_rewards


# ─────────────────────────────────────────────────────────────────────────────
# MAPPO baseline training function
# ─────────────────────────────────────────────────────────────────────────────

def train_mappo(env, config, log_dir):
    print("=" * 60 + "\n  MAPPO (Baseline) training started\n" + "=" * 60)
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
    )
    logger = TrainingLogger(log_dir=log_dir, use_tb=False,
                            log_interval=config.LOG_INTERVAL)
    best = -float("inf")

    for ep in range(1, config.MAX_EPISODES + 1):
        episode_start = time.time()
        obs_list, gs = env.reset()
        ep_r = np.zeros(config.NUM_AGENTS)
        done = False
        last_info = {}
        while not done:
            actions, log_probs, values = mappo.select_actions(
                obs_list, gs, deterministic=False)
            next_obs, next_gs, rewards, done, last_info = env.step(actions)
            mappo.store_transition(obs_list, gs, actions,
                                   log_probs, rewards, done, values)
            obs_list, gs = next_obs, next_gs
            ep_r += np.array(rewards)
        episode_time = time.time() - episode_start
        print(f'episode_time={episode_time}')

        time1 = time.time()
        update_info = mappo.update()
        print(f'update_time={time.time() - time1}')
        mean_r = float(np.mean(ep_r))
        best = max(best, mean_r)

        logger.log_episode(
            ep,
            ep_r.tolist(),
            last_info if isinstance(last_info, dict) else {},
            update_info if isinstance(update_info, dict) else {},
        )
        if ep % config.LOG_INTERVAL == 0:
            print(f"[MAPPO] {ep}/{config.MAX_EPISODES}  reward={mean_r:.2f}")

    try:
        env.close()
    except Exception:
        pass
    logger.close()
    print(f"[MAPPO] Training finished  best={best:.2f}")
    return mappo, []


# ─────────────────────────────────────────────────────────────────────────────
# Ablation line chart  (4-algorithm version, adjusted spacing)
# ─────────────────────────────────────────────────────────────────────────────

def plot_reward_curves(log_dir, scenario, out_dir):
    """
    Plot the 4-algorithm ablation comparison line chart

    Expected log directory structure:
        log_dir/<scenario>/better_mappo/training_log.csv
        log_dir/<scenario>/better_mappo_no_priority/training_log.csv
        log_dir/<scenario>/better_mappo_no_dqn/training_log.csv
        log_dir/<scenario>/mappo_baseline/training_log.csv
    """
    import pandas as pd
    from scipy.ndimage import uniform_filter1d
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # The 4 algorithms: { log subdirectory: (display label, line color) }
    algo_map = {
        "better_mappo":             ("BetterMAPPO (Full)",          "#e74c3c"),
        "better_mappo_no_priority": ("BetterMAPPO w/o Priority",    "#e67e22"),
        "better_mappo_no_dqn":      ("BetterMAPPO w/o DQN",         "#3498db"),
        "mappo_baseline":           ("MAPPO (Baseline)",             "#27ae60"),
    }

    os.makedirs(out_dir, exist_ok=True)

    # Canvas: 14x7, enough room for 4 lines
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#fdfdfd")
    found = False

    for folder, (label, color) in algo_map.items():
        csv_path = os.path.join(log_dir, scenario, folder, "training_log.csv")
        if not os.path.exists(csv_path):
            print(f"[Plot] Skipping {label}: log not found ({csv_path})")
            continue
        df = pd.read_csv(csv_path)
        if "reward_mean" not in df.columns:
            print(f"[Plot] Skipping {label}: missing reward_mean column")
            continue

        rewards  = df["reward_mean"].values.astype(float)
        episodes = np.arange(1, len(rewards) + 1)

        # Smoothing window: about 5% of total length, at least 1
        w = max(1, min(60, len(rewards) // 20))
        smooth = uniform_filter1d(rewards, size=w)

        ax.plot(episodes, smooth, color=color, linewidth=2.2,
                label=label, zorder=3)
        ax.fill_between(episodes,
                        smooth - np.std(rewards) * 0.15,
                        smooth + np.std(rewards) * 0.15,
                        color=color, alpha=0.08)
        found = True

    if not found:
        print("[Plot] No training logs found, skipping line chart")
        plt.close()
        return

    # ── Axis labels and title, with larger padding ──
    ax.set_xlabel("Episode", fontsize=13, labelpad=12)
    ax.set_ylabel("Mean Reward (per agent)", fontsize=13, labelpad=12)
    ax.set_title(
        f"Ablation Study — {scenario_display_name(scenario)}",
        fontsize=15, fontweight="bold", pad=16
    )

    # ── Legend: 4 lines, lower right, adjusted padding and spacing ──
    ax.legend(
        loc="lower right",
        framealpha=0.92,
        fontsize=11,
        borderpad=0.9,
        labelspacing=0.7,
        handlelength=2.2,
        handletextpad=0.6,
    )

    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Margin adjustment: leave enough room on all sides to avoid clipped labels
    plt.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.10)

    out_path = os.path.join(out_dir, "ablation_reward_convergence.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#f8f9fa")
    plt.close()
    print(f"[Plot] Ablation comparison chart saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Ablation training on the 3x3 network (4-algorithm version)")

    parser.add_argument("--scenario", type=str, default="medium",
                        choices=VALID_SCENARIOS,
                        help="Traffic scenario: low/medium/high/burst  (default: medium)")
    parser.add_argument("--episodes", type=int, default=1,
                        help="Number of training episodes")
    parser.add_argument("--sim-steps", type=int, default=3600,
                        help="SUMO simulation steps per episode")
    parser.add_argument("--gui", action="store_true",
                        help="Whether to enable the SUMO GUI")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--cfg", type=str,
                        default=r"D:\cardemo22\sumo_net3\grid3x3.sumocfg",
                        help="Path to the SUMO config file")
    parser.add_argument("--algo", type=str, default="all",
                        choices=["all", "better_mappo",
                                 "no_priority", "no_dqn", "mappo"],
                        help=(
                            "Run a single algorithm (default: all)\n"
                            "  all          — run all 4 algorithms sequentially\n"
                            "  better_mappo — run full BetterMAPPO only\n"
                            "  no_priority  — run the variant without prioritized replay only\n"
                            "  no_dqn       — run the variant without DQN only\n"
                            "  mappo        — run the MAPPO baseline only"
                        ))
    # Dual-GPU support: 0 = GPU 0 runs BetterMAPPO+NoPriority, 1 = GPU 1 runs NoDQN+MAPPO_Baseline
    parser.add_argument("--dqn-loss-weight", type=float, default=None)
    parser.add_argument("--ppo-loss-weight", type=float, default=None)
    parser.add_argument("--priority-alpha", type=float, default=None)


    parser.add_argument("--gpu", type=int, default=None, choices=[0, 1],
                        help="Select a GPU and run only its ablation subset "
                             "(0: BetterMAPPO+NoPriority, 1: NoDQN+MAPPO_Baseline, omitted: all)")
    args = parser.parse_args()

    # --gpu and --algo are mutually exclusive; --gpu takes precedence
    if args.gpu is not None:
        gpu_tag = f"[GPU {args.gpu}]"
    else:
        gpu_tag = "[single GPU/all]"

    set_seed(args.seed)
    print(f"\n{'='*60}")
    print(f"  {gpu_tag} Ablation training script  (4-algorithm version)")
    print(f"  Scenario: {scenario_display_name(args.scenario)} ({args.scenario})")
    print(f"  Episodes: {args.episodes}  Seed: {args.seed}")
    print(f"{'='*60}\n")

    base_config = get_3x3_config("mappo")
    base_config.MAX_EPISODES = args.episodes
    base_config.SIM_STEPS = args.sim_steps
    base_config.GUI = args.gui

    # ── Definitions of the 4 algorithm variants ──
    # Format: (display_name, train_fn, log_folder)
    def _bm_entry(use_dqn, use_priority, vname, folder):
        """Build a BetterMAPPO variant entry"""
        def _fn(env, cfg, ld):
            return train_better_mappo_variant(
                env, cfg, ld,
                use_dqn=use_dqn,
                use_priority=use_priority,
                variant_name=vname,
            )
        return (vname, _fn, folder)

    algorithms = [
        # idx=0  full BetterMAPPO
        _bm_entry(True,  True,  "BetterMAPPO",             "better_mappo"),
        # idx=1  ablation A: prioritized replay removed
        _bm_entry(True,  False, "BetterMAPPO_NoPriority",  "better_mappo_no_priority"),
        # idx=2  ablation B: DQN assistance removed
        _bm_entry(False, True,  "BetterMAPPO_NoDQN",       "better_mappo_no_dqn"),
        # idx=3  MAPPO baseline
        ("MAPPO_Baseline",
         lambda env, cfg, ld: train_mappo(env, cfg, ld),
         "mappo_baseline"),
    ]

    # --gpu takes precedence; if --gpu is given, --algo is ignored
    if args.gpu == 0:
        run_indices = [0, 1]   # BetterMAPPO + NoPriority
        print(f"[GPU 0] Running: BetterMAPPO / BetterMAPPO_NoPriority")
    elif args.gpu == 1:
        run_indices = [2, 3]   # NoDQN + MAPPO_Baseline
        print(f"[GPU 1] Running: BetterMAPPO_NoDQN / MAPPO_Baseline")
    else:
        # Single-GPU mode, apply the --algo filter
        algo_index = {
            "all":          [0, 1, 2, 3],
            "better_mappo": [0],
            "no_priority":  [1],
            "no_dqn":       [2],
            "mappo":        [3],
        }
        run_indices = algo_index.get(args.algo, [0, 1, 2, 3])

    # ── Run the selected algorithms sequentially ──
    for idx in run_indices:
        name, train_fn, log_folder = algorithms[idx]
        print(f"\n{'='*40}")
        print(f"  {gpu_tag} [{idx+1}/4] {name}")
        print(f"  Scenario: {args.scenario}")
        print(f"{'='*40}")

        try:
            cfg = get_3x3_config("mappo")
            cfg.MAX_EPISODES = args.episodes
            cfg.SIM_STEPS = args.sim_steps
            cfg.GUI = args.gui

            env = _make_env(cfg, args.cfg, args.scenario, args.seed)
            ld  = _log_dir(cfg.LOG_DIR, args.scenario, log_folder)

            train_fn(env, cfg, ld)
            print(f"[OK] {name} done")

        except Exception as e:
            import traceback
            print(f"[ERR] {name} failed: {e}")
            traceback.print_exc()
            raise

    # In dual-GPU mode, launch_dual_gpu.py generates the charts once both processes have finished
    if args.gpu is None:
        print("\nGenerating ablation reward line chart...")
        plot_reward_curves(
            base_config.LOG_DIR,
            args.scenario,
            os.path.join("comparison_plots", args.scenario),
        )
    print("\nAll done.")


if __name__ == "__main__":
    main()
