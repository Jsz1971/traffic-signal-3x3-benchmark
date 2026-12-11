"""
=============================================================================
unified_evaluator_3x3_ablation.py — Unified evaluation script for the ablation study (4-algorithm version)
=============================================================================
Features:
    1. Loads the trained models of the 4 ablation variants and evaluates them one by one
    2. Supports multiple traffic scenarios (low / medium / high / burst)
    3. Outputs unified metrics: reward, queue length, waiting time, throughput
    4. Generates comparison charts: bar chart (mean comparison) + line chart (training convergence curves, 4 algorithms)

The 4 algorithm variants evaluated (matching the training script):
    better_mappo             — BetterMAPPO (Full)
    better_mappo_no_priority — BetterMAPPO w/o Priority
    better_mappo_no_dqn      — BetterMAPPO w/o DQN
    mappo_baseline           — MAPPO (Baseline)

Usage:
    python unified_evaluator_3x3_ablation.py --scenario medium --episodes 10
    python unified_evaluator_3x3_ablation.py --scenario high --episodes 5 --algo better_mappo
    python unified_evaluator_3x3_ablation.py --plot-only --scenario medium
=============================================================================
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_3x3 import Config3x3, get_3x3_config
from env.sumo_env_3x3 import create_3x3_env as create_3x3_environment
from algo.mappo import MAPPO
from traffic_scenarios import VALID_SCENARIOS, scenario_display_name
from evaluation.metrics import EpisodeMetricsAccumulator, summarize_episodes
from utils.publication_style import FigureStyle, METHOD_COLORS, apply_publication_style

apply_publication_style(FigureStyle(font_size=10, axes_linewidth=1.2))
plt.rcParams["axes.unicode_minus"] = False

# ─────────────────────────────────────────────────────────────────────────────
# Global definition: the 4 algorithm variants
# ─────────────────────────────────────────────────────────────────────────────

ALGO_DEFS = {
    "better_mappo": {
        "label":      "BetterMAPPO (Full)",
        "log_folder": "better_mappo",
        "color":      METHOD_COLORS["BetterMAPPO (Full)"],
        "algo_type":  "better_mappo",
    },
    "better_mappo_no_priority": {
        "label":      "BetterMAPPO w/o Priority",
        "log_folder": "better_mappo_no_priority",
        "color":      METHOD_COLORS["BetterMAPPO w/o Priority"],
        "algo_type":  "better_mappo",
    },
    "better_mappo_no_dqn": {
        "label":      "BetterMAPPO w/o DQN",
        "log_folder": "better_mappo_no_dqn",
        "color":      METHOD_COLORS["BetterMAPPO w/o DQN"],
        "algo_type":  "better_mappo",
    },
    "mappo_baseline": {
        "label":      "MAPPO (Baseline)",
        "log_folder": "mappo_baseline",
        "color":      METHOD_COLORS["MAPPO (Baseline)"],
        "algo_type":  "mappo",
    },
}

METRICS = ["reward_mean", "queue_mean", "waiting_mean", "throughput"]
METRIC_LABELS = {
    "reward_mean":  "Mean Reward (per agent)",
    "queue_mean":   "Mean Queue Length (veh)",
    "waiting_mean": "Mean Waiting Time (s)",
    "throughput":   "Total Throughput (veh)",
}

# ─────────────────────────────────────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────────────────────────────────────

def _find_model(log_dir, scenario, log_folder, prefer="best"):
    """
    Look for saved model files under the log directory
    Prefer *_best.pth, then *_final.pth, then any .pth
    """
    folder = os.path.join(log_dir, scenario, log_folder)
    if not os.path.isdir(folder):
        return None

    candidates = [f for f in os.listdir(folder) if f.endswith(".pth")]
    if not candidates:
        return None

    # Priority order: best > final > any
    for keyword in ["best", "final"]:
        hits = [f for f in candidates if keyword in f]
        if hits:
            # If there are several best files, take the one with the largest episode
            hits.sort()
            return os.path.join(folder, hits[-1])

    return os.path.join(folder, sorted(candidates)[-1])


def _make_env(cfg, sumo_cfg_path, scenario, seed=None):
    return create_3x3_environment(
        gui=cfg.GUI,
        sim_steps=cfg.SIM_STEPS,
        config_file=sumo_cfg_path,
        traffic_scenario=scenario,
        random_seed=seed,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Single-episode evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _run_episode(env, policy_fn, config):
    """
    Run one evaluation episode
    policy_fn(obs_list, global_state) -> actions (list of int)
    Returns: dict{reward_mean, queue_mean, waiting_mean, throughput}
    """
    obs_list, global_state = env.reset()
    accumulator = EpisodeMetricsAccumulator(config.NUM_AGENTS)
    done = False
    step = 0

    while not done and step < config.SIM_STEPS:
        actions = policy_fn(obs_list, global_state)
        next_obs, next_gs, rewards, done, info = env.step(actions)
        info = info if isinstance(info, dict) else {}

        accumulator.update(rewards, info)

        obs_list, global_state = next_obs, next_gs
        step += 1

    result = accumulator.finalize()
    result.update({
        "reward_mean": result["reward_episode_mean_per_agent"],
        "queue_mean": result["queue_time_mean_per_intersection_vehicles"],
        "waiting_mean": result["waiting_time_mean_active_vehicle_s"],
        "throughput": result["throughput_completed_vehicles"],
    })
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation function: BetterMAPPO variants
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_better_mappo(env, config, model_path, algo_key, n_episodes=10):
    """
    Load and evaluate a BetterMAPPO variant
    """
    from algo.better_mappo import BetterMAPPO, BetterMAPPOConfig

    bm_cfg = BetterMAPPOConfig()
    bm_cfg.NUM_AGENTS       = config.NUM_AGENTS
    bm_cfg.OBS_DIM          = config.OBS_DIM
    bm_cfg.ACT_DIM          = config.ACT_DIM
    bm_cfg.GLOBAL_STATE_DIM = config.GLOBAL_STATE_DIM

    # Pass through the ablation configuration
    bm_cfg.USE_DQN           = ("no_dqn"      not in algo_key)
    bm_cfg.PRIORITIZED_REPLAY = ("no_priority" not in algo_key)

    try:
        algorithm = BetterMAPPO(bm_cfg)
    except Exception as e:
        print(f"  [ERR] BetterMAPPO initialization failed: {e}")
        return []

    # Load model weights
    if model_path and os.path.exists(model_path):
        try:
            algorithm.load_model(model_path)
            print(f"  [OK] Model loaded: {os.path.basename(model_path)}")
        except Exception as e:
            print(f"  [WARN] Model load failed ({e}), evaluating with random weights")
    else:
        print(f"  [WARN] No model file found, evaluating with random weights")

    def policy_fn(obs_list, global_state):
        # Unified evaluation protocol: same as the MAPPO baseline, deterministic argmax inference
        actions, _, _ = algorithm.select_actions(
            obs_list, global_state, training=False, deterministic=True)
        return actions

    results = []
    for ep in range(1, n_episodes + 1):
        r = _run_episode(env, policy_fn, config)
        results.append(r)
        print(f"    ep {ep:>3}/{n_episodes}  "
              f"reward={r['reward_mean']:>7.2f}  "
              f"queue={r['queue_mean']:>6.1f}  "
              f"wait={r['waiting_mean']:>6.1f}  "
              f"thru={r['throughput']:>6.0f}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation function: MAPPO baseline
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_mappo(env, config, model_path, n_episodes=10):
    """
    Load and evaluate the MAPPO baseline
    """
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

    if model_path and os.path.exists(model_path):
        try:
            mappo.load(model_path)
            print(f"  [OK] MAPPO model loaded: {os.path.basename(model_path)}")
        except Exception as e:
            print(f"  [WARN] MAPPO model load failed ({e}), evaluating with random weights")
    else:
        print(f"  [WARN] No MAPPO model file found, evaluating with random weights")

    def policy_fn(obs_list, global_state):
        actions, _, _ = mappo.select_actions(obs_list, global_state, deterministic=True)
        return actions

    results = []
    for ep in range(1, n_episodes + 1):
        r = _run_episode(env, policy_fn, config)
        results.append(r)
        print(f"    ep {ep:>3}/{n_episodes}  "
              f"reward={r['reward_mean']:>7.2f}  "
              f"queue={r['queue_mean']:>6.1f}  "
              f"wait={r['waiting_mean']:>6.1f}  "
              f"thru={r['throughput']:>6.0f}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Result aggregation
# ─────────────────────────────────────────────────────────────────────────────

def summarize(results):
    """Aggregate a list of episode results into mean ± std"""
    if not results:
        return {m: {"mean": 0.0, "std": 0.0} for m in METRICS}
    explicit = summarize_episodes(results)
    summary = {}
    for m in METRICS:
        vals = [r[m] for r in results]
        summary[m] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    summary["schema_version"] = explicit["schema_version"]
    summary["num_evaluation_episodes"] = explicit["num_evaluation_episodes"]
    summary["explicit_metrics"] = explicit
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def _bar_chart(all_summaries, scenario, out_dir, scenario_str):
    """
    Bar chart comparison: 4 metrics × 4 algorithms (2×2 subplot layout)
    all_summaries: { algo_key: summary_dict }
    """
    algo_keys = [k for k in ALGO_DEFS if k in all_summaries]
    labels    = [ALGO_DEFS[k]["label"] for k in algo_keys]
    colors    = [ALGO_DEFS[k]["color"] for k in algo_keys]
    n         = len(algo_keys)
    x         = np.arange(n)
    bar_w     = 0.55

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.patch.set_facecolor("#f8f9fa")
    fig.suptitle(
        f"Ablation Study Results — {scenario_str}",
        fontsize=16, fontweight="bold", y=0.97
    )

    metric_order = ["reward_mean", "queue_mean", "waiting_mean", "throughput"]
    ax_flat = axes.flatten()

    for idx, metric in enumerate(metric_order):
        ax = ax_flat[idx]
        ax.set_facecolor("#fdfdfd")

        means = [all_summaries[k][metric]["mean"] for k in algo_keys]
        stds  = [all_summaries[k][metric]["std"]  for k in algo_keys]

        bars = ax.bar(x, means, bar_w,
                      color=colors, alpha=0.82,
                      edgecolor="black", linewidth=1.0,
                      yerr=stds, capsize=4, error_kw={"elinewidth": 1.2})

        # Value labels
        for bar, mean_v in zip(bars, means):
            height = bar.get_height()
            offset = max(abs(height) * 0.03, 0.5)
            ax.text(bar.get_x() + bar.get_width() / 2,
                    height + offset,
                    f"{mean_v:.1f}",
                    ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold")

        ax.set_ylabel(METRIC_LABELS[metric], fontsize=11, labelpad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=9.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", pad=6)

    # Subplot spacing
    plt.subplots_adjust(
        left=0.07, right=0.97,
        top=0.91,  bottom=0.11,
        hspace=0.46, wspace=0.30
    )

    out_path = os.path.join(out_dir, "ablation_bar_comparison.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[Plot] Bar chart saved: {out_path}")


def _line_chart(log_dir, scenario, out_dir, scenario_str, algo_keys=None):
    """
    Training convergence line chart for the 4 algorithms
    Reads reward_mean from each algorithm's training_log.csv
    """
    from scipy.ndimage import uniform_filter1d

    if algo_keys is None:
        algo_keys = list(ALGO_DEFS.keys())

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#fdfdfd")
    found = False

    for key in algo_keys:
        defn     = ALGO_DEFS[key]
        csv_path = os.path.join(log_dir, scenario, defn["log_folder"], "training_log.csv")
        if not os.path.exists(csv_path):
            print(f"[Plot] Skipping {defn['label']}: log not found")
            continue
        df = pd.read_csv(csv_path)
        if "reward_mean" not in df.columns:
            print(f"[Plot] Skipping {defn['label']}: missing reward_mean column")
            continue

        rewards  = df["reward_mean"].values.astype(float)
        if len(rewards) == 0:
            print(f"[Plot] Skipping {defn['label']}: log has no data rows")
            continue
        episodes = np.arange(1, len(rewards) + 1)
        w        = max(1, min(60, len(rewards) // 20))
        smooth   = uniform_filter1d(rewards, size=w)

        ax.plot(episodes, smooth,
                color=defn["color"], linewidth=2.2,
                label=defn["label"], zorder=3)
        ax.fill_between(episodes,
                        smooth - np.std(rewards) * 0.15,
                        smooth + np.std(rewards) * 0.15,
                        color=defn["color"], alpha=0.08)
        found = True

    if not found:
        print("[Plot] No training logs found, skipping line chart")
        plt.close()
        return

    ax.set_xlabel("Episode", fontsize=13, labelpad=12)
    ax.set_ylabel("Mean Reward (per agent)", fontsize=13, labelpad=12)
    ax.set_title(
        f"Ablation Study — Training Convergence ({scenario_str})",
        fontsize=15, fontweight="bold", pad=16
    )
    ax.legend(
        loc="lower right", framealpha=0.92, fontsize=11,
        borderpad=0.9, labelspacing=0.7,
        handlelength=2.2, handletextpad=0.6,
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.10)

    out_path = os.path.join(out_dir, "ablation_convergence.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[Plot] Convergence line chart saved: {out_path}")


def _radar_chart(all_summaries, scenario_str, out_dir):
    """
    Radar chart: overall comparison of the 4 algorithms on 4 metrics
    Metrics normalized to [0, 1], higher is better (queue/waiting are inverted)
    """
    algo_keys = [k for k in ALGO_DEFS if k in all_summaries]
    if len(algo_keys) < 2:
        return

    # The 4 metrics shown on the radar chart
    radar_metrics = ["reward_mean", "queue_mean", "waiting_mean", "throughput"]
    radar_labels  = ["Reward", "Queue\n(lower=better)", "Wait\n(lower=better)", "Throughput"]
    N = len(radar_metrics)

    # Normalization: collect all values
    all_vals = {m: [] for m in radar_metrics}
    for k in algo_keys:
        for m in radar_metrics:
            all_vals[m].append(all_summaries[k][m]["mean"])

    def normalize(vals, lower_is_better=False):
        mn, mx = min(vals), max(vals)
        if mx == mn:
            return [0.5] * len(vals)
        normed = [(v - mn) / (mx - mn) for v in vals]
        if lower_is_better:
            normed = [1 - n for n in normed]
        return normed

    normed = {}
    lower_better = {"queue_mean": True, "waiting_mean": True}
    for m in radar_metrics:
        normed[m] = normalize(all_vals[m], lower_better.get(m, False))

    # Angles
    angles = [n / N * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#f8f9fa")

    for i, key in enumerate(algo_keys):
        vals = [normed[m][i] for m in radar_metrics]
        vals += vals[:1]
        ax.plot(angles, vals,
                color=ALGO_DEFS[key]["color"], linewidth=2,
                label=ALGO_DEFS[key]["label"])
        ax.fill(angles, vals, color=ALGO_DEFS[key]["color"], alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_labels, fontsize=11)
    ax.set_yticklabels([])
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_title(
        f"Ablation — Comprehensive Comparison\n({scenario_str})",
        fontsize=13, fontweight="bold", pad=20
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              fontsize=10, framealpha=0.9)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "ablation_radar.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[Plot] Radar chart saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Result export
# ─────────────────────────────────────────────────────────────────────────────

def _export_results(all_summaries, scenario, out_dir, all_episode_results=None):
    """Export evaluation results to CSV and JSON"""
    rows = []
    for key, summary in all_summaries.items():
        row = {
            "algorithm": ALGO_DEFS[key]["label"],
            "algo_key":  key,
            "scenario":  scenario,
            "schema_version": summary.get("schema_version"),
            "num_evaluation_episodes": summary.get("num_evaluation_episodes"),
        }
        for m in METRICS:
            row[f"{m}_mean"] = round(summary[m]["mean"], 4)
            row[f"{m}_std"]  = round(summary[m]["std"],  4)
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "ablation_eval_results.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[Export] CSV: {csv_path}")

    json_path = os.path.join(out_dir, "ablation_eval_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)
    print(f"[Export] JSON: {json_path}")

    if all_episode_results:
        episode_rows = []
        for key, episodes in all_episode_results.items():
            for index, episode in enumerate(episodes, 1):
                episode_rows.append({
                    "algorithm": ALGO_DEFS[key]["label"],
                    "algo_key": key,
                    "scenario": scenario,
                    "evaluation_episode": index,
                    **episode,
                })
        episode_path = os.path.join(out_dir, "ablation_eval_episodes_v1.csv")
        pd.DataFrame(episode_rows).to_csv(
            episode_path, index=False, encoding="utf-8-sig")
        print(f"[Export] Episode-level CSV: {episode_path}")

    # Print the summary table to the console
    print(f"\n{'='*72}")
    print(f"  Ablation evaluation summary  —  {scenario}")
    print(f"{'='*72}")
    header = f"{'Algorithm':<32} {'Reward':>10} {'Queue':>10} {'Waiting':>10} {'Throughput':>10}"
    print(header)
    print("-" * 72)
    for key, summary in all_summaries.items():
        label = ALGO_DEFS[key]["label"]
        print(f"  {label:<30} "
              f"{summary['reward_mean']['mean']:>10.2f} "
              f"{summary['queue_mean']['mean']:>10.2f} "
              f"{summary['waiting_mean']['mean']:>10.2f} "
              f"{summary['throughput']['mean']:>10.0f}")
    print(f"{'='*72}\n")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation flow
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(args):
    cfg = get_3x3_config("mappo")
    cfg.SIM_STEPS = args.sim_steps
    cfg.GUI = args.gui

    # GPU split takes precedence over --algo
    # ALGO_DEFS key order: better_mappo(0), better_mappo_no_priority(1),
    #                     better_mappo_no_dqn(2), mappo_baseline(3)
    all_keys = list(ALGO_DEFS.keys())
    if hasattr(args, "gpu") and args.gpu == 0:
        run_keys = all_keys[:2]   # better_mappo, no_priority
        print(f"[GPU 0] Evaluating: {run_keys}")
    elif hasattr(args, "gpu") and args.gpu == 1:
        run_keys = all_keys[2:]   # no_dqn, mappo_baseline
        print(f"[GPU 1] Evaluating: {run_keys}")
    elif args.algo == "all":
        run_keys = all_keys
    else:
        run_keys = [args.algo] if args.algo in ALGO_DEFS else all_keys

    out_dir = args.output_dir or os.path.join("evaluation_results", args.scenario)
    os.makedirs(out_dir, exist_ok=True)

    scene_str = scenario_display_name(args.scenario)
    all_summaries = {}
    all_episode_results = {}

    for key in run_keys:
        defn = ALGO_DEFS[key]
        print(f"\n{'='*50}")
        print(f"  Evaluating: {defn['label']}")
        print(f"  Scenario: {scene_str}")
        print(f"{'='*50}")

        # Find the model
        model_path = _find_model(cfg.LOG_DIR, args.scenario, defn["log_folder"])

        # Create the environment
        try:
            env = _make_env(cfg, args.cfg, args.scenario, args.seed)
        except Exception as e:
            print(f"  [ERR] Environment creation failed: {e}")
            continue

        # Run the evaluation
        try:
            if defn["algo_type"] == "better_mappo":
                results = evaluate_better_mappo(
                    env, cfg, model_path, key, n_episodes=args.episodes)
            else:
                results = evaluate_mappo(
                    env, cfg, model_path, n_episodes=args.episodes)
        except Exception as e:
            import traceback
            print(f"  [ERR] Evaluation failed: {e}")
            traceback.print_exc()
            results = []
        finally:
            try:
                env.close()
            except Exception:
                pass

        if results:
            all_summaries[key] = summarize(results)
            all_episode_results[key] = results
            print(f"  [OK] {defn['label']} evaluation finished, {len(results)} episodes")
        else:
            print(f"  [WARN] {defn['label']} has no valid results")

    if not all_summaries:
        print("\n[ERR] All algorithm evaluations failed, cannot generate charts")
        return

    # Export data
    _export_results(all_summaries, args.scenario, out_dir, all_episode_results)

    # Generate charts
    print("\nGenerating evaluation charts...")
    plot_scene = f"{args.scenario.title()} Traffic"
    _bar_chart(all_summaries, args.scenario, out_dir, plot_scene)
    _line_chart(cfg.LOG_DIR, args.scenario, out_dir, plot_scene, run_keys)
    _radar_chart(all_summaries, plot_scene, out_dir)
    print(f"\nChart output directory: {out_dir}")


def run_plot_only(args):
    """Only re-plot, do not run evaluation (requires existing evaluation_results JSON)"""
    out_dir = args.output_dir or os.path.join("evaluation_results", args.scenario)
    json_path = os.path.join(out_dir, "ablation_eval_results.json")
    scene_str = scenario_display_name(args.scenario)

    if not os.path.exists(json_path):
        print(f"[ERR] Evaluation result file not found: {json_path}")
        print("      Run the full evaluation first, or check the path")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        all_summaries = json.load(f)

    cfg = get_3x3_config("mappo")
    run_keys = list(all_summaries.keys())

    plot_scene = f"{args.scenario.title()} Traffic"
    _bar_chart(all_summaries, args.scenario, out_dir, plot_scene)
    _line_chart(cfg.LOG_DIR, args.scenario, out_dir, plot_scene, run_keys)
    _radar_chart(all_summaries, plot_scene, out_dir)
    print(f"\nCharts regenerated: {out_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Unified ablation evaluation script for the 3x3 network (4-algorithm version)")

    parser.add_argument("--scenario", type=str, default="medium",
                        choices=VALID_SCENARIOS,
                        help="Traffic scenario: low/medium/high/burst  (default: medium)")
    parser.add_argument("--episodes", type=int, default=10,
                        help="Number of evaluation episodes per algorithm (default: 10)")
    parser.add_argument("--sim-steps", type=int, default=3600,
                        help="SUMO simulation steps per episode")
    parser.add_argument("--seed", type=int, default=42,
                        help="Evaluation random seed")
    parser.add_argument("--gui", action="store_true",
                        help="Whether to enable the SUMO GUI")
    parser.add_argument("--cfg", type=str,
                        default="./sumo_net3/grid3x3.sumocfg",
                        help="Path to the SUMO config file")
    parser.add_argument("--algo", type=str, default="all",
                        choices=["all"] + list(ALGO_DEFS.keys()),
                        help="Evaluate a single algorithm (default: all)")
    parser.add_argument("--plot-only", action="store_true",
                        help="Only regenerate charts, do not run evaluation (requires existing JSON results)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Explicit output directory; must be set for smoke tests to avoid overwriting formal results")
    # Dual-GPU support: 0 = GPU 0 runs the first 2, 1 = GPU 1 runs the last 2
    parser.add_argument("--gpu", type=int, default=None, choices=[0, 1],
                        help="Select a GPU and evaluate only its ablation subset "
                             "(0: BetterMAPPO+NoPriority, 1: NoDQN+MAPPO_Baseline, omitted: all)")

    args = parser.parse_args()

    gpu_tag = f"[GPU {args.gpu}]" if args.gpu is not None else "[single GPU/all]"
    print(f"\n{'='*60}")
    print(f"  {gpu_tag} Ablation evaluator  (4-algorithm version)")
    print(f"  Scenario: {scenario_display_name(args.scenario)} ({args.scenario})")
    if not args.plot_only:
        print(f"  Evaluation episodes per algorithm: {args.episodes}")
    print(f"{'='*60}\n")

    if args.plot_only:
        run_plot_only(args)
    else:
        run_evaluation(args)


if __name__ == "__main__":
    main()
