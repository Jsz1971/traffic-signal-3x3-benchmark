"""
unified_evaluator_3x3.py — Unified multi-algorithm evaluation script for the 3×3 network [fixed version]
==============================================================
Fixes:
  1. Default --cfg path changed to a relative path (was a Windows absolute path)
  2. Fixed unpacking of DQN select_actions return values (returns a 2-tuple)
  3. Charts split into three separate files:
       - reward_convergence.png  mean reward line chart (read from training logs)
       - bar_comparison.png      bar chart of waiting time / queue length / throughput
       - radar_chart.png         overall performance radar chart
  4. --plot-only mode regenerates charts from an existing eval_summary.csv without re-running the simulation

Usage:
    python unified_evaluator_3x3.py --scenario medium
    python unified_evaluator_3x3.py --scenario medium --episodes 3
    python unified_evaluator_3x3.py --scenario medium --plot-only
"""

import os
import sys
import argparse
import time
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_3x3 import Config3x3
from env.sumo_env_3x3 import create_3x3_env as create_3x3_environment
from algo.mappo import MAPPO
from algo.ippo import IPPO
from algo.qmix import QMIXTrainer
from algo.dqn import DQNTrainer
from traffic_scenarios import VALID_SCENARIOS, scenario_display_name
from evaluation.metrics import EpisodeMetricsAccumulator, summarize_episodes
from utils.publication_style import (
    FigureStyle, METHOD_COLORS, apply_publication_style,
)

apply_publication_style(FigureStyle(font_size=10, axes_linewidth=1.2))
plt.rcParams["axes.unicode_minus"] = False

COLORS = {name: METHOD_COLORS[name] for name in
          ("Fixed-Time", "Dueling-DQN", "IPPO", "QMIX", "MAPPO")}
ALGO_ORDER = ["Fixed-Time", "Dueling-DQN", "IPPO", "QMIX", "MAPPO"]


def _model_paths(scenario):
    base = os.path.join("checkpoints_3x3", scenario)
    return {
        "dqn":   os.path.join(base, "dqn_final.pth"),
        "ippo":  os.path.join(base, "ippo_final.pth"),
        "qmix":  os.path.join(base, "qmix_final.pth"),
        "mappo": os.path.join(base, "mappo_final.pth"),
    }


class UnifiedEvaluator:

    def __init__(self, sumo_cfg, scenario="medium", eval_episodes=3,
                 log_dir="logs_3x3", sim_steps=3600, seed=None,
                 seed_output=False):
        self.config        = Config3x3()
        self.config.validate_config()
        self.sumo_cfg      = sumo_cfg
        self.scenario      = scenario
        self.eval_episodes = eval_episodes
        self.log_dir       = log_dir
        self.sim_steps     = sim_steps
        self.seed          = seed
        self.results       = {}
        self.episode_results = {}

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        if seed_output and seed is not None:
            out_base = os.path.join("evaluation_results", scenario, "seeds", f"seed_{seed}")
            plot_base = os.path.join("comparison_plots", scenario, "seeds", f"seed_{seed}")
        else:
            out_base  = os.path.join("evaluation_results", scenario)
            plot_base = os.path.join("comparison_plots", scenario)
        os.makedirs(out_base,  exist_ok=True)
        os.makedirs(plot_base, exist_ok=True)
        self._out_base  = out_base
        self._plot_base = plot_base

        print(f"[Evaluator] Scenario: {scenario_display_name(scenario)} ({scenario})"
              f"  |  Eval episodes: {eval_episodes}"
              f"  |  seed: {seed if seed is not None else 'fixed/default'}")

    # ── Create the environment ─────────────────────────────────────────────
    def _make_env(self):
        return create_3x3_environment(
            gui=False,
            sim_steps=self.sim_steps,
            config_file=self.sumo_cfg,
            traffic_scenario=self.scenario,
            random_seed=self.seed,
        )

    # ── Generic episode evaluation loop ────────────────────────────────
    def _run_episodes(self, env, action_fn):
        episode_results = []

        for ep in range(self.eval_episodes):
            obs_list, gs = env.reset()
            accumulator = EpisodeMetricsAccumulator(self.config.NUM_AGENTS)
            done    = False
            info    = {}

            while not done:
                actions = action_fn(obs_list, gs)
                next_obs, next_gs, rewards, done, info = env.step(actions)
                obs_list, gs = next_obs, next_gs
                accumulator.update(rewards, info)

            episode = accumulator.finalize()
            episode["evaluation_episode"] = ep + 1
            episode_results.append(episode)
            print(f"  ep {ep+1}/{self.eval_episodes}"
                  f"  reward={episode['reward_episode_mean_per_agent']:.1f}"
                  f"  queue={episode['queue_time_mean_per_intersection_vehicles']:.2f}"
                  f"  wait={episode['waiting_time_mean_active_vehicle_s']:.2f}s"
                  f"  throughput={episode['throughput_completed_vehicles']:.0f}")

        summary = summarize_episodes(episode_results)
        # Transitional aliases keep existing plotting code functional. Their
        # definitions are now fixed by traffic-eval-v1, not legacy files.
        summary.update({
            "waiting_mean": summary["waiting_time_mean_active_vehicle_s_mean"],
            "queue_mean": summary["queue_time_mean_per_intersection_vehicles_mean"],
            "throughput": summary["throughput_completed_vehicles_mean"],
            "reward_mean": summary["reward_episode_mean_per_agent_mean"],
        })
        self._last_episode_results = episode_results
        return summary

    # ── Per-algorithm evaluation ───────────────────────────────────────────

    def evaluate_fixed_timing(self, _=None):
        print("\n── Evaluating Fixed-Time ──")
        env = self._make_env()

        def action_fn(obs_list, gs, _step=[0]):
            phase = int((_step[0] // 20) % 4)
            _step[0] += 1
            return [phase] * self.config.NUM_AGENTS

        m = self._run_episodes(env, action_fn)
        env.close()
        self.results["Fixed-Time"] = m
        self.episode_results["Fixed-Time"] = self._last_episode_results
        return m

    def evaluate_dqn(self, model_path=None):
        print("\n── Evaluating Dueling-DQN ──")
        env = self._make_env()
        dqn = DQNTrainer(
            num_agents=self.config.NUM_AGENTS,
            state_dim=self.config.OBS_DIM,
            action_dim=self.config.ACT_DIM,
        )
        if model_path and os.path.exists(model_path):
            try:
                dqn.load_model(model_path)
                print(f"  Loaded: {model_path}")
            except Exception as e:
                print(f"  Load failed ({e}), using random weights")
        else:
            print(f"  Model {model_path} not found, using random weights")

        def action_fn(obs_list, gs):
            # ★ Fix: select_actions returns an (actions, info_dict) 2-tuple
            res = dqn.select_actions(obs_list, deterministic=True)
            actions = res[0] if isinstance(res, tuple) else res
            return list(actions)

        m = self._run_episodes(env, action_fn)
        env.close()
        self.results["Dueling-DQN"] = m
        self.episode_results["Dueling-DQN"] = self._last_episode_results
        return m

    def evaluate_ippo(self, model_path=None):
        print("\n── Evaluating IPPO ──")
        env = self._make_env()
        ippo = IPPO(
            num_agents=self.config.NUM_AGENTS,
            obs_dim=self.config.OBS_DIM,
            act_dim=self.config.ACT_DIM,
            global_state_dim=self.config.GLOBAL_STATE_DIM,
            max_grad_norm=0.5,
            value_loss_coeff=0.5,
        )
        if model_path and os.path.exists(model_path):
            try:
                ippo.load(model_path)
                print(f"  Loaded: {model_path}")
            except Exception as e:
                print(f"  Load failed ({e}), using random weights")
        else:
            print(f"  Model {model_path} not found, using random weights")

        def action_fn(obs_list, gs):
            actions, _, _ = ippo.select_actions(obs_list, gs)
            return actions

        m = self._run_episodes(env, action_fn)
        env.close()
        self.results["IPPO"] = m
        self.episode_results["IPPO"] = self._last_episode_results
        return m

    def evaluate_qmix(self, model_path=None):
        print("\n── Evaluating QMIX ──")
        env = self._make_env()
        self.config.HIDDEN_DIM = 128
        qmix = QMIXTrainer(config=self.config)
        if model_path and os.path.exists(model_path):
            try:
                qmix.load_model(model_path)
                print(f"  Loaded: {model_path}")
            except Exception as e:
                print(f"  Load failed ({e}), using random weights")
        else:
            print(f"  Model {model_path} not found, using random weights")

        def action_fn(obs_list, gs):
            actions = qmix.select_actions(obs_list, gs, training=False)
            if isinstance(actions, tuple):
                actions = actions[0]
            return list(actions)

        m = self._run_episodes(env, action_fn)
        env.close()
        self.results["QMIX"] = m
        self.episode_results["QMIX"] = self._last_episode_results
        return m

    def evaluate_mappo(self, model_path=None):
        print("\n── Evaluating MAPPO ──")
        env = self._make_env()
        mappo = MAPPO(
            num_agents=self.config.NUM_AGENTS,
            obs_dim=self.config.OBS_DIM,
            act_dim=self.config.ACT_DIM,
            global_state_dim=self.config.GLOBAL_STATE_DIM,
            hidden_dim=256,
        )
        if model_path and os.path.exists(model_path):
            try:
                mappo.load(model_path)
                print(f"  Loaded: {model_path}")
            except Exception as e:
                print(f"  Load failed ({e}), using random weights")
        else:
            print(f"  Model {model_path} not found, using random weights")

        def action_fn(obs_list, gs):
            actions, _, _ = mappo.select_actions(obs_list, gs, deterministic=True)
            return actions

        m = self._run_episodes(env, action_fn)
        env.close()
        self.results["MAPPO"] = m
        self.episode_results["MAPPO"] = self._last_episode_results
        return m

    # ════════════════════════════════════════════════════════
    #  Chart generation
    # ════════════════════════════════════════════════════════

    # ── Figure 1: mean reward line chart (read from training logs) ────────────────
    def plot_reward_curves(self):
        algo_log_map = {
            "fixed_timing": ("Fixed-Time",  COLORS["Fixed-Time"]),
            "dueling_dqn":  ("Dueling-DQN", COLORS["Dueling-DQN"]),
            "ippo":         ("IPPO",         COLORS["IPPO"]),
            "qmix":         ("QMIX",         COLORS["QMIX"]),
            "mappo":        ("MAPPO",        COLORS["MAPPO"]),
        }

        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor("#f8f9fa")
        ax.set_facecolor("#fdfdfd")
        found = False

        for folder, (label, color) in algo_log_map.items():
            csv_path = os.path.join(self.log_dir, self.scenario,
                                    folder, "training_log.csv")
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
            print("[Fig 1] No training logs found, skipping reward line chart")
            plt.close()
            return

        ax.set_xlabel("Episode", fontsize=12)
        ax.set_ylabel("Mean Reward (per agent)", fontsize=12)
        ax.set_title(
            f"Training Convergence — {self.scenario.title()} Traffic",
            fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", framealpha=0.9, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        out = os.path.join(self._plot_base, "reward_convergence.png")
        plt.tight_layout()
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(os.path.splitext(out)[0] + ".pdf", bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"[Fig 1] Reward line chart → {out}")

    # ── Figure 2: bar chart (waiting time / queue length / throughput) ──────────
    def plot_bar_charts(self):
        if not self.results:
            print("[Fig 2] No evaluation results, skipping bar chart")
            return

        labels  = [a for a in ALGO_ORDER if a in self.results]
        colors  = [COLORS[a] for a in labels]
        waiting = [self.results[a]["waiting_mean"] for a in labels]
        queue   = [self.results[a]["queue_mean"]   for a in labels]
        through = [self.results[a]["throughput"]   for a in labels]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.patch.set_facecolor("#f8f9fa")
        scene_name = f"{self.scenario.title()} Traffic"
        fig.suptitle(
            f"Performance Comparison — {scene_name}",
            fontsize=14, fontweight="bold", color="#2c3e50")

        configs = [
            (axes[0], waiting, "Avg. Waiting Time",
             "s / active vehicle",      True),
            (axes[1], queue,   "Avg. Queue Length",
             "vehicles / intersection", True),
            (axes[2], through, "Throughput",
             "vehicles / episode",      False),
        ]

        for ax, vals, title, ylabel, lower_better in configs:
            ax.set_facecolor("#fdfdfd")
            bars = ax.bar(labels, vals, color=colors,
                          edgecolor="black", linewidth=1.0, width=0.55)
            vmax = max(vals) if max(vals) > 0 else 1
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + vmax * 0.01,
                        f"{v:.1f}", ha="center", va="bottom",
                        fontsize=9.5, fontweight="bold", color="#2c3e50")
            note = "(lower ↓ better)" if lower_better else "(higher ↑ better)"
            ax.set_title(f"{title}\n{note}", fontsize=11,
                         fontweight="bold", color="#2c3e50", pad=6)
            ax.set_ylabel(ylabel, fontsize=10, color="#34495e")
            ax.set_ylim(0, vmax * 1.22)
            ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
            ax.grid(axis="y", linestyle="--", alpha=0.4, color="#bdc3c7")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        out = os.path.join(self._plot_base, "bar_comparison.png")
        plt.tight_layout()
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(os.path.splitext(out)[0] + ".pdf", bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"[Fig 2] Bar chart → {out}")

    # ── Figure 3: radar chart (overall performance) ──────────────────────────────
    def plot_radar_chart(self):
        if not self.results:
            print("[Fig 3] No evaluation results, skipping radar chart")
            return

        labels  = [a for a in ALGO_ORDER if a in self.results]
        waiting = [self.results[a]["waiting_mean"] for a in labels]
        queue   = [self.results[a]["queue_mean"]   for a in labels]
        through = [self.results[a]["throughput"]   for a in labels]
        reward  = [self.results[a]["reward_mean"]  for a in labels]

        cats   = ["Throughput", "Waiting\n(inv)", "Queue\n(inv)", "Reward\n(norm)"]
        N      = len(cats)
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        angles += angles[:1]

        def norm(vals, invert=False):
            arr = np.array(vals, dtype=float)
            mn, mx = arr.min(), arr.max()
            if mx == mn:
                return np.ones(len(vals)) * 0.5
            n = (arr - mn) / (mx - mn)
            return 1 - n if invert else n

        thr_n  = norm(through, invert=False)
        wait_n = norm(waiting, invert=True)
        que_n  = norm(queue,   invert=True)
        rew_n  = norm(reward,  invert=False)

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
        fig.patch.set_facecolor("#f8f9fa")
        ax.set_facecolor("#fdfdfd")

        for i, label in enumerate(labels):
            scores = [thr_n[i], wait_n[i], que_n[i], rew_n[i]]
            scores += scores[:1]
            ax.plot(angles, scores, color=COLORS[label],
                    linewidth=2.2, label=label)
            ax.fill(angles, scores, color=COLORS[label], alpha=0.08)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(cats, fontsize=11, color="#34495e")
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"],
                           fontsize=8, color="#7f8c8d")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_title(
            f"Comprehensive Performance Radar\n"
            f"{self.scenario.title()} Traffic",
            fontsize=12, fontweight="bold", color="#2c3e50", pad=16)
        ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.15),
                  fontsize=10, framealpha=0.9)

        out = os.path.join(self._plot_base, "radar_chart.png")
        plt.tight_layout()
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(os.path.splitext(out)[0] + ".pdf", bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"[Fig 3] Radar chart → {out}")

    # ── Generate all charts ─────────────────────────────────────────
    def generate_all_plots(self):
        self.plot_reward_curves()
        self.plot_bar_charts()
        self.plot_radar_chart()

    # ── Save the summary CSV ─────────────────────────────────────────
    def save_summary(self, merge_existing=False):
        if not self.results:
            return
        rows = []
        for label in ALGO_ORDER:
            if label not in self.results:
                continue
            m = self.results[label]
            rows.append({
                "Algorithm":    label,
                "Scenario":     self.scenario,
                "schema_version": m["schema_version"],
                "num_evaluation_episodes": m["num_evaluation_episodes"],
                "waiting_mean": round(m["waiting_mean"], 3),
                "queue_mean":   round(m["queue_mean"],   3),
                "throughput":   round(m["throughput"],   1),
                "reward_mean":  round(m["reward_mean"],  3),
                "waiting_time_mean_active_vehicle_s_std": round(
                    m["waiting_time_mean_active_vehicle_s_std"], 3),
                "queue_time_mean_per_intersection_vehicles_std": round(
                    m["queue_time_mean_per_intersection_vehicles_std"], 3),
                "throughput_completed_vehicles_std": round(
                    m["throughput_completed_vehicles_std"], 3),
                "reward_episode_mean_per_agent_std": round(
                    m["reward_episode_mean_per_agent_std"], 3),
            })
        new_df = pd.DataFrame(rows)
        out = os.path.join(self._out_base, "eval_summary.csv")

        if merge_existing and os.path.exists(out):
            old_df = pd.read_csv(out)
            old_df = old_df[~old_df["Algorithm"].isin(new_df["Algorithm"])]
            df = pd.concat([old_df, new_df], ignore_index=True)
            order = {name: i for i, name in enumerate(ALGO_ORDER)}
            df["_order"] = df["Algorithm"].map(order)
            df = df.sort_values("_order").drop(columns=["_order"])
        else:
            df = new_df

        try:
            df.to_csv(out, index=False)
            saved_path = out
        except PermissionError:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            fallback = os.path.join(self._out_base, f"eval_summary_{stamp}.csv")
            df.to_csv(fallback, index=False)
            saved_path = fallback
            print(f"\n[Warning] {out} is in use or not writable, saved instead to: {fallback}")

        print(f"\nSummary table → {saved_path}")
        print(df.to_string(index=False))

        detailed_rows = []
        for algorithm, episodes in self.episode_results.items():
            for episode in episodes:
                detailed_rows.append({
                    "Algorithm": algorithm,
                    "Scenario": self.scenario,
                    "training_or_eval_seed": self.seed,
                    **episode,
                })
        if detailed_rows:
            detailed_path = os.path.join(self._out_base, "eval_episodes_v1.csv")
            pd.DataFrame(detailed_rows).to_csv(detailed_path, index=False)
            print(f"Episode-level evidence table → {detailed_path}")

    # ── Run all evaluations + plotting in one go ──────────────────────────────
    def run_all(self, model_paths=None, only=None):
        if model_paths is None:
            model_paths = {}

        steps = [
            ("Fixed-Time",  self.evaluate_fixed_timing, None),
            ("Dueling-DQN", self.evaluate_dqn,          model_paths.get("dqn")),
            ("IPPO",        self.evaluate_ippo,          model_paths.get("ippo")),
            ("QMIX",        self.evaluate_qmix,          model_paths.get("qmix")),
            ("MAPPO",       self.evaluate_mappo,         model_paths.get("mappo")),
        ]

        if only is not None:
            steps = [(n, fn, p) for n, fn, p in steps if n in only]

        for name, fn, path in steps:
            try:
                fn(path) if path is not None else fn()
            except Exception as e:
                import traceback
                print(f"❌ {name} evaluation failed: {e}")
                traceback.print_exc()

        self.save_summary(merge_existing=only is not None)
        self.generate_all_plots()
        print("\n✅ All evaluations finished")
        return self.results


# ── main ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Multi-algorithm evaluation on the 3×3 network [fixed version]")
    parser.add_argument("--scenario", type=str, default="medium",
                        choices=VALID_SCENARIOS)
    parser.add_argument("--episodes", type=int, default=3,
                        help="Number of evaluation episodes per algorithm (default: 3)")
    parser.add_argument("--sim-steps", type=int, default=3600,
                        help="SUMO simulation seconds per evaluation episode (default: 3600)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Evaluation random seed, passed to Python/Numpy/Torch and SUMO")
    parser.add_argument("--save-seed-dir", action="store_true",
                        help="Save eval_summary.csv to evaluation_results/<scenario>/seeds/seed_<seed>/")
    # ★ Fix: default path changed to a relative path
    parser.add_argument("--cfg", type=str,
                        default="./sumo_net3/grid3x3.sumocfg")
    parser.add_argument("--log-dir", type=str, default="logs_3x3",
                        help="Root directory of training logs, used to read reward line chart data")
    parser.add_argument("--gpu", type=int, default=None, choices=[0, 1])
    parser.add_argument("--algo", type=str, default=None,
                        choices=["fixed", "dqn", "ippo", "qmix", "mappo"],
                        help="Evaluate only the specified algorithm; if omitted, evaluate per --gpu or all")
    parser.add_argument("--plot-only", action="store_true",
                        help="Only regenerate charts (requires an existing eval_summary.csv)")
    args = parser.parse_args()

    # ── plot-only mode ──────────────────────────────────────
    if args.plot_only:
        csv_path = os.path.join("evaluation_results", args.scenario,
                                "eval_summary.csv")
        evaluator = UnifiedEvaluator(
            sumo_cfg=args.cfg,
            scenario=args.scenario,
            eval_episodes=1,
            log_dir=args.log_dir,
            sim_steps=args.sim_steps,
            seed=args.seed,
            seed_output=args.save_seed_dir,
        )
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                evaluator.results[row["Algorithm"]] = {
                    "waiting_mean": row["waiting_mean"],
                    "queue_mean":   row["queue_mean"],
                    "throughput":   row["throughput"],
                    "reward_mean":  row["reward_mean"],
                }
            print(f"[plot-only] Loading results from {csv_path} and regenerating charts...")
        else:
            print(f"[plot-only] {csv_path} not found, generating only the reward line chart")

        evaluator.generate_all_plots()
        print("[plot-only] Done")
        return

    # ── Normal evaluation mode ────────────────────────────────────────
    gpu_tag = f"[GPU {args.gpu}]" if args.gpu is not None else "[single GPU/all]"
    print(f"\n{'='*60}")
    print(f"  {gpu_tag} Scenario: {scenario_display_name(args.scenario)}"
          f"  |  {args.episodes} episodes per algorithm")
    print(f"{'='*60}\n")

    evaluator = UnifiedEvaluator(
        sumo_cfg=args.cfg,
        scenario=args.scenario,
        eval_episodes=args.episodes,
        log_dir=args.log_dir,
        sim_steps=args.sim_steps,
        seed=args.seed,
        seed_output=args.save_seed_dir,
    )

    model_paths = _model_paths(args.scenario)

    if args.algo:
        key_map = {
            "fixed": "Fixed-Time",
            "dqn": "Dueling-DQN",
            "ippo": "IPPO",
            "qmix": "QMIX",
            "mappo": "MAPPO",
        }
        only = {key_map[args.algo]}
    elif args.gpu == 0:
        only = {"Fixed-Time", "Dueling-DQN", "IPPO"}
    elif args.gpu == 1:
        only = {"QMIX", "MAPPO"}
    else:
        only = None

    evaluator.run_all(model_paths=model_paths, only=only)


if __name__ == "__main__":
    main()
