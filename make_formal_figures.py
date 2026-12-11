"""Generate the formal-experiment manuscript figures from formal_v3_250ep results.

Style contract (figures4papers, see paper_3x3/figures/README.md):
  Arial/Helvetica fallback, top/right spines removed, semantic color mapping
  (blue=proposed, green=variants, red=comparators, gray=fixed baseline),
  frameless legends, black bar edges, grayscale-safe hatching, vector PDF
  plus 300 dpi PNG.

Data sources:
  summary/formal_method_summary.csv    method level (5 train seeds x 10 eval seeds)
  summary/formal_seed_level.csv        per train seed (paired comparisons)
  summary/formal_episode_level.csv     per episode (distributions, violins)
  _light/<sc>/<method>/train_seed_<s>/training/logs_3x3/<sc>/<folder>/training_log.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # figure_style.py lives in this directory

from figure_style import (  # noqa: E402
    PALETTE,
    FigureStyle,
    METHOD_COLORS,
    apply_publication_style,
    finalize_figure,
    moving_average,
    panel_label,
)

def _parse_args():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--summary", default=str(HERE / "summary"),
                   help="directory with formal_* summary CSVs")
    p.add_argument("--data", default=str(HERE / "_light"),
                   help="run-level result root (for training curves)")
    p.add_argument("--out", default=str(HERE / "figures_formal"),
                   help="output directory for figures")
    p.add_argument("--hardware", default="2 x A100",
                   help="hardware label shown in the cost figure title")
    return p.parse_args()


ARGS = _parse_args()
SUMMARY = Path(ARGS.summary)
DATA = Path(ARGS.data)
OUT = Path(ARGS.out)
OUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["low", "medium", "high", "burst"]
SCENARIO_LABEL = {"low": "Low", "medium": "Medium", "high": "High", "burst": "Burst"}

METHOD_ORDER = [
    ("fixed", "Fixed-Time"),
    ("dqn", "Dueling-DQN"),
    ("ippo", "IPPO"),
    ("qmix", "QMIX"),
    ("mappo", "MAPPO"),
    ("better_mappo", "BetterMAPPO (Full)"),
    ("no_priority", "BetterMAPPO w/o Priority"),
    ("no_dqn", "BetterMAPPO w/o DQN"),
]
BASELINE_ORDER = METHOD_ORDER[:6]

METRICS = ["waiting_mean", "queue_mean", "throughput", "reward_mean"]
METRIC_LABEL = {
    "waiting_mean": "Mean waiting time (s)",
    "queue_mean": "Mean queue length (veh)",
    "throughput": "Throughput (veh/episode)",
    "reward_mean": "Mean per-agent reward",
}
METRIC_LOWER_BETTER = {"waiting_mean": True, "queue_mean": True,
                       "throughput": False, "reward_mean": False}

TRAIN_SEEDS = ["42", "123", "2024", "3407", "7777"]
LOG_FOLDER = {
    "dqn": "dueling_dqn", "ippo": "ippo", "qmix": "qmix", "mappo": "mappo",
    "better_mappo": "better_mappo", "no_priority": "better_mappo_no_priority",
    "no_dqn": "better_mappo_no_dqn",
}

T95_N5 = 2.776  # two-sided 95% t quantile, df=4


def read_csv_dicts(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load_method_summary() -> dict[tuple[str, str], dict]:
    rows = read_csv_dicts(SUMMARY / "formal_method_summary.csv")
    return {(r["scenario"], r["method_key"]): r for r in rows}


def load_seed_level() -> dict[tuple[str, str, str], dict]:
    rows = read_csv_dicts(SUMMARY / "formal_seed_level.csv")
    return {(r["scenario"], r["method_key"], r["train_seed"]): r for r in rows}


def load_episode_level() -> list[dict]:
    rows = read_csv_dicts(SUMMARY / "formal_episode_level.csv")
    for r in rows:
        for k in ("waiting", "queue_per_int", "queue_network", "throughput",
                  "reward_per_agent", "reward_joint", "active_vehicles",
                  "control_decisions"):
            r[k] = float(r[k])
    return rows


def load_curves(scenario: str, method_key: str, column: str) -> np.ndarray | None:
    """Return (n_seeds, n_episodes) array of one training-log column."""
    if method_key not in LOG_FOLDER:
        return None  # fixed-time has no training log
    curves = []
    for seed in TRAIN_SEEDS:
        path = (DATA / scenario / method_key / f"train_seed_{seed}" / "training" /
                "logs_3x3" / scenario / LOG_FOLDER[method_key] / "training_log.csv")
        if not path.exists():
            continue
        rows = read_csv_dicts(path)
        if not rows:
            continue
        curves.append([float(r[column]) for r in rows])
    if not curves:
        return None
    n = min(len(c) for c in curves)
    return np.array([c[:n] for c in curves])


def load_wallclock(scenario: str, method_key: str) -> list[float]:
    """Total training wall-clock (hours) per seed from time_elapsed."""
    curves = load_curves(scenario, method_key, "time_elapsed")
    if curves is None:
        return []
    return [c[-1] / 3600.0 for c in curves]


def seed_dots(ax, x_centers: np.ndarray, values: list[list[float]], colors,
              spread: float = 0.05) -> None:
    """Jittered per-seed scatter on grouped bars."""
    rng = np.random.default_rng(7)
    for xc, vals, color in zip(x_centers, values, colors):
        jitter = rng.uniform(-spread, spread, size=len(vals))
        ax.scatter(np.full(len(vals), xc) + jitter, vals, s=12, zorder=4,
                   color=color, edgecolor="black", linewidth=0.5, alpha=0.85)


# ==========================================================================
# Figure 2: main benchmark, enriched (bars+seed dots / heatmap / violins)
# ==========================================================================
def figure_2_main_benchmark() -> None:
    summary = load_method_summary()
    seed_level = load_seed_level()
    episodes = load_episode_level()
    apply_publication_style(FigureStyle(font_size=8.5, axes_linewidth=1.2))
    fig, axes = plt.subplots(2, 3, figsize=(17.4, 9.4))

    # panels a/b/d/e: grouped bars with per-seed dots
    bar_specs = [
        (axes[0, 0], "waiting_mean", True),
        (axes[0, 1], "queue_mean", True),
        (axes[1, 0], "throughput", False),
        (axes[1, 1], "reward_mean", False),
    ]
    n_methods = len(BASELINE_ORDER)
    width = 0.13
    x = np.arange(len(SCENARIOS))
    for ax, metric, symlog in bar_specs:
        for j, (mk, mname) in enumerate(BASELINE_ORDER):
            means = [float(summary[(sc, mk)][f"{metric}_mean"]) for sc in SCENARIOS]
            stds = [float(summary[(sc, mk)][f"{metric}_std"]) for sc in SCENARIOS]
            # per-seed values for dots (fixed has a single seed)
            seed_vals = []
            for sc in SCENARIOS:
                seeds = ["0"] if mk == "fixed" else TRAIN_SEEDS
                seed_vals.append([float(seed_level[(sc, mk, s)][f"{metric}_mean"])
                                  for s in seeds])
            offset = (j - (n_methods - 1) / 2) * width
            bars = ax.bar(x + offset, means, width * 0.92, yerr=stds,
                          color=METHOD_COLORS[mname], edgecolor="black", linewidth=0.7,
                          error_kw={"ecolor": "black", "capsize": 1.4, "lw": 0.7},
                          label=mname)
            if mk == "fixed":
                for b in bars:
                    b.set_hatch("///")
            seed_dots(ax, x + offset, seed_vals,
                      [METHOD_COLORS[mname]] * len(SCENARIOS), spread=width * 0.35)
            if mk == "mappo":  # annotate the winner
                for b, v in zip(bars, means):
                    ax.annotate(f"{v:.2f}" if metric != "throughput" else f"{v:.0f}",
                                (b.get_x() + b.get_width() / 2, v), xytext=(0, 10),
                                textcoords="offset points", ha="center",
                                fontsize=6.8, fontweight="bold",
                                color=PALETTE["blue_main"])
        ax.set_xticks(x, [SCENARIO_LABEL[s] for s in SCENARIOS])
        # Clip symlog y-range to data to avoid spurious decade ticks (e.g. -10^1)
        # that extend far below any physical value.
        all_vals = [v for j in range(n_methods) for v in
                    [float(summary[(sc, BASELINE_ORDER[j][0])][f"{metric}_mean"]) for sc in SCENARIOS]]
        for sc in SCENARIOS:
            for mk, _ in BASELINE_ORDER:
                seeds = ["0"] if mk == "fixed" else TRAIN_SEEDS
                all_vals += [float(seed_level[(sc, mk, s)][f"{metric}_mean"]) for s in seeds]
        vmin, vmax = min(all_vals), max(all_vals)
        if symlog:
            lo = vmin * 1.15 if vmin < 0 else vmin * 0.85
            hi = vmax * 1.22 if vmax > 0 else vmax * 0.85
            ax.set_ylim(lo, hi)
        ax.set_title(METRIC_LABEL[metric], fontweight="bold")
        direction = "lower is better" if METRIC_LOWER_BETTER[metric] else "higher is better"
        ax.text(0.99, 0.97, direction, transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color=PALETTE["gray"])
        if symlog:
            ax.set_yscale("symlog", linthresh=1.0 if metric == "waiting_mean" else 0.5)
            ax.text(0.01, 0.03, "symlog axis", transform=ax.transAxes,
                    fontsize=7, color=PALETTE["gray"])
        if metric == "reward_mean":
            ax.axhline(0, color=PALETTE["gray"], lw=0.7, ls="--")
        panel_label(ax, "abde"[bar_specs.index((ax, metric, symlog))])

    # panel c: heatmap of waiting time, all 8 methods x 4 scenarios
    ax = axes[0, 2]
    mat = np.zeros((len(METHOD_ORDER), len(SCENARIOS)))
    for i, (mk, _) in enumerate(METHOD_ORDER):
        for jx, sc in enumerate(SCENARIOS):
            mat[i, jx] = float(summary[(sc, mk)]["waiting_mean_mean"])
    im = ax.imshow(mat, aspect="auto", cmap="Blues", norm="log",
                   vmin=max(mat.min(), 1e-2), vmax=mat.max())
    for i in range(mat.shape[0]):
        for jx in range(mat.shape[1]):
            val = mat[i, jx]
            color = "white" if val > np.sqrt(mat.min() * mat.max()) else "black"
            ax.text(jx, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2,
                    color=color)
    ax.set_xticks(range(len(SCENARIOS)), [SCENARIO_LABEL[s] for s in SCENARIOS])
    ax.set_yticks(range(len(METHOD_ORDER)),
                  [m[1].replace("BetterMAPPO", "BM") for m in METHOD_ORDER], fontsize=7.5)
    ax.set_title("Mean waiting time (s), log color", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("s (log)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7)
    for spine in ax.spines.values():
        spine.set_visible(True)
    panel_label(ax, "c")

    # panel f: episode-level waiting distribution (medium), violins
    ax = axes[1, 2]
    names = [m[1] for m in METHOD_ORDER]
    data = [[r["waiting"] for r in episodes
             if r["scenario"] == "medium" and r["method"] == n] for n in names]
    parts = ax.violinplot(data, showextrema=False, widths=0.75)
    for pc, (mk, mname) in zip(parts["bodies"], METHOD_ORDER):
        pc.set_facecolor(METHOD_COLORS[mname])
        pc.set_edgecolor("black")
        pc.set_alpha(0.75)
    for i, vals in enumerate(data):
        ax.scatter(np.random.default_rng(3).normal(i, 0.06, len(vals)), vals,
                   s=5, color="black", alpha=0.35, zorder=3, linewidths=0)
        ax.hlines(np.mean(vals), i - 0.28, i + 0.28, color="white", lw=1.6, zorder=4)
    ax.set_xticks(range(1, len(names) + 1),
                  [n.replace("BetterMAPPO", "BM") for n in names],
                  rotation=32, ha="right", fontsize=7)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylabel("Waiting time (s)")
    ax.set_title("Medium: 50 evaluation episodes per method", fontweight="bold")
    ax.text(0.02, 0.03, "violin + episodes; white bar = mean", transform=ax.transAxes,
            fontsize=7, color=PALETTE["gray"])
    panel_label(ax, "f")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.015),
               fontsize=8.5)
    fig.suptitle("Formal benchmark: 5 training seeds x 10 evaluation seeds per method, "
                 "250 training episodes (dots = per-seed estimates)", fontsize=12,
                 fontweight="bold", y=0.995)
    fig.subplots_adjust(bottom=0.13, wspace=0.28, hspace=0.34)
    finalize_figure(fig, OUT / "Figure2_formal_benchmark")


# ==========================================================================
# Figure 3: training dynamics, waiting + reward, all methods with CI
# ==========================================================================
def figure_3_training_dynamics() -> None:
    summary = load_method_summary()
    apply_publication_style(FigureStyle(font_size=8.5, axes_linewidth=1.2))
    fig, axes = plt.subplots(2, 4, figsize=(17.0, 7.6), sharex=True)

    rows = [("waiting_mean", "Mean waiting time (s)"),
            ("reward_mean", "Mean per-agent reward")]
    for r_idx, (column, ylabel) in enumerate(rows):
        for c_idx, sc in enumerate(SCENARIOS):
            ax = axes[r_idx, c_idx]
            # fixed-time reference (evaluated level, no training)
            if column == "waiting_mean":
                ref = float(summary[(sc, "fixed")]["waiting_mean_mean"])
                ax.axhline(ref, color=PALETTE["gray"], lw=1.2, ls=":", zorder=1)
                if r_idx == 0 and c_idx == 0:
                    ax.annotate("fixed-time level", xy=(0.55, ref), fontsize=7,
                                color=PALETTE["gray"], va="bottom")
            for mk, mname in METHOD_ORDER:
                curves = load_curves(sc, mk, column)
                if curves is None:
                    continue
                smooth = np.array([moving_average(c, 20) for c in curves])
                mean = np.nanmean(smooth, axis=0)
                ci = T95_N5 * np.nanstd(smooth, axis=0, ddof=1) / np.sqrt(len(smooth))
                episodes = np.arange(1, len(mean) + 1)
                lw = 2.4 if mk in ("mappo", "better_mappo") else 1.4
                alpha = 0.16 if mk in ("mappo", "better_mappo") else 0.10
                ax.plot(episodes, mean, color=METHOD_COLORS[mname], lw=lw, label=mname)
                ax.fill_between(episodes, mean - ci, mean + ci,
                                color=METHOD_COLORS[mname], alpha=alpha, lw=0)
            if r_idx == 0:
                ax.set_title(f"{SCENARIO_LABEL[sc]} demand", fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(ylabel)
            if r_idx == 1:
                ax.set_xlabel("Training episode (3600 s each)")
            if column == "waiting_mean":
                ax.set_yscale("symlog", linthresh=10)
            panel_label(ax, chr(ord("a") + r_idx * 4 + c_idx))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.055),
               fontsize=8.5)
    fig.suptitle("Training dynamics over five seeds: 20-episode moving mean, "
                 "shaded = 95% CI", fontsize=12, fontweight="bold", y=0.995)
    fig.subplots_adjust(bottom=0.18, wspace=0.24, hspace=0.30)
    finalize_figure(fig, OUT / "Figure3_formal_training_dynamics")


# ==========================================================================
# Figure 4: ablation with seed dots and relative-change annotations
# ==========================================================================
def figure_4_ablation() -> None:
    summary = load_method_summary()
    seed_level = load_seed_level()
    variants = [
        ("mappo", "MAPPO (Baseline)"),
        ("no_priority", "BetterMAPPO w/o Priority"),
        ("no_dqn", "BetterMAPPO w/o DQN"),
        ("better_mappo", "BetterMAPPO (Full)"),
    ]
    hatches = ["", "..", "\\\\", "//"]
    metric_groups = ["waiting_mean", "queue_mean", "reward_mean"]

    apply_publication_style(FigureStyle(font_size=8.5, axes_linewidth=1.2))
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4))

    for idx, (ax, sc) in enumerate(zip(axes.flat, SCENARIOS)):
        x = np.arange(len(metric_groups))
        width = 0.19
        for j, (mk, mname) in enumerate(variants):
            means = [float(summary[(sc, mk)][f"{m}_mean"]) for m in metric_groups]
            stds = [float(summary[(sc, mk)][f"{m}_std"]) for m in metric_groups]
            seed_vals = [[float(seed_level[(sc, mk, s)][f"{m}_mean"])
                          for s in TRAIN_SEEDS] for m in metric_groups]
            offset = (j - 1.5) * width
            ax.bar(x + offset, means, width * 0.9, yerr=stds,
                   color=METHOD_COLORS[mname], edgecolor="black", linewidth=0.8,
                   hatch=hatches[j], label=mname,
                   error_kw={"ecolor": "black", "capsize": 2, "lw": 0.7})
            seed_dots(ax, x + offset, seed_vals,
                      [METHOD_COLORS[mname]] * 3, spread=width * 0.32)
            # relative change vs MAPPO above each variant group
            if mk != "mappo":
                for gx, m in enumerate(metric_groups):
                    base = float(summary[(sc, "mappo")][f"{m}_mean"])
                    rel = (means[gx] - base) / abs(base) * 100.0
                    if METRIC_LOWER_BETTER[m]:
                        rel = -rel  # positive = better
                    y_pos = means[gx] + stds[gx]
                    # guard: near-zero MAPPO base makes % meaningless (e.g. reward)
                    if abs(base) < 1e-9 or not np.isfinite(rel) or abs(rel) > 1e4:
                        txt, col = "n/a", PALETTE["gray"]
                    else:
                        txt = f"{rel:+.0f}%"
                        col = PALETTE["blue_main"] if rel > 0 else PALETTE["red_strong"]
                    # stagger vertically per variant to avoid collisions near zero line
                    dy = 6 + (j % 2) * 10
                    ax.annotate(txt, (x[gx] + offset, y_pos),
                                xytext=(0, dy), textcoords="offset points",
                                ha="center", fontsize=6.4, color=col)
        ax.set_xticks(x, ["Waiting time (s)", "Queue (veh)", "Reward"])
        ax.set_title(f"{SCENARIO_LABEL[sc]} demand", fontweight="bold")
        if idx == 0:
            ax.text(0.99, 0.97, "bars = mean ± std (5 seeds); dots = seeds;\n"
                    "labels = paired % change vs MAPPO (positive = better)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    color=PALETTE["gray"])
        ax.set_yscale("symlog", linthresh=5)
        panel_label(ax, chr(ord("a") + idx))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.012),
               fontsize=8.5)
    fig.suptitle("Ablation of prioritized replay and DQN value assistance "
                 "(10 evaluation seeds per training seed)",
                 fontsize=12, fontweight="bold", y=0.995)
    fig.subplots_adjust(bottom=0.12, hspace=0.35, wspace=0.22)
    finalize_figure(fig, OUT / "Figure4_formal_ablation")


# ==========================================================================
# Figure 5: paired dumbbell + forest for three comparators vs MAPPO
# ==========================================================================
def figure_5_paired_difference() -> None:
    seed_level = load_seed_level()
    comparators = [
        ("better_mappo", "BetterMAPPO (Full)"),
        ("qmix", "QMIX"),
        ("dqn", "Dueling-DQN"),
    ]
    metric = "waiting_mean"

    apply_publication_style(FigureStyle(font_size=8.5, axes_linewidth=1.2))
    fig = plt.figure(figsize=(15.0, 9.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.30)
    ax_left = fig.add_subplot(grid[0])
    ax_right = fig.add_subplot(grid[1])

    n_rows = len(comparators) * len(SCENARIOS)
    yticks, ylabels = [], []

    for i, (ck, cname) in enumerate(comparators):
        for jx, sc in enumerate(SCENARIOS):
            row = len(comparators) * len(SCENARIOS) - 1 - (i * len(SCENARIOS) + jx)
            mappo_vals = np.array([float(seed_level[(sc, "mappo", s)][f"{metric}_mean"])
                                   for s in TRAIN_SEEDS])
            comp_vals = np.array([float(seed_level[(sc, ck, s)][f"{metric}_mean"])
                                  for s in TRAIN_SEEDS])
            # relative improvement (positive = better; lower waiting is better)
            rel = (mappo_vals - comp_vals) / mappo_vals * 100.0
            mean_rel = rel.mean()
            half = T95_N5 * rel.std(ddof=1) / np.sqrt(len(rel))

            # left: paired dumbbell of absolute waiting times
            y_jit = row + np.linspace(-0.14, 0.14, len(mappo_vals))
            ax_left.hlines(y_jit, mappo_vals, comp_vals, color=PALETTE["gray"],
                           lw=0.8, zorder=1)
            ax_left.scatter(mappo_vals, y_jit, s=26, color=METHOD_COLORS["MAPPO"],
                            edgecolor="black", linewidth=0.5, zorder=3)
            ax_left.scatter(comp_vals, y_jit, s=26, color=METHOD_COLORS[cname],
                            edgecolor="black", linewidth=0.5, zorder=3,
                            marker="D" if ck != "better_mappo" else "o")
            # right: forest of relative improvement
            color = METHOD_COLORS["BetterMAPPO (Full)"] if mean_rel > 0 else METHOD_COLORS["MAPPO"]
            ax_right.plot([mean_rel - half, mean_rel + half], [row, row],
                          color=color, lw=1.8)
            ax_right.scatter([mean_rel], [row], s=52, color=color,
                             edgecolor="black", zorder=3, linewidth=0.8)
            ax_right.annotate(f"{mean_rel:+.0f}%", (mean_rel, row), xytext=(8, -3),
                              textcoords="offset points", fontsize=7,
                              color=PALETTE["dark"])
            yticks.append(row)
            ylabels.append(f"{cname.replace(' (Full)', '')} / {SCENARIO_LABEL[sc]}")

    for ax in (ax_left, ax_right):
        ax.set_yticks(yticks, ylabels if ax is ax_left else [""] * len(yticks))
        # separators between comparator blocks (rows are ordered top-down)
        for sep in (2 * len(SCENARIOS) - 0.5, len(SCENARIOS) - 0.5):
            ax.axhline(sep, color=PALETTE["gray"], lw=0.6)
    ax_left.set_xscale("symlog", linthresh=0.5)
    ax_left.set_xlabel("Mean waiting time (s), paired by training seed")
    ax_left.set_title("Seed-paired absolute values", fontweight="bold")
    ax_left.scatter([], [], s=26, color=METHOD_COLORS["MAPPO"], edgecolor="black",
                    label="MAPPO")
    for ck, cname in comparators:
        ax_left.scatter([], [], s=26, color=METHOD_COLORS[cname], edgecolor="black",
                        marker="D" if ck != "better_mappo" else "o", label=cname)
    ax_left.legend(loc="lower right", fontsize=8, markerscale=1.4)
    ax_left.text(0.02, 0.985, "each line = one training seed", transform=ax_left.transAxes,
                 va="top", fontsize=7.5, color=PALETTE["gray"])

    ax_right.axvline(0, color=PALETTE["dark"], lw=1.0, ls="--")
    ax_right.set_xscale("symlog", linthresh=20)
    ax_right.set_xlim(-120, 4000)
    ax_right.set_xlabel("Relative improvement of comparator over MAPPO (%)  "
                        "(positive = better; 95% CI over 5 seeds)")
    ax_right.set_title("Paired relative difference", fontweight="bold")
    ax_right.text(0.02, 0.985, "dashed line: parity with MAPPO", transform=ax_right.transAxes,
                  va="top", fontsize=7.5, color=PALETTE["gray"])
    panel_label(ax_left, "a")
    panel_label(ax_right, "b")

    fig.suptitle("Primary outcome (waiting time): comparators vs MAPPO, "
                 "paired across the five common training seeds",
                 fontsize=12, fontweight="bold", y=0.995)
    finalize_figure(fig, OUT / "Figure5_paired_difference")


# ==========================================================================
# Figure 6 (NEW): mechanism diagnostics from training logs
# ==========================================================================
def figure_6_mechanism_diagnostics() -> None:
    apply_publication_style(FigureStyle(font_size=8.5, axes_linewidth=1.2))
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))

    diag = [("entropy", "Policy entropy", False),
            ("critic_loss", "Critic loss", True),
            ("actor_loss", "Actor loss", True)]
    diag_order = [("mappo", "MAPPO"), ("better_mappo", "BetterMAPPO (Full)"),
                  ("no_priority", "BetterMAPPO w/o Priority"),
                  ("no_dqn", "BetterMAPPO w/o DQN")]

    for idx, (column, title, symlog) in enumerate(diag):
        ax = axes.flat[idx]
        for mk, mname in diag_order:
            curves = load_curves("medium", mk, column)
            if curves is None:
                continue
            smooth = np.array([moving_average(c, 20) for c in curves])
            mean = np.nanmean(smooth, axis=0)
            ci = T95_N5 * np.nanstd(smooth, axis=0, ddof=1) / np.sqrt(len(smooth))
            episodes = np.arange(1, len(mean) + 1)
            lw = 2.4 if mk in ("mappo", "better_mappo") else 1.5
            ax.plot(episodes, mean, color=METHOD_COLORS[mname], lw=lw, label=mname)
            ax.fill_between(episodes, mean - ci, mean + ci,
                            color=METHOD_COLORS[mname], alpha=0.14, lw=0)
        ax.set_title(f"{title} (medium demand)", fontweight="bold")
        ax.set_xlabel("Training episode")
        if symlog:
            ax.set_yscale("symlog", linthresh=0.02 if column == "critic_loss" else 0.01)
        panel_label(ax, chr(ord("a") + idx))

    # panel d: final-50-episode entropy across scenarios
    ax = axes[1, 1]
    x = np.arange(len(SCENARIOS))
    width = 0.19
    for j, (mk, mname) in enumerate(diag_order):
        finals = []
        for sc in SCENARIOS:
            curves = load_curves(sc, mk, "entropy")
            finals.append(np.mean([np.mean(c[-50:]) for c in curves]) if curves is not None
                          else np.nan)
        offset = (j - 1.5) * width
        ax.bar(x + offset, finals, width * 0.9, color=METHOD_COLORS[mname],
               edgecolor="black", linewidth=0.8,
               error_kw={"ecolor": "black", "capsize": 2, "lw": 0.7})
        for gx, v in enumerate(finals):
            if not np.isnan(v):
                ax.annotate(f"{v:.2f}", (x[gx] + offset, v), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=6.5)
    ax.set_xticks(x, [SCENARIO_LABEL[s] for s in SCENARIOS])
    ax.set_ylabel("Entropy, mean of last 50 episodes")
    ax.set_title("Final policy entropy by scenario", fontweight="bold")
    panel_label(ax, "d")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.012),
               fontsize=8.5)
    fig.suptitle("Training diagnostics: does the DQN auxiliary destabilize the policy? "
                 "(5-seed means, shaded = 95% CI)", fontsize=12, fontweight="bold", y=0.995)
    fig.subplots_adjust(bottom=0.13, hspace=0.42, wspace=0.24)
    finalize_figure(fig, OUT / "Figure6_mechanism_diagnostics")


# ==========================================================================
# Figure 7 (NEW): computational cost and performance-cost trade-off
# ==========================================================================
def figure_7_computational_cost() -> None:
    summary = load_method_summary()
    apply_publication_style(FigureStyle(font_size=8.5, axes_linewidth=1.2))
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # panel a: wall-clock bars per method (mean over scenarios, dots per scenario)
    ax = axes[0]
    cost_methods = [m for m in METHOD_ORDER if m[0] in LOG_FOLDER]
    means, dots, colors = [], [], []
    for mk, mname in cost_methods:
        per_scenario = {sc: load_wallclock(sc, mk) for sc in SCENARIOS}
        all_vals = [v for vals in per_scenario.values() for v in vals]
        means.append(np.mean(all_vals))
        dots.append([np.mean(per_scenario[sc]) for sc in SCENARIOS])
        colors.append(METHOD_COLORS[mname])
    x = np.arange(len(cost_methods))
    bars = ax.bar(x, means, 0.62, color=colors, edgecolor="black", linewidth=0.8,
                  error_kw={"ecolor": "black", "capsize": 2, "lw": 0.7})
    for b, v, ds in zip(bars, means, dots):
        # place label above the highest element (bar top or scenario dot) to avoid overlap
        top = max([v] + list(ds))
        ax.annotate(f"{v:.1f}h", (b.get_x() + b.get_width() / 2, top),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=7.5)
    markers = ["o", "s", "^", "v"]
    for i, (b, ds) in enumerate(zip(bars, dots)):
        for k, v in enumerate(ds):
            ax.scatter(b.get_x() + b.get_width() / 2, v, marker=markers[k], s=22,
                       color="white", edgecolor="black", linewidth=0.8, zorder=4)
    ax.set_xticks(x, [m[1].replace("BetterMAPPO", "BM") for m in cost_methods],
                  rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("Training wall-clock (hours, 250 episodes)")
    ax.set_title("Computational cost per method", fontweight="bold")
    for k, sc in enumerate(SCENARIOS):
        ax.scatter([], [], marker=markers[k], s=26, color="white", edgecolor="black",
                   label=SCENARIO_LABEL[sc])
    ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    panel_label(ax, "a")

    # panel b: performance vs cost Pareto view (per scenario)
    ax = axes[1]
    for mk, mname in METHOD_ORDER:
        if mk not in LOG_FOLDER:
            continue
        for k, sc in enumerate(SCENARIOS):
            hours = np.mean(load_wallclock(sc, mk))
            waiting = float(summary[(sc, mk)]["waiting_mean_mean"])
            ax.scatter(hours, waiting, marker=markers[k], s=70,
                       color=METHOD_COLORS[mname], edgecolor="black", linewidth=0.8,
                       zorder=3, label=mname if k == 0 else None)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("Training wall-clock (hours)")
    ax.set_ylabel("Final mean waiting time (s)")
    ax.set_title("Cost-performance trade-off", fontweight="bold")
    ax.axhline(0.3, color=PALETTE["gray"], lw=0.6, ls=":")
    ax.text(0.985, 0.32, "best-performing band", transform=ax.get_yaxis_transform(),
            fontsize=7, color=PALETTE["gray"], ha="right")
    for k, sc in enumerate(SCENARIOS):
        ax.scatter([], [], marker=markers[k], s=26, color=PALETTE["gray"],
                   label=f"{SCENARIO_LABEL[sc]} demand")
    ax.legend(loc="center left", fontsize=7.5, ncol=1, bbox_to_anchor=(1.01, 0.5))
    panel_label(ax, "b")

    fig.suptitle(f"Computational cost of 250-episode training runs ({ARGS.hardware})",
                 fontsize=12, fontweight="bold", y=0.995)
    fig.subplots_adjust(bottom=0.18, right=0.86, wspace=0.25)
    finalize_figure(fig, OUT / "Figure7_computational_cost")


# ==========================================================================
# Appendix A2: episode-level waiting distributions across all scenarios
# ==========================================================================
def figure_a2_episode_distributions() -> None:
    episodes = load_episode_level()
    apply_publication_style(FigureStyle(font_size=8.5, axes_linewidth=1.2))
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.0))
    names = [m[1] for m in METHOD_ORDER]

    for idx, (ax, sc) in enumerate(zip(axes.flat, SCENARIOS)):
        data = [[r["waiting"] for r in episodes
                 if r["scenario"] == sc and r["method"] == n] for n in names]
        parts = ax.violinplot(data, showextrema=False, widths=0.75)
        for pc, (mk, mname) in zip(parts["bodies"], METHOD_ORDER):
            pc.set_facecolor(METHOD_COLORS[mname])
            pc.set_edgecolor("black")
            pc.set_alpha(0.75)
        for i, vals in enumerate(data):
            ax.scatter(np.random.default_rng(3).normal(i + 1, 0.06, len(vals)), vals,
                       s=5, color="black", alpha=0.3, zorder=3, linewidths=0)
            ax.hlines(np.mean(vals), i + 0.72, i + 1.28, color="white", lw=1.6, zorder=4)
        ax.set_xticks(range(1, len(names) + 1),
                      [n.replace("BetterMAPPO", "BM") for n in names],
                      rotation=32, ha="right", fontsize=7)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylabel("Waiting time (s)")
        ax.set_title(f"{SCENARIO_LABEL[sc]} demand (50 episodes per method)",
                     fontweight="bold")
        panel_label(ax, chr(ord("a") + idx))

    fig.suptitle("Appendix: episode-level evaluation distributions of waiting time "
                 "(all scenarios)", fontsize=12, fontweight="bold", y=0.995)
    fig.subplots_adjust(hspace=0.45, wspace=0.24, bottom=0.14)
    finalize_figure(fig, OUT / "FigureA2_episode_distributions")


# ==========================================================================
# Appendix A1: reward training curves
# ==========================================================================
def figure_a1_reward_curves() -> None:
    apply_publication_style(FigureStyle(font_size=9, axes_linewidth=1.2))
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), sharex=True)
    for idx, (ax, sc) in enumerate(zip(axes.flat, SCENARIOS)):
        for mk, mname in METHOD_ORDER:
            curves = load_curves(sc, mk, "reward_mean")
            if curves is None:
                continue
            smooth = np.array([moving_average(c, 20) for c in curves])
            mean = np.nanmean(smooth, axis=0)
            ax.plot(np.arange(1, len(mean) + 1), mean, color=METHOD_COLORS[mname],
                    lw=2.4 if mk in ("mappo", "better_mappo") else 1.6, label=mname)
        ax.set_title(f"{SCENARIO_LABEL[sc]} demand", fontweight="bold")
        ax.set_xlabel("Training episode")
        if idx == 0:
            ax.set_ylabel("Mean per-agent reward")
        panel_label(ax, chr(ord("a") + idx))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05),
               fontsize=8.5)
    fig.suptitle("Appendix: reward training curves (20-episode moving mean over 5 seeds)",
                 fontsize=12, fontweight="bold", y=0.995)
    fig.subplots_adjust(bottom=0.17)
    finalize_figure(fig, OUT / "FigureA1_reward_curves")


def main() -> None:
    generators = [
        figure_2_main_benchmark,
        figure_3_training_dynamics,
        figure_4_ablation,
        figure_5_paired_difference,
        figure_6_mechanism_diagnostics,
        figure_7_computational_cost,
        figure_a2_episode_distributions,
        figure_a1_reward_curves,
    ]
    for generator in generators:
        generator()
        print(f"generated: {generator.__name__}")


if __name__ == "__main__":
    main()
