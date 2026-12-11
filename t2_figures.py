"""T2 wrap-up: three new figures.

FigureA4_maxpressure : Max-Pressure vs all learning methods (4 scenarios, waiting + throughput)
FigureA5_generalization : generalization heatmap, 6 methods × 4 training scenarios (waiting on non-training scenarios,
                          with the diagonal = native-scenario performance)
FigureA6_burst_trace : per-timestep waiting/queue response curves of 4 methods under the burst scenario

Data: ../evaljobs_v1/{maxpressure,generalization,burst_trace}
Output: figures_formal_v6/ + summary_v6/ (CSV)
"""

from __future__ import annotations

import csv
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import argparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # figure_style.py lives in this directory

_p = argparse.ArgumentParser()
_p.add_argument("--data", default=str(HERE.parent / "evaljobs"),
                help="evaljobs result root (maxpressure/ generalization/ burst_trace/)")
_p.add_argument("--summary", default=str(HERE / "summary"),
                help="directory containing formal_seed_level.csv")
_p.add_argument("--out", default=str(HERE / "figures"),
                help="output directory for figures")
ARGS = _p.parse_args()
from figure_style import (  # noqa: E402
    METHOD_COLORS,
    apply_publication_style,
    finalize_figure,
    panel_label,
)

DATA = Path(ARGS.data)
SUMMARY = Path(ARGS.summary)
OUT = Path(ARGS.out)
OUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["low", "medium", "high", "burst"]
SC_LABEL = {"low": "Low", "medium": "Medium", "high": "High", "burst": "Burst"}
METHOD_LABEL = {
    "max_pressure": "Max-Pressure",
    "dqn": "Dueling-DQN",
    "qmix": "QMIX",
    "mappo": "MAPPO",
    "better_mappo": "BetterMAPPO (Full)",
    "no_priority": "w/o Priority",
    "no_dqn": "w/o DQN",
}


def load_native_waiting() -> dict[str, dict[str, float]]:
    """Native (same-scenario training) waiting, read from the v6 seed-level summary."""
    df = pd.read_csv(SUMMARY / "formal_seed_level.csv")
    out: dict[str, dict[str, float]] = {}
    for (sc, mk), g in df.groupby(["scenario", "method_key"]):
        out.setdefault(sc, {})[mk] = float(g["waiting_mean_mean"].mean())
    return out


def load_mp() -> pd.DataFrame:
    rows = []
    for sc in SCENARIOS:
        f = DATA / "maxpressure" / sc / "episodes.csv"
        if f.exists():
            df = pd.read_csv(f)
            rows.append({
                "scenario": sc, "method_key": "max_pressure",
                "waiting_mean": df["waiting"].astype(float).mean(),
                "waiting_std": df["waiting"].astype(float).std(),
                "throughput_mean": df["throughput"].astype(float).mean(),
            })
    return pd.DataFrame(rows)


def fig_maxpressure(native: dict[str, dict[str, float]], mp: pd.DataFrame) -> None:
    apply_publication_style()
    methods = ["mappo", "qmix", "dqn", "better_mappo", "no_dqn"]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.2))
    for pi, sc in enumerate(SCENARIOS):
        ax = axes[pi]
        names, vals, errs = [], [], []
        mpr = mp[mp.scenario == sc].iloc[0]
        names.append("Max-Pressure")
        vals.append(mpr.waiting_mean)
        errs.append(mpr.waiting_std)
        for mk in methods:
            names.append(METHOD_LABEL[mk])
            vals.append(native[sc][mk])
            errs.append(float("nan"))
        x = np.arange(len(names))
        colors = [METHOD_COLORS.get(n, "#888888") for n in names]
        ax.bar(x, vals, yerr=[np.nan_to_num(e) for e in errs], width=0.62,
               color=colors, edgecolor="black", linewidth=0.5,
               error_kw={"elinewidth": 1.2, "capsize": 2.5})
        ax.set_yscale("log")
        for xi, v in zip(x, vals):
            ax.text(xi, v * 1.25, f"{v:.2f}", ha="center", fontsize=6.5)
        ax.set_ylim(top=max(vals) * 5)  # headroom so labels never touch panel titles
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=42, ha="right", fontsize=7)
        ax.set_title(SC_LABEL[sc], fontsize=10, fontweight="bold")
        if pi == 0:
            ax.set_ylabel("Mean waiting (s)", fontsize=9)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        panel_label(ax, "(" + "abcd"[pi] + ")")
    fig.suptitle("Max-Pressure rule baseline vs learned policies (mean waiting, eval protocol)",
                 fontsize=11, fontweight="bold", y=1.0)
    finalize_figure(fig, OUT / "FigureA4_maxpressure")
    print("wrote FigureA4_maxpressure")


def load_xeval() -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(DATA / "generalization" / "*" / "*" / "seed*" / "episodes.csv")):
        df = pd.read_csv(f)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def fig_generalization(xeval: pd.DataFrame, native: dict[str, dict[str, float]]) -> None:
    methods = ["dqn", "qmix", "mappo", "better_mappo", "no_priority", "no_dqn"]
    # Transfer performance: for each (method, eval_sc), average over all training sources × 5 seeds × 3 eval seeds
    piv = (xeval.groupby(["method_key", "eval_scenario"])["waiting"]
           .mean().reset_index())
    transfer = np.full((len(methods), len(SCENARIOS)), np.nan)
    for _, r in piv.iterrows():
        transfer[methods.index(r.method_key), SCENARIOS.index(r.eval_scenario)] = r.waiting
    # Native performance
    native_g = np.full((len(methods), len(SCENARIOS)), np.nan)
    for mi, mk in enumerate(methods):
        for ei, sc in enumerate(SCENARIOS):
            native_g[mi, ei] = native[sc][mk]

    # Export CSV
    with (SUMMARY / "generalization_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "method"] + [f"eval_{s}" for s in SCENARIOS])
        for mi, mk in enumerate(methods):
            w.writerow(["native"] + [mk] + [f"{v:.4f}" for v in native_g[mi]])
        for mi, mk in enumerate(methods):
            w.writerow(["transfer_mean"] + [mk] + [f"{v:.4f}" for v in transfer[mi]])

    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    vmax = float(np.nanmax([np.nanmax(native_g), np.nanmax(transfer)]))
    for pi, (grid, title) in enumerate([
            (native_g, "(a) Native: trained on the eval scenario"),
            (transfer, "(b) Transfer: mean over 3 other training scenarios")]):
        ax = axes[pi]
        log_grid = np.log10(np.maximum(grid, 1e-3))
        im = ax.imshow(log_grid, cmap="RdYlGn_r", aspect="auto",
                       vmin=-1, vmax=np.log10(max(vmax, 1)))
        for mi in range(len(methods)):
            for ei in range(len(SCENARIOS)):
                v = grid[mi, ei]
                ax.text(ei, mi, f"{v:.2f}", ha="center", va="center",
                        fontsize=8, color="black")
        ax.set_xticks(range(len(SCENARIOS)))
        ax.set_xticklabels([SC_LABEL[s] for s in SCENARIOS], fontsize=9)
        ax.set_yticks(range(len(methods)))
        if pi == 0:
            ax.set_yticklabels([METHOD_LABEL[m] for m in methods], fontsize=9)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Evaluation scenario", fontsize=10)
    axes[0].set_xlabel("Evaluation scenario", fontsize=10)
    # explicit colorbar axis appended to the right of panel (b) with real spacing
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(axes[1])
    cax = divider.append_axes("right", size="4.5%", pad=0.55)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("log10(mean waiting, s)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    fig.suptitle("Cross-scenario generalization: native vs transferred policies "
                 "(5 train seeds x 3 eval seeds)", fontsize=11, fontweight="bold", y=1.06)
    fig.subplots_adjust(top=0.86, wspace=0.10)
    finalize_figure(fig, OUT / "FigureA5_generalization")
    print("wrote FigureA5_generalization")


def fig_burst_trace() -> None:
    apply_publication_style()
    methods = ["mappo", "better_mappo", "no_priority", "no_dqn"]
    labels = {"mappo": "MAPPO", "better_mappo": "BetterMAPPO (Full)",
              "no_priority": "w/o Priority", "no_dqn": "w/o DQN"}
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    bursts = {}
    for m in methods:
        f = DATA / "burst_trace" / f"{m}_seed42.csv"
        df = pd.read_csv(f)
        # Each RL step = 5 SUMO seconds
        t = df["step"] * 5.0
        axes[0].plot(t, df["waiting_sum_s"], lw=1.2,
                     color=METHOD_COLORS.get(labels[m], "#666"),
                     label=labels[m])
        axes[1].plot(t, df["queue_total"], lw=1.2,
                     color=METHOD_COLORS.get(labels[m], "#666"))
        # Burst injection window: detected by a jump in arrived_step
        arr = df["arrived_step"].to_numpy(float)
        spikes = np.where(arr > np.percentile(arr, 99))[0]
        if len(spikes):
            bursts[m] = (t.iloc[spikes[0]], t.iloc[spikes[-1]])
    axes[0].set_ylabel("Network waiting (s/step)", fontsize=9)
    # legend above the axes (outside the data area) so it never covers curves
    axes[0].legend(fontsize=8, ncol=4, frameon=False,
                   loc="lower left", bbox_to_anchor=(0.0, 1.0),
                   columnspacing=1.4, handlelength=1.6)
    axes[0].grid(alpha=0.25, linewidth=0.6)
    axes[1].set_ylabel("Total queue (vehicles)", fontsize=9)
    axes[1].set_xlabel("SUMO simulation time (s)", fontsize=9)
    axes[1].grid(alpha=0.25, linewidth=0.6)
    axes[1].margins(x=0.02)  # keep the tail of the curves inside the canvas
    # Mark the burst window
    if bursts:
        t0 = float(np.median([v[0] for v in bursts.values()]))
        t1 = float(np.median([v[1] for v in bursts.values()]))
        for ax in axes:
            ax.axvspan(t0, t1, color="red", alpha=0.10)
        # place the annotation at the BOTTOM of the span (curves spike upward there,
        # so this region is empty) using a blended data/axes transform
        import matplotlib.transforms as mtransforms
        trans = mtransforms.blended_transform_factory(axes[0].transData, axes[0].transAxes)
        axes[0].text((t0 + t1) / 2, 0.05, "burst injection", transform=trans,
                     ha="center", va="bottom", fontsize=8, color="darkred")
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    fig.suptitle("Burst-scenario temporal response (seed-42 policies, eval seed 1001)",
                 fontsize=11, fontweight="bold", y=1.10)
    fig.subplots_adjust(top=0.86, hspace=0.14)
    finalize_figure(fig, OUT / "FigureA6_burst_trace")
    print("wrote FigureA6_burst_trace")


def main() -> None:
    native = load_native_waiting()
    mp = load_mp()
    fig_maxpressure(native, mp)
    xeval = load_xeval()
    fig_generalization(xeval, native)
    fig_burst_trace()
    # MP summary CSV
    mp.to_csv(SUMMARY / "maxpressure_summary.csv", index=False)
    print("wrote maxpressure_summary.csv")


if __name__ == "__main__":
    main()
