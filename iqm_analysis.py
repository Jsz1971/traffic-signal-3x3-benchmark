"""T1-1: rliable-style IQM with stratified bootstrap over training seeds.

Data source : summary_v6/formal_episode_level.csv (one row per eval episode)
Aggregation : per (scenario, method) -> mean waiting per train seed (10 episodes
              each), then IQM of the 5 seed values with a bootstrap-over-seeds
              95% CI (10k resamples). This mirrors Agarwal et al. (NeurIPS 2021)
              "rliable" with runs=stratification unit = training seeds.
Outputs     : summary_v6/iqm_by_scenario.csv
              figures_formal_v6/FigureA3_iqm.{png,pdf}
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

import argparse

_p = argparse.ArgumentParser()
_p.add_argument("--summary", default=str(HERE / "summary"),
                help="directory containing formal_episode_level.csv")
_p.add_argument("--out", default=str(HERE / "figures"),
                help="output directory for figures")
ARGS = _p.parse_args()
SUMMARY = Path(ARGS.summary)
OUT = Path(ARGS.out)
OUT.mkdir(parents=True, exist_ok=True)
from figure_style import (  # noqa: E402
    METHOD_COLORS,
    apply_publication_style,
    finalize_figure,
    panel_label,
)

SUMMARY = Path(ARGS.summary)
OUT = Path(ARGS.out)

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

N_BOOT = 10_000
RNG = np.random.default_rng(20260905)


def iqm(x: np.ndarray) -> float:
    """Interquartile mean with linear interpolation (rliable definition)."""
    lo, hi = np.quantile(x, [0.25, 0.75])
    return float(np.mean(x[(x >= lo) & (x <= hi)]))


def load_seed_means() -> dict[tuple[str, str], np.ndarray]:
    """(scenario, method_key) -> array of per-train-seed mean waiting."""
    acc: dict[tuple[str, str, str], list[float]] = {}
    with (SUMMARY / "formal_episode_level.csv").open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["scenario"], r["method_key"], r["train_seed"])
            acc.setdefault(key, []).append(float(r["waiting"]))
    out: dict[tuple[str, str], np.ndarray] = {}
    for (sc, mk, ts), vals in acc.items():
        out.setdefault((sc, mk), {})[int(ts)] = float(np.mean(vals))
    return {k: np.array([v[s] for s in sorted(v)]) for k, v in out.items()}


def main() -> None:
    seed_means = load_seed_means()
    rows = []
    for sc in SCENARIOS:
        for mk, _ in METHOD_ORDER:
            vals = seed_means.get((sc, mk))
            if vals is None:
                continue
            boot = np.array([
                iqm(vals[RNG.integers(0, len(vals), len(vals))]) for _ in range(N_BOOT)
            ])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({
                "scenario": sc,
                "method_key": mk,
                "n_seeds": len(vals),
                "iqm_waiting_s": f"{iqm(vals):.4f}",
                "ci95_lo": f"{lo:.4f}",
                "ci95_hi": f"{hi:.4f}",
                "seed_means": ";".join(f"{v:.4f}" for v in vals),
            })

    csv_path = SUMMARY / "iqm_by_scenario.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path} ({len(rows)} rows)")

    # ---- figure: one panel per scenario, log x ------------------------------
    apply_publication_style()
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.4), sharey=True)
    for pi, sc in enumerate(SCENARIOS):
        ax = axes[pi]
        entries = [r for r in rows if r["scenario"] == sc]
        entries = [e for mk, _ in METHOD_ORDER for e in entries if e["method_key"] == mk]
        y = np.arange(len(entries))[::-1]
        labels = [dict(METHOD_ORDER)[e["method_key"]] for e in entries]
        for yi, e, lab in zip(y, entries, labels):
            est = float(e["iqm_waiting_s"])
            xerr = np.array([[est - float(e["ci95_lo"])], [float(e["ci95_hi"]) - est]])
            color = METHOD_COLORS.get(lab, "#666666")
            ax.errorbar(est, yi, xerr=xerr, fmt="o", color=color,
                        ecolor=color, elinewidth=1.6, capsize=3, ms=5, zorder=3)
        ax.set_yticks(y)
        if pi == 0:
            ax.set_yticklabels([dict(METHOD_ORDER)[e["method_key"]] for e in entries],
                               fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("Mean waiting time (s, IQM + 95% CI)", fontsize=9)
        ax.set_title(SCENARIO_LABEL[sc], fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.25, linewidth=0.6)
        panel_label(ax, "(" + "abcd"[pi] + ")")
    fig.suptitle("IQM of mean waiting time with stratified bootstrap over 5 training seeds",
                 fontsize=11, fontweight="bold", y=1.06)
    fig.subplots_adjust(top=0.88)
    finalize_figure(fig, OUT / "FigureA3_iqm")
    print(f"wrote {OUT / 'FigureA3_iqm.png'}")


if __name__ == "__main__":
    main()
