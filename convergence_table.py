"""T1-2: convergence-speed table (episodes-to-threshold).

For every (scenario, method, train seed) run, smooth waiting_mean with a
20-episode moving average and find the first episode at which the smoothed
curve drops below 1.0 s and 0.5 s (and stays below for the following 10
episodes, to avoid transient spikes).

Outputs: summary_v6/convergence_speed.csv / .md
Data   : ../formal_v6_ablationfix/<sc>/<method>/train_seed_<s>/
         training/logs_3x3/<sc>/<folder>/training_log.csv
         (dqn/qmix/mappo use training/checkpoints_3x3 layout but the
          training_log.csv path is the same logs_3x3/<sc>/<folder> one)
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

import argparse

HERE = Path(__file__).resolve().parent

_p = argparse.ArgumentParser()
_p.add_argument("--data", default=str(HERE.parent / "formal_results"),
                help="run-level result root (contains <scenario>/<method>/train_seed_<s>)")
_p.add_argument("--out", default=str(HERE / "summary"),
                help="output directory for the convergence tables")
ARGS = _p.parse_args()
DATA = Path(ARGS.data)
SUMMARY = Path(ARGS.out)
SUMMARY.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["low", "medium", "high", "burst"]
METHODS = {
    "dqn": ("dueling_dqn", "Dueling-DQN"),
    "ippo": ("ippo", "IPPO"),
    "qmix": ("qmix", "QMIX"),
    "mappo": ("mappo", "MAPPO"),
    "better_mappo": ("better_mappo", "BetterMAPPO (Full)"),
    "no_priority": ("better_mappo_no_priority", "BetterMAPPO w/o Priority"),
    "no_dqn": ("better_mappo_no_dqn", "BetterMAPPO w/o DQN"),
}
TRAIN_SEEDS = ["42", "123", "2024", "3407", "7777"]
SMOOTH_W = 20
HOLD_EP = 10
WINDOW = 50  # final-window size for reporting
PLATEAU_FACTOR = 1.2  # converged when smoothed waiting <= 1.2 x plateau


def first_below(smooth: np.ndarray, thr: float) -> int:
    """1-based episode where smoothed waiting <= thr and stays <= thr for HOLD_EP eps."""
    ok = smooth <= thr
    for i in range(len(ok) - HOLD_EP + 1):
        if ok[i:i + HOLD_EP].all():
            return i + 1
    return -1


def main() -> None:
    rows = []
    for sc in SCENARIOS:
        for mk, (folder, label) in METHODS.items():
            per_seed = {}
            for ts in TRAIN_SEEDS:
                log = (DATA / sc / mk / f"train_seed_{ts}" / "training" / "logs_3x3"
                       / sc / folder / "training_log.csv")
                if not log.exists():
                    continue
                df = pd.read_csv(log)
                wait = df["waiting_mean"].to_numpy(dtype=float)
                if len(wait) < SMOOTH_W:
                    continue
                smooth = pd.Series(wait).rolling(SMOOTH_W, min_periods=SMOOTH_W).mean().to_numpy()
                plateau = float(np.nanmean(smooth[-WINDOW:]))
                per_seed[ts] = {
                    "ep_plateau": first_below(smooth, PLATEAU_FACTOR * plateau),
                    "final_wait": float(np.nanmean(wait[-WINDOW:])),
                    "final_entropy": float(np.nanmean(df["entropy"].to_numpy(float)[-WINDOW:])),
                }
            if not per_seed:
                continue
            agg = {
                "scenario": sc, "method_key": mk, "method": label,
                "n_seeds": len(per_seed),
            }
            vals = [v["ep_plateau"] for v in per_seed.values()]
            reached = [x for x in vals if x > 0]
            agg["median_ep_to_plateau"] = (f"{int(np.median(reached))}" if reached else "never")
            agg["seeds_reached"] = f"{len(reached)}/{len(vals)}"
            agg["final50_wait_train_metric"] = f"{np.mean([v['final_wait'] for v in per_seed.values()]):.3f}"
            agg["final50_entropy_mean"] = f"{np.mean([v['final_entropy'] for v in per_seed.values()]):.3f}"
            agg["per_seed_ep_to_plateau"] = ";".join(
                f"{ts}:{per_seed[ts]['ep_plateau']}" for ts in sorted(per_seed))
            rows.append(agg)

    csv_path = SUMMARY / "convergence_speed.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path} ({len(rows)} rows)")

    md_path = SUMMARY / "convergence_speed.md"
    with md_path.open("w", encoding="utf-8") as fh:
        fh.write("# Convergence speed: episodes to reach the run's own plateau\n\n")
        fh.write(f"Criterion: 20-episode smoothed training waiting <= {PLATEAU_FACTOR}x "
                 f"the run's final-50-episode mean, held for {HOLD_EP} episodes. "
                 "Training-metric waiting is the network-wide lane waiting sum "
                 "(larger scale than the per-vehicle evaluation metric).\n\n")
        fh.write("| Scenario | Method | ep to plateau (median) | seeds reached | final-50 train wait | final-50 entropy |\n")
        fh.write("|---|---|---:|---:|---:|---:|\n")
        for r in rows:
            fh.write(f"| {r['scenario']} | {r['method']} | {r['median_ep_to_plateau']} | "
                     f"{r['seeds_reached']} | {r['final50_wait_train_metric']} | "
                     f"{r['final50_entropy_mean']} |\n")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
