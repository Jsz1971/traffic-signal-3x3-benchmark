"""T1-3: failure-seed / instability audit for the BetterMAPPO family.

For each (scenario, method in {Full, w/o Priority}) and train seed:
  - last-50-episode mean waiting and mean entropy
  - outlier flag: waiting > 3x the median across the 5 seeds of that group
For w/o DQN the same table doubles as the entropy-collapse record.

Outputs: summary_v6/failure_seed_analysis.csv / .md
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
                help="output directory for the failure-seed tables")
ARGS = _p.parse_args()
DATA = Path(ARGS.data)
SUMMARY = Path(ARGS.out)
SUMMARY.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["low", "medium", "high", "burst"]
METHODS = {
    "better_mappo": ("better_mappo", "BetterMAPPO (Full)"),
    "no_priority": ("better_mappo_no_priority", "BetterMAPPO w/o Priority"),
    "no_dqn": ("better_mappo_no_dqn", "BetterMAPPO w/o DQN"),
}
TRAIN_SEEDS = ["42", "123", "2024", "3407", "7777"]
WINDOW = 50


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
                per_seed[ts] = {
                    "wait": float(np.nanmean(df["waiting_mean"].to_numpy(float)[-WINDOW:])),
                    "entropy": float(np.nanmean(df["entropy"].to_numpy(float)[-WINDOW:])),
                    "actor_loss": float(np.nanmean(df["actor_loss"].to_numpy(float)[-WINDOW:])),
                }
            if not per_seed:
                continue
            med_wait = float(np.median([v["wait"] for v in per_seed.values()]))
            med_ent = float(np.median([v["entropy"] for v in per_seed.values()]))
            for ts in sorted(per_seed):
                v = per_seed[ts]
                rows.append({
                    "scenario": sc, "method_key": mk, "method": label, "train_seed": ts,
                    "final50_wait_s": f"{v['wait']:.3f}",
                    "final50_entropy": f"{v['entropy']:.4f}",
                    "final50_actor_loss": f"{v['actor_loss']:+.4f}",
                    "wait_vs_group_median": f"{v['wait'] / max(med_wait, 1e-9):.2f}x",
                    "is_wait_outlier_3x": "YES" if v["wait"] > 3 * med_wait else "",
                    "entropy_below_half_median": "YES" if v["entropy"] < 0.5 * med_ent else "",
                })

    csv_path = SUMMARY / "failure_seed_analysis.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path} ({len(rows)} rows)")

    flagged = [r for r in rows if r["is_wait_outlier_3x"] == "YES"]
    collapsed = [r for r in rows if r["entropy_below_half_median"] == "YES"]
    md_path = SUMMARY / "failure_seed_analysis.md"
    with md_path.open("w", encoding="utf-8") as fh:
        fh.write("# Failure-seed audit: BetterMAPPO family, final-50-episode statistics\n\n")
        fh.write(f"- wait outliers (>3x group median): **{len(flagged)}**\n")
        for r in flagged:
            fh.write(f"  - {r['scenario']}/{r['method']}/seed{r['train_seed']}: "
                     f"{r['final50_wait_s']} s ({r['wait_vs_group_median']})\n")
        fh.write(f"- entropy collapse (<0.5x group median): **{len(collapsed)}**\n")
        for r in collapsed:
            fh.write(f"  - {r['scenario']}/{r['method']}/seed{r['train_seed']}: "
                     f"entropy {r['final50_entropy']}\n")
        fh.write("\n## Full table\n\n")
        fh.write("| Scenario | Method | Seed | wait(s) | vs median | outlier | entropy | low-ent | actor loss |\n")
        fh.write("|---|---|---|---:|---:|---|---:|---|---:|\n")
        for r in rows:
            fh.write(f"| {r['scenario']} | {r['method']} | {r['train_seed']} | "
                     f"{r['final50_wait_s']} | {r['wait_vs_group_median']} | "
                     f"{r['is_wait_outlier_3x']} | {r['final50_entropy']} | "
                     f"{r['entropy_below_half_median']} | {r['final50_actor_loss']} |\n")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
