"""Paired seed-level significance tests on the primary outcome (waiting time).

Reads:  summary_v6/formal_seed_level.csv   (per train seed, mean over 10 eval seeds)
Writes: summary_v6/formal_paired_tests.csv / .md

For each (scenario, comparator) pair:
  diff_i = waiting(comparator, seed_i) - waiting(MAPPO, seed_i), i in 5 common seeds
  positive diff  => comparator is WORSE (higher waiting) than MAPPO.
Tests:
  - paired t-test (scipy.stats.ttest_rel)
  - Wilcoxon signed-rank (n=5: minimum two-sided p = 0.0625; reported with
    zero_method="wilcox" and exact fallback)
  - paired Cohen's dz
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent

import argparse

_p = argparse.ArgumentParser()
_p.add_argument("--summary", default=str(HERE / "summary"),
                help="directory containing formal_seed_level.csv")
ARGS = _p.parse_args()
SUMMARY = Path(ARGS.summary)

SCENARIOS = ["low", "medium", "high", "burst"]
COMPARATORS = [
    ("better_mappo", "BetterMAPPO (Full)"),
    ("no_priority", "BetterMAPPO w/o Priority"),
    ("no_dqn", "BetterMAPPO w/o DQN"),
    ("qmix", "QMIX"),
]
TRAIN_SEEDS = ["42", "123", "2024", "3407", "7777"]


def load_seed_level() -> dict[tuple[str, str, str], float]:
    rows = {}
    with (SUMMARY / "formal_seed_level.csv").open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows[(r["scenario"], r["method_key"], r["train_seed"])] = float(r["waiting_mean_mean"])
    return rows


def main() -> None:
    seed = load_seed_level()
    out_rows = []
    for sc in SCENARIOS:
        mappo = np.array([seed[(sc, "mappo", s)] for s in TRAIN_SEEDS])
        for ck, cname in COMPARATORS:
            comp = np.array([seed[(sc, ck, s)] for s in TRAIN_SEEDS])
            diff = comp - mappo  # positive = comparator worse
            mean_d = float(diff.mean())
            std_d = float(diff.std(ddof=1))
            # paired t-test
            t_stat, p_t = stats.ttest_rel(comp, mappo)
            # Wilcoxon (n=5 -> minimal two-sided p is 0.0625)
            try:
                w_res = stats.wilcoxon(diff, zero_method="wilcox")
                p_w = float(w_res.pvalue)
            except ValueError:
                p_w = float("nan")
            dz = mean_d / std_d if std_d > 0 else float("inf")
            # 95% CI of mean difference (t, df=4)
            half = 2.776 * std_d / np.sqrt(len(diff))
            out_rows.append({
                "scenario": sc,
                "comparator": cname,
                "mappo_waiting": f"{mappo.mean():.4f}",
                "comp_waiting": f"{comp.mean():.4f}",
                "mean_diff_s": f"{mean_d:+.4f}",
                "ci95": f"[{mean_d - half:+.4f}, {mean_d + half:+.4f}]",
                "t": f"{float(t_stat):+.2f}",
                "p_ttest": f"{float(p_t):.4g}",
                "p_wilcoxon": f"{p_w:.4g}",
                "cohens_dz": f"{dz:+.2f}" if np.isfinite(dz) else "inf",
                "rel_worse_pct": f"{mean_d / mappo.mean() * 100:+.1f}%",
            })

    csv_path = SUMMARY / "formal_paired_tests.csv"
    fields = list(out_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {csv_path} ({len(out_rows)} rows)")

    md_path = SUMMARY / "formal_paired_tests.md"
    with md_path.open("w", encoding="utf-8") as fh:
        fh.write("# Paired seed-level tests (primary outcome: mean waiting time, s)\n\n")
        fh.write("diff = comparator − MAPPO over the 5 common training seeds; "
                 "positive = comparator worse. Wilcoxon n=5 has a two-sided p floor of 0.0625.\n\n")
        fh.write("| Scenario | Comparator | MAPPO | Comparator | Δ mean (95% CI) | rel. | t | p(t) | p(Wilcoxon) | dz |\n")
        fh.write("|---|---|---:|---:|---|---:|---:|---:|---:|---:|\n")
        for r in out_rows:
            fh.write(f"| {r['scenario']} | {r['comparator']} | {r['mappo_waiting']} | "
                     f"{r['comp_waiting']} | {r['mean_diff_s']} {r['ci95']} | {r['rel_worse_pct']} | "
                     f"{r['t']} | {r['p_ttest']} | {r['p_wilcoxon']} | {r['cohens_dz']} |\n")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
