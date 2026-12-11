"""Aggregate the formal 4-scenario experiment results into method-level summaries.

Reads:   formal_experiments_3x3/_light/<scenario>/<method>/train_seed_<s>/evaluation/seed_<e>/*.csv
Writes:  formal_experiments_3x3/summary/*.csv

Aggregation contract (matches docs/EVALUATION_PROTOCOL.md, schema traffic-eval-v1):
  1. per (method, train_seed): mean over the 10 evaluation seeds -> seed-level point estimate
  2. per (method, scenario): mean +/- std across the 5 training-seed estimates (reported values)
  3. bootstrap 95% CI over the pooled 50 evaluation episodes (secondary output)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import fmean, pstdev, stdev

ROOT = Path(__file__).resolve().parent


def _parse_args():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "_light"),
                   help="run-level result root (contains <scenario>/<method>/train_seed_<s>)")
    p.add_argument("--out", default=str(ROOT / "summary"),
                   help="output directory for aggregated CSVs")
    return p.parse_args()


ARGS = _parse_args()
DATA = Path(ARGS.data)
OUT = Path(ARGS.out)
OUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["low", "medium", "high", "burst"]

METHODS = {
    "fixed":        "Fixed-Time",
    "dqn":          "Dueling-DQN",
    "ippo":         "IPPO",
    "qmix":         "QMIX",
    "mappo":        "MAPPO",
    "better_mappo": "BetterMAPPO (Full)",
    "no_priority":  "BetterMAPPO w/o Priority",
    "no_dqn":       "BetterMAPPO w/o DQN",
}

METRICS = ["waiting_mean", "queue_mean", "throughput", "reward_mean"]

# ablation evaluator uses *_mean_mean style keys
ABLATION_KEYMAP = {
    "waiting_mean": "waiting_mean_mean",
    "queue_mean": "queue_mean_mean",
    "throughput": "throughput_mean",
    "reward_mean": "reward_mean_mean",
}

TRAIN_SEEDS = {"fixed": ["0"], "default": ["42", "123", "2024", "3407", "7777"]}
EVAL_SEEDS = [str(s) for s in range(1001, 1011)]


def read_csv_dicts(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def collect_eval_rows(scenario: str, method_key: str, train_seed: str) -> list[dict]:
    """Return one metric dict per evaluation seed for a trained model."""
    rows = []
    base = DATA / scenario / method_key / f"train_seed_{train_seed}" / "evaluation"
    for eseed in EVAL_SEEDS:
        sdir = base / f"seed_{eseed}"
        if method_key in ("better_mappo", "no_priority", "no_dqn"):
            path = sdir / "ablation_eval_results.csv"
            keymap = ABLATION_KEYMAP
        else:
            path = sdir / "eval_summary.csv"
            keymap = {m: m for m in METRICS}
        if not path.exists():
            continue
        data = read_csv_dicts(path)
        if not data:
            continue
        row = data[0]
        rec = {"eval_seed": eseed}
        for metric in METRICS:
            rec[metric] = float(row[keymap[metric]])
        rows.append(rec)
    return rows


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    import random

    rng = random.Random(seed)
    n = len(values)
    if n < 2:
        return (float("nan"), float("nan"))
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(fmean(sample))
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(int(0.975 * n_boot), n_boot - 1)]
    return (lo, hi)


def aggregate() -> None:
    seed_rows = []      # (scenario, method, train_seed) level
    method_rows = []    # (scenario, method) level
    pooled = {}         # (scenario, method, metric) -> list of 50 episode values

    for scenario in SCENARIOS:
        for mk, mname in METHODS.items():
            seeds = TRAIN_SEEDS["fixed"] if mk == "fixed" else TRAIN_SEEDS["default"]
            seed_level = {m: [] for m in METRICS}
            for tseed in seeds:
                rows = collect_eval_rows(scenario, mk, tseed)
                if not rows:
                    print(f"[warn] missing eval rows: {scenario}/{mk}/seed_{tseed}")
                    continue
                rec = {"scenario": scenario, "method": mname, "method_key": mk,
                       "train_seed": tseed, "n_eval_seeds": len(rows)}
                for metric in METRICS:
                    vals = [r[metric] for r in rows]
                    rec[f"{metric}_mean"] = fmean(vals)
                    seed_level[metric].append(fmean(vals))
                    pooled.setdefault((scenario, mname, metric), []).extend(vals)
                seed_rows.append(rec)

            rec = {"scenario": scenario, "method": mname, "method_key": mk,
                   "n_train_seeds": len(seed_level[METRICS[0]])}
            for metric in METRICS:
                vals = seed_level[metric]
                rec[f"{metric}_mean"] = fmean(vals) if vals else float("nan")
                rec[f"{metric}_std"] = stdev(vals) if len(vals) > 1 else 0.0
                lo, hi = bootstrap_ci(pooled[(scenario, mname, metric)])
                rec[f"{metric}_ci95_lo"] = lo
                rec[f"{metric}_ci95_hi"] = hi
            method_rows.append(rec)

    def write(path: Path, rows: list[dict], fields: list[str]) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {path} ({len(rows)} rows)")

    seed_fields = ["scenario", "method", "method_key", "train_seed", "n_eval_seeds"]
    seed_fields += [f"{m}_{agg}" for m in METRICS for agg in ("mean",)]
    write(OUT / "formal_seed_level.csv", seed_rows, seed_fields)

    method_fields = ["scenario", "method", "method_key", "n_train_seeds"]
    method_fields += [f"{m}_{agg}" for m in METRICS
                      for agg in ("mean", "std", "ci95_lo", "ci95_hi")]
    write(OUT / "formal_method_summary.csv", method_rows, method_fields)

    # markdown summary for quick reading
    with (OUT / "formal_method_summary.md").open("w", encoding="utf-8") as fh:
        fh.write("# Formal experiment method-level summary (5 train seeds x 10 eval seeds)\n\n")
        for scenario in SCENARIOS:
            fh.write(f"## {scenario}\n\n")
            fh.write("| Method | Waiting (s) | Queue (veh) | Throughput | Reward |\n|---|---:|---:|---:|---:|\n")
            for r in method_rows:
                if r["scenario"] != scenario:
                    continue
                fh.write(
                    f"| {r['method']} | "
                    f"{r['waiting_mean_mean']:.3f} ± {r['waiting_mean_std']:.3f} | "
                    f"{r['queue_mean_mean']:.3f} ± {r['queue_mean_std']:.3f} | "
                    f"{r['throughput_mean']:.1f} ± {r['throughput_std']:.1f} | "
                    f"{r['reward_mean_mean']:.3f} ± {r['reward_mean_std']:.3f} |\n"
                )
            fh.write("\n")
    print(f"wrote {OUT / 'formal_method_summary.md'}")


if __name__ == "__main__":
    aggregate()
