"""Collect all per-episode evaluation records into one tidy CSV.

Output: summary/formal_episode_level.csv
  One row per (scenario, method, train_seed, eval_seed) episode.
  8 methods x 4 scenarios x (5|1 train seeds) x 10 eval seeds = 1620 rows.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _parse_args():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "_light"),
                   help="run-level result root (contains <scenario>/<method>/train_seed_<s>)")
    p.add_argument("--out", default=str(ROOT / "summary"),
                   help="output directory for the tidy episode-level CSV")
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
TRAIN_SEEDS = {"fixed": ["0"], "default": ["42", "123", "2024", "3407", "7777"]}
EVAL_SEEDS = [str(s) for s in range(1001, 1011)]

COLUMNS = {
    "waiting": "waiting_time_mean_active_vehicle_s",
    "queue_per_int": "queue_time_mean_per_intersection_vehicles",
    "queue_network": "queue_time_mean_network_vehicles",
    "throughput": "throughput_completed_vehicles",
    "reward_per_agent": "reward_episode_mean_per_agent",
    "reward_joint": "reward_episode_joint",
    "active_vehicles": "active_vehicles_time_mean",
    "control_decisions": "control_decisions",
}

FIELDS = ["scenario", "method", "method_key", "train_seed", "eval_seed"] + list(COLUMNS)


def read_csv_dicts(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    rows_out = []
    missing = 0
    for scenario in SCENARIOS:
        for mk, mname in METHODS.items():
            seeds = TRAIN_SEEDS["fixed"] if mk == "fixed" else TRAIN_SEEDS["default"]
            for tseed in seeds:
                for eseed in EVAL_SEEDS:
                    sdir = DATA / scenario / mk / f"train_seed_{tseed}" / "evaluation" / f"seed_{eseed}"
                    if mk in ("better_mappo", "no_priority", "no_dqn"):
                        path = sdir / "ablation_eval_episodes_v1.csv"
                    else:
                        path = sdir / "eval_episodes_v1.csv"
                    if not path.exists():
                        missing += 1
                        continue
                    data = read_csv_dicts(path)
                    if not data:
                        missing += 1
                        continue
                    rec = data[0]
                    out = {"scenario": scenario, "method": mname, "method_key": mk,
                           "train_seed": tseed, "eval_seed": eseed}
                    for key, col in COLUMNS.items():
                        out[key] = float(rec[col])
                    rows_out.append(out)

    out_path = OUT / "formal_episode_level.csv"
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"wrote {out_path} ({len(rows_out)} rows, {missing} missing episode files)")

    # quick sanity: per (scenario, method) episode counts and active-vehicle consistency
    import collections
    counts = collections.Counter((r["scenario"], r["method"]) for r in rows_out)
    for (sc, m), n in sorted(counts.items()):
        if n != 50:
            print(f"  note: {sc}/{m}: {n} episodes (expected 50)")
    act = collections.defaultdict(list)
    for r in rows_out:
        act[(r["scenario"], r["method"])].append(r["active_vehicles"])
    print("active-vehicles mean per method (medium):")
    for (sc, m), vals in sorted(act.items()):
        if sc == "medium":
            print(f"  {m:28s} {sum(vals)/len(vals):8.2f}")


if __name__ == "__main__":
    main()
