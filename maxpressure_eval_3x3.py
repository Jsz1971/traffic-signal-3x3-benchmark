"""maxpressure_eval_3x3.py — Evaluation of the Max-Pressure rule-based controller (T2-4)

Classic Varaiya pressure control, used as a zero-training baseline:
  for each intersection i and each phase p:
      P_i(p) = Σ_{(in,out) links green under p} [ q(in) − q(out) ]
  action = argmax_p P_i(p); on ties, keep the current phase.
Yellow transitions and the min_green constraint are enforced by the environment's _apply_action mechanism
(exactly the same action channel as the RL agents, ensuring a fair protocol).

Usage:
  python maxpressure_eval_3x3.py --scenario medium \
      --eval-seeds 1001 1002 ... --out-dir <dir>
Output: <out-dir>/<scenario>/episodes.csv   (one eval episode per row)
      <out-dir>/<scenario>/DONE
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import traci

from config_3x3 import get_3x3_config
from env.sumo_env_3x3 import create_3x3_env
from unified_evaluator_3x3_ablation import _run_episode


class MaxPressureController:
    """Per-intersection Max-Pressure, reusing the environment's internal topology cache and phase mapping."""

    def __init__(self, env):
        self.env = env
        self.tl_ids = list(env.tl_ids)
        self._built = False
        self.phase_links = {}

    def _build_topology(self):
        """Lazy construction: must be called after env.reset() has started the SUMO connection."""
        traci.switch(self.env._conn_label)
        self.phase_links = {}   # tl_id -> {phase: [(in_lane, out_lane), ...]}
        for tl_id in self.tl_ids:
            try:
                n = len(traci.trafficlight.getRedYellowGreenState(tl_id))
                group = max(n // 4, 1)
                green = {
                    0: set(range(group)) | set(range(2 * group, 3 * group)),
                    1: set(range(group, 2 * group)) | set(range(3 * group, n)),
                    2: set(range(min(group, 2))) | set(range(2 * group, min(2 * group + 2, n))),
                    3: set(range(group, min(group + 2, n))) | set(range(3 * group, min(3 * group + 2, n))),
                }
                links = traci.trafficlight.getControlledLinks(tl_id)
                phase_links = {}
                for p, sigs in green.items():
                    mv = []
                    for sig in sorted(sigs):
                        if sig < len(links):
                            for link in links[sig]:
                                mv.append((link[0], link[1]))  # (in_lane, out_lane)
                    phase_links[p] = mv
                self.phase_links[tl_id] = phase_links
            except traci.TraCIException:
                self.phase_links[tl_id] = {p: [] for p in range(4)}
        self._built = True

    def _pressure(self, tl_id, phase):
        traci.switch(self.env._conn_label)
        total = 0.0
        for in_lane, out_lane in self.phase_links[tl_id].get(phase, []):
            try:
                total += traci.lane.getLastStepHaltingNumber(in_lane)
                total -= traci.lane.getLastStepHaltingNumber(out_lane)
            except traci.TraCIException:
                continue
        return total

    def act(self):
        """Return a list of actions (in the same order as tl_ids)."""
        if not self._built:
            self._build_topology()
        actions = []
        for tl_id in self.tl_ids:
            traci.switch(self.env._conn_label)
            try:
                current = self.env._current_phase[tl_id]
            except (AttributeError, KeyError):
                current = 0
            pressures = {p: self._pressure(tl_id, p) for p in range(4)}
            best = max(pressures.values())
            # On ties, prefer keeping the current phase (avoids unnecessary switching)
            if abs(pressures[current] - best) < 1e-9:
                actions.append(current)
            else:
                actions.append(max(pressures, key=pressures.get))
        return actions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True,
                    choices=["low", "medium", "high", "burst"])
    ap.add_argument("--eval-seeds", type=int, nargs="+",
                    default=[1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010])
    ap.add_argument("--sim-steps", type=int, default=3600)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = os.path.join(args.out_dir, args.scenario)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "episodes.csv")

    cfg = get_3x3_config("mappo")
    cfg.SIM_STEPS = args.sim_steps

    rows = []
    for es in args.eval_seeds:
        torch.manual_seed(es)
        np.random.seed(es)
        env = create_3x3_env(
            gui=False, sim_steps=args.sim_steps,
            config_file=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "sumo_net3", "grid3x3.sumocfg"),
            traffic_scenario=args.scenario, random_seed=es)
        controller = MaxPressureController(env)

        def policy_fn(obs_list, global_state, _c=controller):
            return _c.act()

        r = _run_episode(env, policy_fn, cfg)
        env.close()
        rows.append({
            "scenario": args.scenario, "method": "Max-Pressure",
            "method_key": "max_pressure", "train_seed": 0, "eval_seed": es,
            "waiting": f"{r['waiting_mean']:.4f}",
            "queue_per_int": f"{r['queue_mean']:.4f}",
            "throughput": f"{r['throughput']:.0f}",
            "reward_per_agent": f"{r['reward_mean']:.4f}",
        })
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    with open(os.path.join(out_dir, "DONE"), "w", encoding="utf-8") as fh:
        fh.write(f"maxpressure {args.scenario} seeds={args.eval_seeds}\n")
    print(f"[MP] {args.scenario}: wrote {csv_path}")


if __name__ == "__main__":
    main()
