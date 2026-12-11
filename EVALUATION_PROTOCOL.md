# Unified evaluation protocol (`traffic-eval-v1`)

This document is the metric contract for every baseline, BetterMAPPO variant, scenario, seed, table, and paper figure. Legacy files without `schema_version=traffic-eval-v1` must not be merged with new results.

## Atomic measurements emitted by the environment

At every control decision the environment emits:

| Field | Unit | Definition |
|---|---|---|
| `sim_time_s` | s | SUMO time elapsed in the episode |
| `total_queue_vehicles` | vehicles | Sum of halting vehicles over all unique incoming controlled lanes |
| `active_vehicle_count` | vehicles | Number of vehicles currently in the network |
| `active_vehicle_waiting_sum_s` | s | Sum of current SUMO waiting time over active vehicles |
| `step_arrived_vehicles` | vehicles | Vehicles completing their trip during the control interval |
| `episode_arrived_vehicles` | vehicles | Cumulative completed trips in the episode |

Legacy aliases (`total_queue`, `total_waiting`, `throughput`) remain temporarily for training compatibility, but evaluators may not use them for paper metrics.

## Episode metrics

- `queue_time_mean_network_vehicles`: integral of network queue length divided by simulated seconds.
- `queue_time_mean_per_intersection_vehicles`: network time-mean queue divided by nine controlled intersections.
- `waiting_time_mean_active_vehicle_s`: time-weighted sum of current waiting time divided by active-vehicle-seconds. This is the time-average waiting state of an active vehicle. It is not trip-completion delay.
- `throughput_completed_vehicles`: cumulative number of completed trips at episode end.
- `reward_episode_mean_per_agent`: mean across agents of each agent's episode return.
- `reward_episode_joint`: sum of all agent episode returns.
- `active_vehicles_time_mean`: time-average number of vehicles present in the network.

Every integration is weighted by elapsed SUMO seconds rather than assuming a fixed number of evaluator loop iterations.

## Statistical aggregation

The evaluator saves one row per evaluation episode in `*_episodes_v1.csv`. Summary values are computed only from those rows. Across episodes or training seeds, standard deviation uses `ddof=1` when at least two observations are available.

For the final paper:

1. Train each method independently for five training seeds.
2. Evaluate every saved model on the same ten evaluation demand seeds.
3. First average evaluation episodes within each training seed.
4. Treat training seed as the independent statistical unit.
5. Report mean, standard deviation, bootstrap 95% confidence interval, and paired difference against the strongest baseline.

## Metric limitations

SUMO's `vehicle.getWaitingTime` reports the current accumulated waiting time since the vehicle was last moving above the threshold. Therefore `waiting_time_mean_active_vehicle_s` is precisely named and should not be described as completed-trip mean delay. If the target journal expects trip-level delay, enable SUMO `tripinfo-output` and add a separately named `trip_waiting_time_mean_completed_vehicle_s` metric.

## Compatibility rule

The existing `evaluation_results/medium/multi_seed_summary.csv`, legacy ablation summaries, and stable BetterMAPPO outputs predate this contract. They may be used for historical diagnosis and provisional writing only. Final Figures 2--5 and the main result table must be regenerated entirely from `traffic-eval-v1` episode files.
