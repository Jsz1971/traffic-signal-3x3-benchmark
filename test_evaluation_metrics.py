"""Dependency-light tests for the unified evaluation metric contract."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import EpisodeMetricsAccumulator, summarize_episodes


def synthetic_episode(scale=1.0):
    acc = EpisodeMetricsAccumulator(num_agents=2)
    acc.update(
        [1.0 * scale, 3.0 * scale],
        {
            "sim_time_s": 5,
            "total_queue_vehicles": 4,
            "active_vehicle_count": 2,
            "active_vehicle_waiting_sum_s": 6,
            "episode_arrived_vehicles": 1,
        },
    )
    acc.update(
        [2.0 * scale, 4.0 * scale],
        {
            "sim_time_s": 10,
            "total_queue_vehicles": 8,
            "active_vehicle_count": 4,
            "active_vehicle_waiting_sum_s": 20,
            "episode_arrived_vehicles": 3,
        },
    )
    return acc.finalize()


def main():
    result = synthetic_episode()
    assert result["simulated_seconds"] == 10
    assert result["control_decisions"] == 2
    assert result["reward_episode_mean_per_agent"] == 5
    assert result["reward_episode_joint"] == 10
    assert result["queue_time_mean_network_vehicles"] == 6
    assert result["queue_time_mean_per_intersection_vehicles"] == 3
    assert math.isclose(result["waiting_time_mean_active_vehicle_s"], 26 / 6)
    assert result["throughput_completed_vehicles"] == 3

    summary = summarize_episodes([synthetic_episode(1.0), synthetic_episode(2.0)])
    assert summary["num_evaluation_episodes"] == 2
    assert summary["reward_episode_mean_per_agent_mean"] == 7.5
    print("unified evaluation metric tests: PASS")


if __name__ == "__main__":
    main()
