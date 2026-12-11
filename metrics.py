"""Versioned, unit-explicit traffic evaluation metrics.

The accumulator accepts atomic environment measurements once per control
decision and integrates them over simulated time. It intentionally does not
reuse ambiguous legacy names such as ``waiting_mean``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np


METRIC_SCHEMA_VERSION = "traffic-eval-v1"


@dataclass
class EpisodeMetricsAccumulator:
    num_agents: int
    previous_sim_time_s: float = 0.0
    decision_count: int = 0
    simulated_seconds: float = 0.0
    queue_vehicle_seconds: float = 0.0
    active_waiting_seconds_integral: float = 0.0
    active_vehicle_seconds: float = 0.0
    active_vehicle_count_integral: float = 0.0
    reward_sum_by_agent: np.ndarray = field(init=False)
    throughput_completed_vehicles: int = 0

    def __post_init__(self) -> None:
        if self.num_agents <= 0:
            raise ValueError("num_agents must be positive")
        self.reward_sum_by_agent = np.zeros(self.num_agents, dtype=np.float64)

    def update(self, rewards: Iterable[float], info: Mapping[str, object]) -> None:
        reward_array = np.asarray(list(rewards), dtype=np.float64)
        if reward_array.shape != (self.num_agents,):
            raise ValueError(
                f"expected {self.num_agents} rewards, got shape {reward_array.shape}"
            )
        sim_time_s = float(info.get("sim_time_s", info.get("step", 0.0)))
        elapsed_s = sim_time_s - self.previous_sim_time_s
        if elapsed_s <= 0:
            raise ValueError(
                f"simulation time must increase, previous={self.previous_sim_time_s}, current={sim_time_s}"
            )

        total_queue = float(info.get("total_queue_vehicles", info.get("total_queue", 0.0)))
        active_count = float(info.get("active_vehicle_count", 0.0))
        total_active_waiting = float(info.get("active_vehicle_waiting_sum_s", 0.0))
        if total_queue < 0 or active_count < 0 or total_active_waiting < 0:
            raise ValueError("traffic measurements cannot be negative")

        self.reward_sum_by_agent += reward_array
        self.queue_vehicle_seconds += total_queue * elapsed_s
        self.active_waiting_seconds_integral += total_active_waiting * elapsed_s
        self.active_vehicle_seconds += active_count * elapsed_s
        self.active_vehicle_count_integral += active_count * elapsed_s
        self.throughput_completed_vehicles = int(
            info.get("episode_arrived_vehicles", info.get("throughput", 0))
        )
        self.simulated_seconds += elapsed_s
        self.previous_sim_time_s = sim_time_s
        self.decision_count += 1

    def finalize(self) -> dict[str, object]:
        if self.decision_count == 0 or self.simulated_seconds <= 0:
            raise ValueError("cannot finalize an empty episode")
        mean_waiting = (
            self.active_waiting_seconds_integral / self.active_vehicle_seconds
            if self.active_vehicle_seconds > 0 else 0.0
        )
        return {
            "schema_version": METRIC_SCHEMA_VERSION,
            "simulated_seconds": self.simulated_seconds,
            "control_decisions": self.decision_count,
            "reward_episode_mean_per_agent": float(np.mean(self.reward_sum_by_agent)),
            "reward_episode_joint": float(np.sum(self.reward_sum_by_agent)),
            "queue_time_mean_network_vehicles": self.queue_vehicle_seconds / self.simulated_seconds,
            "queue_time_mean_per_intersection_vehicles": (
                self.queue_vehicle_seconds / self.simulated_seconds / self.num_agents
            ),
            "waiting_time_mean_active_vehicle_s": mean_waiting,
            "active_vehicles_time_mean": self.active_vehicle_count_integral / self.simulated_seconds,
            "throughput_completed_vehicles": self.throughput_completed_vehicles,
        }


SUMMARY_METRICS = (
    "reward_episode_mean_per_agent",
    "reward_episode_joint",
    "queue_time_mean_network_vehicles",
    "queue_time_mean_per_intersection_vehicles",
    "waiting_time_mean_active_vehicle_s",
    "active_vehicles_time_mean",
    "throughput_completed_vehicles",
)


def summarize_episodes(episodes: list[Mapping[str, object]]) -> dict[str, object]:
    if not episodes:
        raise ValueError("episodes must not be empty")
    versions = {episode.get("schema_version") for episode in episodes}
    if versions != {METRIC_SCHEMA_VERSION}:
        raise ValueError(f"mixed or invalid schema versions: {versions}")
    summary: dict[str, object] = {
        "schema_version": METRIC_SCHEMA_VERSION,
        "num_evaluation_episodes": len(episodes),
    }
    for metric in SUMMARY_METRICS:
        values = np.asarray([float(episode[metric]) for episode in episodes])
        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return summary
