"""
=============================================================================
logger.py — Training logger
=============================================================================

Features:
    1. Real-time training progress printed to the console
    2. TensorBoard visualization (optional)
    3. CSV export of training curves
    4. Training metric statistics and smoothing
"""

import os
import csv
import time
import numpy as np
from collections import defaultdict

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


class TrainingLogger:
    """
    Training logger

    Args:
        log_dir:      directory for saving logs
        use_tb:       whether to use TensorBoard
        log_interval: print every N episodes
    """

    def __init__(self, log_dir="logs", use_tb=True, log_interval=5):
        self.log_dir = log_dir
        self.log_interval = log_interval
        os.makedirs(log_dir, exist_ok=True)

        # TensorBoard
        self.writer = None
        if False:
            self.writer = SummaryWriter(log_dir=log_dir)
            print(f"[Logger] TensorBoard logs: {log_dir}")
            print(f"[Logger] View with: tensorboard --logdir {log_dir}")
        elif use_tb and not HAS_TB:
            print("[Logger] tensorboard not installed, using CSV logging only")

        # CSV logging
        self.csv_path = os.path.join(log_dir, "training_log.csv")
        self.csv_file = open(self.csv_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "episode", "reward_mean", "reward_sum",
            "queue_mean", "waiting_mean", "throughput",
            "actor_loss", "critic_loss", "entropy",
            "time_elapsed"
        ])

        # Statistics cache
        self.episode_rewards = []
        self.episode_queues = []
        self.episode_waitings = []
        self.episode_throughputs = []

        self.start_time = time.time()
        self.best_reward = -float("inf")

    def log_episode(self, episode, rewards, info, update_info):
        """
        Log the information of a single episode

        Args:
            episode:     current episode number
            rewards:     list of float, cumulative rewards of all agents
            info:        dict, extra info returned by the environment
            update_info: dict, info returned by the algorithm update
        """
        mean_reward = np.mean(rewards)
        sum_reward = np.sum(rewards)

        self.episode_rewards.append(mean_reward)
        self.episode_queues.append(info.get("total_queue", 0))
        self.episode_waitings.append(info.get("total_waiting", 0))
        self.episode_throughputs.append(info.get("throughput", 0))

        elapsed = time.time() - self.start_time

        # ---- TensorBoard ----
        if self.writer:
            self.writer.add_scalar("reward/mean", mean_reward, episode)
            self.writer.add_scalar("reward/sum", sum_reward, episode)
            self.writer.add_scalar("traffic/queue", info.get("total_queue", 0), episode)
            self.writer.add_scalar("traffic/waiting_time", info.get("total_waiting", 0), episode)
            self.writer.add_scalar("traffic/throughput", info.get("throughput", 0), episode)
            self.writer.add_scalar("loss/actor", update_info.get("actor_loss", 0), episode)
            self.writer.add_scalar("loss/critic", update_info.get("critic_loss", 0), episode)
            self.writer.add_scalar("loss/entropy", update_info.get("entropy", 0), episode)

        # ---- CSV ----
        self.csv_writer.writerow([
            episode, f"{mean_reward:.4f}", f"{sum_reward:.4f}",
            f"{info.get('total_queue', 0):.2f}",
            f"{info.get('total_waiting', 0):.2f}",
            info.get("throughput", 0),
            f"{update_info.get('actor_loss', 0):.6f}",
            f"{update_info.get('critic_loss', 0):.6f}",
            f"{update_info.get('entropy', 0):.6f}",
            f"{elapsed:.1f}"
        ])
        self.csv_file.flush()

        # ---- Console output ----
        if episode % self.log_interval == 0 or episode == 1:
            # Average over the most recent N episodes
            window = min(self.log_interval, len(self.episode_rewards))
            avg_r = np.mean(self.episode_rewards[-window:])
            avg_q = np.mean(self.episode_queues[-window:])

            print(f"\n{'='*60}")
            print(f"  Episode {episode}")
            print(f"{'='*60}")
            print(f"  Mean reward:      {mean_reward:>10.2f}  (last-{window}-ep mean: {avg_r:.2f})")
            print(f"  Total queue:      {info.get('total_queue', 0):>10.1f}")
            print(f"  Total waiting:    {info.get('total_waiting', 0):>10.1f}")
            print(f"  Throughput:       {info.get('throughput', 0):>10d}")
            print(f"  Actor Loss:   {update_info.get('actor_loss', 0):>10.6f}")
            print(f"  Critic Loss:  {update_info.get('critic_loss', 0):>10.6f}")
            print(f"  Entropy:      {update_info.get('entropy', 0):>10.6f}")
            print(f"  Elapsed:          {elapsed:>10.1f}s")
            print(f"{'='*60}")

        # ---- Check for the best model ----
        is_best = mean_reward > self.best_reward
        if is_best:
            self.best_reward = mean_reward

        return is_best

    def close(self):
        """Close all resources"""
        if self.writer:
            self.writer.close()
        if self.csv_file:
            self.csv_file.close()
        print(f"\n[Logger] Training logs saved to: {self.log_dir}")
        print(f"[Logger] CSV file: {self.csv_path}")
