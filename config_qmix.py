"""
=============================================================================
config_qmix.py — Unified configuration for the QMIX algorithm
=============================================================================
Centralizes all QMIX-related parameters for better maintainability
"""

import os


class QMIXConfig:
    """Unified configuration class for QMIX"""

    # ======================== Path configuration ========================
    PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
    CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "qmix_checkpoints")
    LOG_DIR = os.path.join(PROJECT_DIR, "qmix_logs")

    # Make sure the directories exist
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # ======================== Environment configuration ========================
    NUM_AGENTS = 4  # Number of agents
    STATE_DIM = 29  # Per-agent state dimension
    GLOBAL_STATE_DIM = 116  # Global state dimension (29 * 4)
    ACTION_DIM = 4  # Action space dimension

    # ======================== Network architecture ========================
    HIDDEN_DIM = 128  # Q-network hidden dimension
    MIXING_HIDDEN_DIM = 64  # Mixing network hidden dimension
    GRU_LAYERS = 1  # Number of GRU layers
    SEQ_LEN = 8  # Sequence length

    # ======================== Training hyperparameters ========================
    LR = 1e-4  # Learning rate
    GAMMA = 0.99  # Discount factor
    BATCH_SIZE = 32  # Batch size
    BUFFER_SIZE = 10000  # Replay buffer size
    TARGET_UPDATE = 200  # Target network update interval

    # ======================== Exploration parameters ========================
    EPSILON_START = 1.0  # Initial exploration rate
    EPSILON_END = 0.01  # Minimum exploration rate
    EPSILON_DECAY = 0.995  # Exploration rate decay

    # ======================== Training configuration ========================
    MAX_EPISODES = 1000  # Maximum number of training episodes
    MAX_STEPS = 2000  # Maximum steps per episode
    EVAL_EPISODES = 5  # Number of evaluation episodes
    SAVE_INTERVAL = 50  # Model save interval
    LOG_INTERVAL = 10  # Logging interval
    SEED = 42

    # ======================== SUMO environment configuration ========================
    SUMO_CFG = os.path.join(PROJECT_DIR, "sumo_net", "grid2x2.sumocfg")
    TL_IDS = ["n_0_0", "n_0_1", "n_1_0", "n_1_1"]  # Traffic light IDs
    DELTA_T = 5  # Decision interval
    YELLOW_TIME = 3  # Yellow time
    MIN_GREEN = 5  # Minimum green time
    MAX_GREEN = 50  # Maximum green time
    GUI = False  # Whether to enable the GUI

    # ======================== Reward function parameters ========================
    REWARD_CONFIG = {
        "queue_weight": 1.0,
        "wait_weight": 0.5,
        "switch_penalty": 2.0
    }


def get_qmix_args():
    """Get command-line arguments (if needed)"""
    import argparse
    parser = argparse.ArgumentParser(description="QMIX Traffic Signal Control")

    parser.add_argument("--gui", action="store_true", help="Enable the SUMO GUI")
    parser.add_argument("--episodes", type=int, default=QMIXConfig.MAX_EPISODES)
    parser.add_argument("--lr", type=float, default=QMIXConfig.LR)
    parser.add_argument("--batch_size", type=int, default=QMIXConfig.BATCH_SIZE)

    return parser.parse_args()