"""
=============================================================================
config_dqn.py — DQN training configuration (optimized version)
=============================================================================
"""
import torch

DQN_CONFIG = {
    # Environment configuration
    'sumo_cfg': 'sumo_net/grid2x2.sumocfg',
    'tl_ids': ['n_0_0', 'n_0_1', 'n_1_0', 'n_1_1'],
    'delta_t': 5,
    'sim_steps': 3600,

    # DQN parameter tuning
    'lr': 1e-4,
    'gamma': 0.95,
    'epsilon_start': 1.0,
    'epsilon_end': 0.01,
    'epsilon_decay': 0.998,
    'batch_size': 32,
    'target_update': 100,
    'hidden_dim': 128,

    # Training parameters
    'total_episodes': 1000,
    'log_interval': 10,
    'log_dir': 'dqn_logs',

    # Device configuration
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}