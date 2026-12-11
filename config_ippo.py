"""
=============================================================================
config_ippo.py — IPPO training configuration
=============================================================================

Uses the same hyperparameters as MAPPO to keep the comparison fair
"""

import torch

IPPO_CONFIG = {
    # Environment configuration (same as MAPPO)
    'sumo_cfg': 'sumo_net/grid2x2.sumocfg',
    'tl_ids': ['n_0_0', 'n_0_1', 'n_1_0', 'n_1_1'],
    'delta_t': 5,
    'sim_steps': 3600,

    # PPO hyperparameters (same as MAPPO)
    'lr_actor': 3e-4,
    'lr_critic': 1e-3,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_epsilon': 0.2,
    'entropy_coeff': 0.01,
    'value_loss_coeff': 0.5,
    'max_grad_norm': 0.5,
    'n_epochs': 10,
    'batch_size': 64,

    # Network architecture (same as MAPPO)
    'hidden_dim': 128,
    'num_layers': 2,

    # Training parameters
    'total_episodes': 1000,
    'log_interval': 10,
    'save_interval': 100,
    'log_dir': 'ippo_logs',

    # Device configuration
    # Device configuration
    # Device configuration
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}