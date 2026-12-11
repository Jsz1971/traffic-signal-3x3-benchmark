"""
=============================================================================
network.py — Actor-critic neural network definitions
=============================================================================

MAPPO architecture:
  - Actor  (decentralized): local observation in → action probability distribution out
  - Critic (centralized):   global state in → state value V(s) out

Design notes:
  1. The actor only uses local observations, ensuring decentralized execution
  2. The critic uses the global state (concatenation of all agents' observations) for centralized training
  3. Orthogonal initialization for training stability
  4. LayerNorm instead of BatchNorm (better suited to RL)
"""

import torch
import torch.nn as nn
import numpy as np


def init_weights(module, gain=np.sqrt(2)):
    """Orthogonal initialization (common in PPO)"""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


class Actor(nn.Module):
    """
    Decentralized actor network

    Input: local observation of a single agent (obs_dim,)
    Output: action probability distribution (act_dim,)

    Args:
        obs_dim:    observation dimension
        act_dim:    action dimension
        hidden_dim: hidden layer dimension
        num_layers: number of hidden layers
    """

    def __init__(self, obs_dim, act_dim, hidden_dim=128, num_layers=2):
        super().__init__()

        # ---- Build network layers ----
        layers = []
        input_dim = obs_dim

        for i in range(num_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        self.feature_net = nn.Sequential(*layers)

        # Output layer: action probabilities (logits)
        self.action_head = nn.Linear(hidden_dim, act_dim)

        # Initialize weights
        self.feature_net.apply(lambda m: init_weights(m, gain=np.sqrt(2)))
        init_weights(self.action_head, gain=0.01)  # Small gain for the output layer

    def forward(self, obs):
        """
        Forward pass

        Args:
            obs: (batch, obs_dim) local observation

        Returns:
            action_probs: (batch, act_dim) action probability distribution
        """
        features = self.feature_net(obs)
        logits = self.action_head(features)
        action_probs = torch.softmax(logits, dim=-1)
        return action_probs

    def get_action(self, obs, deterministic=False):
        """
        Sample an action (stochastic during training, greedy during evaluation)

        Args:
            obs:           (batch, obs_dim) observation
            deterministic: whether to use the greedy policy

        Returns:
            action:   (batch,) action index
            log_prob: (batch,) action log probability
            entropy:  (batch,) policy entropy
        """
        action_probs = self.forward(obs)
        dist = torch.distributions.Categorical(action_probs)

        if deterministic:
            action = action_probs.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy

    def evaluate_action(self, obs, action):
        """
        Evaluate probabilities of given actions (for the PPO update)

        Args:
            obs:    (batch, obs_dim)
            action: (batch,) actions that were taken

        Returns:
            log_prob: (batch,) action log probability
            entropy:  (batch,) policy entropy
        """
        action_probs = self.forward(obs)
        dist = torch.distributions.Categorical(action_probs)

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return log_prob, entropy


class Critic(nn.Module):
    """
    Centralized critic network

    Input: global state (global_state_dim,) = concatenation of all agents' observations
    Output: state value V(s) (scalar)

    Args:
        global_state_dim: global state dimension
        hidden_dim:       hidden layer dimension
        num_layers:       number of hidden layers
    """

    def __init__(self, global_state_dim, hidden_dim=128, num_layers=2):
        super().__init__()

        # ---- Build network layers ----
        layers = []
        input_dim = global_state_dim

        for i in range(num_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        self.feature_net = nn.Sequential(*layers)

        # Output layer: state value (scalar)
        self.value_head = nn.Linear(hidden_dim, 1)

        # Initialize weights
        self.feature_net.apply(lambda m: init_weights(m, gain=np.sqrt(2)))
        init_weights(self.value_head, gain=1.0)

    def forward(self, global_state):
        """
        Forward pass

        Args:
            global_state: (batch, global_state_dim) global state

        Returns:
            value: (batch, 1) state value
        """
        features = self.feature_net(global_state)
        value = self.value_head(features)
        return value

    class LocalCritic(nn.Module):
        """
        Critic network for IPPO - based on local observations

        Args:
            obs_dim:      local observation dimension
            hidden_dim:   hidden layer dimension
            num_layers:   number of hidden layers
        """

        def __init__(self, obs_dim, hidden_dim=128, num_layers=2):
            super().__init__()

            # Build network layers (same structure as the global critic, different input dimension)
            layers = []
            input_dim = obs_dim

            for i in range(num_layers):
                layers.append(nn.Linear(input_dim, hidden_dim))
                layers.append(nn.LayerNorm(hidden_dim))
                layers.append(nn.ReLU())
                input_dim = hidden_dim

            self.feature_net = nn.Sequential(*layers)
            self.value_head = nn.Linear(hidden_dim, 1)

            # Initialize weights
            self.feature_net.apply(lambda m: init_weights(m, gain=np.sqrt(2)))
            init_weights(self.value_head, gain=1.0)

        def forward(self, obs):
            """Forward pass - local observation in, value estimate out"""
            features = self.feature_net(obs)
            value = self.value_head(features)
            return value
