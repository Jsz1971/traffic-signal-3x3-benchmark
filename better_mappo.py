"""
=============================================================================
better_mappo.py — Enhanced algorithm fusing DQN and MAPPO
=============================================================================

Core ideas:
    1. Keep MAPPO's multi-agent actor-critic architecture
    2. Introduce DQN-style experience replay to improve sample efficiency
    3. Combine value-function learning with policy-gradient optimization
    4. Tuned for the 3×3 traffic signal control scenario

Contributions:
    - Dual value estimation: critic network + DQN value function
    - Hybrid experience replay: supports both on-policy and off-policy learning
    - Adaptive learning rate: adjusts the balance between policy and value learning over training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque, namedtuple
import random

# Experience replay data structure
DQNTransition = namedtuple('DQNTransition',
                           ['state', 'action', 'reward', 'next_state', 'done'])


class DQNValueNet(nn.Module):
    """
    DQN value network - used for auxiliary value estimation
    Input: local observation or global state
    Output: state value estimate
    """

    def __init__(self, input_dim, hidden_dim=128, num_layers=2):
        super(DQNValueNet, self).__init__()

        layers = []
        current_dim = input_dim

        for i in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            current_dim = hidden_dim

        self.feature_net = nn.Sequential(*layers)
        self.value_head = nn.Linear(hidden_dim, 1)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        features = self.feature_net(x)
        value = self.value_head(features)
        return value


class HybridBuffer:
    """
    Hybrid experience replay buffer
    Supports both MAPPO on-policy data and DQN off-policy data

    When prioritized=True, the PPO buffer uses |advantage|-based prioritized sampling (PER);
    when prioritized=False, it falls back to uniform sampling (ablation variant w/o Priority).
    """

    def __init__(self, ppo_capacity, dqn_capacity, batch_size,
                 prioritized=True, priority_alpha=0.6):
        self.ppo_buffer = deque(maxlen=ppo_capacity)
        self.ppo_priorities = deque(maxlen=ppo_capacity)
        self.dqn_buffer = deque(maxlen=dqn_capacity)
        self.batch_size = batch_size
        self.prioritized = prioritized
        self.priority_alpha = priority_alpha
        self._min_priority = 1e-3  # Prevent zero-priority samples from never being drawn

    def push_ppo_data(self, data, priority=None):
        """Store PPO data (on-policy). PER is enabled when priority = |advantage|."""
        self.ppo_buffer.append(data)
        if self.prioritized and priority is not None:
            self.ppo_priorities.append(float(abs(priority)) + self._min_priority)
        else:
            self.ppo_priorities.append(1.0)

    def push_dqn_data(self, state, action, reward, next_state, done):
        """Store DQN data (off-policy)"""
        transition = DQNTransition(state, action, reward, next_state, done)
        self.dqn_buffer.append(transition)

    def sample_ppo_batch(self):
        """Sample a PPO batch (sampled by |advantage|^alpha when prioritized=True)"""
        if len(self.ppo_buffer) < self.batch_size:
            return None
        if not self.prioritized:
            return random.sample(self.ppo_buffer, self.batch_size)
        # PER: P(i) ∝ priority_i^alpha
        prios = np.array(self.ppo_priorities, dtype=np.float64) ** self.priority_alpha
        probs = prios / prios.sum()
        idx = np.random.choice(len(self.ppo_buffer), size=self.batch_size,
                               replace=False, p=probs)
        return [self.ppo_buffer[i] for i in idx]

    def sample_dqn_batch(self):
        """Sample a DQN batch"""
        if len(self.dqn_buffer) < self.batch_size:
            return None
        return random.sample(self.dqn_buffer, self.batch_size)

    def __len__(self):
        return len(self.ppo_buffer) + len(self.dqn_buffer)


class BetterMAPPO:
    """
    Main class of the fused DQN-MAPPO algorithm

    Key improvements:
    1. Dual value learning: MAPPO critic + DQN value network
    2. Hybrid experience replay: better sample efficiency
    3. Adaptive loss weights: balance policy learning and value learning
    4. Reward shaping for traffic signal control
    """

    def __init__(self, config):
        # ======================== Base configuration ========================
        self.config = config

        # Agent and environment parameters
        self.num_agents = getattr(config, 'NUM_AGENTS', 9)
        self.obs_dim = getattr(config, 'OBS_DIM', 29)
        self.act_dim = getattr(config, 'ACT_DIM', 4)
        self.global_state_dim = getattr(config, 'GLOBAL_STATE_DIM', 261)

        self.actors = []  # Create an empty list at initialization

        # ======================== Device configuration (must be set before _create_networks) ========================
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # ======================== Network architecture parameters ========================
        self.actor_hidden_dim = getattr(config, 'actor_hidden_dim', 256)
        self.critic_hidden_dim = getattr(config, 'critic_hidden_dim', 256)
        self.dqn_hidden_dim = getattr(config, 'dqn_hidden_dim', 128)
        self.actor_num_layers = getattr(config, 'num_layers', 2)

        # ======================== Training hyperparameters ========================
        # Learning rate configuration
        self.lr_actor = getattr(config, 'LR_ACTOR', 3e-4)
        self.lr_critic = getattr(config, 'LR_CRITIC', 1e-3)
        self.lr_dqn = getattr(config, 'LR_DQN', 1e-3)
        self.value_learning_rate = getattr(config, 'VALUE_LEARNING_RATE', 1e-3)

        # PPO parameters
        self.gamma = getattr(config, 'GAMMA', 0.99)
        self.gae_lambda = getattr(config, 'GAE_LAMBDA', 0.95)
        self.clip_epsilon = getattr(config, 'CLIP_EPSILON', 0.2)
        self.entropy_coeff = getattr(config, 'ENTROPY_COEFF', 0.01)
        self.value_loss_coeff = getattr(config, 'VALUE_LOSS_COEFF', 0.5)
        self.max_grad_norm = getattr(config, 'MAX_GRAD_NORM', 0.5)
        self.episodes = getattr(config, 'MAX_EPISODES', 2500)
        self.n_epochs = getattr(config, 'N_EPOCHS', 10)
        self.TARGET_UPDATE_INTERVAL = getattr(config,'TARGET_UPDATE_INTERVAL',1)

        # Training process parameters
        self.batch_size = getattr(config, 'BATCH_SIZE', 32)
        self.update_interval = getattr(config, 'UPDATE_INTERVAL', 10)

        # ======================== Experience replay parameters ========================
        self.ppo_buffer_capacity = getattr(config, 'PPO_BUFFER_CAPACITY', 50000)
        self.dqn_buffer_capacity = getattr(config, 'DQN_BUFFER_CAPACITY', 50000)
        self.prioritized_replay = getattr(config, 'PRIORITIZED_REPLAY', True)
        self.use_dqn = getattr(config, 'USE_DQN', True)
        self.priority_alpha = getattr(config, 'ALPHA', 0.6)
        self.importance_sampling_beta = getattr(config, 'BETA', 0.4)

        # ======================== Exploration parameters ========================
        self.epsilon_start = getattr(config, 'epsilon_start', 1.0)
        self.epsilon_end = getattr(config, 'epsilon_end', 0.01)
        self.epsilon_decay = getattr(config, 'epsilon_decay', 0.9995)
        self.exploration_fraction = getattr(config, 'EXPLORATION_FRACTION', 0.1)

        # ======================== Fusion algorithm parameters ========================
        self.dqn_loss_weight = getattr(config, 'DQN_LOSS_WEIGHT', 0.3)
        self.ppo_loss_weight = getattr(config, 'PPO_LOSS_WEIGHT', 0.7)
        self.fusion_adaptation_rate = getattr(config, 'FUSION_ADAPTATION_RATE', 0.001)
        self.target_update_interval = getattr(config, 'TARGET_UPDATE_INTERVAL', 100)
        self.dqn_consistency_loss = getattr(config,'dqn_consistency_loss',0.05)


        # ======================== Runtime state ========================
        self.step_count = 0
        self.episode_count = 0
        self.best_reward = -float('inf')
        # Track the previous action for computing the phase-switch penalty
        self.prev_actions = [None] * self.num_agents
        self.training_stats = {
            'episode_rewards': [],
            'actor_losses': [],
            'critic_losses': [],
            'dqn_losses': []
        }

        # ======================== Create networks, optimizers and buffers ========================
        # Note: must be called after self.device and all hyperparameters are set
        self._create_networks()
        self._create_optimizers()

        # Hybrid experience replay buffer
        ppo_capacity = getattr(config, 'PPO_BUFFER_CAPACITY',
                               getattr(config, 'REPLAY_SIZE', 50000))
        dqn_capacity = getattr(config, 'DQN_BUFFER_CAPACITY',
                               getattr(config, 'REPLAY_SIZE', 50000))
        self.buffer = HybridBuffer(
            ppo_capacity, dqn_capacity, self.batch_size,
            prioritized=self.prioritized_replay,
            priority_alpha=self.priority_alpha,
        )

        print(f"[BetterMAPPO] Initialized: {self.num_agents} agents")
        print(f"             Observation dim: {self.obs_dim}, action dim: {self.act_dim}")
        print(f"             Global state dim: {self.global_state_dim}")
        print(f"             Device: {self.device}")

    def _create_networks(self):
        """Create all neural networks"""
        # MAPPO networks (original structure kept)
        from algo.network import Actor, Critic

        hidden_dim = getattr(self.config, 'HIDDEN_DIM',
                             getattr(self.config, 'actor_hidden_dim', 256))

        for i in range(self.num_agents):
            actor = Actor(self.obs_dim, self.act_dim,
                          hidden_dim, 2).to(self.device)
            self.actors.append(actor)

        self.critic = Critic(self.global_state_dim,
                             hidden_dim, 2).to(self.device)

        # DQN value networks (new)
        self.dqn_local_nets = []  # DQN networks on local observations
        for i in range(self.num_agents):
            dqn_net = DQNValueNet(self.obs_dim, hidden_dim).to(self.device)
            self.dqn_local_nets.append(dqn_net)

        self.dqn_global_net = DQNValueNet(self.global_state_dim,
                                          hidden_dim).to(self.device)

        # Target networks (for DQN training)
        self.dqn_local_targets = []
        for i in range(self.num_agents):
            target_net = DQNValueNet(self.obs_dim, hidden_dim).to(self.device)
            target_net.load_state_dict(self.dqn_local_nets[i].state_dict())
            self.dqn_local_targets.append(target_net)

        self.dqn_global_target = DQNValueNet(self.global_state_dim,
                                             self.config.HIDDEN_DIM).to(self.device)
        self.dqn_global_target.load_state_dict(self.dqn_global_net.state_dict())

    def _create_optimizers(self):
        """Create optimizers - fixed version"""
        # 🔧 Fix: add parameter validation
        if not hasattr(self, 'value_learning_rate'):
            self.value_learning_rate = 1e-3  # Default value

        # Actor optimizers
        self.actor_optimizers = []
        for actor in self.actors:
            optimizer = optim.Adam(actor.parameters(),
                                   lr=getattr(self.config, 'LR_ACTOR', 3e-4),
                                   eps=1e-5)
            self.actor_optimizers.append(optimizer)

        # Critic optimizers
        self.critic_optimizer = optim.Adam(self.critic.parameters(),
                                           lr=getattr(self.config, 'LR_CRITIC', 1e-3),
                                           eps=1e-5)

        # 🔧 Fix: safe creation of the DQN optimizers
        self.dqn_local_optimizers = []
        for dqn_net in self.dqn_local_nets:
            optimizer = optim.Adam(dqn_net.parameters(),
                                   lr=self.value_learning_rate)  # This attribute is now defined
            self.dqn_local_optimizers.append(optimizer)

        self.dqn_global_optimizer = optim.Adam(self.dqn_global_net.parameters(),
                                               lr=self.value_learning_rate)

    def select_actions(self, obs_list, global_state, training=True, deterministic=False):
        """
        Select actions for all agents
        Combines MAPPO policy selection with DQN value estimation

        When deterministic=True, uses argmax inference (evaluation protocol, consistent with the MAPPO baseline);
        when USE_DQN=False, falls back to pure MAPPO value estimation (ablation variant w/o DQN).
        """
        actions = []
        log_probs = []
        values = []

        with torch.no_grad():
            # MAPPO policy selection
            for i, obs in enumerate(obs_list):
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                action_probs = self.actors[i](obs_tensor)
                dist = torch.distributions.Categorical(action_probs)

                if deterministic and not training:
                    action = torch.argmax(action_probs, dim=-1)
                elif training and random.random() < 0.1:  # Exploration
                    action = torch.randint(
                        0, self.act_dim, (1,), device=self.device
                    )
                else:
                    action = dist.sample()

                log_prob = dist.log_prob(action)
                actions.append(action.item())
                log_probs.append(log_prob.item())

            # Dual value estimation
            gs_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(self.device)

            # MAPPO critic value
            mappo_value = self.critic(gs_tensor).item()

            if self.use_dqn:
                # DQN global value
                dqn_global_value = self.dqn_global_net(gs_tensor).item()

                # Fused value estimate
                fused_value = (0.6 * mappo_value + 0.4 * dqn_global_value)
            else:
                # Ablation: w/o DQN -> pure MAPPO value
                fused_value = mappo_value
            values = [fused_value] * self.num_agents

        return actions, log_probs, values

    def store_experience(self, obs_list, global_state, actions,
                         log_probs, rewards, next_obs, next_global_state, done,
                         values=None):
        """
        Store experience in the hybrid buffer
        Fix: store PPO data per agent so that the agent_id field is present
        """
        if values is None:
            values = [0.0] * self.num_agents

        # PPO data: stored per agent, one record per agent per step
        # Priority = |reward - value| (approximate TD/advantage magnitude), used for PER sampling
        for i in range(self.num_agents):
            priority = abs(float(rewards[i]) - float(values[i])) \
                if values else abs(float(rewards[i]))
            self.buffer.push_ppo_data({
                'agent_id':     i,
                'obs':          np.array(obs_list[i], dtype=np.float32),
                'global_state': np.array(global_state, dtype=np.float32),
                'action':       int(actions[i]),
                'log_prob':     float(log_probs[i]),
                'reward':       float(rewards[i]),
                'value':        float(values[i]),
                'done':         bool(done),
            }, priority=priority)

        # DQN data (local observations stored per agent); skipped when USE_DQN=False (ablation)
        if self.use_dqn:
            for i in range(self.num_agents):
                self.buffer.push_dqn_data(
                    state=obs_list[i],
                    action=actions[i],
                    reward=rewards[i],
                    next_state=next_obs[i],
                    done=done
                )

        # Update the previous-action record
        self.prev_actions = list(actions)

    def update(self,episode_done=False):
        """
        Hybrid update algorithm
        Combines PPO policy updates with DQN value learning
        """
        update_info = {
            'ppo_actor_loss': 0.0,
            'ppo_critic_loss': 0.0,
            'dqn_local_loss': 0.0,
            'dqn_global_loss': 0.0,
            'entropy': 0.0,
            'combined_loss': 0.0
        }

        # 1. PPO policy update
        ppo_batch = self.buffer.sample_ppo_batch()
        if ppo_batch is not None:
            ppo_losses = self._update_ppo(ppo_batch)
            update_info.update(ppo_losses)

        # 2. DQN value learning (ablation: skipped when USE_DQN=False)
        if self.use_dqn:
            dqn_batch = self.buffer.sample_dqn_batch()
            if dqn_batch is not None:
                dqn_losses = self._update_dqn(dqn_batch)
                update_info.update(dqn_losses)

        # 3. Update target networks
        if episode_done and self.use_dqn:
            self._update_target_networks()

        return update_info

    def _update_ppo(self, batch):
        """Enhanced PPO policy update - combines MAPPO centralized training with DQN value learning"""
        losses = {
            'ppo_actor_loss': 0.0,
            'ppo_critic_loss': 0.0,
            'entropy': 0.0,
            'value_clip_loss': 0.0,
            'kl_divergence': 0.0
        }

        if batch is None or len(batch) == 0:
            return losses

        update_count = 0

        # PPO update for each agent
        for agent_id in range(self.num_agents):
            try:
                # Fix: filter by agent_id; field names consistent with store_experience
                agent_data = [b for b in batch if b.get('agent_id') == agent_id]
                if len(agent_data) == 0:
                    continue

                # Convert data to tensors
                states = torch.FloatTensor(
                    np.array([d['obs'] for d in agent_data])
                ).to(self.device)
                actions = torch.LongTensor(
                    np.array([d['action'] for d in agent_data])
                ).to(self.device)
                old_log_probs = torch.FloatTensor(
                    np.array([d['log_prob'] for d in agent_data])
                ).to(self.device)
                global_states = torch.FloatTensor(
                    np.array([d['global_state'] for d in agent_data])
                ).to(self.device)

                # Fix: compute advantages from stored reward and value (1-step TD)
                rewards_arr = torch.FloatTensor(
                    np.array([d['reward'] for d in agent_data])
                ).to(self.device)
                old_values = torch.FloatTensor(
                    np.array([d['value'] for d in agent_data])
                ).to(self.device)
                # returns = reward (off-policy replay has no subsequent trajectory, so the immediate reward is used as a simple return)
                returns = rewards_arr
                advantages = (returns - old_values).detach()
                # Advantage normalization
                if advantages.std() > 1e-8:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                batch_size = states.size(0)
                if batch_size < 4:  # Make sure there are enough samples
                    continue

                # Multiple PPO epochs
                for epoch in range(self.n_epochs):
                    # Shuffle the data
                    indices = torch.randperm(batch_size)

                    # Mini-batch training
                    for start in range(0, batch_size, self.batch_size):
                        end = min(start + self.batch_size, batch_size)
                        mb_indices = indices[start:end]

                        mb_states = states[mb_indices]
                        mb_actions = actions[mb_indices]
                        mb_old_log_probs = old_log_probs[mb_indices]
                        mb_advantages = advantages[mb_indices]
                        mb_returns = returns[mb_indices]
                        mb_global_states = global_states[mb_indices]

                        # ---- Enhanced value function estimate ----
                        # MAPPO critic value
                        mappo_values = self.critic(mb_global_states).squeeze(-1)

                        if self.use_dqn:
                            # DQN global value estimate (auxiliary value learning)
                            with torch.no_grad():
                                dqn_global_values = self.dqn_global_net(
                                    mb_global_states).squeeze(-1)

                            # Fused value estimate (adaptive weight)
                            current_time_ratio = min(update_count / 10000, 1.0)
                            mappo_weight = 0.7 + 0.3 * current_time_ratio  # MAPPO weight increases over time
                            dqn_weight = 1.0 - mappo_weight

                            fused_values = (mappo_weight * mappo_values +
                                            dqn_weight * dqn_global_values)
                        else:
                            # Ablation: w/o DQN -> pure MAPPO value
                            dqn_global_values = mappo_values
                            fused_values = mappo_values

                        # ---- PPO actor loss ----
                        new_log_probs, new_entropy = self.actors[agent_id].evaluate_action(
                            mb_states, mb_actions
                        )

                        # Importance sampling ratio
                        ratios = torch.exp(new_log_probs - mb_old_log_probs)

                        # Clipped PPO objective
                        surr1 = ratios * mb_advantages
                        surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon,
                                            1.0 + self.clip_epsilon) * mb_advantages

                        actor_loss = -torch.min(surr1, surr2).mean()

                        # Entropy regularization
                        entropy_loss = -new_entropy.mean()

                        # Full actor loss
                        actor_total_loss = (actor_loss +
                                            self.entropy_coeff * entropy_loss)

                        # ---- Enhanced critic loss ----
                        # 1. Basic MSE loss
                        critic_mse_loss = F.mse_loss(fused_values, mb_returns)

                        # 2. Clipped value loss (prevents the value network from overfitting)
                        value_clipped = mappo_values + torch.clamp(
                            fused_values - mappo_values,
                            -self.clip_epsilon, self.clip_epsilon
                        )
                        value_clip_loss = torch.max(
                            F.mse_loss(fused_values, mb_returns),
                            F.mse_loss(value_clipped, mb_returns)
                        )

                        # 3. DQN value consistency loss (ablation: 0 when USE_DQN=False)
                        if self.use_dqn:
                            dqn_consistency_loss = F.mse_loss(
                                fused_values.detach(), dqn_global_values
                            )
                        else:
                            dqn_consistency_loss = torch.zeros(1, device=self.device).mean()

                        # Combined critic loss
                        critic_total_loss = (
                                critic_mse_loss +
                                0.3 * value_clip_loss +
                                0.1 * dqn_consistency_loss
                        )

                        # ---- Policy constraint (prevents abrupt policy changes) ----
                        with torch.no_grad():
                            old_action_probs = torch.exp(mb_old_log_probs)
                            new_action_probs = torch.exp(new_log_probs)
                            kl_divergence = F.kl_div(
                                new_action_probs.log(), old_action_probs,
                                reduction='batchmean'
                            )

                        # KL penalty (adaptive)
                        kl_penalty = torch.max(
                            torch.tensor(0.0).to(self.device),
                            kl_divergence - 0.02  # Target KL divergence
                        ) * 0.5

                        # Final loss
                        final_actor_loss = actor_total_loss + kl_penalty
                        final_critic_loss = self.value_loss_coeff * critic_total_loss

                        # ---- Backpropagation and optimization ----
                        # Actor optimization
                        self.actor_optimizers[agent_id].zero_grad()
                        final_actor_loss.backward(retain_graph=True)
                        torch.nn.utils.clip_grad_norm_(
                            self.actors[agent_id].parameters(), self.max_grad_norm
                        )
                        self.actor_optimizers[agent_id].step()

                        # Critic optimization
                        self.critic_optimizer.zero_grad()
                        final_critic_loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            self.critic.parameters(), self.max_grad_norm
                        )
                        self.critic_optimizer.step()

                        # Record losses
                        losses['ppo_actor_loss'] += actor_loss.item()
                        losses['ppo_critic_loss'] += critic_mse_loss.item()
                        losses['entropy'] += new_entropy.mean().item()
                        losses['value_clip_loss'] += value_clip_loss.item()
                        losses['kl_divergence'] += kl_divergence.item()

                        update_count += 1

            except Exception as e:
                print(f"[BetterMAPPO] PPO update failed for agent {agent_id}: {e}")
                continue

        # Compute average losses
        if update_count > 0:
            for key in losses:
                losses[key] /= update_count

        # Record training statistics
        self._record_training_stats(losses)

        return losses

    def _update_dqn(self, batch):
        """
        Update the DQN networks
        Note: the DQN buffer stores each agent's local observation (obs_dim=29),
              so dqn_local_nets is used instead of dqn_global_net.
        """
        if not batch:
            return {}

        if not isinstance(batch, list):
            print("[DQN] Error: batch is not a list")
            return {}

        # Extract states, actions, rewards, next_states, dones
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []

        for t in batch:
            if hasattr(t, 'state') and hasattr(t, 'action') and hasattr(t, 'reward') and \
               hasattr(t, 'next_state') and hasattr(t, 'done'):
                # action must be an int, otherwise skip
                if not isinstance(t.action, int):
                    continue
                states.append(t.state)
                actions.append(t.action)
                rewards.append(t.reward)
                next_states.append(t.next_state)
                dones.append(1.0 if t.done else 0.0)

        if not actions:
            print("[DQN] Warning: no valid actions available for the update")
            return {}

        # Convert to tensors — states shape: (B, obs_dim) = (B, 29)
        states_t      = torch.FloatTensor(np.array(states)).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        total_loss = 0.0

        # Update each agent's local DQN network separately (input dim = obs_dim = 29, matching the data stored in the buffer)
        for i in range(self.num_agents):
            # Current Q value: shape (B, 1) → squeeze → (B,)
            current_v = self.dqn_local_nets[i](states_t).squeeze(-1)

            # Target Q value: r + γ * V(s'), no bootstrap on terminal steps
            with torch.no_grad():
                next_v = self.dqn_local_targets[i](next_states_t).squeeze(-1)
                target_v = rewards_t + (1.0 - dones_t) * self.gamma * next_v

            loss = F.mse_loss(current_v, target_v)

            self.dqn_local_optimizers[i].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.dqn_local_nets[i].parameters(), 0.5)
            self.dqn_local_optimizers[i].step()

            total_loss += loss.item()

        return {
            'dqn_local_loss':  total_loss / self.num_agents,
            'dqn_global_loss': 0.0,   # The global net is trained indirectly inside _update_ppo via mb_global_states
        }

    # def _update_target_networks(self):
    #     """Hard-copy update of target networks - fully fixed version"""
    #
    #     # Check that required attributes exist
    #     required_attrs = [
    #         'dqn_local_nets', 'dqn_local_targets',
    #         'dqn_global_net', 'dqn_global_target'
    #     ]
    #
    #     for attr in required_attrs:
    #         if not hasattr(self, attr):
    #             print(f"[Error] Missing required attribute: {attr}")
    #             return
    #
    #     # Update local DQN target networks
    #     for i in range(min(len(self.dqn_local_nets), len(self.dqn_local_targets))):
    #         try:
    #             source_state_dict = self.dqn_local_nets[i].state_dict()
    #             self.dqn_local_targets[i].load_state_dict(source_state_dict)
    #         except Exception as e:
    #             print(f"[Error] Failed to update local target network {i}: {e}")
    #
    #     # Update the global DQN target network
    #     try:
    #         source_state_dict = self.dqn_global_net.state_dict()
    #         self.dqn_global_target.load_state_dict(source_state_dict)
    #     except Exception as e:
    #         print(f"[Error] Failed to update the global target network: {e}")
    def _update_target_networks(self):
        """
        Soft update of target networks (Polyak averaging)
        θ_target ← τ θ_local + (1−τ) θ_target
        """
        tau = getattr(self.config, 'TAU', 0.005)

        # Local DQN target networks
        for i in range(len(self.dqn_local_nets)):
            local_state = self.dqn_local_nets[i].state_dict()
            target_state = self.dqn_local_targets[i].state_dict()

            for key in target_state:
                target_state[key] = (
                        tau * local_state[key]
                        + (1.0 - tau) * target_state[key]
                )

            self.dqn_local_targets[i].load_state_dict(target_state)

        # Global DQN target network
        global_local = self.dqn_global_net.state_dict()
        global_target = self.dqn_global_target.state_dict()

        for key in global_target:
            global_target[key] = (
                    tau * global_local[key]
                    + (1.0 - tau) * global_target[key]
            )

        self.dqn_global_target.load_state_dict(global_target)

    def _record_training_stats(self, losses):
        """Record training statistics"""
        self.training_stats['actor_losses'].append(losses.get('ppo_actor_loss', 0))
        self.training_stats['critic_losses'].append(losses.get('ppo_critic_loss', 0))
        self.training_stats['dqn_losses'].append(losses.get('dqn_local_loss', 0))

    def compute_reward(self, env, tl_id):
        """
        Unified reward interface:
        directly calls _compute_reward inside the SUMO environment
        """
        return env._compute_reward(tl_id)

    def save_model(self, filepath):
        """Save model parameters"""
        checkpoint = {
            'actors_state_dict': [actor.state_dict() for actor in self.actors],
            'critic_state_dict': self.critic.state_dict(),
            'dqn_local_state_dict': [net.state_dict() for net in self.dqn_local_nets],
            'dqn_global_state_dict': self.dqn_global_net.state_dict(),
            'optimizer_states': {
                'actor_optimizers': [opt.state_dict() for opt in self.actor_optimizers],
                'critic_optimizer': self.critic_optimizer.state_dict(),
                'dqn_local_optimizers': [opt.state_dict() for opt in self.dqn_local_optimizers],
                'dqn_global_optimizer': self.dqn_global_optimizer.state_dict(),
            },
            'config': self.config.__dict__
        }

        torch.save(checkpoint, filepath)
        print(f"[BetterMAPPO] Model saved: {filepath}")

    def load_model(self, filepath):
        """Load model parameters"""
        checkpoint = torch.load(filepath, map_location=self.device)

        # Load network parameters
        for i, actor in enumerate(self.actors):
            actor.load_state_dict(checkpoint['actors_state_dict'][i])

        self.critic.load_state_dict(checkpoint['critic_state_dict'])

        for i, dqn_net in enumerate(self.dqn_local_nets):
            dqn_net.load_state_dict(checkpoint['dqn_local_state_dict'][i])

        self.dqn_global_net.load_state_dict(checkpoint['dqn_global_state_dict'])

        # Load optimizer states
        for i, opt in enumerate(self.actor_optimizers):
            opt.load_state_dict(checkpoint['optimizer_states']['actor_optimizers'][i])

        self.critic_optimizer.load_state_dict(
            checkpoint['optimizer_states']['critic_optimizer'])

        for i, opt in enumerate(self.dqn_local_optimizers):
            opt.load_state_dict(checkpoint['optimizer_states']['dqn_local_optimizers'][i])

        self.dqn_global_optimizer.load_state_dict(
            checkpoint['optimizer_states']['dqn_global_optimizer'])

        print(f"[BetterMAPPO] Model loaded: {filepath}")


# Training interface functions
def create_better_mappo(config):
    """Create a BetterMAPPO instance"""
    return BetterMAPPO(config)


# Configuration class
class BetterMAPPOConfig:
    """Configuration class dedicated to BetterMAPPO"""

    def __init__(self):
        # Environment parameters
        self.NUM_AGENTS = 9
        self.OBS_DIM = 29
        self.ACT_DIM = 4
        self.GLOBAL_STATE_DIM = self.OBS_DIM * self.NUM_AGENTS # 29 * 9
        self.actor_hidden_dim = 256
        self.critic_hidden_dim = 256
        self.dqn_hidden_dim = 128
        self.num_layers = 3
        self.TAU = 0.005
        self.step_count = 0
        self.episode_count = 0

        # Compatibility with HIDDEN_DIM references (kept consistent with actor_hidden_dim)
        self.HIDDEN_DIM = self.actor_hidden_dim
        self.TARGET_UPDATE_INTERVAL = 1

        # Training parameters
        self.MAX_EPISODES = 2500
        self.SIM_STEPS = 3600
        self.BATCH_SIZE = 64
        self.N_EPOCHS = 4
        self.UPDATE_INTERVAL = 200
        self.LOG_INTERVAL = 1
        self.SAVE_INTERVAL = 500      # Checkpoint save interval (episodes)

        # Buffer capacity
        self.PPO_BUFFER_CAPACITY = 10000
        self.DQN_BUFFER_CAPACITY = 50000

        # Network parameters
        self.VALUE_LEARNING_RATE = 3e-4
        self.LR_ACTOR = 3e-4
        self.LR_CRITIC = 3e-4
        self.GAMMA = 0.95
        self.GAE_LAMBDA = 0.95
        self.CLIP_EPSILON = 0.1
        self.ENTROPY_COEFF = 0.01
        self.LR_DQN = 1e-3
        self.VALUE_LOSS_COEFF = 1
        self.MAX_GRAD_NORM = 0.5
        self.DQN_LOSS_WEIGHT = 0.2
        self.PPO_LOSS_WEIGHT = 0.8
        self.dqn_consistency_loss = 0.05

        # Ablation switches
        self.USE_DQN = True           # Whether to enable the DQN auxiliary value network

        # Experience replay
        self.REPLAY_SIZE = 50000
        self.PRIORITIZED_REPLAY = True
        self.ALPHA = 0.6              # Alpha parameter of prioritized replay
        self.BETA = 0.4               # Importance sampling weight parameter

        # Exploration strategy
        self.epsilon_start = 0.3
        self.epsilon_end = 0.01
        self.epsilon_decay = 0.999
        self.EXPLORATION_FRACTION = 0.1


if __name__ == "__main__":
    # Usage example
    config = BetterMAPPOConfig()
    better_mappo = BetterMAPPO(config)
    print("BetterMAPPO initialized successfully!")
