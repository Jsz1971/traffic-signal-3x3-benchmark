"""
=============================================================================
ippo.py — Independent PPO implementation (multi-agent fixed version)
=============================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from algo.buffer import RolloutBuffer


# Network definitions reused directly from the original implementation
class Actor(nn.Module):
    """Actor network (policy network)"""

    def __init__(self, obs_dim, act_dim, hidden_dim=128, num_layers=2):
        super().__init__()
        layers = []
        input_dim = obs_dim

        for i in range(num_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        self.feature_net = nn.Sequential(*layers)
        self.action_head = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs):
        features = self.feature_net(obs)
        logits = self.action_head(features)
        action_probs = torch.softmax(logits, dim=-1)
        return action_probs

    def evaluate_action(self, obs, action):
        """Evaluate probabilities of given actions (adds the previously missing method)"""
        action_probs = self.forward(obs)
        dist = torch.distributions.Categorical(action_probs)

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return log_prob, entropy


class Critic(nn.Module):
    """Critic network (value network)"""

    def __init__(self, obs_dim, hidden_dim=128, num_layers=2):
        super().__init__()
        layers = []
        input_dim = obs_dim

        for i in range(num_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        self.feature_net = nn.Sequential(*layers)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs):
        features = self.feature_net(obs)
        value = self.value_head(features)
        return value


class PPONetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=128):
        super().__init__()
        self.actor = Actor(obs_dim, act_dim, hidden_dim)
        self.critic = Critic(obs_dim, hidden_dim)

    def forward(self, x):
        action_probs = self.actor(x)
        value = self.critic(x)
        return action_probs, value

class IPPO:
    def __init__(self, num_agents, obs_dim, act_dim, global_state_dim,
                 lr_actor=1e-4, lr_critic=5e-4, gamma=0.94, gae_lambda=0.90,
                 clip_epsilon=0.15, entropy_coeff=0.02, value_loss_coeff=0.5,
                 batch_size=32,  max_grad_norm=0.5,n_epochs=10, hidden_dim=256, device=None):

        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.corrected_global_state_dim = global_state_dim
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.agents = []  # Or another suitable data structure
        self.actor_nets = nn.ModuleList()  # Separate actor network for each agent
        self.actor_optimizers = []
        self.max_grad_norm = max_grad_norm

        print(f"[IPPO] Initializing {num_agents} agents, observation dim: {obs_dim}, action dim: {act_dim}")

        # 🔧 Key fix: correctly initialize all actor networks
        self.actors = nn.ModuleList([
            Actor(obs_dim, act_dim, hidden_dim).to(self.device)
            for _ in range(num_agents)
        ])

        # Critic network - IPPO uses local observations, not the global state
        # Note: global_state_dim (261) is only for MAPPO; IPPO should use obs_dim (29)
        self.critic = Critic(obs_dim, hidden_dim).to(self.device)

        # Validate initialization
        if len(self.actors) != num_agents:
            raise ValueError(f"Actor network initialization failed: expected {num_agents}, got {len(self.actors)}")

        print(f"[IPPO] Successfully initialized {len(self.actors)} actor networks")

        # Optimizer
        self.actor_optimizers = [
            optim.Adam(actor.parameters(), lr=lr_actor)
            for actor in self.actors
        ]
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # Experience buffer
        self.buffer = RolloutBuffer(num_agents, obs_dim, global_state_dim, gamma, gae_lambda)

        # Hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coeff = entropy_coeff
        self.value_loss_coeff = value_loss_coeff
        self.batch_size = batch_size
        self.n_epochs = n_epochs

        # Training statistics
        self.losses = []


    def select_actions(self, obs_list, global_state=None):
        """
        Select actions for all agents - fixed return format
        """
        actions = []
        log_probs = []
        values = []

        for i, obs in enumerate(obs_list):
            try:
                # Make sure the observation data format is correct
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

                # Actor network selects the action
                action_probs = self.actors[i](obs_tensor)
                dist = torch.distributions.Categorical(action_probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)

                # Critic network evaluates state value - IPPO always uses local observations
                value = self.critic(obs_tensor).squeeze(-1)

                actions.append(action.item())
                log_probs.append(log_prob.item())
                values.append(value.item())

            except Exception as e:
                print(f"[IPPO] Action selection failed for agent {i}: {e}")
                # Return a random action as a fallback
                actions.append(np.random.randint(self.act_dim))
                log_probs.append(0.0)
                values.append(0.0)

        # 🔧 Fix: make sure three values are returned
        return actions, log_probs, values

    def store_transition(self, obs_list, global_state, actions, log_probs, rewards, done, values):
        """Store experience in the buffer - fixed multi-agent support"""
        stored_count = 0

        # 🔧 Fix: make sure the global state dimension is correct
        if len(global_state) != self.corrected_global_state_dim:
            # Adjust the global state dimension automatically
            if len(global_state) < self.corrected_global_state_dim:
                global_state = np.pad(global_state, (0, self.corrected_global_state_dim - len(global_state)))
            else:
                global_state = global_state[:self.corrected_global_state_dim]

        for i in range(self.num_agents):
            try:
                if i < len(obs_list) and i < len(actions) and i < len(rewards):
                    success = self.buffer.store(
                        agent_id=i,
                        obs=obs_list[i],
                        global_state=global_state,
                        action=actions[i],
                        log_prob=log_probs[i] if i < len(log_probs) else 0.0,
                        reward=rewards[i],
                        done=done,
                        value=values[i] if i < len(values) else 0.0
                    )
                    if success:
                        stored_count += 1
                else:
                    print(f"[IPPO] Warning: data index out of range for agent {i}")
            except Exception as e:
                print(f"[IPPO] Failed to store experience for agent {i}: {e}")

        return stored_count

    def update(self, last_values=None):
        """Update the policy - fixed multi-agent training"""
        if last_values is None:
            last_values = [0.0] * self.num_agents

        # 🔧 Fix: check whether the buffer has enough data
        if len(self.buffer) == 0:
            print("[IPPO] Warning: buffer is empty, skipping update")
            return None

        # Compute GAE
        batch_data = self.buffer.compute_gae(last_values)

        update_info = {
            'actor_loss': 0.0,
            'critic_loss': 0.0,
            'entropy': 0.0
        }

        valid_updates = 0

        # Update the networks of each agent
        for i in range(self.num_agents):
            try:
                # Check whether the agent has data
                if len(batch_data['obs'][i]) == 0:
                    continue

                agent_loss = self._update_agent(i, batch_data)
                if agent_loss is not None:
                    update_info['actor_loss'] += agent_loss.get('actor_loss', 0)
                    update_info['critic_loss'] += agent_loss.get('critic_loss', 0)
                    update_info['entropy'] += agent_loss.get('entropy', 0)
                    valid_updates += 1

            except Exception as e:
                print(f"[IPPO] Update failed for agent {i}: {e}")
                continue

        # Compute average losses
        if valid_updates > 0:
            update_info['actor_loss'] /= valid_updates
            update_info['critic_loss'] /= valid_updates
            update_info['entropy'] /= valid_updates

        # Clear the buffer
        self.buffer.clear()

        return update_info

    def _update_agent(self, agent_id, batch_data):
        """Update a single agent's networks - fixed version"""
        try:
            # 🔧 Fix: make sure the data is a sequence, not a scalar
            obs_data = batch_data['obs'][agent_id]
            actions_data = batch_data['actions'][agent_id]
            old_log_probs_data = batch_data['old_log_probs'][agent_id]
            returns_data = batch_data['returns'][agent_id]
            advantages_data = batch_data['advantages'][agent_id]

            # Check the data dimension to make sure it is a sequence
            if isinstance(obs_data, (int, float)):
                # If it is a scalar, convert it to a 1-D sequence
                obs_data = [obs_data]
            if isinstance(actions_data, (int, float)):
                actions_data = [actions_data]
            if isinstance(old_log_probs_data, (int, float)):
                old_log_probs_data = [old_log_probs_data]
            if isinstance(returns_data, (int, float)):
                returns_data = [returns_data]
            if isinstance(advantages_data, (int, float)):
                advantages_data = [advantages_data]

            # Convert to tensors
            obs = torch.FloatTensor(np.array(obs_data, dtype=np.float32)).to(self.device)
            actions = torch.LongTensor(np.array(actions_data, dtype=np.int64)).to(self.device)
            old_log_probs = torch.FloatTensor(np.array(old_log_probs_data, dtype=np.float32)).to(self.device)
            returns = torch.FloatTensor(np.array(returns_data, dtype=np.float32)).to(self.device)
            advantages = torch.FloatTensor(np.array(advantages_data, dtype=np.float32)).to(self.device)

            # Make sure tensor dimensions are correct
            if obs.dim() == 1:
                obs = obs.unsqueeze(0)  # Add a batch dimension
            if actions.dim() == 0:
                actions = actions.unsqueeze(0)
            if old_log_probs.dim() == 0:
                old_log_probs = old_log_probs.unsqueeze(0)
            if returns.dim() == 0:
                returns = returns.unsqueeze(0)
            if advantages.dim() == 0:
                advantages = advantages.unsqueeze(0)

            T = obs.shape[0]
            if T == 0:
                print(f"[IPPO] Agent {agent_id} has no valid data, skipping update")
                return None

            # Mini-batch training
            indices = np.arange(T)
            np.random.shuffle(indices)

            total_actor_loss = 0.0
            total_critic_loss = 0.0
            total_entropy = 0.0
            update_count = 0

            for start in range(0, T, self.batch_size):
                end = min(start + self.batch_size, T)
                if start >= end:  # Guard against empty batches
                    continue

                mb_idx = indices[start:end]

                mb_obs = obs[mb_idx]
                mb_actions = actions[mb_idx]
                mb_old_logp = old_log_probs[mb_idx]
                mb_returns = returns[mb_idx]
                mb_adv = advantages[mb_idx]

                # ---- Actor Loss ----
                new_log_prob, entropy = self.actors[agent_id].evaluate_action(mb_obs, mb_actions)

                # Importance sampling ratio
                ratio = torch.exp(new_log_prob - mb_old_logp)

                # PPO clipped objective
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * mb_adv

                actor_loss = -torch.min(surr1, surr2).mean()
                entropy_loss = -entropy.mean()

                # Total actor loss = policy loss + entropy penalty
                actor_total_loss = actor_loss + self.entropy_coeff * entropy_loss

                # Update the actor
                self.actor_optimizers[agent_id].zero_grad()
                actor_total_loss.backward()
                nn.utils.clip_grad_norm_(self.actors[agent_id].parameters(), self.max_grad_norm)
                self.actor_optimizers[agent_id].step()

                # ---- Critic Loss ---- 
                # IPPO always uses the local observations mb_obs and does not depend on global_states
                new_value = self.critic(mb_obs).squeeze(-1)
                critic_loss = nn.MSELoss()(new_value, mb_returns)

                # Update the critic
                self.critic_optimizer.zero_grad()
                (self.value_loss_coeff * critic_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                # Record statistics
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                update_count += 1

            if update_count == 0:
                return None

            return {
                'actor_loss': total_actor_loss / update_count,
                'critic_loss': total_critic_loss / update_count,
                'entropy': total_entropy / update_count
            }

        except Exception as e:
            print(f"[IPPO] Network update failed for agent {agent_id}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def get_training_info(self):
        """Get training statistics"""
        buffer_stats = self.buffer.get_agent_data_stats()
        return {
            'buffer_stats': buffer_stats,
            'total_experience': len(self.buffer)
        }