"""
=============================================================================
mappo.py — Core MAPPO (Multi-Agent Proximal Policy Optimization) algorithm
=============================================================================

Algorithm flow:
    1. Collect trajectories: each agent collects data with its own actor
    2. Compute GAE: estimate advantages with the centralized critic
    3. PPO update: update the actor with the clipped objective and the critic with MSE loss
    4. All agents share the same critic (parameter sharing)

Key formulas:
    Actor Loss:  L_clip = min(r(θ)A, clip(r(θ), 1-ε, 1+ε)A) - c_ent * H(π)
    Critic Loss: L_value = (V(s) - G_t)²
    r(θ) = π_new(a|o) / π_old(a|o)  (importance sampling ratio)

References:
    Yu et al., "The Surprising Effectiveness of PPO in Cooperative
    Multi-Agent Games", NeurIPS 2022.
"""

import os
import torch
import torch.nn as nn
import numpy as np

from algo.network import Actor, Critic
from algo.buffer import RolloutBuffer


class MAPPO:
    """
    Main MAPPO algorithm class

    Args:
        num_agents:       number of agents
        obs_dim:          per-agent observation dimension
        act_dim:          action dimension
        global_state_dim: global state dimension
        lr_actor:         actor learning rate
        lr_critic:        critic learning rate
        gamma:            discount factor
        gae_lambda:       GAE λ parameter
        clip_epsilon:     PPO clipping range
        entropy_coeff:    entropy regularization coefficient
        value_loss_coeff: value loss coefficient
        max_grad_norm:    gradient clipping norm
        n_epochs:         number of epochs per update
        batch_size:       mini-batch size
        hidden_dim:       hidden layer dimension
        num_layers:       number of hidden layers
        device:           compute device (cpu/cuda)
    """

    def __init__(
        self,
        num_agents,
        obs_dim,
        act_dim,
        global_state_dim,
        lr_actor=3e-4,
        lr_critic=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coeff=0.01,
        value_loss_coeff=0.5,
        max_grad_norm=0.5,
        n_epochs=10,
        batch_size=64,
        hidden_dim=128,
        num_layers=2,
        share_actor=False,
        normalize_advantage=True,
        device=None,
    ):
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.global_state_dim = global_state_dim
        self.clip_epsilon = clip_epsilon
        self.entropy_coeff = entropy_coeff
        self.value_loss_coeff = value_loss_coeff
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.share_actor = share_actor
        self.normalize_advantage = normalize_advantage

        # ---- Device ----
        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        print(f"[MAPPO] Using device: {self.device}")

        # ---- Create networks ----
        # Each agent has its own actor (parameters not shared, allowing heterogeneous policies)
        self.actors = []
        self.actor_optimizers = []

        if self.share_actor:
            shared_actor = Actor(obs_dim, act_dim, hidden_dim, num_layers).to(self.device)
            shared_optimizer = torch.optim.Adam(shared_actor.parameters(), lr=lr_actor, eps=1e-5)
            self.actors = [shared_actor for _ in range(num_agents)]
            self.actor_optimizers = [shared_optimizer for _ in range(num_agents)]
            print("[MAPPO] Actor parameter sharing: enabled")
        else:
            for i in range(num_agents):
                actor = Actor(obs_dim, act_dim, hidden_dim, num_layers).to(self.device)
                optimizer = torch.optim.Adam(actor.parameters(), lr=lr_actor, eps=1e-5)
                self.actors.append(actor)
                self.actor_optimizers.append(optimizer)

        # Shared critic (centralized training)
        self.critic = Critic(global_state_dim, hidden_dim, num_layers).to(self.device)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=lr_critic, eps=1e-5
        )

        # ---- Experience buffer ----
        self.buffer = RolloutBuffer(
            num_agents, obs_dim, global_state_dim, gamma, gae_lambda
        )

        print(f"[MAPPO] Initialized: {num_agents} agents, "
              f"obs={obs_dim}, act={act_dim}, global_state={global_state_dim}")

    # ================================================================
    #                       Action selection
    # ================================================================

    @torch.no_grad()
    def select_actions(self, obs_list, global_state, deterministic=False):
        """
        Select actions for all agents

        Args:
            obs_list:      list of np.array, local observation of each agent
            global_state:  np.array, global state
            deterministic: whether to select greedily

        Returns:
            actions:   list of int, action of each agent
            log_probs: list of float, log probability of each action
            values:    list of float, critic value estimates
        """
        actions = []
        log_probs = []

        # ---- Actor: each agent decides independently ----
        for i in range(self.num_agents):
            obs_tensor = torch.FloatTensor(obs_list[i]).unsqueeze(0).to(self.device)
            action, log_prob, _ = self.actors[i].get_action(
                obs_tensor, deterministic=deterministic
            )
            actions.append(action.item())
            log_probs.append(log_prob.item())

        # ---- Critic: centralized value estimate ----
        gs_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(self.device)
        value = self.critic(gs_tensor)
        value = value.item()
        values = [value] * self.num_agents  # Shared critic, all agents have the same value

        return actions, log_probs, values

    # ================================================================
    #                       Store experience
    # ================================================================

    def store_transition(self, obs_list, global_state, actions,
                         log_probs, rewards, done, values):
        """
        Store one transition in the buffer

        Args:
            obs_list:     list of np.array
            global_state: np.array
            actions:      list of int
            log_probs:    list of float
            rewards:      list of float
            done:         bool
            values:       list of float
        """
        for i in range(self.num_agents):
            self.buffer.store(
                agent_id=i,
                obs=obs_list[i],
                global_state=global_state,
                action=actions[i],
                log_prob=log_probs[i],
                reward=rewards[i],
                done=done,
                value=values[i],
            )

    # ================================================================
    #                       Policy update
    # ================================================================

    def update(self, last_obs_list=None, last_global_state=None):
        """
        MAPPO policy update

        Flow:
            1. Compute the final state value (bootstrap)
            2. Compute advantages and returns with GAE
            3. Multi-epoch mini-batch PPO updates

        Args:
            last_obs_list:     final observations (for bootstrap)
            last_global_state: final global state

        Returns:
            update_info: dict, containing losses and statistics
        """
        """Update the policy - fixed multi-agent training"""

        # ---- 1) Compute the final value (for GAE bootstrap) ----
        with torch.no_grad():
            if last_global_state is not None:
                gs_tensor = torch.FloatTensor(last_global_state).unsqueeze(0).to(self.device)
                last_value = self.critic(gs_tensor).item()
            else:
                last_value = 0.0
        last_values = [last_value] * self.num_agents

        # ---- 2) Compute GAE ----
        all_data = self.buffer.compute_gae(last_values)

        if not all_data["obs"]:
            self.buffer.clear()
            return {"actor_loss": 0, "critic_loss": 0, "entropy": 0}

        # ---- 3) PPO update ----
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        update_count = 0

        for epoch in range(self.n_epochs):
            for agent_id in range(self.num_agents):
                if agent_id >= len(all_data["obs"]):
                    continue

                obs_batch = torch.FloatTensor(np.array(all_data["obs"][agent_id])).to(self.device)
                gs_batch = torch.FloatTensor(np.array(all_data["global_states"][agent_id])).to(self.device)
                act_batch = torch.LongTensor(np.array(all_data["actions"][agent_id])).to(self.device)
                old_logp_batch = torch.FloatTensor(np.array(all_data["old_log_probs"][agent_id])).to(self.device)
                returns_batch = torch.FloatTensor(np.array(all_data["returns"][agent_id])).to(self.device)
                adv_batch = torch.FloatTensor(np.array(all_data["advantages"][agent_id])).to(self.device)
                if self.normalize_advantage and adv_batch.numel() > 1:
                    adv_batch = (adv_batch - adv_batch.mean()) / (adv_batch.std(unbiased=False) + 1e-8)

                T = obs_batch.shape[0]

                # Mini-batch training
                indices = np.arange(T)
                np.random.shuffle(indices)

                for start in range(0, T, self.batch_size):
                    end = min(start + self.batch_size, T)
                    mb_idx = indices[start:end]

                    mb_obs = obs_batch[mb_idx]
                    mb_gs = gs_batch[mb_idx]
                    mb_act = act_batch[mb_idx]
                    mb_old_logp = old_logp_batch[mb_idx]
                    mb_returns = returns_batch[mb_idx]
                    mb_adv = adv_batch[mb_idx]

                    # ---- Actor Loss ----
                    new_log_prob, entropy = self.actors[agent_id].evaluate_action(
                        mb_obs, mb_act
                    )

                    # Importance sampling ratio
                    ratio = torch.exp(new_log_prob - mb_old_logp)

                    # PPO clipped objective
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(
                        ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                    ) * mb_adv

                    actor_loss = -torch.min(surr1, surr2).mean()
                    entropy_loss = -entropy.mean()

                    # Total actor loss = policy loss + entropy penalty
                    actor_total_loss = actor_loss + self.entropy_coeff * entropy_loss

                    # Update the actor
                    self.actor_optimizers[agent_id].zero_grad()
                    actor_total_loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.actors[agent_id].parameters(), self.max_grad_norm
                    )
                    self.actor_optimizers[agent_id].step()

                    # ---- Critic Loss ----
                    new_value = self.critic(mb_gs).squeeze(-1)
                    critic_loss = nn.MSELoss()(new_value, mb_returns)

                    # Update the critic
                    self.critic_optimizer.zero_grad()
                    (self.value_loss_coeff * critic_loss).backward()
                    nn.utils.clip_grad_norm_(
                        self.critic.parameters(), self.max_grad_norm
                    )
                    self.critic_optimizer.step()

                    # Record statistics
                    total_actor_loss += actor_loss.item()
                    total_critic_loss += critic_loss.item()
                    total_entropy += entropy.mean().item()
                    update_count += 1

        # ---- Clear the buffer ----
        self.buffer.clear()

        # ---- Return statistics ----
        n = max(update_count, 1)
        return {
            "actor_loss": total_actor_loss / n,
            "critic_loss": total_critic_loss / n,
            "entropy": total_entropy / n,
        }

    # ================================================================
    #                       Model save/load
    # ================================================================


    def load_state_dict(self, checkpoint):
        if "critic_state_dict" in checkpoint:
            self.critic.load_state_dict(checkpoint["critic_state_dict"])
        for i in range(self.num_agents):
            key = f"actor_{i}_state_dict"
            if key in checkpoint:
                self.actors[i].load_state_dict(checkpoint[key])
        return self

    def save(self, path):
        """Save all network parameters"""
        os.makedirs(os.path.dirname(path), exist_ok=True)

        checkpoint = {
            "critic_state_dict": self.critic.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

        for i in range(self.num_agents):
            checkpoint[f"actor_{i}_state_dict"] = self.actors[i].state_dict()
            checkpoint[f"actor_{i}_optimizer"] = self.actor_optimizers[i].state_dict()

        torch.save(checkpoint, path)
        print(f"[MAPPO] Model saved to: {path}")

    def load(self, path):
        """Load network parameters"""
        checkpoint = torch.load(path, map_location=self.device)

        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])

        for i in range(self.num_agents):
            key = f"actor_{i}_state_dict"
            if key in checkpoint:
                self.actors[i].load_state_dict(checkpoint[key])
                self.actor_optimizers[i].load_state_dict(
                    checkpoint[f"actor_{i}_optimizer"]
                )

        print(f"[MAPPO] Model loaded: {path}")
