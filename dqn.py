"""
=============================================================================
dqn.py — Deep Q-Network implementation (multi-agent traffic signal control)
=============================================================================

DQN adaptation based on the MAPPO project architecture:

Core design:
1. An independent DQN agent for each intersection
2. Centralized experience replay buffer
3. Fixed target networks for training stability
4. ε-greedy exploration

Characteristics:
- Input: local observation (29-dim)
- Output: Q values for 4 actions (corresponding to 4 signal phases)
- Uses Double DQN and Dueling Network architectures

References:
    Mnih et al., "Human-level control through deep reinforcement learning", Nature 2015
    Wang et al., "Dueling Network Architectures for Deep Reinforcement Learning", ICML 2016
"""

"""
=============================================================================
dqn.py — Deep Q-Network implementation (multi-agent traffic signal control)
=============================================================================
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque, namedtuple
import torch.nn.functional as F

# Experience tuple definition
Transition = namedtuple('Transition',
                        ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Experience replay buffer (centralized)
    """

    def __init__(self, capacity=10000, batch_size=64):
        self.capacity = capacity
        self.batch_size = batch_size
        self.buffer = deque(maxlen=capacity)
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        """Store an experience"""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = Transition(state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self):
        """Randomly sample a batch"""
        if len(self.buffer) < self.batch_size:
            return None

        batch = random.sample(self.buffer, self.batch_size)
        batch = Transition(*zip(*batch))

        state_batch = torch.FloatTensor(np.array(batch.state))
        action_batch = torch.LongTensor(batch.action).unsqueeze(1)
        reward_batch = torch.FloatTensor(batch.reward)
        next_state_batch = torch.FloatTensor(np.array(batch.next_state))
        done_batch = torch.BoolTensor(batch.done)

        return state_batch, action_batch, reward_batch, next_state_batch, done_batch

    def __len__(self):
        return len(self.buffer)


class DuelingDQN(nn.Module):
    """
    Dueling DQN network architecture
    """

    def __init__(self, input_dim=29, output_dim=4, hidden_dim=128):
        super(DuelingDQN, self).__init__()

        # Feature extraction layers
        self.feature = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        # Value stream (state value)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Advantage stream (action advantages)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Orthogonal initialization"""
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        """Forward pass"""
        features = self.feature(x)

        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Dueling architecture: Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values


class DQNAgent:
    """
    DQN agent (single intersection)
    """

    def __init__(self, agent_id, state_dim=29, action_dim=4, lr=3e-4,
                 gamma=0.95, epsilon_start=1.0, epsilon_end=0.05,
                 epsilon_decay=0.998, buffer_size=50000, batch_size=128,
                 target_update=200, hidden_dim=256, device=None):

        self.agent_id = agent_id
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Step counter
        self.step_count = 0

        # Q network and target network
        self.policy_net = DuelingDQN(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = DuelingDQN(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr, eps=1e-5)

        # Experience replay buffer
        self.memory = ReplayBuffer(buffer_size, batch_size)

        # Training statistics
        self.losses = []
        self.q_values = []

    def select_action(self, state, training=True):
        """
        Select an action (ε-greedy policy)
        """
        if training and random.random() < self.epsilon:
            # Explore: choose a random action
            action = random.randrange(self.action_dim)
        else:
            # Exploit: choose the action with the highest Q value
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.policy_net(state_tensor)
                action = q_values.max(1)[1].item()

        return action

    def store_experience(self, state, action, reward, next_state, done):
        """Store an experience in the replay buffer"""
        self.memory.push(state, action, reward, next_state, done)

    def update(self):
        """Update the Q network"""
        if len(self.memory) < self.batch_size:
            return None

        # Sample a batch of experiences
        samples = self.memory.sample()
        if samples is None:
            return None

        states, actions, rewards, next_states, dones = samples
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Compute current Q values
        current_q_values = self.policy_net(states).gather(1, actions)

        # Compute target Q values (Double DQN)
        with torch.no_grad():
            # Select actions with the policy network
            next_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
            # Evaluate Q values with the target network
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            target_q_values = rewards.unsqueeze(1) + (self.gamma * next_q_values * ~dones.unsqueeze(1))

        # Compute the Huber loss
        loss = F.smooth_l1_loss(current_q_values, target_q_values)

        # Optimize the network
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
        self.optimizer.step()

        # Update the target network
        self.step_count += 1
        if self.step_count % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Record statistics
        loss_value = loss.item()
        self.losses.append(loss_value)
        self.q_values.append(current_q_values.mean().item())

        return loss_value

    def update_epsilon(self):
        """Decay the exploration rate"""
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.epsilon_decay

    def get_training_info(self):
        """Get training statistics"""
        if not self.losses:
            return {"loss": 0, "q_value": 0, "epsilon": self.epsilon}

        return {
            "loss": np.mean(self.losses[-100:]) if len(self.losses) >= 100 else np.mean(self.losses),
            "q_value": np.mean(self.q_values[-100:]) if len(self.q_values) >= 100 else np.mean(self.q_values),
            "epsilon": self.epsilon
        }

    def save(self, filepath):
        """Save model parameters"""
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count
        }, filepath)

    def load(self, filepath):
        """Load model parameters"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_start)
        self.step_count = checkpoint.get('step_count', 0)


class MultiAgentDQN:
    """
    Multi-agent DQN controller (4 intersections)
    """

    def __init__(self, num_agents=4, state_dim=29, action_dim=4, **kwargs):
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Create multiple DQN agents
        self.agents = []
        for i in range(num_agents):
            agent = DQNAgent(
                agent_id=i,
                state_dim=state_dim,
                action_dim=action_dim,
                **kwargs
            )
            self.agents.append(agent)

        # Training statistics
        self.episode_rewards = []

        print(f"[MultiAgentDQN] Initialized: {num_agents} agents")
        print(f"[MultiAgentDQN] State dim: {state_dim}, action dim: {action_dim}")

    def select_actions(self, states, training=True):
        """Select actions for all agents"""
        actions = []
        for i, state in enumerate(states):
            action = self.agents[i].select_action(state, training)
            actions.append(action)
        return actions

    def store_experiences(self, experiences):
        """
        Store experiences for all agents
        """
        for i, (state, action, reward, next_state, done) in enumerate(experiences):
            self.agents[i].store_experience(state, action, reward, next_state, done)

    def update(self):
        """
        Update all agents
        """
        losses = []
        for agent in self.agents:
            loss = agent.update()
            if loss is not None:
                losses.append(loss)
        return losses if losses else [0] * self.num_agents

    def update_epsilon(self):
        """Manually update the exploration rate (called after each episode)"""
        for agent in self.agents:
            agent.update_epsilon()

    def get_epsilons(self):
        """Get the exploration rates of all agents"""
        return [agent.epsilon for agent in self.agents]

    def get_training_info(self):
        """Get training info for all agents"""
        info = {
            "losses": [],
            "q_values": [],
            "epsilons": []
        }

        for agent in self.agents:
            agent_info = agent.get_training_info()
            info["losses"].append(agent_info["loss"])
            info["q_values"].append(agent_info["q_value"])
            info["epsilons"].append(agent_info["epsilon"])

        info["avg_loss"] = np.mean(info["losses"]) if info["losses"] else 0
        info["avg_q_value"] = np.mean(info["q_values"]) if info["q_values"] else 0
        info["avg_epsilon"] = np.mean(info["epsilons"]) if info["epsilons"] else 0

        return info

    def save(self, directory):
        """Save all agent models"""
        os.makedirs(directory, exist_ok=True)
        for i, agent in enumerate(self.agents):
            filepath = os.path.join(directory, f"dqn_agent_{i}.pth")
            agent.save(filepath)
        print(f"[MultiAgentDQN] Models saved to: {directory}")

    def load(self, directory):
        """Load all agent models"""
        for i, agent in enumerate(self.agents):
            filepath = os.path.join(directory, f"dqn_agent_{i}.pth")
            if os.path.exists(filepath):
                agent.load(filepath)
        print(f"[MultiAgentDQN] Models loaded from {directory}")


class DQNTrainer:
    """
    DQN trainer (compatible with the MAPPO interface)
    """

    def __init__(self, num_agents=4, state_dim=29, action_dim=4, **kwargs):
        self.multi_agent = MultiAgentDQN(num_agents, state_dim, action_dim, **kwargs)
        self.episode_count = 0
        self.total_steps = 0

    def select_actions(self, obs_list, global_state=None, deterministic=False):
        """
        Select actions (compatible with the MAPPO interface)
        """
        # DQN uses ε-greedy by default; deterministic=True forces greedy actions
        training = not deterministic
        actions = self.multi_agent.select_actions(obs_list, training)

        # Get the exploration rates of all agents via MultiAgentDQN methods
        epsilons = self.multi_agent.get_epsilons()

        # Return similar info for interface compatibility
        info = {
            "q_values": [0] * len(actions),  # Placeholder
            "epsilons": epsilons
        }

        return actions, info

    def store_experience(self, obs_list, actions, rewards, next_obs_list, dones):
        """Store an experience"""
        experiences = []
        for i in range(len(obs_list)):
            experience = (
                obs_list[i],  # state
                actions[i],  # action
                rewards[i],  # reward
                next_obs_list[i],  # next_state
                dones  # done
            )
            experiences.append(experience)

        self.multi_agent.store_experiences(experiences)

    def update(self):
        """Run one training update"""
        losses = self.multi_agent.update()
        avg_loss = np.mean(losses) if losses else 0

        update_info = {
            "loss": avg_loss,
            "q_value": 0,
            "epsilon": self.multi_agent.agents[0].epsilon if self.multi_agent.agents else 0
        }

        return update_info

    def get_training_info(self):
        """Get training info"""
        return self.multi_agent.get_training_info()

    def save_model(self, path):
        """Save the model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state_dicts = {}
        for i, agent in enumerate(self.multi_agent.agents):
            prefix = f"dqn.multi_agent.agents.{i}"
            state_dicts[f"{prefix}.policy_net"] = agent.policy_net.state_dict()
            state_dicts[f"{prefix}.target_net"] = agent.target_net.state_dict()
            state_dicts[f"{prefix}.optimizer"] = agent.optimizer.state_dict()

        torch.save({
            "algo": "dqn",
            "num_agents": self.multi_agent.num_agents,
            "obs_dim": self.multi_agent.state_dim,
            "act_dim": self.multi_agent.action_dim,
            "state_dicts": state_dicts,
            "epsilons": self.multi_agent.get_epsilons(),
            "step_counts": [agent.step_count for agent in self.multi_agent.agents],
        }, path)
        print(f"[DQNTrainer] Single-file model saved: {path}")

    def load_model(self, path):
        """Load the model"""
        if os.path.isfile(path):
            checkpoint = torch.load(path, map_location=self.multi_agent.agents[0].device)
            state_dicts = checkpoint.get("state_dicts", {})

            loaded = 0
            for i, agent in enumerate(self.multi_agent.agents):
                prefix = f"dqn.multi_agent.agents.{i}"
                policy_key = f"{prefix}.policy_net"
                target_key = f"{prefix}.target_net"
                optimizer_key = f"{prefix}.optimizer"

                if policy_key in state_dicts:
                    agent.policy_net.load_state_dict(state_dicts[policy_key])
                    loaded += 1
                if target_key in state_dicts:
                    agent.target_net.load_state_dict(state_dicts[target_key])
                elif policy_key in state_dicts:
                    agent.target_net.load_state_dict(state_dicts[policy_key])
                if optimizer_key in state_dicts:
                    agent.optimizer.load_state_dict(state_dicts[optimizer_key])

            epsilons = checkpoint.get("epsilons")
            if epsilons:
                for agent, eps in zip(self.multi_agent.agents, epsilons):
                    agent.epsilon = float(eps)

            step_counts = checkpoint.get("step_counts")
            if step_counts:
                for agent, step_count in zip(self.multi_agent.agents, step_counts):
                    agent.step_count = int(step_count)

            print(f"[DQNTrainer] Single-file model loaded: {path} ({loaded}/{self.multi_agent.num_agents} agents)")
            if loaded == 0:
                raise RuntimeError(f"No DQN agent weights found in checkpoint: {path}")
            return

        self.multi_agent.load(path)

    def episode_callback(self, episode_reward):
        """Callback at the end of each episode"""
        self.episode_count += 1
        self.multi_agent.update_epsilon()


def create_dqn_agent(config=None):
    """
    Create a DQN agent (configuration interface)
    """
    if config is None:
        config = {}

    # Default configuration (compatible with the MAPPO project)
    default_config = {
        'num_agents': 4,
        'state_dim': 29,
        'action_dim': 4,
        'lr': 1e-3,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'buffer_size': 10000,
        'batch_size': 64,
        'target_update': 100,
        'hidden_dim': 128
    }

    # Update the default configuration
    default_config.update(config)

    return DQNTrainer(**default_config)


if __name__ == "__main__":
    # Test code
    print("Testing DQN implementation...")

    # Create the DQN trainer
    dqn_trainer = create_dqn_agent()

    # Test action selection
    dummy_obs = [np.random.randn(29) for _ in range(4)]
    actions, info = dqn_trainer.select_actions(dummy_obs)
    print(f"Selected actions: {actions}")
    print(f"Exploration rates: {info['epsilons']}")

    print("DQN implementation test finished!")
