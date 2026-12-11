"""
=============================================================================
qmix.py — QMIX implementation (multi-agent traffic signal control) - optimized version
=============================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque, namedtuple

# Storage structure of the experience replay buffer
Transition = namedtuple('Transition', [
    'states', 'actions', 'rewards', 'next_states', 'dones',
    'global_states', 'next_global_states'
])


class QNetwork(nn.Module):
    """Optimized Q network with a GRU for temporal dependencies"""

    def __init__(self, input_dim, action_dim, hidden_dim=128, gru_layers=1):
        super(QNetwork, self).__init__()
        self.hidden_dim = hidden_dim
        self.gru_layers = gru_layers

        # Feature extraction layers
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

        # GRU layer for temporal dependencies
        self.gru = nn.GRU(hidden_dim, hidden_dim, gru_layers, batch_first=True)

        # Q-value output layer
        self.q_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Weight initialization"""
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def init_hidden(self, batch_size=1):
        """Initialize the GRU hidden state"""
        return torch.zeros(self.gru_layers, batch_size, self.hidden_dim)

    def forward(self, x, hidden=None):
        """Forward pass"""
        batch_size = x.size(0)

        # Feature extraction
        x = self.feature_net(x)

        # Handle sequence data
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # Add a sequence dimension

        # GRU processing
        if hidden is None:
            hidden = self.init_hidden(batch_size)

        x, hidden_out = self.gru(x, hidden)
        q_values = self.q_net(x)

        # For single-step prediction, remove the sequence dimension
        if q_values.shape[1] == 1:
            q_values = q_values.squeeze(1)

        return q_values, hidden_out


class MixingNetwork(nn.Module):
    """Mixing network that combines individual Q values into a global Q value"""

    def __init__(self, num_agents, state_dim, hidden_dim=64):
        super(MixingNetwork, self).__init__()
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim

        # Hypernetworks generate the mixing weights
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_agents * hidden_dim)
        )

        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Bias hypernetwork
        self.hyper_b1 = nn.Linear(state_dim, hidden_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, agent_qs, states):
        """Mix individual Q values into the total Q value"""
        batch_size = agent_qs.size(0)

        # First mixing layer (absolute values guarantee monotonicity)
        w1 = torch.abs(self.hyper_w1(states))
        w1 = w1.view(-1, self.num_agents, self.hidden_dim)
        b1 = self.hyper_b1(states).view(-1, 1, self.hidden_dim)

        # Mixing computation
        hidden = torch.bmm(agent_qs.unsqueeze(1), w1) + b1
        hidden = F.elu(hidden)

        # Second mixing layer
        w2 = torch.abs(self.hyper_w2(states)).view(-1, self.hidden_dim, 1)
        b2 = self.hyper_b2(states).view(-1, 1, 1)

        q_total = torch.bmm(hidden, w2) + b2
        return q_total.squeeze(-1)


class QMIXAgent:
    """Q-learning for a single agent"""

    def __init__(self, agent_id, state_dim, action_dim, lr, gamma,
                 epsilon_start, epsilon_end, epsilon_decay, hidden_dim, gru_layers):
        self.agent_id = agent_id
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Q network and target network
        self.q_net = QNetwork(state_dim, action_dim, hidden_dim, gru_layers)
        self.target_q_net = QNetwork(state_dim, action_dim, hidden_dim, gru_layers)
        self.target_q_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.losses = []

    def select_action(self, state, hidden=None, training=True):
        """ε-greedy action selection"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        if training and random.random() < self.epsilon:
            # Explore: choose a random action
            action = random.randrange(self.action_dim)
            new_hidden = hidden
        else:
            # Exploit: choose the action with the highest Q value
            with torch.no_grad():
                q_values, new_hidden = self.q_net(state_tensor, hidden)
                action = q_values.max(1)[1].item()

        return action, new_hidden

    def update_epsilon(self):
        """Decay the exploration rate"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)


class ReplayBuffer:
    """Experience replay buffer"""

    def __init__(self, capacity, batch_size, num_agents, state_dim, global_state_dim):
        self.capacity = capacity
        self.batch_size = batch_size
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.global_state_dim = global_state_dim
        self.buffer = deque(maxlen=capacity)
        self.position = 0

    def push(self, states, actions, rewards, next_states, dones, global_state, next_global_state):
        """Store an experience"""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)

        experience = (states, actions, rewards, next_states, dones, global_state, next_global_state)
        self.buffer[self.position] = experience
        self.position = (self.position + 1) % self.capacity

    def sample(self):
        """Randomly sample a batch"""
        if len(self.buffer) < self.batch_size:
            return None

        batch = random.sample(self.buffer, self.batch_size)

        # Reorganize the data
        states, actions, rewards, next_states, dones, global_states, next_global_states = zip(*batch)

        return Transition(
            states=np.array(states, dtype=np.float32),
            actions=np.array(actions, dtype=np.int64),
            rewards=np.array(rewards, dtype=np.float32),
            next_states=np.array(next_states, dtype=np.float32),
            dones=np.array(dones, dtype=np.bool_),
            global_states=np.array(global_states, dtype=np.float32),
            next_global_states=np.array(next_global_states, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)


class QMIXTrainer:
    """Main QMIX trainer class"""

    def __init__(self, config):
        self.config = config
        self.num_agents = config.NUM_AGENTS
        self.state_dim = config.STATE_DIM
        self.global_state_dim = config.GLOBAL_STATE_DIM
        self.action_dim = config.ACTION_DIM

        # Create agents
        self.agents = []
        for i in range(self.num_agents):
            agent = QMIXAgent(
                agent_id=i,
                state_dim=self.state_dim,
                action_dim=self.action_dim,
                lr=config.LR,
                gamma=config.GAMMA,
                epsilon_start=config.EPSILON_START,
                epsilon_end=config.EPSILON_END,
                epsilon_decay=config.EPSILON_DECAY,
                hidden_dim=config.HIDDEN_DIM,
                gru_layers=config.GRU_LAYERS
            )
            self.agents.append(agent)

        # Mixing network
        self.mixing_net = MixingNetwork(self.num_agents, self.global_state_dim, config.MIXING_HIDDEN_DIM)
        self.target_mixing_net = MixingNetwork(self.num_agents, self.global_state_dim, config.MIXING_HIDDEN_DIM)
        self.target_mixing_net.load_state_dict(self.mixing_net.state_dict())

        self.mixer_optimizer = optim.Adam(self.mixing_net.parameters(), lr=config.LR)

        # Experience replay buffer
        self.buffer = ReplayBuffer(
            capacity=config.BUFFER_SIZE,
            batch_size=config.BATCH_SIZE,
            num_agents=self.num_agents,
            state_dim=self.state_dim,
            global_state_dim=self.global_state_dim
        )

        # Training statistics
        self.step_count = 0
        self.losses = []

    def store_experience(self, states, actions, rewards, next_states, dones, global_state, next_global_state):
        """Store experience in the buffer - fixed version"""
        try:
            # Make sure all inputs are numpy arrays of the correct format
            states = np.array(states, dtype=np.float32)
            actions = np.array(actions, dtype=np.int64)
            rewards = np.array(rewards, dtype=np.float32)
            next_states = np.array(next_states, dtype=np.float32)
            dones = np.bool_(dones)
            global_state = np.array(global_state, dtype=np.float32)
            next_global_state = np.array(next_global_state, dtype=np.float32)

            self.buffer.push(states, actions, rewards, next_states, dones, global_state, next_global_state)
        except Exception as e:
            print(f"Error while storing experience: {e}")

    def update(self):
        """Run a QMIX training update"""
        if len(self.buffer) < self.config.BATCH_SIZE:
            return None

        batch = self.buffer.sample()
        if batch is None:
            return None

        # Compute the loss
        loss = self._compute_loss(batch)

        # Optimization step
        self.mixer_optimizer.zero_grad()
        for agent in self.agents:
            agent.optimizer.zero_grad()

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.mixing_net.parameters(), 10.0)
        for agent in self.agents:
            torch.nn.utils.clip_grad_norm_(agent.q_net.parameters(), 10.0)

        self.mixer_optimizer.step()
        for agent in self.agents:
            agent.optimizer.step()

        # Update the target network
        self.step_count += 1
        if self.step_count % self.config.TARGET_UPDATE == 0:
            self._update_target_networks()

        loss_value = loss.item()
        self.losses.append(loss_value)
        return loss_value

    def _compute_loss(self, batch):
        """Compute the QMIX loss"""
        # Convert to tensors
        states = torch.FloatTensor(batch.states)
        actions = torch.LongTensor(batch.actions)
        rewards = torch.FloatTensor(batch.rewards)
        next_states = torch.FloatTensor(batch.next_states)
        dones = torch.BoolTensor(batch.dones)
        global_states = torch.FloatTensor(batch.global_states)
        next_global_states = torch.FloatTensor(batch.next_global_states)

        # Fix: make sure tensor dimensions are consistent
        current_q_values = []
        target_q_values = []

        for i, agent in enumerate(self.agents):
            agent_states = states[:, i, :]
            next_agent_states = next_states[:, i, :]
            agent_actions = actions[:, i]

            # Current Q values - make sure dimensions are correct
            q_values, _ = agent.q_net(agent_states)
            current_q = q_values.gather(1, agent_actions.unsqueeze(1)).squeeze(1)  # Added squeeze
            current_q_values.append(current_q.unsqueeze(1))  # Keep the correct dimension

            # Target Q values - make sure dimensions are correct
            with torch.no_grad():
                next_q_values, _ = agent.target_q_net(next_agent_states)
                max_next_q = next_q_values.max(1)[0]
                target_q_values.append(max_next_q.unsqueeze(1))

        # Fix the concatenation dimension
        current_q_tensor = torch.cat(current_q_values, dim=1)  # shape: [batch_size, num_agents]
        target_q_tensor = torch.cat(target_q_values, dim=1)  # shape: [batch_size, num_agents]

        # Mixing network computation
        current_q_total = self.mixing_net(current_q_tensor, global_states)
        with torch.no_grad():
            target_q_total = self.target_mixing_net(target_q_tensor, next_global_states)

        # Make sure dimensions match
        if current_q_total.dim() > 1:
            current_q_total = current_q_total.squeeze(1)
        if target_q_total.dim() > 1:
            target_q_total = target_q_total.squeeze(1)

        # Compute the TD target
        targets = rewards.sum(dim=1) + (~dones).float() * self.config.GAMMA * target_q_total

        # Dimensions should now match
        loss = F.mse_loss(current_q_total, targets)
        return loss

    def _update_target_networks(self):
        """Soft-update target networks - all networks soft-updated uniformly, hard copy removed"""
        tau = 0.01
        # Soft-update every agent's target Q network (original hard-copy code removed)
        for agent in self.agents:
            for t_p, p in zip(agent.target_q_net.parameters(),
                              agent.q_net.parameters()):
                t_p.data.copy_(tau * p.data + (1 - tau) * t_p.data)

        # Soft-update the mixing target network
        for t_p, p in zip(self.target_mixing_net.parameters(),
                          self.mixing_net.state_dict().values()):
            t_p.data.copy_(tau * p.data + (1 - tau) * t_p.data)

    def select_actions(self, states, global_state, training=True):
        """Select actions for all agents"""
        actions = []
        for i, agent in enumerate(self.agents):
            action, _ = agent.select_action(states[i], training=training)
            actions.append(action)
        return actions

    def save_model(self, filepath):
        """Save the model"""
        checkpoint = {
            'agent_params': [agent.q_net.state_dict() for agent in self.agents],
            'mixing_net_params': self.mixing_net.state_dict(),
            'target_mixing_net_params': self.target_mixing_net.state_dict(),
            'optimizer_states': [agent.optimizer.state_dict() for agent in self.agents],
            'mixer_optimizer_state': self.mixer_optimizer.state_dict(),
            'step_count': self.step_count,
            'config': self.config.__dict__
        }
        torch.save(checkpoint, filepath)
        print(f"Model saved to: {filepath}")

    def load_model(self, filepath):
        """Load the model"""
        checkpoint = torch.load(filepath, map_location='cpu')

        for i, agent in enumerate(self.agents):
            agent.q_net.load_state_dict(checkpoint['agent_params'][i])
            agent.target_q_net.load_state_dict(checkpoint['agent_params'][i])
            if 'optimizer_states' in checkpoint:
                agent.optimizer.load_state_dict(checkpoint['optimizer_states'][i])

        self.mixing_net.load_state_dict(checkpoint['mixing_net_params'])
        self.target_mixing_net.load_state_dict(checkpoint['target_mixing_net_params'])

        if 'mixer_optimizer_state' in checkpoint:
            self.mixer_optimizer.load_state_dict(checkpoint['mixer_optimizer_state'])

        self.step_count = checkpoint.get('step_count', 0)
        print(f"Model loaded from {filepath}")


    def create_qmix_traffic_controller(config=None):
        """Create a QMIX traffic signal controller"""
        from config_qmix import QMIXConfig

        if config is None:
            config = QMIXConfig()

        return QMIXTrainer(config)