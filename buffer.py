"""
=============================================================================
buffer.py — Experience replay buffer (rollout buffer) - multi-agent fixed version
=============================================================================
"""

import torch
import numpy as np

class RolloutBuffer:
    def __init__(self, num_agents, obs_dim, global_state_dim, gamma=0.99, gae_lambda=0.95):
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.global_state_dim = global_state_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clear()

    def clear(self):
        """Clear the buffer - fixed multi-agent data structure"""
        # 🔧 Fix: create separate data storage for each agent
        self.data = {
            "obs": [[] for _ in range(self.num_agents)],
            "global_states": [[] for _ in range(self.num_agents)],
            "actions": [[] for _ in range(self.num_agents)],
            "log_probs": [[] for _ in range(self.num_agents)],
            "rewards": [[] for _ in range(self.num_agents)],
            "dones": [[] for _ in range(self.num_agents)],
            "values": [[] for _ in range(self.num_agents)]
        }

        # Add buffer statistics
        self.step_count = 0
        self.agent_counts = [0] * self.num_agents

    def store(self, agent_id, obs, global_state, action, log_prob, reward, done, value):
        """Store experience - fixed multi-agent support"""
        try:
            # 🔧 Fix: strict agent ID validation
            if not isinstance(agent_id, int) or agent_id < 0 or agent_id >= self.num_agents:
                print(f"[Buffer] Error: invalid agent_id: {agent_id}, expected range: 0-{self.num_agents-1}")
                return False

            # 🔧 Fix: data format validation
            obs = np.asarray(obs, dtype=np.float32).flatten()
            global_state = np.asarray(global_state, dtype=np.float32).flatten()

            # Make sure the dimensions are correct
            if len(obs) != self.obs_dim:
                # Adjust dimensions automatically
                if len(obs) < self.obs_dim:
                    obs = np.pad(obs, (0, self.obs_dim - len(obs)))
                else:
                    obs = obs[:self.obs_dim]

            if len(global_state) != self.global_state_dim:
                if len(global_state) < self.global_state_dim:
                    global_state = np.pad(global_state, (0, self.global_state_dim - len(global_state)))
                else:
                    global_state = global_state[:self.global_state_dim]

            # Store data
            self.data["obs"][agent_id].append(obs)
            self.data["global_states"][agent_id].append(global_state)
            self.data["actions"][agent_id].append(int(action))
            self.data["log_probs"][agent_id].append(float(log_prob))
            self.data["rewards"][agent_id].append(float(reward))
            self.data["dones"][agent_id].append(bool(done))
            self.data["values"][agent_id].append(float(value))

            self.agent_counts[agent_id] += 1
            self.step_count += 1

            # Debug info
            # if self.step_count % 500 == 0:
            #     print(f"[Buffer] Total steps: {self.step_count}, experiences per agent: {self.agent_counts}")

            return True

        except Exception as e:
            print(f"[Buffer] Failed to store data for agent {agent_id}: {e}")
            import traceback
            traceback.print_exc()
            return False

    def compute_gae(self, last_values):
        """Compute GAE - fixed multi-agent version - corrected data structure issues"""
        #print(f"[Buffer] Starting multi-agent GAE computation: {self.num_agents} agents")

        # Fix: make sure the length of last_values matches the number of agents
        if len(last_values) < self.num_agents:
            last_values = last_values + [0.0] * (self.num_agents - len(last_values))

        # Fix: initialize the correct data structure; each key maps to a list indexed by agent
        all_data = {
            "obs": [None] * self.num_agents,
            "global_states": [None] * self.num_agents,
            "actions": [None] * self.num_agents,
            "old_log_probs": [None] * self.num_agents,
            "returns": [None] * self.num_agents,
            "advantages": [None] * self.num_agents,
        }

        valid_agents = 0

        for agent_id in range(self.num_agents):
            try:
                # Fix: check whether the agent's data is empty and valid
                if (len(self.data["rewards"][agent_id]) == 0 or
                        len(self.data["obs"][agent_id]) == 0):
                    print(f"[Buffer] Warning: agent {agent_id} has no valid data, skipping GAE computation")
                    continue

                # Get the data length to ensure consistency
                min_length = min(
                    len(self.data["rewards"][agent_id]),
                    len(self.data["values"][agent_id]),
                    len(self.data["dones"][agent_id])
                )

                if min_length == 0:
                    continue

                # Slice valid data and make sure it is a numpy array
                rewards = np.array(self.data["rewards"][agent_id][:min_length], dtype=np.float32)
                values = np.array(self.data["values"][agent_id][:min_length], dtype=np.float32)
                dones = np.array(self.data["dones"][agent_id][:min_length], dtype=np.bool_)

                T = len(rewards)
                advantages = np.zeros(T, dtype=np.float32)
                last_advantage = 0.0

                # GAE computation
                for t in reversed(range(T)):
                    if t == T - 1:
                        next_value = last_values[agent_id] if agent_id < len(last_values) else 0.0
                        next_non_terminal = 1.0 - float(dones[t])
                    else:
                        next_value = values[t + 1]
                        next_non_terminal = 1.0 - float(dones[t + 1])

                    delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
                    advantages[t] = delta + self.gamma * self.gae_lambda * next_non_terminal * last_advantage
                    last_advantage = advantages[t]

                returns = advantages + values

                # Fix: make sure data is in list format rather than scalars
                # Convert all data to list format
                obs_list = [np.array(obs, dtype=np.float32) for obs in self.data["obs"][agent_id][:T]]
                gs_list = [np.array(gs, dtype=np.float32) for gs in self.data["global_states"][agent_id][:T]]
                actions_list = list(self.data["actions"][agent_id][:T])
                log_probs_list = list(self.data["log_probs"][agent_id][:T])

                # Fix: use append instead of extend to keep the per-agent indexed structure
                # extend would flatten all agents' data into one big list,
                # so all_data["obs"][agent_id] would return a single obs instead of the i-th agent's list
                all_data["obs"][agent_id] = obs_list
                all_data["global_states"][agent_id] = gs_list
                all_data["actions"][agent_id] = actions_list
                all_data["old_log_probs"][agent_id] = log_probs_list
                all_data["returns"][agent_id] = returns.tolist()
                all_data["advantages"][agent_id] = advantages.tolist()

                valid_agents += 1
                #print(f"[Buffer] GAE computed for agent {agent_id}, data length: {T}")

            except Exception as e:
                print(f"[Buffer] GAE computation failed for agent {agent_id}: {e}")
                import traceback
                traceback.print_exc()
                continue

        #print(f"[Buffer] GAE computation finished: {valid_agents}/{self.num_agents} agents valid")

        # Fix: return an empty dict if there is no valid data
        if valid_agents == 0:
            return {"obs": [], "global_states": [], "actions": [], "old_log_probs": [], "returns": [], "advantages": []}

        return all_data

    def get_agent_data_stats(self):
        """Get per-agent data statistics"""
        stats = {}
        for i in range(self.num_agents):
            stats[f"agent_{i}"] = {
                "experience_count": len(self.data["rewards"][i]),
                "last_10_rewards": self.data["rewards"][i][-10:] if len(self.data["rewards"][i]) > 0 else []
            }
        return stats

    def __len__(self):
        """Return the total number of experiences"""
        total = sum(len(self.data["rewards"][i]) for i in range(self.num_agents))
        return total