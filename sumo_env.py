"""
=============================================================================
sumo_env.py — Multi-agent SUMO traffic signal control environment (connection issues fixed)
=============================================================================

Fixes:
1. Stronger connection-closing logic to make sure connections are fully closed
2. Added a connection status check method
3. Improved exception handling
"""

import os
import sys
import numpy as np
import time

# ======== Auto-detect the SUMO environment ========
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    default_paths = [
        r"C:\Program Files (x86)\Eclipse\Sumo",
        r"C:\Program Files\Eclipse\Sumo",
        r"C:\Sumo",
    ]
    found = False
    for p in default_paths:
        if os.path.isdir(p):
            os.environ["SUMO_HOME"] = p
            sys.path.append(os.path.join(p, "tools"))
            found = True
            break
    if not found:
        sys.exit("Please set the SUMO_HOME environment variable")

import traci
import traci.constants as tc


class SumoEnvironment:
    """
    Multi-agent SUMO traffic signal control environment - connection issues fixed

    Args:
        cfg_file:     path to the SUMO config file (.sumocfg)
        tl_ids:       list of traffic light intersection IDs
        delta_t:      decision interval (s)
        yellow_time:  yellow duration (s)
        min_green:    minimum green time (s)
        max_green:    maximum green time (s)
        sim_steps:    maximum simulation steps per episode
        gui:          whether to enable the SUMO GUI
        reward_cfg:   dict of reward function parameters
    """

    def __init__(self, cfg_file, tl_ids, delta_t=5, yellow_time=3,
                 min_green=5, max_green=50, sim_steps=3600, gui=False,
                 reward_cfg=None, random_seed=None):

        self.cfg_file = cfg_file
        self.tl_ids = tl_ids
        self.num_agents = len(tl_ids)
        self.delta_t = delta_t
        self.yellow_time = yellow_time
        self.min_green = min_green
        self.max_green = max_green
        self.sim_steps = sim_steps
        self.gui = gui
        self.random_seed = random_seed

        # Fix: use a timestamp to generate a unique connection label
        self._conn_label = f"sumo_conn_{int(time.time()*1000)}"
        self._is_connected = False

        # Reward parameters
        rcfg = reward_cfg or {}
        self.rw_queue = rcfg.get("queue_weight", 1.0)
        self.rw_wait = rcfg.get("wait_weight", 0.5)
        self.rw_switch = rcfg.get("switch_penalty", 2.0)

        # ---- Traffic light phase definitions ----
        self.phase_defs = [
            "GGGrrrrrrggg",  # 0: NS through + right turn
            "rrrGGGrrrggg",  # 1: EW through + right turn
            "rrrrrrGGGrrr",  # 2: (symmetric NS)
            "gggrrrrrrGGG",  # 3: (symmetric EW)
        ]
        self.num_phases = 4

        # ---- Runtime state ----
        self._step = 0

        # Per-intersection state cache
        self._current_phase = {}       # Current phase index
        self._phase_duration = {}      # Time elapsed in the current phase
        self._prev_queue = {}          # Queue length at the previous step
        self._prev_wait = {}           # Waiting time at the previous step
        self._yellow_phase = {}        # Whether in a yellow transition
        self._yellow_timer = {}        # Remaining yellow time
        self._next_phase = {}          # Phase to switch to after yellow

        # Incoming edge cache
        self._incoming_edges = {}
        self._incoming_lanes = {}

    # ================================================================
    #                         Core interface (fixed version)
    # ================================================================

    def reset(self):
        """
        Reset the environment and start a new SUMO simulation - connection issues fixed
        """
        # Make sure existing connections are closed first
        self._close_sim()

        # Add a delay to make sure the connection is fully closed
        time.sleep(1)

        # Regenerate the connection label to avoid conflicts
        self._conn_label = f"sumo_conn_{int(time.time()*1000)}"

        self._start_sim()
        self._step = 0

        # Initialize per-intersection state
        for tl_id in self.tl_ids:
            self._current_phase[tl_id] = 0
            self._phase_duration[tl_id] = 0
            self._prev_queue[tl_id] = 0.0
            self._prev_wait[tl_id] = 0.0
            self._yellow_phase[tl_id] = False
            self._yellow_timer[tl_id] = 0
            self._next_phase[tl_id] = 0

        # Cache incoming edges and lane info
        self._cache_topology()

        # Warm up the simulation for a few steps
        for _ in range(self.delta_t):
            traci.simulationStep()
            self._step += 1

        # Get the initial observations
        obs_list = [self._get_observation(tl_id) for tl_id in self.tl_ids]
        global_state = np.concatenate(obs_list)

        # Record the initial queue/waiting values
        for tl_id in self.tl_ids:
            self._prev_queue[tl_id] = self._get_total_queue(tl_id)
            self._prev_wait[tl_id] = self._get_total_waiting_time(tl_id)

        self._episode_arrived = 0
        return obs_list, global_state

    def step(self, actions):
        """
        Execute one action step - enhanced error handling
        """
        try:
            # ---- 1) Apply actions (handle yellow transitions) ----
            for i, tl_id in enumerate(self.tl_ids):
                action = actions[i]
                self._apply_action(tl_id, action)

            step_arrived = 0
            for _ in range(self.delta_t):
                self._update_yellow_phases()
                traci.simulationStep()
                step_arrived += traci.simulation.getArrivedNumber()
                self._step += 1
            self._episode_arrived += step_arrived

            # ---- 3) Compute rewards ----
            rewards = []
            for tl_id in self.tl_ids:
                reward = self._compute_reward(tl_id)
                rewards.append(reward)

            # ---- 4) Update caches ----
            for tl_id in self.tl_ids:
                self._prev_queue[tl_id] = self._get_total_queue(tl_id)
                self._prev_wait[tl_id] = self._get_total_waiting_time(tl_id)

            # ---- 5) Get new observations ----
            obs_list = [self._get_observation(tl_id) for tl_id in self.tl_ids]
            global_state = np.concatenate(obs_list)

            # ---- 6) Check whether the episode is done ----
            done = self._step >= self.sim_steps

            # ---- 7) Extra info ----
            vehicle_ids = list(traci.vehicle.getIDList())
            active_waiting_sum_s = 0.0
            for vehicle_id in vehicle_ids:
                try:
                    active_waiting_sum_s += float(traci.vehicle.getWaitingTime(vehicle_id))
                except traci.TraCIException:
                    pass
            total_queue = sum(self._get_total_queue(tl) for tl in self.tl_ids)
            total_intersection_waiting = sum(
                self._get_total_waiting_time(tl) for tl in self.tl_ids
            )
            info = {
                # v1 unit-explicit atomic measurements used by evaluation.metrics.
                "sim_time_s": self._step,
                "total_queue_vehicles": total_queue,
                "active_vehicle_count": len(vehicle_ids),
                "active_vehicle_waiting_sum_s": active_waiting_sum_s,
                "step_arrived_vehicles": step_arrived,
                "episode_arrived_vehicles": self._episode_arrived,
                # Legacy aliases retained while old training code is migrated.
                "step": self._step,
                "total_queue": total_queue,
                "total_waiting": total_intersection_waiting,
                "throughput": self._episode_arrived,
            }

            return obs_list, global_state, rewards, done, info

        except traci.TraCIException as e:
            print(f"[Error] Step execution failed: {e}")
            # Error recovery: return default values and end the current episode
            obs = [np.zeros(self.obs_dim) for _ in range(self.num_agents)]
            global_state = np.zeros(self.global_state_dim)
            rewards = [0.0] * self.num_agents
            done = True
            info = {"error": str(e)}
            return obs, global_state, rewards, done, info

    def close(self):
        """Close the SUMO simulation - fixed version"""
        self._close_sim()

    def is_connection_active(self):
        """Check whether the connection is alive - new method"""
        try:
            traci.switch(self._conn_label)
            traci.simulation.getCurrentTime()
            return True
        except:
            return False

    # ================================================================
    #                     SUMO simulation management (fixed version)
    # ================================================================

    def _start_sim(self):
        """Start the SUMO simulation"""
        sumo_binary = "sumo-gui" if self.gui else "sumo"

        sumo_cmd = [
            sumo_binary,
            "-c", self.cfg_file,
            "--no-step-log", "true",
            "--waiting-time-memory", "1000",
            "--time-to-teleport", "-1",
        ]
        if self.random_seed is not None:
            sumo_cmd += ["--seed", str(int(self.random_seed))]

        if self.gui:
            sumo_cmd += ["--start", "--quit-on-end"]

        # print(f"[SUMO] Launch command: {' '.join(sumo_cmd)}")
        # print(f"[SUMO] Connection label: {self._conn_label}")

        try:
            traci.start(sumo_cmd, label=self._conn_label)
            self._is_connected = True
            # print(f"[SUMO] Connected successfully")
        except Exception as e:
            print(f"[SUMO] Connection failed: {e}")
            raise

    def _close_sim(self):
        """Close the SUMO simulation - complete fix"""
        if hasattr(self, '_is_connected') and self._is_connected:
            try:
                # Try to switch to the current connection and close it
                traci.switch(self._conn_label)
                traci.close()
                # print(f"[SUMO] Connection {self._conn_label} closed")
            except Exception as e:
                print(f"[SUMO] Error while closing connection: {e}")
            finally:
                self._is_connected = False

        # Extra cleanup: try to close any possible leftover connections
        try:
            traci.close()
        except:
            pass

    # ================================================================
    #                       Original methods unchanged
    # ================================================================

    def _get_observation(self, tl_id):
        """Get the local observation of a single intersection"""
        # -- Number of queued vehicles --
        queue_lengths = []
        for lane_id in self._incoming_lanes[tl_id]:
            queue = traci.lane.getLastStepHaltingNumber(lane_id)
            queue_lengths.append(queue)

        while len(queue_lengths) < 12:
            queue_lengths.append(0)
        queue_arr = np.array(queue_lengths, dtype=np.float32)
        queue_arr = np.clip(queue_arr / 20.0, 0, 1)

        # -- Mean speed --
        speeds = []
        for lane_id in self._incoming_lanes[tl_id]:
            speed = traci.lane.getLastStepMeanSpeed(lane_id)
            max_speed = traci.lane.getMaxSpeed(lane_id)
            norm_speed = speed / max(max_speed, 1e-5)
            speeds.append(norm_speed)

        while len(speeds) < 12:
            speeds.append(0)
        speeds = speeds[:12]
        speed_arr = np.array(speeds, dtype=np.float32)
        speed_arr = np.clip(speed_arr, 0, 1)

        # -- Current phase one-hot --
        phase_onehot = np.zeros(self.num_phases, dtype=np.float32)
        phase_idx = self._current_phase[tl_id]
        if 0 <= phase_idx < self.num_phases:
            phase_onehot[int(phase_idx)] = 1.0

        # -- Current phase duration (normalized) --
        duration = np.array([
            self._phase_duration[tl_id] / self.max_green
        ], dtype=np.float32).clip(0, 1)

        obs = np.concatenate([queue_arr, speed_arr, phase_onehot, duration])
        return obs

    def _apply_action(self, tl_id, action):
        """Apply traffic light actions"""
        current = self._current_phase[tl_id]

        if action == current:
            self._phase_duration[tl_id] += self.delta_t
            return

        if self._phase_duration[tl_id] < self.min_green:
            self._phase_duration[tl_id] += self.delta_t
            return

        self._yellow_phase[tl_id] = True
        self._yellow_timer[tl_id] = self.yellow_time
        self._next_phase[tl_id] = action
        self._set_yellow_signal(tl_id)

    def _update_yellow_phases(self):
        """Update yellow state at every simulation step"""
        for tl_id in self.tl_ids:
            if self._yellow_phase[tl_id]:
                self._yellow_timer[tl_id] -= 1
                if self._yellow_timer[tl_id] <= 0:
                    self._yellow_phase[tl_id] = False
                    target = self._next_phase[tl_id]
                    self._current_phase[tl_id] = target
                    self._phase_duration[tl_id] = 0
                    self._set_green_phase(tl_id, target)

    def _set_yellow_signal(self, tl_id):
        """Set an all-yellow signal"""
        try:
            current_state = traci.trafficlight.getRedYellowGreenState(tl_id)
            yellow_state = ""
            for ch in current_state:
                if ch in ("G", "g"):
                    yellow_state += "y"
                else:
                    yellow_state += ch
            traci.trafficlight.setRedYellowGreenState(tl_id, yellow_state)
        except traci.TraCIException:
            pass

    def _set_green_phase(self, tl_id, phase_idx):
        """Set the green signal for the specified phase"""
        try:
            state_str = self._build_phase_string(tl_id, phase_idx)
            traci.trafficlight.setRedYellowGreenState(tl_id, state_str)
        except traci.TraCIException:
            pass

    def _build_phase_string(self, tl_id, phase_idx):
        """Build the signal state string based on the actual number of intersection connections"""
        try:
            current = traci.trafficlight.getRedYellowGreenState(tl_id)
            n = len(current)
            group_size = max(n // 4, 1)
            state = list("r" * n)

            if phase_idx == 0:
                for i in range(group_size):
                    state[i] = "G"
                for i in range(2 * group_size, 3 * group_size):
                    if i < n:
                        state[i] = "G"
            elif phase_idx == 1:
                for i in range(group_size, 2 * group_size):
                    if i < n:
                        state[i] = "G"
                for i in range(3 * group_size, n):
                    state[i] = "G"
            elif phase_idx == 2:
                for i in range(min(group_size, 2)):
                    state[i] = "G"
                for i in range(2 * group_size, min(2 * group_size + 2, n)):
                    state[i] = "G"
            elif phase_idx == 3:
                for i in range(group_size, min(group_size + 2, n)):
                    state[i] = "G"
                start = 3 * group_size
                for i in range(start, min(start + 2, n)):
                    state[i] = "G"

            return "".join(state)
        except traci.TraCIException:
            return "r" * 12

    def _compute_reward(self, tl_id):
        curr_queue = self._get_total_queue(tl_id)
        curr_wait = self._get_total_waiting_time(tl_id)

        delta_queue = curr_queue - self._prev_queue[tl_id]
        delta_wait = curr_wait - self._prev_wait[tl_id]

        switch_penalty = self.rw_switch if self._yellow_phase.get(tl_id, False) else 0.0

        reward = -(
                self.rw_queue * delta_queue *0.2 +  # Penalty on change, kept
                0.02 * curr_queue +  # Absolute queue penalty
                0.2 * self.rw_wait * delta_wait / 100.0 +
                0.2 * switch_penalty
        )
        return reward

    def _get_total_queue(self, tl_id):
        """Get the total number of queued vehicles on all incoming edges of the intersection"""
        total = 0
        for lane_id in self._incoming_lanes.get(tl_id, []):
            try:
                total += traci.lane.getLastStepHaltingNumber(lane_id)
            except traci.TraCIException:
                pass
        return float(total)

    def _get_total_waiting_time(self, tl_id):
        """Get the total waiting time on all incoming edges of the intersection"""
        total = 0.0
        for lane_id in self._incoming_lanes.get(tl_id, []):
            try:
                total += traci.lane.getWaitingTime(lane_id)
            except traci.TraCIException:
                pass
        return total

    def _get_throughput(self):
        """Get the global number of vehicles that have passed"""
        try:
            return traci.simulation.getArrivedNumber()
        except traci.TraCIException:
            return 0

    def _cache_topology(self):
        """Cache the road network topology"""
        for tl_id in self.tl_ids:
            try:
                controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
                seen = set()
                unique_lanes = []
                for lane in controlled_lanes:
                    if lane not in seen:
                        seen.add(lane)
                        unique_lanes.append(lane)

                self._incoming_lanes[tl_id] = unique_lanes

                edges = set()
                for lane in unique_lanes:
                    edge = lane.rsplit("_", 1)[0]
                    edges.add(edge)
                self._incoming_edges[tl_id] = list(edges)

            except traci.TraCIException:
                self._incoming_lanes[tl_id] = []
                self._incoming_edges[tl_id] = []

    @property
    def obs_dim(self):
        """Per-agent observation dimension"""
        return 29

    @property
    def act_dim(self):
        """Per-agent action dimension"""
        return self.num_phases

    @property
    def global_state_dim(self):
        """Global state dimension"""
        return self.obs_dim * self.num_agents
