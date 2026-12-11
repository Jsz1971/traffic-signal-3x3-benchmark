"""
=============================================================================
config_3x3.py — Configuration file dedicated to the 3×3 road network (fixed version)
=============================================================================
Fixes path configuration issues so that SUMO can correctly locate its config files
"""

import os


class Config3x3:
    """3×3 road network configuration class - path issues fixed"""

    # ======================== Path configuration fix ========================
    PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

    # Fix: make sure the SUMO network file path is correct
    SUMO_NET_DIR = os.path.join(PROJECT_DIR, "sumo_net3")

    # Fix: use absolute paths to avoid relative-path issues
    SUMO_CFG = os.path.join(SUMO_NET_DIR, "grid3x3.sumocfg")

    # Check whether the file exists
    if not os.path.exists(SUMO_CFG):
        print(f"[Warning] SUMO config file does not exist: {SUMO_CFG}")
        # Try to find other possible locations
        possible_paths = [
            os.path.join(PROJECT_DIR, "sumo_net_3x3", "grid3x3.sumocfg"),
            os.path.join(PROJECT_DIR, "sumo_net", "grid3x3.sumocfg"),
            os.path.join(PROJECT_DIR, "grid3x3.sumocfg")
        ]

        for path in possible_paths:
            if os.path.exists(path):
                SUMO_CFG = path
                print(f"[Info] Using fallback config file: {path}")
                break
        else:
            print("[Error] No valid SUMO config file found")

    CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints_3x3")
    LOG_DIR = os.path.join(PROJECT_DIR, "logs_3x3")

    # Make sure the directories exist
    os.makedirs(SUMO_NET_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # ======================== Environment configuration ========================
    TL_IDS = [
        "n_0_0", "n_0_1", "n_0_2",
        "n_1_0", "n_1_1", "n_1_2",
        "n_2_0", "n_2_1", "n_2_2"
    ]

    # 🔧 Fix: make sure the number of agents is correct
    NUM_AGENTS = 9  # The 3x3 network has 9 intersections

    # Observation and action spaces
    OBS_DIM = 29  # Per-agent observation dimension
    ACT_DIM = 4  # Action space dimension

    # 🔧 Fix: correct computation of the global state dimension
    GLOBAL_STATE_DIM = OBS_DIM * NUM_AGENTS  # 29 * 9 = 261
    STATE_DIM = OBS_DIM  # Add this attribute
    IPPO_LR_ACTOR = 3e-4
    IPPO_LR_CRITIC = 1e-3
    ACTION_DIM = 4
    LR = 5e-4  # Add this line

    # Add validation to ensure dimension consistency
    def validate_dimensions(self):
        """Validate that the dimension configuration is correct"""
        assert self.OBS_DIM == 29, f"Observation dimension should be 29, got {self.OBS_DIM}"
        assert self.GLOBAL_STATE_DIM == self.OBS_DIM * self.NUM_AGENTS, \
            f"Global state dimension misconfigured: {self.GLOBAL_STATE_DIM} != {self.OBS_DIM} * {self.NUM_AGENTS}"

    def validate_config(self):
        """Validate the configuration (called by get_3x3_config)"""
        self.validate_dimensions()

    # ======================== Training parameters ========================
    MAX_EPISODES = 2500
    SIM_STEPS = 3600
    DELTA_T = 5
    GUI = False
    # ======================== IPPO-specific parameters ========================
    IPPO_LR_ACTOR = 3e-4
    IPPO_LR_CRITIC = 1e-3
    IPPO_GAMMA = 0.99
    IPPO_GAE_LAMBDA = 0.95
    IPPO_CLIP_EPSILON = 0.2
    IPPO_ENTROPY_COEFF = 0.01
    IPPO_VALUE_LOSS_COEFF = 0.5
    IPPO_BATCH_SIZE = 64
    IPPO_N_EPOCHS = 10
    IPPO_HIDDEN_DIM = 128
    IPPO_ACTION_DIM = 4

    # ======================== QMIX-specific configuration ========================
    EPSILON_START = 0.9  # Initial exploration rate
    EPSILON_END = 0.05  # Minimum exploration rate
    EPSILON_DECAY = 0.9995  # Exploration rate decay
    BUFFER_SIZE = 50000  # Replay buffer size
    TARGET_UPDATE = 200  # Target network update interval
    MIXING_HIDDEN_DIM = 128  # Mixing network hidden dimension
    GRU_LAYERS = 2  # Number of GRU layers

    # ======================== Algorithm parameters ========================
    LR_ACTOR = 5e-4
    LR_CRITIC = 1e-3
    GAMMA = 0.99
    GAE_LAMBDA = 0.95
    CLIP_EPSILON = 0.2
    ENTROPY_COEFF = 0.03
    BATCH_SIZE = 128
    N_EPOCHS = 10
    HIDDEN_DIM = 256
    MAPPO_SHARE_ACTOR = True
    MAPPO_NORMALIZE_ADVANTAGE = True

    # Other settings unchanged...
    SEED = 42
    SAVE_INTERVAL = 1
    LOG_INTERVAL = 1

    # ======================== Multi-scenario traffic configuration ========================
    TRAFFIC_SCENARIOS = {
        "low": {
            "name": "Low traffic",
            "vehicle_rate": 0.3,  # Vehicle generation rate at 30% of normal
            "description": "Off-peak period, free-flowing traffic"
        },
        "medium": {
            "name": "Medium traffic",
            "vehicle_rate": 0.6,  # Vehicle generation rate at 60% of normal
            "description": "Normal weekday traffic"
        },
        "high": {
            "name": "Peak traffic",
            "vehicle_rate": 1.0,  # 100% of normal traffic
            "description": "Morning/evening rush hour, heavy traffic"
        },
        "burst": {
            "name": "Burst traffic",
            "vehicle_rate": 0.8,  # 80% base traffic
            "burst_rate": 2.0,  # Traffic multiplier during the burst period
            "burst_start": 1200,  # Burst start time (s)
            "burst_duration": 600,  # Burst duration (s)
            "description": "Simulates a traffic surge caused by an accident or event"
        }
    }

    def get_traffic_scenario_config(self, scenario_name):
        """Get the configuration of the specified traffic scenario"""
        if scenario_name not in self.TRAFFIC_SCENARIOS:
            print(f"[Warning] Scenario '{scenario_name}' does not exist, using default scenario 'medium'")
            scenario_name = self.DEFAULT_SCENARIO

        return self.TRAFFIC_SCENARIOS[scenario_name]

    @classmethod
    def validate_paths(cls):
        """Validate that all paths are valid"""
        print("=" * 50)
        print("Path validation report")
        print("=" * 50)

        paths_to_check = {
            "Project directory": cls.PROJECT_DIR,
            "SUMO network directory": cls.SUMO_NET_DIR,
            "SUMO config file": cls.SUMO_CFG,
            "Checkpoint directory": cls.CHECKPOINT_DIR,
            "Log directory": cls.LOG_DIR
        }

        for name, path in paths_to_check.items():
            exists = os.path.exists(path)
            status = "✓ exists" if exists else "✗ missing"
            print(f"{name:15} : {status:10} | {path}")

            if not exists and name == "SUMO config file":
                print(f"    [Important] Make sure {path} exists and is configured correctly")

        print("=" * 50)
        return all(os.path.exists(path) for path in paths_to_check.values())


def get_3x3_config(algorithm="ippo"):
    """Get the 3×3 configuration for the specified algorithm"""
    config = Config3x3()

    if algorithm == "ippo":
        config.LR_ACTOR = config.IPPO_LR_ACTOR
        config.LR_CRITIC = config.IPPO_LR_CRITIC
        config.GAMMA = config.IPPO_GAMMA
        config.GAE_LAMBDA = config.IPPO_GAE_LAMBDA
        config.CLIP_EPSILON = config.IPPO_CLIP_EPSILON
        config.ENTROPY_COEFF = config.IPPO_ENTROPY_COEFF
        config.VALUE_LOSS_COEFF = config.IPPO_VALUE_LOSS_COEFF
        config.BATCH_SIZE = config.IPPO_BATCH_SIZE
        config.N_EPOCHS = config.IPPO_N_EPOCHS
        config.HIDDEN_DIM = config.IPPO_HIDDEN_DIM
        config.ACTION_DIM = config.IPPO_ACTION_DIM
    elif algorithm == "dqn":
        config.BATCH_SIZE = 32
    elif algorithm == "qmix":
        config.HIDDEN_DIM = 128

    config.validate_config()
    return config
