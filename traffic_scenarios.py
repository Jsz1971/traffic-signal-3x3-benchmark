"""
traffic_scenarios.py — Multi-scenario traffic configuration
======================================
Key names match the TRAFFIC_SCENARIOS dict in config_3x3.py:
    "low" / "medium" / "high" / "burst"

How scenarios are implemented:
  - low / medium / high  global traffic multiplier controlled via the SUMO --scale startup option
  - burst               base traffic via --scale; during the simulation, TraCI
                        dynamically calls traci.simulation.setScale() to simulate the burst
"""

VALID_SCENARIOS = ["low", "medium", "high", "burst"]

# Fully consistent with TRAFFIC_SCENARIOS in config_3x3.py
SCENARIO_CONFIGS = {
    "low": {
        "name":        "Low traffic",
        "scale":       0.3,      # SUMO --scale value, 30% of base traffic
        "burst":       False,
        "description": "Off-peak period, sparse vehicles, free-flowing traffic",
    },
    "medium": {
        "name":        "Medium traffic",
        "scale":       0.6,      # 60% of base traffic
        "burst":       False,
        "description": "Normal weekday traffic",
    },
    "high": {
        "name":        "Peak traffic",
        "scale":       1.0,      # 100% of base traffic
        "burst":       False,
        "description": "Morning/evening rush hour, heavy traffic",
    },
    "burst": {
        "name":        "Burst traffic",
        "scale":       0.8,      # Base traffic (outside the burst period)
        "burst":       True,
        "burst_scale": 1.6,      # Traffic multiplier during the burst (0.8 × 2.0 = 1.6)
        "burst_start": 1200,     # Burst start (simulation seconds)
        "burst_end":   1800,     # Burst end (simulation seconds; lasts 600 s)
        "description": "Traffic surge in a specific period, simulating an accident or an event letting out",
    },
}


def get_scenario(name: str) -> dict:
    """
    Get the scenario configuration dict.
    Falls back to 'medium' and prints a warning if name is invalid.
    """
    if name not in SCENARIO_CONFIGS:
        print(f"[Scenario] Warning: scenario '{name}' does not exist, falling back to 'medium'")
        name = "medium"
    return SCENARIO_CONFIGS[name]


def scenario_display_name(name: str) -> str:
    """Return the scenario display name used in chart titles"""
    return SCENARIO_CONFIGS.get(name, SCENARIO_CONFIGS["medium"])["name"]
