"""
sumo_env_3x3.py — 3×3 road network environment (with scenario support)
=============================================
New: the traffic_scenario argument now actually takes effect
  - low / medium / high  passed to SUMO via --scale
  - burst               dynamically calls traci.simulation.setScale() during the run
"""

import os
import sys
import time
import numpy as np

# SUMO path detection
if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
else:
    for p in [
        r"C:\Program Files (x86)\Eclipse\Sumo",
        r"C:\Program Files\Eclipse\Sumo",
        r"C:\Sumo",
        r"D:\SUMO",
        r"D:\SUMO1",
    ]:
        if os.path.isdir(p):
            os.environ["SUMO_HOME"] = p
            sys.path.append(os.path.join(p, "tools"))
            print(f"[SUMO] Auto-detected path: {p}")
            break
    else:
        print("[Warning] SUMO path not detected, please set the SUMO_HOME environment variable")

try:
    import traci
except ImportError as e:
    print(f"[Error] Cannot import traci: {e}")
    sys.exit(1)

from env.sumo_env import SumoEnvironment
from traffic_scenarios import get_scenario, VALID_SCENARIOS


class SumoEnvironment3x3(SumoEnvironment):
    """
    3×3 road network environment

    traffic_scenario options: "low" / "medium" / "high" / "burst"
    """

    def __init__(self, cfg_file=None, tl_ids=None,
                 traffic_scenario="medium", **kwargs):

        # ── Scenario configuration ──────────────────────────────────────────
        self.traffic_scenario = traffic_scenario
        self._scene_cfg = get_scenario(traffic_scenario)
        print(f"[Env] Traffic scenario: {self._scene_cfg['name']}  "
              f"(scale={self._scene_cfg['scale']})")

        # ── Paths ──────────────────────────────────────────────
        if cfg_file is None:
            from config_3x3 import Config3x3
            cfg_file = Config3x3.SUMO_CFG

        if not os.path.exists(cfg_file):
            raise FileNotFoundError(f"SUMO config file does not exist: {cfg_file}")

        # ── Intersection IDs ─────────────────────────────────────────
        if tl_ids is None:
            tl_ids = [
                "n_0_0", "n_0_1", "n_0_2",
                "n_1_0", "n_1_1", "n_1_2",
                "n_2_0", "n_2_1", "n_2_2",
            ]

        self.connection_retries = 3
        self.retry_delay = 2

        super().__init__(cfg_file=cfg_file, tl_ids=tl_ids, **kwargs)

    # ── Start SUMO (inject --scale) ─────────────────────────────
    def _start_sim(self):
        """Start SUMO with retries; scenario traffic is passed via the --scale argument"""
        base_scale = self._scene_cfg["scale"]

        sumo_cmd = [
            "sumo-gui" if self.gui else "sumo",
            "-c", self.cfg_file,
            "--quit-on-end",         "true",
            "--waiting-time-memory", "1000",
            "--time-to-teleport",    "300",
            "--no-step-log",         "true",
            "--scale",               str(base_scale),   # ← Scenario traffic multiplier
        ]
        if self.random_seed is not None:
            sumo_cmd += ["--seed", str(int(self.random_seed))]
        else:
            sumo_cmd += ["--random", "false"]
        if self.gui:
            sumo_cmd.insert(1, "--start")

        last_err = None
        for attempt in range(self.connection_retries):
            try:
                try:
                    traci.close()
                except Exception:
                    pass
                time.sleep(self.retry_delay)
                traci.start(sumo_cmd, label=self._conn_label)
                self._is_connected = True
                return
            except Exception as e:
                last_err = e
                print(f"[SUMO] Connection failed ({attempt+1}/{self.connection_retries}): {e}")
                if attempt < self.connection_retries - 1:
                    time.sleep(self.retry_delay)
        raise ConnectionError(f"Cannot connect to SUMO: {last_err}")

    # ── step: dynamically switch traffic in the burst scenario ────────────────────────────
    def step(self, actions):
        """
        On top of the parent step, in the burst scenario, when simulation time enters the burst window,
        traci.simulation.setScale() is called dynamically to switch the traffic multiplier.
        """
        # Burst scenario: check the current simulation time before applying actions
        if self._scene_cfg.get("burst", False):
            try:
                sim_time = traci.simulation.getTime()
                burst_start = self._scene_cfg["burst_start"]
                burst_end   = self._scene_cfg["burst_end"]
                target_scale = (
                    self._scene_cfg["burst_scale"]
                    if burst_start <= sim_time < burst_end
                    else self._scene_cfg["scale"]
                )
                traci.simulation.setScale(target_scale)
            except Exception:
                pass  # Silently skip if setScale is unavailable; does not affect training

        try:
            return super().step(actions)
        except traci.TraCIException as e:
            print(f"[Error] Step execution failed: {e}")
            obs = [np.zeros(self.obs_dim) for _ in range(self.num_agents)]
            return (obs, np.zeros(self.global_state_dim),
                    [0.0] * self.num_agents, True, {"error": str(e)})

    # ── reset ─────────────────────────────────────────────────
    def reset(self):
        try:
            self._close_sim()
            time.sleep(1)
            return super().reset()
        except Exception as e:
            print(f"[Error] Reset failed: {e}")
            try:
                self.close()
                time.sleep(2)
                self._conn_label = f"sumo_conn_{int(time.time()*1000)}"
                self._start_sim()
                return super().reset()
            except Exception as e2:
                raise RuntimeError(f"Environment reset failed: {e2}")


# ── Factory function ─────────────────────────────────────────────────

def create_3x3_env(gui=False, sim_steps=3600,
                   config_file=None, traffic_scenario="medium",
                   random_seed=None):
    """
    Create the 3×3 road network environment.

    Parameters
    ----
    traffic_scenario : str
        Traffic scenario, one of "low" / "medium" / "high" / "burst"
    """
    from config_3x3 import Config3x3

    if config_file is None:
        config_file = Config3x3.SUMO_CFG
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"SUMO config file does not exist: {config_file}")

    try:
        traci.close()
    except Exception:
        pass

    return SumoEnvironment3x3(
        cfg_file=config_file,
        tl_ids=Config3x3.TL_IDS,
        delta_t=5,
        yellow_time=3,
        min_green=5,
        max_green=50,
        sim_steps=sim_steps,
        gui=gui,
        traffic_scenario=traffic_scenario,
        random_seed=random_seed,
    )
