# environment/sin_power_env.py
"""
Gym-like SCADA power environment (agent & main loop).

The :class:`SINPowerEnv` class provides an OpenAI-Gym-compatible environment
for simulating a SCADA-controlled power system in a SIN (Sistema
Interligado Nacional) context.  It coordinates four sub-components:

1. :class:`PowerSimulatorAdapter` — synthetic grid physics.
2. :class:`SCADANetworkAdapter` — Modbus-style network telemetry.
3. :class:`ScenarioOrchestrator` — event timeline from YAML config.
4. :class:`DataLogger` — synchronised data collection & export.

The environment supports both autonomous (scripted scenario) and
agent-controlled (RL / adversarial) operation via a discrete action space.

Safety
------
* ``SIMULATION_ONLY = True`` is enforced at import time.
* All adapters are local stubs — no real network or hardware I/O.
* Every logged record carries ``is_synthetic = True``.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional, Tuple

# Attempt to use OpenAI Gym if available; gracefully degrade otherwise.
try:
    import gymnasium as gym
    from gymnasium import spaces
    BaseEnv = gym.Env
except ImportError:
    try:
        import gym
        from gym import spaces
        BaseEnv = gym.Env  # type: ignore[assignment]
    except ImportError:
        BaseEnv = object  # type: ignore[assignment,misc]
        spaces = None  # type: ignore[assignment]

from .power_sim_adapter import PowerSimulatorAdapter
from .scada_net_adapter import SCADANetworkAdapter
from .orchestrator import ScenarioOrchestrator
from .logger import DataLogger

# ---------------------------------------------------------------------------
# Safety gate
# ---------------------------------------------------------------------------
SIMULATION_ONLY: bool = True
if not SIMULATION_ONLY:
    raise RuntimeError(
        "SIMULATION_ONLY must be True. "
        "This agent is for simulation use only — it must NEVER connect to "
        "real SCADA/ICS infrastructure."
    )


class SINPowerEnv(BaseEnv):
    """OpenAI Gym-like environment for a SCADA-controlled SIN power system.

    Parameters
    ----------
    scenario_config : dict
        Scenario description including ``duration``, ``events``,
        ``power_system``, ``network_topology``, and ``action_meanings``.
    seed : int, optional
        Random seed for reproducibility.
    """

    metadata: Dict[str, Any] = {"render.modes": ["human"]}

    def __init__(
        self,
        scenario_config: Dict[str, Any],
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.scenario_config = scenario_config
        self.scenario_duration: int = scenario_config.get("duration", 1000)

        # ----- sub-components -----
        self.power_sim = PowerSimulatorAdapter(
            config=scenario_config.get("power_system"),
        )
        self.scada_net = SCADANetworkAdapter(
            topology=scenario_config.get("network_topology"),
        )
        self.orchestrator = ScenarioOrchestrator(scenario_config)
        self.logger = DataLogger()

        # ----- action / observation spaces -----
        self.action_meanings: Dict[int, str] = scenario_config.get(
            "action_meanings", {0: "no_attack"}
        )
        self._obs_dim: int = scenario_config.get("obs_dim", 10)

        if spaces is not None:
            self.action_space = spaces.Discrete(len(self.action_meanings))
            self.observation_space = spaces.Box(
                low=-1e6, high=1e6,
                shape=(self._obs_dim,),
                dtype=np.float32,
            )
        else:
            self.action_space = None  # type: ignore[assignment]
            self.observation_space = None  # type: ignore[assignment]

        self.current_time: int = 0

        if seed is not None:
            self._set_seed(seed)

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Reset the simulation environment to its initial state.

        Returns
        -------
        observation : list[float]
            Initial observation vector.
        """
        if seed is not None:
            self._set_seed(seed)

        self.orchestrator.reset()
        self.current_time = 0
        self.power_sim.connect()
        self.scada_net.connect()
        self.logger = DataLogger()
        return self._get_observation()

    def step(
        self, action: int = 0
    ) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        """Advance the simulation by one tick.

        Parameters
        ----------
        action : int
            Agent action index (0 = no attack by convention).

        Returns
        -------
        observation : list[float]
        reward : float
        done : bool
        info : dict
        """
        if not SIMULATION_ONLY:
            raise RuntimeError("Environment is not in simulation-only mode!")

        # 1. Apply agent action (if adversarial)
        control_actions: Dict[str, Any] = {}
        if action != 0 and action in self.action_meanings:
            event = {
                "time": self.current_time,
                "action": self.action_meanings[action],
                "source": "agent",
            }
            self._apply_event(event, control_actions)

        # 2. Apply scheduled scenario events
        for event in self.orchestrator.get_events_at(self.current_time):
            self._apply_event(event, control_actions)

        # 3. Step the physical & network simulations
        phys_state = self.power_sim.step(control_actions=control_actions)
        phys_state["sim_time"] = self.current_time
        net_packet = self.scada_net.read_measurements()
        net_packet["sim_time"] = self.current_time

        # 4. Log outputs
        self.logger.log_physical(phys_state)
        self.logger.log_packet(net_packet)

        # 5. Advance clock
        self.current_time = self.orchestrator.advance_time(step=1)

        # 6. Build observation
        obs = self._get_observation(phys_state=phys_state)

        # 7. Termination check
        done = self.current_time >= self.scenario_duration

        # Reward stub — override in subclass for RL use
        reward = 0.0
        info: Dict[str, Any] = {"time": self.current_time}

        return obs, reward, done, info

    def close(self) -> None:
        """Clean up simulation resources."""
        self.scada_net.disconnect()
        self.power_sim.disconnect()

    # ------------------------------------------------------------------
    # Convenience runner
    # ------------------------------------------------------------------

    def run_scenario(self, verbose: bool = False) -> DataLogger:
        """Run the full scenario with no adversarial agent (action=0).

        Returns
        -------
        DataLogger
            The populated logger with all three log streams.
        """
        self.reset()
        done = False
        step_count = 0
        while not done:
            _, _, done, _ = self.step(action=0)
            step_count += 1
            if verbose and step_count % 100 == 0:
                print(f"  [SINPowerEnv] step {step_count} / {self.scenario_duration}")
        self.close()
        if verbose:
            print(f"  [SINPowerEnv] finished — {self.logger.summary()}")
        return self.logger

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_event(
        self,
        event: Dict[str, Any],
        control_actions: Dict[str, Any],
    ) -> None:
        """Inject an event into the simulation (benign or malicious)."""
        self.logger.log_event(event)

        action_type = event.get("action", "")

        if action_type == "open_breaker":
            pkt = self.scada_net.send_command(
                source=event.get("source", "attacker"),
                target=event.get("target", "PLC1"),
                command="OPEN_BREAKER",
            )
            self.logger.log_packet(pkt)
            control_actions["open_breaker"] = True

        elif action_type == "close_breaker":
            pkt = self.scada_net.send_command(
                source=event.get("source", "operator"),
                target=event.get("target", "PLC1"),
                command="CLOSE_BREAKER",
            )
            self.logger.log_packet(pkt)
            control_actions["close_breaker"] = True

        elif action_type == "dos_attack":
            flood_pkts = self.scada_net.inject_dos(
                target=event.get("target", "HMI"),
                flood_count=event.get("flood_count", 50),
            )
            for pkt in flood_pkts:
                self.logger.log_packet(pkt)

        elif action_type == "gen_trip":
            self.power_sim.apply_fault("gen_trip")

        # Extend with additional event types as needed.

    def _get_observation(
        self, phys_state: Optional[Dict[str, Any]] = None
    ) -> List[float]:
        """Build a fixed-size numeric observation vector.

        The observation encodes the most recent physical measurements.
        Override this method for richer feature engineering.
        """
        if phys_state is None:
            return [0.0] * self._obs_dim

        # Extract numeric values from phys_state
        numeric_vals: List[float] = []
        for key in sorted(phys_state.keys()):
            val = phys_state[key]
            if isinstance(val, (int, float)):
                numeric_vals.append(float(val))

        # Pad or truncate to fixed dimension
        if len(numeric_vals) < self._obs_dim:
            numeric_vals.extend([0.0] * (self._obs_dim - len(numeric_vals)))
        return numeric_vals[: self._obs_dim]

    @staticmethod
    def _set_seed(seed: int) -> None:
        import random
        random.seed(seed)
        np.random.seed(seed)
