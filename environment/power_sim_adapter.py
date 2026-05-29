# environment/power_sim_adapter.py
"""
Adapter for interfacing with a power system simulator (e.g., GridLAB-D, OpenDSS).

This module wraps the external simulator behind a standardised API so that
the core :class:`SINPowerEnv` environment never depends on a specific
simulator implementation.  The stub below returns plausible synthetic
measurements; replace the body of each method when integrating a real
simulator.

Design notes
------------
* **Dependency inversion** – the environment imports only this adapter's
  interface; the concrete simulator can be swapped without touching env code.
* **Safety** – ``connect()`` never opens real hardware channels.  The flag
  ``SIMULATION_ONLY`` in ``sin_power_env.py`` is the authoritative gate.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Optional


class PowerSimulatorAdapter:
    """Stub adapter for the power system simulator (e.g., GridLAB-D, OpenDSS).

    Parameters
    ----------
    config : dict, optional
        Grid model parameters such as base load, number of buses, nominal
        voltage, etc.  Passed straight from the scenario YAML.
    """

    # Default physical parameters (SIN-inspired)
    _NOMINAL_FREQ_HZ: float = 60.0          # Brazilian grid frequency
    _NOMINAL_VOLTAGE_PU: float = 1.0        # per-unit voltage
    _FREQ_NOISE_STD: float = 0.02           # small frequency jitter (Hz)
    _VOLTAGE_NOISE_STD: float = 0.005       # voltage jitter (p.u.)

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = config or {}
        self.connected: bool = False
        self._step_count: int = 0
        self._base_load_mw: float = self.config.get("base_load", 5.0)
        self._num_buses: int = self.config.get("num_buses", 3)
        self._breaker_open: bool = False  # track breaker state for attack sim

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Initialise the power system simulation (no real hardware)."""
        self.connected = True
        self._step_count = 0
        self._breaker_open = False

    def step(self, control_actions: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Advance the power simulation by one time step.

        Parameters
        ----------
        control_actions : dict, optional
            Actions to apply this tick (e.g., ``{'open_breaker': True}``).

        Returns
        -------
        dict
            Snapshot of key physical measurements for the current tick.
        """
        control_actions = control_actions or {}

        # Handle control actions
        if control_actions.get("open_breaker"):
            self._breaker_open = True
        if control_actions.get("close_breaker"):
            self._breaker_open = False

        self._step_count += 1

        # Build synthetic but plausible measurements
        state: Dict[str, Any] = {
            "time_step": self._step_count,
            "frequency_hz": self._synthetic_frequency(),
            "total_load_mw": self._synthetic_load(),
        }

        # Per-bus voltages
        for bus_idx in range(1, self._num_buses + 1):
            state[f"bus{bus_idx}_voltage_pu"] = self._synthetic_voltage(bus_idx)

        return state

    def apply_fault(self, fault_type: str, **kwargs: Any) -> None:
        """Apply a physical fault to the simulated grid.

        Parameters
        ----------
        fault_type : str
            E.g. ``"gen_trip"``, ``"line_fault"``.
        """
        if fault_type == "gen_trip":
            # Simulate sudden load/generation imbalance
            self._base_load_mw *= 1.15  # load increases relative to gen
        elif fault_type == "line_fault":
            pass  # stub – could reduce voltage at a bus
        # Extend with more fault types as needed.

    def disconnect(self) -> None:
        """Clean up simulation resources."""
        self.connected = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _synthetic_frequency(self) -> float:
        """Return a plausible frequency reading (Hz)."""
        base = self._NOMINAL_FREQ_HZ
        # If breaker is open the grid is disturbed – model a small droop
        if self._breaker_open:
            base -= 0.15
        # Add small sinusoidal variation + Gaussian noise
        variation = 0.01 * math.sin(2 * math.pi * self._step_count / 120)
        noise = random.gauss(0, self._FREQ_NOISE_STD)
        return round(base + variation + noise, 4)

    def _synthetic_voltage(self, bus_idx: int) -> float:
        """Return a per-unit voltage for a given bus."""
        base = self._NOMINAL_VOLTAGE_PU
        if self._breaker_open and bus_idx == 1:
            base -= 0.08  # voltage sag on affected bus
        noise = random.gauss(0, self._VOLTAGE_NOISE_STD)
        return round(base + noise, 4)

    def _synthetic_load(self) -> float:
        """Return the total system load (MW) with a diurnal-like pattern."""
        # Simple sinusoidal load curve (period ~24 h ≈ 86400 steps at 1 s/step)
        diurnal = 0.3 * math.sin(2 * math.pi * self._step_count / 86400)
        noise = random.gauss(0, 0.05)
        return round(self._base_load_mw + diurnal + noise, 4)
