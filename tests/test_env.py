# tests/test_env.py
"""
Unit tests for the SINPowerEnv environment behaviour and safety guards.

Run with:  python -m pytest tests/test_env.py -v
"""

from __future__ import annotations

import pytest

from environment.sin_power_env import SINPowerEnv, SIMULATION_ONLY


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def minimal_scenario() -> dict:
    """A minimal 10-step scenario with no events."""
    return {"duration": 10, "events": []}


@pytest.fixture
def attack_scenario() -> dict:
    """Short scenario with a single attack event."""
    return {
        "duration": 20,
        "events": [
            {"time": 5, "action": "open_breaker", "source": "attacker", "target": "PLC1"},
        ],
        "action_meanings": {0: "no_attack", 1: "open_breaker"},
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSimulationOnlyGuard:
    """Verify that the SIMULATION_ONLY safety flag is active."""

    def test_flag_is_true(self):
        assert SIMULATION_ONLY is True, (
            "SIMULATION_ONLY must always be True in the shipped code."
        )


class TestEnvironmentLifecycle:
    """Basic create → reset → step → close lifecycle."""

    def test_reset_returns_observation(self, minimal_scenario):
        env = SINPowerEnv(minimal_scenario)
        obs = env.reset()
        assert obs is not None
        assert len(obs) == 10  # default obs_dim

    def test_step_returns_four_tuple(self, minimal_scenario):
        env = SINPowerEnv(minimal_scenario)
        env.reset()
        result = env.step(action=0)
        assert len(result) == 4
        obs, reward, done, info = result
        assert isinstance(obs, list)
        assert isinstance(done, bool)

    def test_scenario_terminates(self, minimal_scenario):
        env = SINPowerEnv(minimal_scenario)
        env.reset()
        done = False
        step_count = 0
        while not done and step_count < 50:
            _, _, done, _ = env.step(action=0)
            step_count += 1
        env.close()
        assert done, "Scenario should terminate after 'duration' steps."
        assert step_count == minimal_scenario["duration"]


class TestDataLogging:
    """Verify that logs are populated correctly during a run."""

    def test_physical_logs_populated(self, minimal_scenario):
        env = SINPowerEnv(minimal_scenario)
        env.reset()
        for _ in range(minimal_scenario["duration"]):
            env.step(action=0)
        env.close()
        assert len(env.logger.physical_logs) == minimal_scenario["duration"]

    def test_network_logs_populated(self, minimal_scenario):
        env = SINPowerEnv(minimal_scenario)
        env.reset()
        for _ in range(minimal_scenario["duration"]):
            env.step(action=0)
        env.close()
        assert len(env.logger.network_logs) >= minimal_scenario["duration"]

    def test_synthetic_watermark(self, minimal_scenario):
        env = SINPowerEnv(minimal_scenario)
        env.reset()
        env.step(action=0)
        env.close()
        for record in env.logger.physical_logs:
            assert record.get("is_synthetic") is True
        for record in env.logger.network_logs:
            assert record.get("is_synthetic") is True

    def test_no_events_logged_without_scenario_events(self, minimal_scenario):
        env = SINPowerEnv(minimal_scenario)
        env.reset()
        for _ in range(minimal_scenario["duration"]):
            env.step(action=0)
        env.close()
        assert env.logger.event_logs == []


class TestEventInjection:
    """Verify that scenario events are applied and logged."""

    def test_attack_event_logged(self, attack_scenario):
        env = SINPowerEnv(attack_scenario)
        env.reset()
        done = False
        while not done:
            _, _, done, _ = env.step(action=0)
        env.close()
        actions = [e.get("action") for e in env.logger.event_logs]
        assert "open_breaker" in actions

    def test_agent_action_injection(self, attack_scenario):
        env = SINPowerEnv(attack_scenario)
        env.reset()
        # Manually inject action=1 at step 0
        env.step(action=1)
        env.close()
        actions = [e.get("action") for e in env.logger.event_logs]
        assert "open_breaker" in actions

    def test_network_command_packet_created(self, attack_scenario):
        env = SINPowerEnv(attack_scenario)
        env.reset()
        done = False
        while not done:
            _, _, done, _ = env.step(action=0)
        env.close()
        commands = [
            p.get("command") for p in env.logger.network_logs
            if p.get("command") == "OPEN_BREAKER"
        ]
        assert len(commands) >= 1


class TestRunScenario:
    """Verify the convenience runner."""

    def test_run_scenario_returns_logger(self, minimal_scenario):
        env = SINPowerEnv(minimal_scenario)
        logger = env.run_scenario()
        assert logger is not None
        summary = logger.summary()
        assert summary["physical_snapshots"] == minimal_scenario["duration"]
