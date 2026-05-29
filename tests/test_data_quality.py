# tests/test_data_quality.py
"""
Statistical realism checks for synthetic SCADA data.

These tests verify that the generated physical measurements fall within
plausible ranges for a Brazilian (SIN) power system.  They serve as
lightweight "data quality gates" that can be run after every code change.

Run with:  python -m pytest tests/test_data_quality.py -v
"""

from __future__ import annotations

import statistics

import pytest

from environment.sin_power_env import SINPowerEnv


@pytest.fixture
def long_scenario_logger():
    """Run a 500-step scenario and return the populated DataLogger."""
    scenario = {
        "duration": 500,
        "events": [
            {"time": 200, "action": "open_breaker", "source": "attacker", "target": "PLC1"},
            {"time": 350, "action": "gen_trip"},
        ],
        "power_system": {"base_load": 5.0, "num_buses": 3},
    }
    env = SINPowerEnv(scenario, seed=42)
    logger = env.run_scenario()
    return logger


class TestFrequencyRealism:
    """Verify that simulated grid frequency stays within realistic bounds."""

    def test_frequency_within_range(self, long_scenario_logger):
        """All frequency readings should be within ±1 Hz of 60 Hz."""
        freqs = [
            r["frequency_hz"]
            for r in long_scenario_logger.physical_logs
            if "frequency_hz" in r
        ]
        assert freqs, "No frequency data recorded."
        for f in freqs:
            assert 58.5 <= f <= 61.5, f"Frequency {f} Hz out of realistic range"

    def test_mean_frequency_near_nominal(self, long_scenario_logger):
        """Mean frequency should be close to 60 Hz under normal + minor attack."""
        freqs = [
            r["frequency_hz"]
            for r in long_scenario_logger.physical_logs
            if "frequency_hz" in r
        ]
        mean_freq = statistics.mean(freqs)
        assert 59.5 <= mean_freq <= 60.5, f"Mean frequency {mean_freq} Hz too far from nominal"


class TestVoltageRealism:
    """Verify that per-unit voltages stay within realistic bounds."""

    def test_voltages_within_range(self, long_scenario_logger):
        """All bus voltages should be within 0.85–1.15 p.u."""
        for record in long_scenario_logger.physical_logs:
            for key, val in record.items():
                if "voltage_pu" in key:
                    assert 0.85 <= val <= 1.15, (
                        f"{key} = {val} p.u. out of realistic range"
                    )


class TestLoadRealism:
    """Verify that total load values are non-negative and bounded."""

    def test_load_positive(self, long_scenario_logger):
        loads = [
            r["total_load_mw"]
            for r in long_scenario_logger.physical_logs
            if "total_load_mw" in r
        ]
        assert loads, "No load data recorded."
        for load in loads:
            assert load > 0, f"Negative load {load} MW is unrealistic."

    def test_load_bounded(self, long_scenario_logger):
        loads = [
            r["total_load_mw"]
            for r in long_scenario_logger.physical_logs
            if "total_load_mw" in r
        ]
        for load in loads:
            assert load < 100, f"Load {load} MW unexpectedly high for this model."


class TestSyntheticWatermark:
    """Ensure every record is marked as synthetic."""

    def test_all_physical_logs_watermarked(self, long_scenario_logger):
        for r in long_scenario_logger.physical_logs:
            assert r.get("is_synthetic") is True

    def test_all_network_logs_watermarked(self, long_scenario_logger):
        for r in long_scenario_logger.network_logs:
            assert r.get("is_synthetic") is True


class TestLogCompleteness:
    """Verify that all three log streams are populated."""

    def test_has_physical_logs(self, long_scenario_logger):
        assert len(long_scenario_logger.physical_logs) == 500

    def test_has_network_logs(self, long_scenario_logger):
        assert len(long_scenario_logger.network_logs) > 0

    def test_has_event_logs(self, long_scenario_logger):
        assert len(long_scenario_logger.event_logs) >= 2  # at least two events
