# environment/orchestrator.py
"""
Event scheduler & injection controller.

The :class:`ScenarioOrchestrator` reads a scenario configuration dict
(typically deserialised from a YAML file in ``scenarios/``) and exposes a
timeline-based interface that the environment queries each tick.

Key design choices
------------------
* Events are pre-sorted by time at construction so look-ups are O(1)
  amortised (simple index scan).
* The orchestrator is fully stateless with respect to the simulation —
  it does not mutate the grid or network; the environment's
  ``_apply_event`` handles side-effects.
* ``reset()`` allows the same scenario to be replayed across Monte Carlo
  runs without re-parsing the config.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class ScenarioOrchestrator:
    """Schedules normal operations and attack events based on scenario config.

    Parameters
    ----------
    scenario_config : dict
        Must contain at least an ``"events"`` key (list of event dicts,
        each with a mandatory ``"time"`` field).  Additional metadata
        (``"duration"``, ``"description"``, etc.) is stored but not used
        directly by the orchestrator.
    """

    def __init__(self, scenario_config: Dict[str, Any]) -> None:
        self._raw_config = scenario_config
        self.events: List[Dict[str, Any]] = sorted(
            scenario_config.get("events", []),
            key=lambda e: e["time"],
        )
        self.current_time: int = 0
        self._event_idx: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset the orchestrator clock and event pointer to the beginning."""
        self.current_time = 0
        self._event_idx = 0

    def get_events_at(self, time: int) -> List[Dict[str, Any]]:
        """Return all events scheduled at the given simulation *time*.

        Events are consumed in order; calling this method advances the
        internal pointer past the returned events, so they will not be
        returned again on a subsequent call for the same time.
        """
        events_now: List[Dict[str, Any]] = []
        while (
            self._event_idx < len(self.events)
            and self.events[self._event_idx]["time"] == time
        ):
            events_now.append(self.events[self._event_idx])
            self._event_idx += 1
        return events_now

    def peek_next_event(self) -> Optional[Dict[str, Any]]:
        """Return the next upcoming event without consuming it, or ``None``."""
        if self._event_idx < len(self.events):
            return self.events[self._event_idx]
        return None

    def advance_time(self, step: int = 1) -> int:
        """Increment the simulation clock by *step* time units.

        Returns
        -------
        int
            The new current time after advancing.
        """
        self.current_time += step
        return self.current_time

    @property
    def total_events(self) -> int:
        """Total number of events in the loaded scenario."""
        return len(self.events)

    @property
    def remaining_events(self) -> int:
        """Number of events that have not yet been consumed."""
        return len(self.events) - self._event_idx
