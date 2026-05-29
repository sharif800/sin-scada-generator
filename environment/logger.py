# environment/logger.py
"""
Data logging and output schema definitions.

The :class:`DataLogger` collects three synchronised streams of information
during a simulation run:

1. **Network logs** – packet-level records (Modbus polls, commands, floods).
2. **Physical logs** – time-series snapshots of grid state (frequency,
   voltages, loads).
3. **Event logs** – ground-truth annotations marking when and what type
   of benign/malicious event occurred.

All records are watermarked with ``is_synthetic = True`` so downstream
consumers can unambiguously identify synthetic origins.

The ``export()`` helper can serialise the three streams to CSV / JSON or
return a merged ``pandas.DataFrame`` ready for the CNN–LSTM IDS pipeline.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional


class DataLogger:
    """Logs synthetic network traffic, physical states, and ground-truth events.

    Attributes
    ----------
    network_logs : list[dict]
        Packet-level records.
    physical_logs : list[dict]
        Grid state snapshots per time step.
    event_logs : list[dict]
        Annotated event records (attack labels, fault types, etc.).
    """

    def __init__(self) -> None:
        self.network_logs: List[Dict[str, Any]] = []
        self.physical_logs: List[Dict[str, Any]] = []
        self.event_logs: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def log_packet(self, packet_info: Dict[str, Any]) -> None:
        """Record a network packet, watermarked as synthetic."""
        packet_info["is_synthetic"] = True
        self.network_logs.append(packet_info)

    def log_physical(self, phys_state: Dict[str, Any]) -> None:
        """Record a physical state snapshot, watermarked as synthetic."""
        phys_state["is_synthetic"] = True
        self.physical_logs.append(phys_state)

    def log_event(self, event: Dict[str, Any]) -> None:
        """Record a ground-truth event annotation."""
        event["time_logged"] = event.get("time", None)
        self.event_logs.append(event)

    # ------------------------------------------------------------------
    # Export helpers
    # ------------------------------------------------------------------

    def export(
        self,
        output_dir: str = "output",
        fmt: str = "csv",
    ) -> Optional[Any]:
        """Persist logs to disk and optionally return a merged DataFrame.

        Parameters
        ----------
        output_dir : str
            Directory to write files into (created if missing).
        fmt : {"csv", "json", "dataframe"}
            Output format.  ``"dataframe"`` requires ``pandas``.

        Returns
        -------
        pandas.DataFrame or None
            A merged frame when *fmt* is ``"dataframe"``; otherwise ``None``
            (data is written to files).
        """
        os.makedirs(output_dir, exist_ok=True)

        if fmt == "json":
            self._write_json(output_dir)
        elif fmt == "dataframe":
            return self._to_dataframe()
        else:  # default: csv
            self._write_csv(output_dir)

        return None

    def summary(self) -> Dict[str, int]:
        """Return a quick count of records in each stream."""
        return {
            "network_packets": len(self.network_logs),
            "physical_snapshots": len(self.physical_logs),
            "events": len(self.event_logs),
        }

    # ------------------------------------------------------------------
    # Internal serialisation
    # ------------------------------------------------------------------

    @staticmethod
    def _write_dicts_csv(path: str, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        fieldnames = list(rows[0].keys())
        # Collect any extra fields from later rows
        for row in rows:
            for k in row:
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def _write_csv(self, output_dir: str) -> None:
        self._write_dicts_csv(
            os.path.join(output_dir, "network_logs.csv"), self.network_logs
        )
        self._write_dicts_csv(
            os.path.join(output_dir, "physical_logs.csv"), self.physical_logs
        )
        self._write_dicts_csv(
            os.path.join(output_dir, "event_logs.csv"), self.event_logs
        )

    def _write_json(self, output_dir: str) -> None:
        for name, data in [
            ("network_logs", self.network_logs),
            ("physical_logs", self.physical_logs),
            ("event_logs", self.event_logs),
        ]:
            path = os.path.join(output_dir, f"{name}.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, default=str)

    def _to_dataframe(self) -> Any:
        """Merge logs into a single pandas DataFrame, indexed by time_step."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for DataFrame export. "
                "Install it with: pip install pandas"
            ) from exc

        df_phys = pd.DataFrame(self.physical_logs)
        df_net = pd.DataFrame(self.network_logs)
        df_evt = pd.DataFrame(self.event_logs)

        # Tag each stream before merge
        if not df_net.empty:
            df_net["log_type"] = "network"
        if not df_phys.empty:
            df_phys["log_type"] = "physical"
        if not df_evt.empty:
            df_evt["log_type"] = "event"

        merged = pd.concat([df_phys, df_net, df_evt], ignore_index=True)
        return merged
