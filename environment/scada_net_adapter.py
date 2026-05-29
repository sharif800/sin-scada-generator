# environment/scada_net_adapter.py
"""
Adapter for SCADA network communications (Modbus message emulation).

This stub simulates network-level telemetry exchanges between PLCs, RTUs,
and the HMI/Master without opening real sockets.  Each "packet" is
represented as a Python dict with fields inspired by Modbus/TCP framing and
common ICS traffic datasets (e.g., fields found in the Mississippi State
gas-pipeline or power-system datasets).

When integrating a real network simulator (NS-3, Mininet, or a live Modbus
test-bed), replace the body of each method while keeping the signature.
"""

from __future__ import annotations

import random
import time as _time
from typing import Any, Dict, List, Optional


class SCADANetworkAdapter:
    """Stub adapter for SCADA network communications (messages, telemetry).

    Parameters
    ----------
    topology : dict, optional
        Network topology description (node addresses, protocol config).
        Expected keys: ``nodes`` (list of node IDs), ``protocol`` (str).
    """

    _MODBUS_FUNCTION_CODES: Dict[str, int] = {
        "read_coils": 1,
        "read_holding_registers": 3,
        "write_single_coil": 5,
        "write_single_register": 6,
        "read_input_registers": 4,
    }

    def __init__(self, topology: Optional[Dict[str, Any]] = None) -> None:
        self.topology: Dict[str, Any] = topology or {}
        self.nodes: List[str] = self.topology.get("nodes", ["PLC1", "PLC2", "HMI"])
        self.protocol: str = self.topology.get("protocol", "modbus_tcp")
        self.connected: bool = False
        self._packet_seq: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Set up virtual network environment (simulation only)."""
        self.connected = True
        self._packet_seq = 0

    def send_command(
        self,
        source: str,
        target: str,
        command: str,
        *,
        function_code: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Simulate sending a control command from *source* to *target*.

        Parameters
        ----------
        source, target : str
            Node identifiers (e.g., ``"HMI"``, ``"PLC1"``).
        command : str
            Human-readable command label (e.g., ``"OPEN_BREAKER"``).
        function_code : int, optional
            Modbus function code override; auto-selected if omitted.

        Returns
        -------
        dict
            A packet-info dictionary describing the emulated message.
        """
        self._packet_seq += 1
        fc = function_code or self._MODBUS_FUNCTION_CODES.get("write_single_coil", 5)
        packet: Dict[str, Any] = {
            "seq": self._packet_seq,
            "timestamp": _time.time(),
            "protocol": self.protocol,
            "src": source,
            "dst": target,
            "function_code": fc,
            "command": command,
            "payload_bytes": random.randint(8, 64),
            "is_response": False,
        }
        return packet

    def read_measurements(self, requester: str = "HMI") -> Dict[str, Any]:
        """Simulate reading sensor/telemetry data from SCADA network.

        Mimics a Modbus "Read Holding Registers" poll from the *requester*
        to a randomly selected PLC node.

        Returns
        -------
        dict
            A packet-info dictionary representing the poll response.
        """
        if not self.nodes:
            return {}

        target = random.choice([n for n in self.nodes if n != requester] or self.nodes)
        self._packet_seq += 1

        packet: Dict[str, Any] = {
            "seq": self._packet_seq,
            "timestamp": _time.time(),
            "protocol": self.protocol,
            "src": target,
            "dst": requester,
            "function_code": self._MODBUS_FUNCTION_CODES["read_holding_registers"],
            "command": "POLL_RESPONSE",
            "payload_bytes": random.randint(12, 128),
            "is_response": True,
            "register_values": [
                round(random.uniform(0, 100), 2) for _ in range(4)
            ],
        }
        return packet

    def inject_dos(self, target: str, *, flood_count: int = 50) -> List[Dict[str, Any]]:
        """Simulate a denial-of-service flood against *target*.

        Parameters
        ----------
        target : str
            Node to flood.
        flood_count : int
            Number of junk packets to generate.

        Returns
        -------
        list[dict]
            The generated flood packets (for logging).
        """
        packets: List[Dict[str, Any]] = []
        for _ in range(flood_count):
            self._packet_seq += 1
            pkt: Dict[str, Any] = {
                "seq": self._packet_seq,
                "timestamp": _time.time(),
                "protocol": self.protocol,
                "src": "attacker",
                "dst": target,
                "function_code": 0,  # invalid / junk
                "command": "DOS_FLOOD",
                "payload_bytes": random.randint(64, 1500),
                "is_response": False,
            }
            packets.append(pkt)
        return packets

    def disconnect(self) -> None:
        """Tear down the virtual network environment."""
        self.connected = False
