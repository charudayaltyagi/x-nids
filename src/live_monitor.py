"""Opt-in local packet-header capture and CIC-IDS flow feature extraction."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scapy.all import AsyncSniffer, IP, IPv6, TCP, UDP, conf

from src.explain import predict_with_explanation

MAX_ACTIVE_FLOWS = 20_000
MAX_PENDING_FLOWS = 512
MAX_RECENT_EVENTS = 200


def _mean(values: list[float]) -> float:
    """Return a finite arithmetic mean, or zero when no values are available."""
    return float(np.mean(values)) if values else 0.0


def _std(values: list[float]) -> float:
    """Return sample standard deviation when at least two values are available."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _summary(values: list[float]) -> tuple[float, float, float, float]:
    """Return max, min, mean, and sample standard deviation for lengths."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    return max(values), min(values), _mean(values), _std(values)


@dataclass
class FlowStats:
    """Header-only statistics for one bidirectional TCP or UDP flow."""

    protocol: str
    source_address: str
    destination_address: str
    source_port: int
    destination_port: int
    first_seen: float
    last_seen: float
    packet_times: list[float] = field(default_factory=list)
    forward_times: list[float] = field(default_factory=list)
    backward_times: list[float] = field(default_factory=list)
    forward_lengths: list[float] = field(default_factory=list)
    backward_lengths: list[float] = field(default_factory=list)
    forward_header_lengths: list[float] = field(default_factory=list)
    backward_header_lengths: list[float] = field(default_factory=list)
    tcp_flags: list[int] = field(default_factory=list)
    forward_flags: list[int] = field(default_factory=list)
    backward_flags: list[int] = field(default_factory=list)
    forward_windows: list[int] = field(default_factory=list)
    backward_windows: list[int] = field(default_factory=list)
    forward_data_packets: int = 0
    minimum_forward_segment_size: float = 0.0

    @property
    def packet_count(self) -> int:
        """Return the number of packet-header records retained in this flow."""
        return len(self.packet_times)

    def add_packet(
        self,
        source_address: str,
        destination_address: str,
        source_port: int,
        destination_port: int,
        packet_length: float,
        header_length: float,
        payload_length: float,
        timestamp: float,
        flags: int = 0,
        window: int = 0,
    ) -> None:
        """Add header-derived statistics without retaining a packet or its payload."""
        forward = (
            source_address == self.source_address
            and destination_address == self.destination_address
            and source_port == self.source_port
            and destination_port == self.destination_port
        )
        backward = (
            source_address == self.destination_address
            and destination_address == self.source_address
            and source_port == self.destination_port
            and destination_port == self.source_port
        )
        if not forward and not backward:
            raise ValueError("Packet endpoints do not belong to this flow")

        packet_time = float(timestamp)
        self.packet_times.append(packet_time)
        self.last_seen = max(self.last_seen, packet_time)
        self.tcp_flags.append(flags)
        if forward:
            self.forward_times.append(packet_time)
            self.forward_lengths.append(float(packet_length))
            self.forward_header_lengths.append(float(header_length))
            self.forward_flags.append(flags)
            self.forward_windows.append(int(window))
            if payload_length > 0:
                self.forward_data_packets += 1
            if self.minimum_forward_segment_size == 0.0:
                self.minimum_forward_segment_size = float(header_length)
            else:
                self.minimum_forward_segment_size = min(
                    self.minimum_forward_segment_size,
                    float(header_length),
                )
        else:
            self.backward_times.append(packet_time)
            self.backward_lengths.append(float(packet_length))
            self.backward_header_lengths.append(float(header_length))
            self.backward_flags.append(flags)
            self.backward_windows.append(int(window))

    def to_features(self) -> dict[str, float]:
        """Build the CIC-IDS2017 numeric feature mapping expected by the model."""
        forward_count = len(self.forward_lengths)
        backward_count = len(self.backward_lengths)
        packet_lengths = self.forward_lengths + self.backward_lengths
        forward_bytes = float(sum(self.forward_lengths))
        backward_bytes = float(sum(self.backward_lengths))
        total_bytes = forward_bytes + backward_bytes
        packet_count = len(packet_lengths)
        duration_seconds = max(0.0, self.last_seen - self.first_seen)
        duration_us = duration_seconds * 1_000_000.0

        flow_iat = np.diff(self.packet_times).tolist()
        forward_iat = np.diff(self.forward_times).tolist()
        backward_iat = np.diff(self.backward_times).tolist()
        flow_iat_us = [value * 1_000_000.0 for value in flow_iat]
        forward_iat_us = [value * 1_000_000.0 for value in forward_iat]
        backward_iat_us = [value * 1_000_000.0 for value in backward_iat]

        forward_max, forward_min, forward_mean, forward_std = _summary(
            self.forward_lengths
        )
        backward_max, backward_min, backward_mean, backward_std = _summary(
            self.backward_lengths
        )
        packet_max, packet_min, packet_mean, packet_std = _summary(packet_lengths)
        flow_iat_max, flow_iat_min, flow_iat_mean, flow_iat_std = _summary(flow_iat_us)
        forward_iat_max, forward_iat_min, forward_iat_mean, forward_iat_std = _summary(
            forward_iat_us
        )
        backward_iat_max, backward_iat_min, backward_iat_mean, backward_iat_std = _summary(
            backward_iat_us
        )

        def flag_count(mask: int) -> float:
            return float(sum(bool(packet_flags & mask) for packet_flags in self.tcp_flags))

        def directional_flag_count(flags: list[int], mask: int) -> float:
            return float(sum(bool(packet_flags & mask) for packet_flags in flags))

        active_intervals: list[float] = []
        idle_intervals: list[float] = []
        if flow_iat:
            active_time = 0.0
            for gap in flow_iat:
                if gap > 1.0:
                    if active_time > 0.0:
                        active_intervals.append(active_time * 1_000_000.0)
                    idle_intervals.append(gap * 1_000_000.0)
                    active_time = 0.0
                else:
                    active_time += gap
            if active_time > 0.0:
                active_intervals.append(active_time * 1_000_000.0)
        active_max, active_min, active_mean, active_std = _summary(active_intervals)
        idle_max, idle_min, idle_mean, idle_std = _summary(idle_intervals)

        features = {
            "Destination Port": float(self.destination_port),
            "Flow Duration": duration_us,
            "Total Fwd Packets": float(forward_count),
            "Total Backward Packets": float(backward_count),
            "Total Length of Fwd Packets": forward_bytes,
            "Total Length of Bwd Packets": backward_bytes,
            "Fwd Packet Length Max": forward_max,
            "Fwd Packet Length Min": forward_min,
            "Fwd Packet Length Mean": forward_mean,
            "Fwd Packet Length Std": forward_std,
            "Bwd Packet Length Max": backward_max,
            "Bwd Packet Length Min": backward_min,
            "Bwd Packet Length Mean": backward_mean,
            "Bwd Packet Length Std": backward_std,
            "Flow Bytes/s": total_bytes / duration_seconds if duration_seconds else 0.0,
            "Flow Packets/s": packet_count / duration_seconds if duration_seconds else 0.0,
            "Flow IAT Mean": flow_iat_mean,
            "Flow IAT Std": flow_iat_std,
            "Flow IAT Max": flow_iat_max,
            "Flow IAT Min": flow_iat_min,
            "Fwd IAT Total": sum(forward_iat_us),
            "Fwd IAT Mean": forward_iat_mean,
            "Fwd IAT Std": forward_iat_std,
            "Fwd IAT Max": forward_iat_max,
            "Fwd IAT Min": forward_iat_min,
            "Bwd IAT Total": sum(backward_iat_us),
            "Bwd IAT Mean": backward_iat_mean,
            "Bwd IAT Std": backward_iat_std,
            "Bwd IAT Max": backward_iat_max,
            "Bwd IAT Min": backward_iat_min,
            "Fwd PSH Flags": directional_flag_count(self.forward_flags, 0x08),
            "Bwd PSH Flags": directional_flag_count(self.backward_flags, 0x08),
            "Fwd URG Flags": directional_flag_count(self.forward_flags, 0x20),
            "Bwd URG Flags": directional_flag_count(self.backward_flags, 0x20),
            "Fwd Header Length": float(sum(self.forward_header_lengths)),
            "Bwd Header Length": float(sum(self.backward_header_lengths)),
            "Fwd Packets/s": forward_count / duration_seconds if duration_seconds else 0.0,
            "Bwd Packets/s": backward_count / duration_seconds if duration_seconds else 0.0,
            "Min Packet Length": packet_min,
            "Max Packet Length": packet_max,
            "Packet Length Mean": packet_mean,
            "Packet Length Std": packet_std,
            "Packet Length Variance": packet_std**2,
            "FIN Flag Count": flag_count(0x01),
            "SYN Flag Count": flag_count(0x02),
            "RST Flag Count": flag_count(0x04),
            "PSH Flag Count": flag_count(0x08),
            "ACK Flag Count": flag_count(0x10),
            "URG Flag Count": flag_count(0x20),
            "CWE Flag Count": flag_count(0x80),
            "ECE Flag Count": flag_count(0x40),
            "Down/Up Ratio": backward_count / forward_count if forward_count else 0.0,
            "Average Packet Size": packet_mean,
            "Avg Fwd Segment Size": forward_mean,
            "Avg Bwd Segment Size": backward_mean,
            "Fwd Header Length.1": float(sum(self.forward_header_lengths)),
            "Fwd Avg Bytes/Bulk": 0.0,
            "Fwd Avg Packets/Bulk": 0.0,
            "Fwd Avg Bulk Rate": 0.0,
            "Bwd Avg Bytes/Bulk": 0.0,
            "Bwd Avg Packets/Bulk": 0.0,
            "Bwd Avg Bulk Rate": 0.0,
            "Subflow Fwd Packets": float(forward_count),
            "Subflow Fwd Bytes": forward_bytes,
            "Subflow Bwd Packets": float(backward_count),
            "Subflow Bwd Bytes": backward_bytes,
            "Init_Win_bytes_forward": float(self.forward_windows[0]) if self.forward_windows else 0.0,
            "Init_Win_bytes_backward": float(self.backward_windows[0]) if self.backward_windows else 0.0,
            "act_data_pkt_fwd": float(self.forward_data_packets),
            "min_seg_size_forward": self.minimum_forward_segment_size,
            "Active Mean": active_mean,
            "Active Std": active_std,
            "Active Max": active_max,
            "Active Min": active_min,
            "Idle Mean": idle_mean,
            "Idle Std": idle_std,
            "Idle Max": idle_max,
            "Idle Min": idle_min,
        }
        return features


class LiveFlowMonitor:
    """Run opt-in packet-header capture and classify completed flows."""

    def __init__(
        self,
        on_result: Any,
        idle_timeout: float = 3.0,
        max_flow_duration: float = 15.0,
        threshold: float = 0.75,
    ) -> None:
        self._on_result = on_result
        self._idle_timeout = idle_timeout
        self._max_flow_duration = max_flow_duration
        self._threshold = threshold
        self._lock = threading.RLock()
        self._flows: dict[tuple[Any, ...], FlowStats] = {}
        self._pending: queue.Queue[FlowStats] = queue.Queue(maxsize=MAX_PENDING_FLOWS)
        self._events: deque[dict[str, Any]] = deque(maxlen=MAX_RECENT_EVENTS)
        self._sniffer: AsyncSniffer | None = None
        self._worker: threading.Thread | None = None
        self._worker_stop = threading.Event()
        self._interface: str | None = None
        self._packets_captured = 0
        self._flows_scored = 0
        self._dropped_flows = 0
        self._last_error: str | None = None

    @staticmethod
    def list_interfaces() -> list[dict[str, str]]:
        """List interfaces that Scapy can pass to Npcap."""
        return [
            {
                "id": str(interface.name),
                "name": str(interface.description or interface.name),
            }
            for interface in conf.ifaces.values()
        ]

    def start(self, interface: str) -> dict[str, Any]:
        """Start header-only capture on one explicitly selected interface."""
        if interface not in {item["id"] for item in self.list_interfaces()}:
            raise ValueError("The selected interface is not available to Npcap")
        with self._lock:
            if self._sniffer is not None and self._sniffer.running:
                raise RuntimeError("Live monitoring is already running")
            self._flows.clear()
            self._events.clear()
            self._packets_captured = 0
            self._flows_scored = 0
            self._dropped_flows = 0
            self._last_error = None
            self._interface = interface
            self._worker_stop.clear()
            self._worker = threading.Thread(
                target=self._process_flows,
                name="x-nids-flow-worker",
                daemon=True,
            )
            self._worker.start()
            started = threading.Event()
            sniffer = AsyncSniffer(
                iface=interface,
                filter="ip and (tcp or udp)",
                store=False,
                prn=self._handle_packet,
                started_callback=started.set,
            )
            self._sniffer = sniffer
            try:
                sniffer.start()
                if not started.wait(timeout=10.0):
                    try:
                        sniffer.join(timeout=0.1)
                    except Exception as error:
                        raise RuntimeError(
                            f"Npcap could not open the selected adapter: {error}"
                        ) from error
                    if sniffer.exception is not None:
                        raise RuntimeError(
                            f"Npcap could not open the selected adapter: {sniffer.exception}"
                        ) from sniffer.exception
                    raise RuntimeError(
                        "Npcap did not confirm capture startup within 10 seconds"
                    )
            except Exception as error:
                if sniffer.running and hasattr(sniffer, "stop_cb"):
                    try:
                        sniffer.stop(join=True)
                    except Exception as stop_error:
                        self._last_error = str(stop_error)
                self._worker_stop.set()
                self._worker.join(timeout=2.0)
                self._sniffer = None
                self._interface = None
                self._last_error = str(error)
                raise RuntimeError(str(error)) from error
        return self.status()

    def stop(self) -> dict[str, Any]:
        """Stop capture and discard incomplete flows that did not time out."""
        with self._lock:
            sniffer = self._sniffer
            self._sniffer = None
            self._interface = None
            self._flows.clear()
        if sniffer is not None and sniffer.running:
            sniffer.stop(join=True)
        self._worker_stop.set()
        worker = self._worker
        if worker is not None:
            worker.join(timeout=5.0)
        return self.status()

    def status(self) -> dict[str, Any]:
        """Return the current capture and flow-processing counters."""
        with self._lock:
            return {
                "running": bool(self._sniffer and self._sniffer.running),
                "interface": self._interface,
                "active_flows": len(self._flows),
                "packets_captured": self._packets_captured,
                "flows_scored": self._flows_scored,
                "dropped_flows": self._dropped_flows,
                "last_error": self._last_error,
            }

    def recent_events(self) -> list[dict[str, Any]]:
        """Return recent scored flow summaries for the local dashboard."""
        with self._lock:
            return list(reversed(self._events))

    def _enqueue_flow(self, flow: FlowStats) -> None:
        try:
            self._pending.put_nowait(flow)
        except queue.Full:
            with self._lock:
                self._dropped_flows += 1

    def _handle_packet(self, packet: Any) -> None:
        """Extract only IP/transport header metadata from one captured packet."""
        try:
            ip_layer = packet.getlayer(IP) or packet.getlayer(IPv6)
            transport = packet.getlayer(TCP) or packet.getlayer(UDP)
            if ip_layer is None or transport is None:
                return

            source_address = str(ip_layer.src)
            destination_address = str(ip_layer.dst)
            source_port = int(transport.sport)
            destination_port = int(transport.dport)
            protocol = "TCP" if packet.haslayer(TCP) else "UDP"
            timestamp = float(packet.time)
            packet_length = float(getattr(ip_layer, "len", None) or len(ip_layer))
            ip_header_length = (
                float(getattr(ip_layer, "ihl", 5) or 5) * 4.0
                if packet.haslayer(IP)
                else 40.0
            )
            transport_header_length = (
                float(getattr(transport, "dataofs", 5) or 5) * 4.0
                if protocol == "TCP"
                else 8.0
            )
            header_length = ip_header_length + transport_header_length
            payload_length = max(0.0, packet_length - header_length)
            flags = int(transport.flags) if protocol == "TCP" else 0
            window = int(getattr(transport, "window", 0)) if protocol == "TCP" else 0

            source = (source_address, source_port)
            destination = (destination_address, destination_port)
            low, high = sorted((source, destination))
            key = (protocol, low, high)
            with self._lock:
                self._packets_captured += 1
                expired = [
                    flow_key
                    for flow_key, flow in self._flows.items()
                    if timestamp - flow.last_seen >= self._idle_timeout
                    or timestamp - flow.first_seen >= self._max_flow_duration
                ]
                for flow_key in expired:
                    self._enqueue_flow(self._flows.pop(flow_key))

                flow = self._flows.get(key)
                if flow is None:
                    if len(self._flows) >= MAX_ACTIVE_FLOWS:
                        oldest_key = min(
                            self._flows,
                            key=lambda flow_key: self._flows[flow_key].last_seen,
                        )
                        self._enqueue_flow(self._flows.pop(oldest_key))
                    flow = FlowStats(
                        protocol=protocol,
                        source_address=source_address,
                        destination_address=destination_address,
                        source_port=source_port,
                        destination_port=destination_port,
                        first_seen=timestamp,
                        last_seen=timestamp,
                    )
                    self._flows[key] = flow
                flow.add_packet(
                    source_address=source_address,
                    destination_address=destination_address,
                    source_port=source_port,
                    destination_port=destination_port,
                    packet_length=packet_length,
                    header_length=header_length,
                    payload_length=payload_length,
                    timestamp=timestamp,
                    flags=flags,
                    window=window,
                )
        except Exception as error:
            with self._lock:
                self._last_error = str(error)

    def _process_flows(self) -> None:
        """Classify completed flows away from the packet-capture callback."""
        while not self._worker_stop.is_set() or not self._pending.empty():
            try:
                flow = self._pending.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                self._score_flow(flow)
            except Exception as error:
                with self._lock:
                    self._last_error = str(error)
            finally:
                self._pending.task_done()

    def _score_flow(self, flow: FlowStats) -> None:
        result = predict_with_explanation(flow.to_features(), threshold=self._threshold)
        event = {
            "time": datetime.now(timezone.utc).isoformat(),
            "protocol": flow.protocol,
            "source": f"{flow.source_address}:{flow.source_port}",
            "destination": f"{flow.destination_address}:{flow.destination_port}",
            "packets": flow.packet_count,
            **result,
        }
        with self._lock:
            self._flows_scored += 1
            self._events.append(event)
        self._on_result(event)
