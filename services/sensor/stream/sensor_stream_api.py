"""Real-time sensor stream WebSocket API.

Provides:
  - SensorStreamHub  : FastAPI WebSocket hub — clients subscribe and receive fused IMU data
  - SensorWebSocketStreamer : client-side helper to push IMU packets from BLE → backend WS
  - FastAPI router at /ws/sensor-stream with fan-out broadcast to all subscribers
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Set

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from services.sensor.imu.sensor_fusion import SensorFusion


router = APIRouter(tags=["sensor-stream"])


# ── Connection manager with fan-out broadcast ─────────────────────────────────

class SensorStreamHub:
    """Thread-safe WebSocket hub for real-time sensor data.

    Multiple consumers (dashboards, monitoring tools) can subscribe.
    One or more producers (BLE bridge, mobile phone) push packets.
    """

    def __init__(self) -> None:
        self._subscribers: Set[WebSocket] = set()
        self._fusion = SensorFusion()
        self._lock = asyncio.Lock()

    async def subscribe(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._subscribers.add(ws)

    async def unsubscribe(self, ws: WebSocket) -> None:
        async with self._lock:
            self._subscribers.discard(ws)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        if not self._subscribers:
            return
        msg = json.dumps(payload)
        dead: Set[WebSocket] = set()
        for ws in list(self._subscribers):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.add(ws)
        if dead:
            async with self._lock:
                self._subscribers -= dead

    def process_imu_packet(self, packet: Dict[str, Any]) -> Dict[str, Any]:
        """Run sensor fusion (Kalman + Madgwick) on a raw IMU packet.

        Expected packet keys: ax, ay, az, gx, gy, gz
        Optional: dt (seconds), timestamp
        Returns enriched packet with quaternion + Euler angles added.
        """
        ax = float(packet.get("ax", 0))
        ay = float(packet.get("ay", 0))
        az = float(packet.get("az", 0))
        gx = float(packet.get("gx", 0))
        gy = float(packet.get("gy", 0))
        gz = float(packet.get("gz", 0))
        dt = float(packet.get("dt", 0.02))

        try:
            result = self._fusion.update(
                accel=(ax, ay, az),
                gyro=(gx, gy, gz),
                dt=dt,
            )
            enriched = dict(packet)
            enriched.update({
                "qx": round(result.get("qx", 0.0), 6),
                "qy": round(result.get("qy", 0.0), 6),
                "qz": round(result.get("qz", 0.0), 6),
                "qw": round(result.get("qw", 1.0), 6),
                "roll":  round(result.get("roll",  0.0), 3),
                "pitch": round(result.get("pitch", 0.0), 3),
                "yaw":   round(result.get("yaw",   0.0), 3),
                "fused": True,
                "server_ts": time.time(),
            })
        except Exception:
            enriched = dict(packet)
            enriched["fused"] = False

        return enriched

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


# Global hub instance (singleton per process)
hub = SensorStreamHub()


# ── WebSocket endpoints ───────────────────────────────────────────────────────

@router.websocket("/ws/sensor-stream")
async def ws_sensor_stream(ws: WebSocket) -> None:
    """Dual-role WebSocket endpoint.

    A client can act as:
      - PRODUCER: sends IMU packets → hub runs sensor fusion → broadcasts to all subscribers
      - CONSUMER: sends {"subscribe": true} → receives all fused sensor broadcasts

    Producer packet format:
        {"type": "imu", "ax": 0.1, "ay": 0.2, "az": 9.8, "gx": 0.01, "gy": 0.0, "gz": 0.0}
        {"type": "ble", "sensor_id": "ESP32-001", "ax": ..., "raw": true}
        Any object with ax/ay/az fields is treated as IMU data.

    Consumer subscribe format:
        {"subscribe": true}

    Server → Consumer broadcast format:
        {"type": "sensor_fused", "payload": {enriched imu packet}}
        {"type": "sensor_stats", "subscribers": N, "total_packets": N}
    """
    await hub.subscribe(ws)
    is_subscriber = False
    total_packets = 0

    try:
        # Send welcome
        await ws.send_text(json.dumps({
            "type": "connected",
            "subscribers": hub.subscriber_count,
            "message": "Connected to sensor stream hub",
        }))

        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            # Subscribe intent
            if data.get("subscribe"):
                is_subscriber = True
                await ws.send_text(json.dumps({
                    "type": "subscribed",
                    "subscribers": hub.subscriber_count,
                }))
                continue

            # Ping / keepalive
            if data.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong", "ts": time.time()}))
                continue

            # IMU / sensor packet — process and broadcast
            if "ax" in data or data.get("type") in ("imu", "ble", "sensor"):
                total_packets += 1
                enriched = hub.process_imu_packet(data)
                broadcast_payload = {
                    "type": "sensor_fused",
                    "payload": enriched,
                    "total_packets": total_packets,
                }
                await hub.broadcast(broadcast_payload)

            # Stats request
            elif data.get("type") == "stats":
                await ws.send_text(json.dumps({
                    "type": "sensor_stats",
                    "subscribers": hub.subscriber_count,
                    "total_packets": total_packets,
                }))

    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        await hub.unsubscribe(ws)


@router.get("/sensor-stream/status")
def sensor_stream_status() -> Dict[str, Any]:
    return {
        "status": "active",
        "subscribers": hub.subscriber_count,
        "ws_endpoint": "/ws/sensor-stream",
    }


# ── Client-side streamer (BLE bridge → backend) ───────────────────────────────

@dataclass
class SensorStreamConfig:
    ws_url: str
    reconnect_delay_s: float = 2.0
    send_hz: float = 50.0
    max_batch_size: int = 100


class SensorWebSocketStreamer:
    """Pushes IMU packets from a local BLE source to the backend WebSocket hub.

    Usage (from BLE bridge script):
        cfg = SensorStreamConfig(ws_url="ws://localhost:8000/ws/sensor-stream")
        streamer = SensorWebSocketStreamer(cfg)
        await streamer.run(queue, stop_event)
    """

    def __init__(self, cfg: SensorStreamConfig):
        self.cfg = cfg
        self._ws = None
        self._buffer: list = []

    async def _connect(self) -> None:
        try:
            import websockets  # type: ignore
        except ImportError as e:
            raise RuntimeError("Install 'websockets' to use SensorWebSocketStreamer.") from e
        self._ws = await websockets.connect(self.cfg.ws_url)

    async def _close(self) -> None:
        try:
            if self._ws is not None:
                await self._ws.close()
        except Exception:
            pass
        self._ws = None

    async def _send(self, payload: Dict[str, Any]) -> None:
        if self._ws is None:
            await self._connect()
        await self._ws.send(json.dumps(payload))

    async def run(
        self,
        queue: asyncio.Queue,
        stop_event: Optional[asyncio.Event] = None,
    ) -> None:
        period = 1.0 / max(1e-9, float(self.cfg.send_hz))
        next_send = time.monotonic() + period

        while True:
            if stop_event is not None and stop_event.is_set():
                return

            try:
                while True:
                    item = queue.get_nowait()
                    if item is not None:
                        self._buffer.append(item)
                    if len(self._buffer) >= self.cfg.max_batch_size:
                        break
            except asyncio.QueueEmpty:
                pass

            now = time.monotonic()
            if now >= next_send and self._buffer:
                # Send each packet individually so hub can fuse each one
                for packet in self._buffer:
                    try:
                        await self._send(packet)
                    except Exception:
                        await self._close()
                        await asyncio.sleep(self.cfg.reconnect_delay_s)
                        break
                else:
                    self._buffer.clear()
                next_send = now + period

            await asyncio.sleep(0.001)
