import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from services.sensor.ble.packet_parser import packet_to_dict, parse_imu_packet
from services.sensor.ble.reconnect_manager import ReconnectManager
from services.sensor.imu.sensor_fusion import SensorFusion


@dataclass(frozen=True)
class BLEClientConfig:
    address: str
    characteristic_uuid: str


class BLEIMUClient:
    """BLE IMU client using bleak.

    Expects BLE notifications to deliver UTF-8 JSON strings that match
    the IMU packet schema parsed in `packet_parser.py`.

    Packet loss handling: notifications are inherently packet-based; any
    malformed packet is discarded. Reconnect uses exponential backoff.
    """

    def __init__(
        self,
        cfg: BLEClientConfig,
        on_packet: Callable[[dict], Awaitable[None]],
        fusion: Optional[SensorFusion] = None,
    ):
        self.cfg = cfg
        self.on_packet = on_packet
        self.fusion = fusion or SensorFusion()
        self.reconnector = ReconnectManager()

    async def _run_once(self) -> None:
        try:
            from bleak import BleakClient  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Missing dependency 'bleak'. Install it to use BLE functionality."
            ) from e

        async with BleakClient(self.cfg.address) as client:

            async def handler(_: int, data: bytearray):
                try:
                    text = data.decode("utf-8")
                    pkt = parse_imu_packet(text)

                    fused = self.fusion.update(
                        pkt.timestamp,
                        (pkt.acc_x, pkt.acc_y, pkt.acc_z),
                        (pkt.gyro_x, pkt.gyro_y, pkt.gyro_z),
                    )

                    out = packet_to_dict(pkt)
                    out.update(
                        {
                            "quaternion_w": fused.quaternion_w,
                            "quaternion_x": fused.quaternion_x,
                            "quaternion_y": fused.quaternion_y,
                            "quaternion_z": fused.quaternion_z,
                        }
                    )

                    await self.on_packet(out)
                except Exception:
                    # Robust to malformed payloads.
                    return

            await client.start_notify(self.cfg.characteristic_uuid, handler)

            # Keep running until connection drops.
            while True:
                await asyncio.sleep(1.0)

    async def run(self, stop_event: Optional[asyncio.Event] = None) -> None:
        await self.reconnector.run_with_reconnect(
            lambda: self._run_once(), stop_event=stop_event
        )
