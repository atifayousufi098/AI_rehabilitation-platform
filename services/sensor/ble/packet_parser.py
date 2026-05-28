import json
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class IMUPacket:
    timestamp: float
    acc_x: float
    acc_y: float
    acc_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float
    quaternion_w: float
    quaternion_x: float
    quaternion_y: float
    quaternion_z: float


REQUIRED_FIELDS = {
    "timestamp",
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "quaternion_w",
    "quaternion_x",
    "quaternion_y",
    "quaternion_z",
}


def parse_imu_packet(payload: Any) -> IMUPacket:
    """Parse a JSON-like payload into an IMUPacket.

    Supports:
    - dict payload
    - JSON string

    Raises ValueError if required fields are missing.
    """

    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON payload: {e}") from e

    if not isinstance(payload, dict):
        raise ValueError(f"IMU packet payload must be dict or JSON string, got {type(payload)}")

    missing = REQUIRED_FIELDS - set(payload.keys())
    if missing:
        raise ValueError(f"IMU packet missing fields: {sorted(missing)}")

    def f(name: str) -> float:
        # float() will also normalize ints.
        return float(payload[name])

    return IMUPacket(
        timestamp=float(payload["timestamp"]),
        acc_x=f("acc_x"),
        acc_y=f("acc_y"),
        acc_z=f("acc_z"),
        gyro_x=f("gyro_x"),
        gyro_y=f("gyro_y"),
        gyro_z=f("gyro_z"),
        quaternion_w=f("quaternion_w"),
        quaternion_x=f("quaternion_x"),
        quaternion_y=f("quaternion_y"),
        quaternion_z=f("quaternion_z"),
    )


def packet_to_dict(pkt: IMUPacket) -> Dict[str, float]:
    return {
        "timestamp": pkt.timestamp,
        "acc_x": pkt.acc_x,
        "acc_y": pkt.acc_y,
        "acc_z": pkt.acc_z,
        "gyro_x": pkt.gyro_x,
        "gyro_y": pkt.gyro_y,
        "gyro_z": pkt.gyro_z,
        "quaternion_w": pkt.quaternion_w,
        "quaternion_x": pkt.quaternion_x,
        "quaternion_y": pkt.quaternion_y,
        "quaternion_z": pkt.quaternion_z,
    }

