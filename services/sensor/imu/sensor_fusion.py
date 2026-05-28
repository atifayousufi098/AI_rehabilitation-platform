from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from services.sensor.imu.kalman_filter import KalmanFilterVec3
from services.sensor.imu.madgwick_filter import MadgwickAHRS, MadgwickConfig


@dataclass(frozen=True)
class FusionOutput:
    quaternion_w: float
    quaternion_x: float
    quaternion_y: float
    quaternion_z: float


class SensorFusion:
    """Fuses IMU signals into orientation quaternion.

    - Accelerometer and gyro are denoised using Kalman filters (independent axes).
    - Orientation is computed with MadgwickAHRS.

    Units:
      - Gyro should be in rad/s
      - Accel should be in g (any consistent unit; normalized internally)
    """

    def __init__(
        self,
        kalman_q: float = 1e-5,
        kalman_r: float = 1e-2,
        madgwick_beta: float = 0.1,
    ):
        self.kalman_acc = KalmanFilterVec3(q=kalman_q, r=kalman_r)
        self.kalman_gyro = KalmanFilterVec3(q=kalman_q, r=kalman_r)
        self.madgwick = MadgwickAHRS(cfg=MadgwickConfig(beta=madgwick_beta))
        self.last_timestamp: float | None = None

    def update(
        self,
        timestamp: float,
        acc_xyz,
        gyro_xyz,
    ) -> FusionOutput:
        acc = self.kalman_acc.update(acc_xyz)
        gyro = self.kalman_gyro.update(gyro_xyz)

        if self.last_timestamp is None:
            self.last_timestamp = float(timestamp)
            q = (self.madgwick.q0, self.madgwick.q1, self.madgwick.q2, self.madgwick.q3)
            return FusionOutput(q[0], q[1], q[2], q[3])

        dt = float(timestamp) - float(self.last_timestamp)
        self.last_timestamp = float(timestamp)

        # Clamp dt to avoid numerical instability
        if dt <= 0.0 or dt > 1.0:
            dt = 1.0 / 100.0

        gx, gy, gz = map(float, gyro)
        ax, ay, az = map(float, acc)

        q0, q1, q2, q3 = self.madgwick.update(gx, gy, gz, ax, ay, az, dt)
        return FusionOutput(q0, q1, q2, q3)

