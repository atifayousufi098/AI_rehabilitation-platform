from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class MadgwickConfig:
    beta: float = 0.1  # algorithm gain
    zeta: float = 0.0


class MadgwickAHRS:
    """Madgwick sensor fusion filter to estimate orientation quaternion.

    This implementation fuses gyro and accelerometer.
    It does not require magnetometer.

    Inputs:
      - gyroscope: (gx, gy, gz) in rad/s
      - accelerometer: (ax, ay, az) in g (or any consistent units)
      - dt: seconds
    Outputs:
      - quaternion (w, x, y, z)
    """

    def __init__(self, cfg: MadgwickConfig | None = None):
        self.cfg = cfg or MadgwickConfig()
        self.q0 = 1.0
        self.q1 = 0.0
        self.q2 = 0.0
        self.q3 = 0.0

    def update(self, gx: float, gy: float, gz: float, ax: float, ay: float, az: float, dt: float):
        q0, q1, q2, q3 = self.q0, self.q1, self.q2, self.q3

        # Normalise accelerometer
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if norm == 0.0:
            return (q0, q1, q2, q3)
        ax /= norm
        ay /= norm
        az /= norm

        # Gradient decent algorithm corrective step
        _2q0 = 2.0 * q0
        _2q1 = 2.0 * q1
        _2q2 = 2.0 * q2
        _2q3 = 2.0 * q3
        _4q0 = 4.0 * q0
        _4q1 = 4.0 * q1
        _4q2 = 4.0 * q2
        _8q1 = 8.0 * q1
        _8q2 = 8.0 * q2
        q0q0 = q0 * q0
        q1q1 = q1 * q1
        q2q2 = q2 * q2
        q3q3 = q3 * q3

        # Objective function and Jacobian
        s0 = _4q0 * q2q2 + _2q2 * ax + _4q0 * q1q1 - _2q1 * ay
        s1 = _4q1 * q3q3 - _2q3 * ax + 4.0 * q0q0 * q1 - _2q0 * ay - _4q1 + _8q1 * q1q1 + _8q1 * q2q2 + _4q1 * az
        s2 = 4.0 * q0q0 * q2 + _2q0 * ax + _4q2 * q3q3 - _2q3 * ay - _4q2 + _8q2 * q1q1 + _8q2 * q2q2 + _4q2 * az
        s3 = 4.0 * q1q1 * q3 - _2q1 * ax + 4.0 * q2q2 * q3 - _2q2 * ay

        norm_s = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
        if norm_s == 0.0:
            # avoid division by zero
            norm_s = 1.0
        s0 /= norm_s
        s1 /= norm_s
        s2 /= norm_s
        s3 /= norm_s

        # Rate of change of quaternion
        qDot0 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz) - self.cfg.beta * s0
        qDot1 = 0.5 * (q0 * gx + q2 * gz - q3 * gy) - self.cfg.beta * s1
        qDot2 = 0.5 * (q0 * gy - q1 * gz + q3 * gx) - self.cfg.beta * s2
        qDot3 = 0.5 * (q0 * gz + q1 * gy - q2 * gx) - self.cfg.beta * s3

        # Integrate
        q0 += qDot0 * dt
        q1 += qDot1 * dt
        q2 += qDot2 * dt
        q3 += qDot3 * dt

        # Normalise quaternion
        norm_q = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
        if norm_q == 0.0:
            norm_q = 1.0
        q0 /= norm_q
        q1 /= norm_q
        q2 /= norm_q
        q3 /= norm_q

        self.q0, self.q1, self.q2, self.q3 = q0, q1, q2, q3
        return (q0, q1, q2, q3)

