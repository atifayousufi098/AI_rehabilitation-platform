from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Kalman1D:
    """Simple 1D Kalman filter."""

    q: float  # process variance
    r: float  # measurement variance
    x: float = 0.0  # state estimate
    p: float = 1.0  # estimation error covariance

    def update(self, measurement: float) -> float:
        # Predict
        self.p = self.p + self.q

        # Update
        k = self.p / (self.p + self.r)
        self.x = self.x + k * (measurement - self.x)
        self.p = (1.0 - k) * self.p
        return self.x


class KalmanFilterVec3:
    """Kalman filter for 3-axis signals (independent 1D filters)."""

    def __init__(self, q: float = 1e-5, r: float = 1e-2):
        self.filters = [Kalman1D(q=q, r=r) for _ in range(3)]

    def update(self, v3) -> np.ndarray:
        v = np.asarray(v3, dtype=np.float64).reshape(3)
        return np.array([f.update(float(v[i])) for i, f in enumerate(self.filters)], dtype=np.float64)

