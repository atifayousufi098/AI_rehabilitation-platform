from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class FeatureAlignConfig:
    seq_len: int = 30
    camera_feature_dim: int = 99
    imu_feature_dim: int = 10
    eps: float = 1e-6


class FeatureAligner:
    """Normalize and convert sequences into tensors-ready arrays."""

    def __init__(self, cfg: FeatureAlignConfig = FeatureAlignConfig()):
        self.cfg = cfg

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        # x: [T, D]
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        std = np.maximum(std, self.cfg.eps)
        return (x - mean) / std

    def align(
        self, camera_seq: np.ndarray, imu_seq: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        cam = np.asarray(camera_seq, dtype=np.float32)
        imu = np.asarray(imu_seq, dtype=np.float32)

        if cam.shape != (self.cfg.seq_len, self.cfg.camera_feature_dim):
            raise ValueError(
                f"camera_seq must be {(self.cfg.seq_len, self.cfg.camera_feature_dim)}, got {cam.shape}"
            )
        if imu.shape != (self.cfg.seq_len, self.cfg.imu_feature_dim):
            raise ValueError(
                f"imu_seq must be {(self.cfg.seq_len, self.cfg.imu_feature_dim)}, got {imu.shape}"
            )

        cam_norm = self._standardize(cam)
        imu_norm = self._standardize(imu)
        return cam_norm, imu_norm
