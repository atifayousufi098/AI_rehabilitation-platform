from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TemporalSyncConfig:
    seq_len: int = 30
    max_time_gap_s: float = 0.2


def _to_numpy_seq(
    seq: Sequence[Dict], feature_key: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert list of {timestamp, value} items into timestamps + feature array."""
    timestamps = np.array([float(item["timestamp"]) for item in seq], dtype=np.float64)
    feats = np.array([item[feature_key] for item in seq], dtype=np.float32)
    return timestamps, feats


def interpolate_missing(
    timestamps: np.ndarray,
    values: np.ndarray,
    target_timestamps: np.ndarray,
) -> np.ndarray:
    """Linear interpolation along time for each feature dimension."""
    if values.shape[0] < 2:
        # Not enough points to interpolate; repeat nearest.
        nearest_idx = int(np.argmin(np.abs(timestamps - target_timestamps[0])))
        return np.repeat(
            values[nearest_idx : nearest_idx + 1],
            repeats=len(target_timestamps),
            axis=0,
        )

    # values: [N, D], target: [T]
    out = []
    for d in range(values.shape[1]):
        out.append(
            np.interp(target_timestamps, timestamps, values[:, d]).astype(np.float32)
        )
    return np.stack(out, axis=1)  # [T, D]


def temporal_sync(
    camera_stream: Sequence[Dict],
    imu_stream: Sequence[Dict],
    cfg: TemporalSyncConfig = TemporalSyncConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Align camera and IMU streams by timestamp.

    Input formats:
      camera_stream items: {"timestamp": float, "features": np.ndarray shape (99,) }
      imu_stream items: {"timestamp": float, "features": np.ndarray shape (10,) }

    Output:
      camera_seq: [seq_len, 99]
      imu_seq: [seq_len, 10]
    """
    if len(camera_stream) == 0 or len(imu_stream) == 0:
        raise ValueError(
            "Both camera_stream and imu_stream must be non-empty for temporal_sync"
        )

    cam_ts, cam_feats = _to_numpy_seq(camera_stream, "features")
    imu_ts, imu_feats = _to_numpy_seq(imu_stream, "features")

    # Determine overlapping time window
    start = max(float(cam_ts.min()), float(imu_ts.min()))
    end = min(float(cam_ts.max()), float(imu_ts.max()))

    if end <= start:
        raise ValueError(
            "No overlapping timestamp range between camera and IMU streams"
        )

    # Build target timestamps uniformly within overlap
    target_ts = np.linspace(start, end, cfg.seq_len, dtype=np.float64)

    cam_seq = interpolate_missing(cam_ts, cam_feats, target_ts)
    imu_seq = interpolate_missing(imu_ts, imu_feats, target_ts)

    # Gap sanity check (optional): ensure first/last close to available data
    if (np.min(np.abs(cam_ts - target_ts[0])) > cfg.max_time_gap_s) or (
        np.min(np.abs(imu_ts - target_ts[0])) > cfg.max_time_gap_s
    ):
        # still return, but could indicate poor alignment
        pass

    return cam_seq, imu_seq
