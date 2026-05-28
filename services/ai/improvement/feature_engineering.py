from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np


def _safe_norm(v: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.sqrt(np.sum(v * v)) + eps)


def _safe_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-8) -> float:
    """Angle at point b formed by (a-b) and (c-b)."""
    ba = a - b
    bc = c - b

    dot = float(ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2])
    mag_ba = _safe_norm(ba, eps=eps)
    mag_bc = _safe_norm(bc, eps=eps)

    cos_angle = dot / (mag_ba * mag_bc)
    cos_angle = max(-1.0, min(1.0, cos_angle))
    return float(np.degrees(np.arccos(cos_angle)))


def _ema_filter(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    if x.size == 0:
        return x
    y = np.zeros_like(x, dtype=np.float32)
    y[0] = x[0]
    for i in range(1, x.shape[0]):
        y[i] = alpha * x[i] + (1.0 - alpha) * y[i - 1]
    return y


@dataclass(frozen=True)
class AngleSpec:
    # landmark indices as per whatever landmark convention you use.
    # These defaults follow common mediapipe pose indices.
    hip: Tuple[int, int, int]  # a-b-c (knee at b)
    knee: Tuple[int, int, int]  # a-b-c (hip at b)
    shoulder: Tuple[int, int, int]
    elbow: Tuple[int, int, int]


DEFAULT_ANGLE_SPEC = AngleSpec(
    hip=(24, 23, 12),
    knee=(23, 25, 27),
    shoulder=(12, 11, 13),
    elbow=(11, 13, 15),
)


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    seq_len: int = 30
    camera_base_dim: int = 99
    imu_base_dim: int = 10

    # enhanced dims targets (not strict; actual depends on config)
    camera_min_enhanced_dim: int = 150
    imu_min_enhanced_dim: int = 30

    ema_alpha_imu: float = 0.2
    ema_alpha_pose: float = 0.2
    zscore_eps: float = 1e-6

    angle_spec: AngleSpec = DEFAULT_ANGLE_SPEC
    include_angles: bool = True
    include_kinematics: bool = True
    include_global_normalization: bool = True


def _flat99_to_xyz33(frame_flat_99: np.ndarray) -> np.ndarray:
    """Convert [99] => [33,3]."""
    arr = np.asarray(frame_flat_99, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 99:
        raise ValueError(f"Expected 99-d pose vector, got {arr.shape[0]}")
    return arr.reshape(33, 3)


def _xyz33_to_flat99(xyz: np.ndarray) -> np.ndarray:
    return np.asarray(xyz, dtype=np.float32).reshape(-1)


def _temporal_derivatives(seq: np.ndarray, dt: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Finite differences -> velocity and acceleration.

    seq: [T, D]
    returns: vel [T,D], acc [T,D]
    """
    t = seq.shape[0]
    vel = np.zeros_like(seq, dtype=np.float32)
    acc = np.zeros_like(seq, dtype=np.float32)

    if t <= 1:
        return vel, acc

    vel[1:] = (seq[1:] - seq[:-1]) / float(dt)
    if t <= 2:
        return vel, acc

    acc[2:] = (vel[2:] - vel[1:-1]) / float(dt)
    return vel, acc


def _temporal_normalize(seq: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Z-score normalize per feature dimension over time."""
    mean = seq.mean(axis=0, keepdims=True)
    std = seq.std(axis=0, keepdims=True)
    return ((seq - mean) / (std + eps)).astype(np.float32)


def _ensure_seq_len(seq: np.ndarray, seq_len: int) -> np.ndarray:
    if seq.shape[0] == seq_len:
        return seq
    if seq.shape[0] < seq_len:
        # repeat last frame
        pad = np.repeat(seq[-1:, :], repeats=seq_len - seq.shape[0], axis=0)
        return np.concatenate([seq, pad], axis=0)
    # truncate
    return seq[:seq_len]


def _compute_selected_angles_from_flat_pose(
    camera_pose_seq_99: np.ndarray,
    angle_spec: AngleSpec,
) -> np.ndarray:
    """camera_pose_seq_99: [T,99] -> [T, num_angles]."""
    angles_per_frame: list[list[float]] = []
    for t in range(camera_pose_seq_99.shape[0]):
        xyz = _flat99_to_xyz33(camera_pose_seq_99[t])

        def angle_triplet(tr: Tuple[int, int, int]) -> float:
            a_i, b_i, c_i = tr
            a = xyz[a_i]
            b = xyz[b_i]
            c = xyz[c_i]
            return _safe_angle_deg(a, b, c)

        angles = [
            angle_triplet(angle_spec.hip),
            angle_triplet(angle_spec.knee),
            angle_triplet(angle_spec.shoulder),
            angle_triplet(angle_spec.elbow),
        ]
        angles_per_frame.append(angles)

    return np.asarray(angles_per_frame, dtype=np.float32)


def enhance_camera_features(
    camera_seq_99: np.ndarray,
    *,
    config: FeatureEngineeringConfig = FeatureEngineeringConfig(),
    landmarks_seq_optional: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Enhance camera pose features.

    Inputs:
      - camera_seq_99: [T,99] (flattened mediapipe pose xyz)
      - landmarks_seq_optional: [T,33,3] if available (overrides angle extraction)

    Output:
      - enhanced: [T, C_enhanced]

    Notes:
      - We keep original 99 dims and append angles + kinematics.
      - If the computed enhanced dim is below camera_min_enhanced_dim, we append
        deterministic projections of joint-kinematic signals to reach the target.
    """
    cam = np.asarray(camera_seq_99, dtype=np.float32)
    if cam.ndim != 2 or cam.shape[1] != config.camera_base_dim:
        raise ValueError(f"camera_seq_99 must be [T,99], got {cam.shape}")

    cam = _ensure_seq_len(cam, config.seq_len)

    # Pose smoothing
    cam_sm = _ema_filter(cam, alpha=config.ema_alpha_pose)

    enhanced_parts: list[np.ndarray] = [cam_sm]

    if config.include_angles:
        if landmarks_seq_optional is not None:
            lm = np.asarray(landmarks_seq_optional, dtype=np.float32)
            lm = _ensure_seq_len(lm, config.seq_len)
            if lm.ndim != 3 or lm.shape[1:] != (33, 3):
                raise ValueError("landmarks_seq_optional must be [T,33,3]")
            # Compute angles from landmarks directly
            angles = []
            for t in range(lm.shape[0]):
                xyz = lm[t]
                angles.append(
                    [
                        _safe_angle_deg(xyz[config.angle_spec.hip[0]], xyz[config.angle_spec.hip[1]], xyz[config.angle_spec.hip[2]]),
                        _safe_angle_deg(xyz[config.angle_spec.knee[0]], xyz[config.angle_spec.knee[1]], xyz[config.angle_spec.knee[2]]),
                        _safe_angle_deg(xyz[config.angle_spec.shoulder[0]], xyz[config.angle_spec.shoulder[1]], xyz[config.angle_spec.shoulder[2]]),
                        _safe_angle_deg(xyz[config.angle_spec.elbow[0]], xyz[config.angle_spec.elbow[1]], xyz[config.angle_spec.elbow[2]]),
                    ]
                )
            angles_arr = np.asarray(angles, dtype=np.float32)
        else:
            angles_arr = _compute_selected_angles_from_flat_pose(cam_sm, config.angle_spec)

        enhanced_parts.append(angles_arr)

    if config.include_kinematics:
        vel, acc = _temporal_derivatives(cam_sm)
        # optional normalization to avoid large magnitudes
        vel = _temporal_normalize(vel, eps=config.zscore_eps)
        acc = _temporal_normalize(acc, eps=config.zscore_eps)
        enhanced_parts.append(vel)
        enhanced_parts.append(acc)

    enhanced = np.concatenate(enhanced_parts, axis=1).astype(np.float32)

    if config.include_global_normalization:
        enhanced = _temporal_normalize(enhanced, eps=config.zscore_eps)

    # Ensure minimum enhanced dim for downstream expectation
    if enhanced.shape[1] < config.camera_min_enhanced_dim:
        # Append deterministic projections of existing signals.
        # Use fixed random seed projection matrix to avoid dependence on runtime.
        rng = np.random.default_rng(42)
        target_dim = int(config.camera_min_enhanced_dim)
        extra_needed = target_dim - enhanced.shape[1]

        proj = rng.normal(loc=0.0, scale=1.0, size=(enhanced.shape[1], extra_needed)).astype(np.float32)
        extra = enhanced @ proj
        enhanced = np.concatenate([enhanced, extra], axis=1)

    return enhanced.astype(np.float32)


def enhance_imu_features(
    imu_seq_10: np.ndarray,
    *,
    config: FeatureEngineeringConfig = FeatureEngineeringConfig(),
) -> np.ndarray:
    """Enhance IMU features.

    Input: imu_seq_10 [T,10]
    Output: imu_enhanced [T, I_enhanced] (>= imu_min_enhanced_dim)
    """
    imu = np.asarray(imu_seq_10, dtype=np.float32)
    if imu.ndim != 2 or imu.shape[1] != config.imu_base_dim:
        raise ValueError(f"imu_seq_10 must be [T,10], got {imu.shape}")

    imu = _ensure_seq_len(imu, config.seq_len)
    imu_sm = _ema_filter(imu, alpha=config.ema_alpha_imu)

    parts: list[np.ndarray] = [imu_sm]
    if config.include_kinematics:
        vel, acc = _temporal_derivatives(imu_sm)
        vel = _temporal_normalize(vel, eps=config.zscore_eps)
        acc = _temporal_normalize(acc, eps=config.zscore_eps)
        parts.extend([vel, acc])

    enhanced = np.concatenate(parts, axis=1).astype(np.float32)
    if config.include_global_normalization:
        enhanced = _temporal_normalize(enhanced, eps=config.zscore_eps)

    if enhanced.shape[1] < config.imu_min_enhanced_dim:
        rng = np.random.default_rng(123)
        target_dim = int(config.imu_min_enhanced_dim)
        extra_needed = target_dim - enhanced.shape[1]
        proj = rng.normal(loc=0.0, scale=1.0, size=(enhanced.shape[1], extra_needed)).astype(np.float32)
        extra = enhanced @ proj
        enhanced = np.concatenate([enhanced, extra], axis=1)

    return enhanced.astype(np.float32)

