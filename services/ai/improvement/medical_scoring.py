from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class MedicalScoringConfig:
    score_min: float = 0.0
    score_max: float = 100.0

    # Thresholds for risk decisions
    risk_low_confidence: float = 0.75
    risk_medium_confidence: float = 0.55

    # Stability heuristics
    stability_velocity_var_weight: float = 0.5
    stability_symmetry_diff_weight: float = 0.5

    # clamp for error type thresholds
    knee_valgus_angle_threshold_deg: float = 15.0
    back_instability_velocity_threshold: float = 8.0
    asymmetry_threshold_deg: float = 10.0


def _clamp(x: float, a: float, b: float) -> float:
    return float(max(a, min(b, x)))


def _safe_mean(x: Sequence[float]) -> float:
    if len(x) == 0:
        return 0.0
    return float(np.mean(np.asarray(x, dtype=np.float32)))


def _compute_stability(
    joint_angles: Optional[Dict[str, np.ndarray]],
    *,
    imu_confidence: float = 0.0,
    cfg: MedicalScoringConfig = MedicalScoringConfig(),
) -> float:
    """Return stability in [0,1] where higher is better.

    joint_angles (optional) expected keys (example):
      - left_knee_angle, right_knee_angle
      - left_hip_angle, right_hip_angle
      - back_angle (spine)
    Each value: [T] array
    """
    if not joint_angles:
        # If we have no angles, use imu confidence as a proxy.
        return _clamp(imu_confidence, 0.0, 1.0)

    # velocity variance proxy for instability
    def var_of_velocity(arr: np.ndarray) -> float:
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size < 2:
            return 0.0
        vel = np.diff(arr)
        return float(np.var(vel))

    left_knee = joint_angles.get("left_knee_angle")
    right_knee = joint_angles.get("right_knee_angle")
    back = joint_angles.get("back_angle")
    left_hip = joint_angles.get("left_hip_angle")
    right_hip = joint_angles.get("right_hip_angle")

    var_back = var_of_velocity(back) if back is not None else 0.0
    # symmetry diffs (end-to-end)
    sym_diffs = []
    if left_knee is not None and right_knee is not None and len(left_knee) == len(right_knee):
        sym_diffs.append(np.mean(np.abs(np.asarray(left_knee) - np.asarray(right_knee))))
    if left_hip is not None and right_hip is not None and len(left_hip) == len(right_hip):
        sym_diffs.append(np.mean(np.abs(np.asarray(left_hip) - np.asarray(right_hip))))

    sym_diff = _safe_mean(sym_diffs)

    # Convert heuristic terms to [0,1]
    # Larger var_back and sym_diff => lower stability.
    stability_from_var = np.exp(-cfg.stability_velocity_var_weight * var_back)
    stability_from_sym = np.exp(-cfg.stability_symmetry_diff_weight * (sym_diff / 10.0))

    stability = float(stability_from_var * stability_from_sym)
    return _clamp(stability, 0.0, 1.0)


def detect_error_types(
    joint_angles: Optional[Dict[str, np.ndarray]],
    stability: float,
    *,
    cfg: MedicalScoringConfig = MedicalScoringConfig(),
) -> List[str]:
    errors: List[str] = []

    if not joint_angles:
        return errors

    # knee valgus: proxy via knee asymmetry magnitude or knee angle out of expected range.
    left_knee = joint_angles.get("left_knee_angle")
    right_knee = joint_angles.get("right_knee_angle")
    if left_knee is not None and right_knee is not None and len(left_knee) == len(right_knee):
        diff = float(np.mean(np.abs(np.asarray(left_knee) - np.asarray(right_knee))))
        if diff > cfg.knee_valgus_angle_threshold_deg:
            errors.append("knee valgus")

    # back instability: use variance of velocity for back.
    back = joint_angles.get("back_angle")
    if back is not None and len(back) >= 3:
        back = np.asarray(back, dtype=np.float32)
        vel = np.diff(back)
        vvar = float(np.var(vel))
        if vvar > (cfg.back_instability_velocity_threshold / 10.0):
            errors.append("back instability")
        # also if overall stability very low
        if stability < 0.35 and "back instability" not in errors:
            errors.append("back instability")

    # asymmetry generic
    if left_knee is not None and right_knee is not None and len(left_knee) == len(right_knee):
        diff = float(np.mean(np.abs(np.asarray(left_knee) - np.asarray(right_knee))))
        if diff > cfg.asymmetry_threshold_deg and "asymmetry" not in errors:
            errors.append("asymmetry")

    # Deterministic ordering and de-dup
    uniq = []
    for e in errors:
        if e not in uniq:
            uniq.append(e)
    return uniq


def medical_score(
    *,
    model_prediction: Dict[str, Any],
    joint_angles: Optional[Dict[str, np.ndarray]] = None,
    motion_stability: Optional[float] = None,
    cfg: MedicalScoringConfig = MedicalScoringConfig(),
) -> Dict[str, Any]:
    """Compute medical-grade scoring from model prediction + signals.

    model_prediction example for this repo:
      {
        'movement': 'squat',
        'correctness': 'correct'/'incorrect',
        'score': float 0-100,
        'confidence': float 0-1
      }

    Returns structured dict.
    """
    movement = model_prediction.get("movement", "unknown")
    correctness = model_prediction.get("correctness", "incorrect")
    base_score = float(model_prediction.get("score", 0.0))
    confidence = float(model_prediction.get("confidence", 0.5))

    if motion_stability is None:
        stability = _compute_stability(joint_angles, imu_confidence=confidence, cfg=cfg)
    else:
        stability = _clamp(float(motion_stability), 0.0, 1.0)

    errors = detect_error_types(joint_angles, stability, cfg=cfg)

    # Score refinement: reduce score if incorrect or instability high.
    # Stability is [0,1] higher is better.
    stability_penalty = (1.0 - stability) * 40.0
    confidence_bonus = (confidence - 0.5) * 10.0

    score = base_score - stability_penalty + confidence_bonus

    if correctness != "correct":
        score -= 15.0

    score = _clamp(score, cfg.score_min, cfg.score_max)

    # Risk level
    if confidence < cfg.risk_medium_confidence or stability < 0.45:
        risk_level = "high"
    elif confidence < cfg.risk_low_confidence or stability < 0.7:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "movement": movement,
        "correctness": correctness,
        "score": float(score),
        "risk_level": risk_level,
        "confidence": confidence,
        "stability": float(stability),
        "error_type": errors,
    }

