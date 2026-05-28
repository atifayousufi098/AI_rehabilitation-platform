from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class SafetyEngineConfig:
    # If injury risk >= critical_threshold -> stop session
    critical_threshold: float = 0.85
    # Warn if >= warning_threshold
    warning_threshold: float = 0.6

    # stability thresholds
    min_stability_for_low_risk: float = 0.7
    max_allowed_velocity_variance: float = 1.5

    # repeated incorrect motions detection
    incorrect_window_size: int = 10
    incorrect_ratio_for_risk: float = 0.6

    # clamp
    max_history: int = 300


class SafetyEngine:
    """Clinical safety layer for real-time session control.

    This engine does NOT modify model logic; it consumes model outputs and
    biomechanical signals to decide warning/stop.

    Input expectations (best-effort):
      - model_prediction: dict containing at least correctness/score/confidence
      - joint_angles: optional dict of angle arrays
      - motion_stability: optional float [0,1]
      - risk_errors: optional list of error_type strings
    """

    def __init__(self, cfg: SafetyEngineConfig = SafetyEngineConfig()):
        self.cfg = cfg
        self._incorrect_history: List[int] = []  # 1 if incorrect else 0

    def reset(self) -> None:
        self._incorrect_history.clear()

    def _risk_probability(
        self,
        *,
        correctness: Optional[str],
        confidence: Optional[float],
        score: Optional[float],
        stability: Optional[float],
        error_types: Optional[Sequence[str]],
        joint_angles: Optional[Dict[str, np.ndarray]],
    ) -> Tuple[float, Dict[str, float]]:
        # Base risk from correctness
        risk = 0.0
        components: Dict[str, float] = {}

        if correctness is not None:
            incorrect = 1.0 if correctness == "incorrect" else 0.0
            risk += 0.55 * incorrect
            components["correctness_incorrect"] = 0.55 * incorrect

        if confidence is not None:
            # lower confidence => higher risk
            conf = float(confidence)
            conf_risk = (1.0 - conf) * 0.35
            risk += conf_risk
            components["low_confidence"] = conf_risk

        if score is not None:
            sc = float(score) / 100.0
            # lower scores -> higher risk
            score_risk = (1.0 - sc) * 0.25
            risk += score_risk
            components["low_score"] = score_risk

        if stability is not None:
            st = float(stability)
            # instability increases risk
            stability_risk = (1.0 - st) * 0.5
            risk += stability_risk
            components["instability"] = stability_risk

        if error_types:
            # certain error patterns increase risk
            high_risk_errors = {"knee valgus", "back instability", "asymmetry"}
            et_set = set(map(str, error_types))
            err_risk = 0.15 * (1.0 if (et_set & high_risk_errors) else 0.0)
            risk += err_risk
            components["error_types"] = err_risk

        # clamp
        risk = float(max(0.0, min(1.0, risk)))

        # Additional penalty: repeated incorrect in recent window
        if correctness is not None:
            incorrect_flag = 1 if correctness == "incorrect" else 0
            self._incorrect_history.append(incorrect_flag)
            if len(self._incorrect_history) > self.cfg.max_history:
                self._incorrect_history = self._incorrect_history[-self.cfg.max_history :]

        if len(self._incorrect_history) >= self.cfg.incorrect_window_size:
            window = self._incorrect_history[-self.cfg.incorrect_window_size :]
            ratio = float(np.mean(window))
            repeated_penalty = max(0.0, (ratio - self.cfg.incorrect_ratio_for_risk) / max(1e-6, (1 - self.cfg.incorrect_ratio_for_risk))) * 0.25
            risk = float(max(0.0, min(1.0, risk + repeated_penalty)))
            components["repeated_incorrect_penalty"] = repeated_penalty
            components["repeated_incorrect_ratio"] = ratio

        return risk, components

    def assess(
        self,
        *,
        model_prediction: Dict[str, Any],
        joint_angles: Optional[Dict[str, np.ndarray]] = None,
        motion_stability: Optional[float] = None,
    ) -> Dict[str, Any]:
        correctness = model_prediction.get("correctness")
        confidence = model_prediction.get("confidence")
        score = model_prediction.get("score")
        error_types = model_prediction.get("error_type") or model_prediction.get("error_types")

        risk_prob, components = self._risk_probability(
            correctness=correctness,
            confidence=confidence,
            score=score,
            stability=motion_stability,
            error_types=error_types,
            joint_angles=joint_angles,
        )

        warning = risk_prob >= self.cfg.warning_threshold
        critical = risk_prob >= self.cfg.critical_threshold

        risk_level = "high" if critical else ("medium" if warning else "low")
        recommendation = (
            "stop exercise" if critical else ("modify movement" if warning else "continue")
        )

        return {
            "risk_probability": risk_prob,
            "risk_level": risk_level,
            "recommendation": recommendation,
            "warning": warning,
            "critical": critical,
            "components": components,
        }

