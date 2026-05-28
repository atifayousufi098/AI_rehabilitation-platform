"""Clinically-graded feedback engine with i18n support.

Generates human-readable feedback messages keyed by:
  - exercise correctness (correct / incorrect)
  - AI confidence band (high / medium / low)
  - detected compensation flags (knee_valgus, hip_drop, etc.)
  - joint angle asymmetry risk level (low / medium / high)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class FeedbackResult:
    primary:     str                  # main message
    details:     List[str]            # one message per compensation flag
    risk_level:  str                  # "low" | "medium" | "high"
    locale:      str
    raw: Dict[str, Any] = None        # original inputs for logging

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary":    self.primary,
            "details":    self.details,
            "risk_level": self.risk_level,
            "locale":     self.locale,
        }


class FeedbackEngine:
    """Generate localised, clinically-graded exercise feedback.

    Args:
        locale: BCP-47 language code (en / fa / ru / kk). Defaults to "en".
    """

    def __init__(self, locale: str = "en") -> None:
        self.locale = locale
        try:
            from services.i18n.translator import Translator
            self._tr = Translator(locale=locale)
        except ImportError:
            self._tr = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def feedback_text(self, prediction: int) -> str:
        """Simple backwards-compatible single string."""
        key = "feedback.correct" if int(prediction) == 1 else "feedback.incorrect"
        return self._t(key)

    def generate(
        self,
        prediction: int,
        confidence: float = 1.0,
        symmetry_result: Optional[Any] = None,
        compensation_flags: Optional[List[str]] = None,
    ) -> FeedbackResult:
        """Full feedback generation.

        Args:
            prediction:        1=correct, 0=incorrect
            confidence:        model confidence score [0, 1]
            symmetry_result:   SymmetryResult object (optional)
            compensation_flags: list of flag strings (e.g. ["knee_valgus"])
        """
        details: List[str] = []
        risk_level = "low"

        # Primary correctness message
        if confidence < 0.5:
            primary = self._t("feedback.low_confidence")
            risk_level = "medium"
        elif int(prediction) == 1:
            primary = self._t("feedback.correct")
        else:
            primary = self._t("feedback.incorrect")
            risk_level = "medium"

        # Compensation flag messages
        flags = list(compensation_flags or [])
        if symmetry_result is not None:
            try:
                flags.extend(f.flag_type for f in (symmetry_result.compensation_flags or []))
            except AttributeError:
                pass

        flag_key_map = {
            "knee_valgus":          "feedback.knee_valgus",
            "hip_drop":             "feedback.hip_drop",
            "trendelenburg":        "feedback.hip_drop",
            "lateral_trunk_shift":  "feedback.lateral_trunk_shift",
            "shoulder_elevation":   "feedback.shoulder_asymmetry",
        }
        for flag in flags:
            key = flag_key_map.get(flag.lower())
            if key:
                details.append(self._t(key))
                risk_level = "medium"

        # Risk escalation from symmetry scores
        if symmetry_result is not None:
            try:
                for joint in (symmetry_result.joints or {}).values():
                    if getattr(joint, "flag", "ok") == "critical":
                        risk_level = "high"
                        break
                    if getattr(joint, "flag", "ok") == "warning" and risk_level == "low":
                        risk_level = "medium"
            except AttributeError:
                pass

        risk_msg = self._t(f"risk.{risk_level}")
        if risk_msg not in details:
            details.append(risk_msg)

        return FeedbackResult(
            primary=primary,
            details=details,
            risk_level=risk_level,
            locale=self.locale,
            raw={
                "prediction": prediction,
                "confidence": confidence,
                "flags": flags,
            },
        )

    # ── Locale management ──────────────────────────────────────────────────────

    def with_locale(self, locale: str) -> "FeedbackEngine":
        return FeedbackEngine(locale=locale)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _t(self, key: str) -> str:
        if self._tr is not None:
            return self._tr.t(key)
        # Fallback: minimal English hardcoded
        _fallback = {
            "feedback.correct":         "Great form! Keep it up.",
            "feedback.incorrect":       "Incorrect posture. Please adjust your form.",
            "feedback.low_confidence":  "Low confidence — ensure full body is visible.",
            "feedback.knee_valgus":     "Knee caving inward — press knees outward.",
            "feedback.hip_drop":        "Hip drop — engage glutes and core.",
            "feedback.lateral_trunk_shift": "Lateral trunk shift — keep torso upright.",
            "feedback.shoulder_asymmetry":  "Shoulder asymmetry — level your shoulders.",
            "risk.low":    "Low risk — good movement quality.",
            "risk.medium": "Moderate risk — monitor compensation patterns.",
            "risk.high":   "High risk — stop and consult your therapist.",
        }
        return _fallback.get(key, key)
