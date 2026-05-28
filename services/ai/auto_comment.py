from __future__ import annotations

from typing import Any, Dict, Optional


def _score_to_text(score: float) -> str:
    if score >= 0.85:
        return "Excellent form — keep it up."
    if score >= 0.7:
        return "Good form with minor adjustments suggested."
    if score >= 0.5:
        return "Fair — try to correct posture and timing."
    return "Poor form — stop and review the demo before continuing."


def generate_feedback(
    decision: Dict[str, Any], angles: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """Generate a short AI feedback message and improvement estimate.

    This is a lightweight rule-based fallback that produces textual guidance
    based on the model's correctness/confidence output and optional joint angles.
    """
    score = float(decision.get("score", 0.0)) if decision else 0.0
    confidence = float(decision.get("confidence", score)) if decision else score
    correctness = decision.get("correctness", "unknown") if decision else "unknown"

    text = _score_to_text(score)

    # Angle-based tips (if available)
    tips = []
    if angles:
        if angles.get("kneeL") and angles.get("kneeL") > 140:
            tips.append("Avoid overextending the left knee.")
        if angles.get("kneeR") and angles.get("kneeR") > 140:
            tips.append("Avoid overextending the right knee.")
        if angles.get("hipL") and angles.get("hipL") < 40:
            tips.append("Increase hip bend for deeper movement.")

    if tips:
        text = text + " " + " ".join(tips)

    # Simple improvement estimate: map confidence to percent
    improvement_estimate = min(100.0, max(0.0, confidence * 100.0))

    return {
        "text": text,
        "correctness": correctness,
        "confidence": confidence,
        "improvement_percent": round(improvement_estimate, 1),
    }
