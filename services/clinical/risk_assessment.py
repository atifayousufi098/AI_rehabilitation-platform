from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence


@dataclass(frozen=True)
class RiskAssessmentConfig:
    # placeholder config for future calibration
    pass


class RiskAssessmentEngine:
    """Thin wrapper around deterministic risk scoring.

    Kept separate for module clarity.
    """

    def __init__(self, engine: Any):
        self.engine = engine

    def assess(
        self,
        *,
        biomechanical_errors: Optional[Sequence[str]] = None,
        motion_stability: Optional[float] = None,
        repeated_incorrect_ratio: Optional[float] = None,
        patient_history_risk: Optional[float] = None,
    ) -> Dict[str, Any]:
        return self.engine.assess(
            biomechanical_errors=biomechanical_errors,
            motion_stability=motion_stability,
            repeated_incorrect_ratio=repeated_incorrect_ratio,
            patient_history_risk=patient_history_risk,
        )

