from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class EmergencyAlertConfig:
    # threshold for sending emergency alert
    critical_risk_threshold: float = 0.85
    # optional: if true, system should request stop session
    stop_session_on_emergency: bool = True


class EmergencyAlertSystem:
    """Emergency alert system.

    This module generates an alert payload.
    Integration with websocket/mobile notification is handled elsewhere.
    """

    def __init__(self, cfg: EmergencyAlertConfig = EmergencyAlertConfig()):
        self.cfg = cfg

    def maybe_alert(
        self,
        *,
        risk_probability: float,
        session_id: Optional[int] = None,
        patient_id: Optional[str] = None,
        model_output: Optional[Dict[str, Any]] = None,
        risk_level: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        rp = float(risk_probability)
        if rp < self.cfg.critical_risk_threshold:
            return None

        return {
            "type": "emergency_alert",
            "risk_probability": rp,
            "risk_level": risk_level or "high",
            "stop_session": bool(self.cfg.stop_session_on_emergency),
            "session_id": session_id,
            "patient_id": patient_id,
            "model_output": model_output or {},
        }

