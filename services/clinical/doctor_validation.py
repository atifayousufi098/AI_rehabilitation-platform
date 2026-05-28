from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class DoctorValidationConfig:
    # If doctor overrides correctness, keep a record.
    allow_override: bool = True


class DoctorValidationWorkflow:
    """Doctor validation workflow.

    This module is intentionally storage-agnostic (no DB writes).
    It provides deterministic structures + validation checks.
    """

    def __init__(self, cfg: DoctorValidationConfig = DoctorValidationConfig()):
        self.cfg = cfg

    def request_validation(self, *, model_output: Dict[str, Any], patient_id: str, session_id: int, doctor_id: str) -> Dict[str, Any]:
        return {
            "patient_id": patient_id,
            "session_id": session_id,
            "doctor_id": doctor_id,
            "status": "pending",
            "model_output": model_output,
            "doctor_notes": None,
            "override": None,
        }

    def approve(self, *, validation_record: Dict[str, Any], doctor_notes: str, override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if validation_record.get("status") not in {"pending"}:
            raise ValueError("validation_record must be pending")

        if override is not None and not self.cfg.allow_override:
            raise ValueError("override not allowed")

        out = dict(validation_record)
        out["status"] = "approved"
        out["doctor_notes"] = doctor_notes
        out["override"] = override
        return out

    def apply_override(self, *, model_output: Dict[str, Any], override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not override:
            return model_output
        merged = dict(model_output)
        merged.update(override)
        return merged

