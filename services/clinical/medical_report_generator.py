from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class MedicalReportConfig:
    output_dir: str = "./medical_reports"


class MedicalReportGenerator:
    """Generate structured clinical report JSON.

    PDF export is provided as a placeholder interface for real integration
    (e.g., reportlab/weasyprint) but not hard-wired to avoid dependency.
    """

    def __init__(self, cfg: MedicalReportConfig = MedicalReportConfig()):
        self.cfg = cfg
        os.makedirs(self.cfg.output_dir, exist_ok=True)

    def generate_json(
        self,
        *,
        patient_id: str,
        session_id: int,
        movement_summary: Dict[str, Any],
        biomechanical_issues: Optional[List[str]] = None,
        progress_over_time: Optional[List[Dict[str, Any]]] = None,
        ai_interpretation: Optional[Dict[str, Any]] = None,
        doctor_notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        report = {
            "patient_id": patient_id,
            "session_id": session_id,
            "generated_at": time.time(),
            "movement_summary": movement_summary,
            "biomechanical_issues": biomechanical_issues or [],
            "progress_over_time": progress_over_time or [],
            "ai_interpretation": ai_interpretation or {},
            "doctor_notes": doctor_notes or "",
        }
        return report

    def save_json(self, report: Dict[str, Any], *, filename: Optional[str] = None) -> str:
        if filename is None:
            filename = f"report_{report.get('patient_id','unknown')}_{report.get('session_id','na')}_{int(time.time())}.json"
        path = os.path.join(self.cfg.output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return path

    def export_pdf(self, *, json_report: Dict[str, Any]) -> Dict[str, Any]:
        """Interface method.

        Real deployments can plug in a PDF renderer.
        Here we return metadata without generating a PDF file.
        """
        # Do not fake PDF; provide a structured response.
        return {"pdf_export_supported": False, "reason": "PDF renderer not configured"}

