from __future__ import annotations

from typing import Any, Dict, List, Optional
from fastapi import APIRouter
from pydantic import BaseModel, Field
from datetime import datetime

router = APIRouter()


class DailyReportIn(BaseModel):
    patient_id: int
    date: Optional[str] = None
    summary: str
    improvements: Optional[float] = Field(None, ge=0, le=100)
    details: Optional[Dict[str, Any]] = None


class DoctorFeedbackIn(BaseModel):
    doctor: str
    notes: str


# In-memory store (replace with DB)
_REPORTS: List[Dict[str, Any]] = []
_NEXT_ID = 1


@router.post("/reports/daily")
def submit_daily_report(payload: DailyReportIn):
    global _NEXT_ID
    item = payload.dict()
    report = {
        "id": _NEXT_ID,
        "patient_id": item["patient_id"],
        "date": item.get("date") or datetime.utcnow().date().isoformat(),
        "summary": item["summary"],
        "improvements": item.get("improvements"),
        "details": item.get("details"),
        "doctor_feedback": [],
    }
    _REPORTS.append(report)
    _NEXT_ID += 1
    return report


@router.get("/reports")
def list_reports(patient_id: Optional[int] = None):
    results = _REPORTS
    if patient_id is not None:
        results = [r for r in results if r.get("patient_id") == patient_id]
    return {"count": len(results), "results": results}


@router.post("/reports/{report_id}/feedback")
def add_doctor_feedback(report_id: int, payload: DoctorFeedbackIn):
    for r in _REPORTS:
        if r["id"] == report_id:
            r.setdefault("doctor_feedback", []).append(
                {
                    "doctor": payload.doctor,
                    "notes": payload.notes,
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                }
            )
            return r
    return {"error": "report_not_found"}
