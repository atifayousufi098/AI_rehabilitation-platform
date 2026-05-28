from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from services.core.database import SessionLocal
from services.models.rehab import (
    AIAnalysisResult,
    Exercise,
    ExerciseFrame,
    Patient,
    RehabilitationSession,
)

router = APIRouter()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Pydantic output models ─────────────────────────────────────────────────────

class SessionSummary(BaseModel):
    session_id: int
    started_at: Optional[str]
    ended_at: Optional[str]
    protocol_name: Optional[str]
    exercise_count: int
    avg_score: Optional[float]
    avg_confidence: Optional[float]
    correctness_rate: Optional[float]   # % of frames rated "correct"


class PatientProgressResponse(BaseModel):
    patient_id: int
    full_name: Optional[str]
    total_sessions: int
    total_exercises: int
    total_frames: int
    overall_avg_score: Optional[float]
    overall_correctness_rate: Optional[float]
    sessions: List[SessionSummary]


class ScoreTrendPoint(BaseModel):
    session_id: int
    started_at: Optional[str]
    avg_score: float
    correctness_rate: float
    frame_count: int


# ── Helpers ───────────────────────────────────────────────────────────────────

def _session_stats(db: Session, session_id: int) -> Dict[str, Any]:
    """Aggregate AI scores for a rehabilitation session."""
    rows = (
        db.execute(
            select(
                AIAnalysisResult.score,
                AIAnalysisResult.confidence,
                AIAnalysisResult.correctness,
            )
            .join(ExerciseFrame, ExerciseFrame.id == AIAnalysisResult.exercise_frame_id)
            .join(Exercise, Exercise.id == ExerciseFrame.exercise_id)
            .where(Exercise.rehabilitation_session_id == session_id)
        )
        .all()
    )

    if not rows:
        return {"avg_score": None, "avg_confidence": None, "correctness_rate": None}

    scores      = [r.score for r in rows]
    confidences = [r.confidence for r in rows]
    correct     = sum(1 for r in rows if r.correctness == "correct")

    return {
        "avg_score":        round(sum(scores) / len(scores), 2),
        "avg_confidence":   round(sum(confidences) / len(confidences), 4),
        "correctness_rate": round(correct / len(rows), 4),
    }


def _exercise_count(db: Session, session_id: int) -> int:
    return db.scalar(
        select(func.count(Exercise.id)).where(
            Exercise.rehabilitation_session_id == session_id
        )
    ) or 0


def _frame_count(db: Session, session_id: int) -> int:
    return db.scalar(
        select(func.count(ExerciseFrame.id))
        .join(Exercise, Exercise.id == ExerciseFrame.exercise_id)
        .where(Exercise.rehabilitation_session_id == session_id)
    ) or 0


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/patient/progress/{id}", response_model=PatientProgressResponse)
def patient_progress(
    id: int,
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> PatientProgressResponse:
    patient = db.get(Patient, id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    sessions_q = (
        db.execute(
            select(RehabilitationSession)
            .where(RehabilitationSession.patient_id == id)
            .order_by(RehabilitationSession.started_at.desc())
            .limit(limit)
        )
        .scalars()
        .all()
    )

    session_summaries: List[SessionSummary] = []
    total_exercises = 0
    total_frames    = 0
    all_scores: List[float] = []
    all_correct_rates: List[float] = []

    for s in sessions_q:
        stats   = _session_stats(db, s.id)
        ex_cnt  = _exercise_count(db, s.id)
        fr_cnt  = _frame_count(db, s.id)
        total_exercises += ex_cnt
        total_frames    += fr_cnt
        if stats["avg_score"] is not None:
            all_scores.append(stats["avg_score"])
        if stats["correctness_rate"] is not None:
            all_correct_rates.append(stats["correctness_rate"])

        session_summaries.append(SessionSummary(
            session_id=s.id,
            started_at=s.started_at.isoformat() if s.started_at else None,
            ended_at=s.ended_at.isoformat() if s.ended_at else None,
            protocol_name=s.protocol_name,
            exercise_count=ex_cnt,
            **stats,
        ))

    overall_avg_score       = round(sum(all_scores) / len(all_scores), 2) if all_scores else None
    overall_correctness_rate= round(sum(all_correct_rates) / len(all_correct_rates), 4) if all_correct_rates else None

    return PatientProgressResponse(
        patient_id=id,
        full_name=patient.full_name,
        total_sessions=len(sessions_q),
        total_exercises=total_exercises,
        total_frames=total_frames,
        overall_avg_score=overall_avg_score,
        overall_correctness_rate=overall_correctness_rate,
        sessions=session_summaries,
    )


@router.get("/patient/progress/{id}/trend", response_model=List[ScoreTrendPoint])
def patient_score_trend(
    id: int,
    limit: int = Query(30, ge=1, le=200),
    db: Session = Depends(get_db),
) -> List[ScoreTrendPoint]:
    patient = db.get(Patient, id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    sessions = (
        db.execute(
            select(RehabilitationSession)
            .where(RehabilitationSession.patient_id == id)
            .order_by(RehabilitationSession.started_at.asc())
            .limit(limit)
        )
        .scalars()
        .all()
    )

    trend: List[ScoreTrendPoint] = []
    for s in sessions:
        stats  = _session_stats(db, s.id)
        fr_cnt = _frame_count(db, s.id)
        if stats["avg_score"] is None:
            continue
        trend.append(ScoreTrendPoint(
            session_id=s.id,
            started_at=s.started_at.isoformat() if s.started_at else None,
            avg_score=stats["avg_score"],
            correctness_rate=stats["correctness_rate"] or 0.0,
            frame_count=fr_cnt,
        ))
    return trend


@router.get("/session/history/{id}", response_model=Dict[str, Any])
def session_history(id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    s = db.get(RehabilitationSession, id)
    if not s:
        raise HTTPException(status_code=404, detail="Session not found")

    stats   = _session_stats(db, id)
    ex_cnt  = _exercise_count(db, id)
    fr_cnt  = _frame_count(db, id)

    return {
        "session_id":       s.id,
        "patient_id":       s.patient_id,
        "started_at":       s.started_at.isoformat() if s.started_at else None,
        "ended_at":         s.ended_at.isoformat() if s.ended_at else None,
        "protocol_name":    s.protocol_name,
        "exercise_count":   ex_cnt,
        "frame_count":      fr_cnt,
        **stats,
    }
