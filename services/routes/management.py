"""Exercise management routes — create/list patients, rehab sessions, exercises."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.core.database import SessionLocal
from services.models.rehab import Exercise, Patient, RehabilitationSession

router = APIRouter(prefix="/manage", tags=["management"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Pydantic models ────────────────────────────────────────────────────────────

class PatientCreate(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=256)
    external_id: Optional[str] = Field(None, max_length=128)


class PatientOut(BaseModel):
    id: int
    full_name: Optional[str]
    external_id: Optional[str]
    created_at: Optional[str]


class RehabSessionCreate(BaseModel):
    patient_id: int
    protocol_name: Optional[str] = Field(None, max_length=128)


class RehabSessionOut(BaseModel):
    id: int
    patient_id: int
    protocol_name: Optional[str]
    started_at: Optional[str]
    ended_at: Optional[str]


class ExerciseCreate(BaseModel):
    rehabilitation_session_id: int
    exercise_type: str = Field(..., min_length=1, max_length=128)


class ExerciseOut(BaseModel):
    id: int
    rehabilitation_session_id: int
    exercise_type: str
    started_at: Optional[str]
    completed_at: Optional[str]


class RehabSessionEnd(BaseModel):
    session_id: int


# ── Patient endpoints ──────────────────────────────────────────────────────────

@router.post("/patients", response_model=PatientOut)
def create_patient(body: PatientCreate, db: Session = Depends(get_db)) -> PatientOut:
    patient = Patient(full_name=body.full_name, external_id=body.external_id)
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return PatientOut(
        id=patient.id,
        full_name=patient.full_name,
        external_id=patient.external_id,
        created_at=patient.created_at.isoformat() if patient.created_at else None,
    )


@router.get("/patients", response_model=List[PatientOut])
def list_patients(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    patients = db.execute(
        select(Patient).order_by(Patient.id.desc()).offset(skip).limit(limit)
    ).scalars().all()
    return [
        PatientOut(
            id=p.id,
            full_name=p.full_name,
            external_id=p.external_id,
            created_at=p.created_at.isoformat() if p.created_at else None,
        )
        for p in patients
    ]


@router.get("/patients/{patient_id}", response_model=PatientOut)
def get_patient(patient_id: int, db: Session = Depends(get_db)) -> PatientOut:
    p = db.get(Patient, patient_id)
    if not p:
        raise HTTPException(status_code=404, detail="Patient not found")
    return PatientOut(
        id=p.id,
        full_name=p.full_name,
        external_id=p.external_id,
        created_at=p.created_at.isoformat() if p.created_at else None,
    )


# ── Rehabilitation session endpoints ──────────────────────────────────────────

@router.post("/rehab-sessions", response_model=RehabSessionOut)
def create_rehab_session(body: RehabSessionCreate, db: Session = Depends(get_db)) -> RehabSessionOut:
    if not db.get(Patient, body.patient_id):
        raise HTTPException(status_code=404, detail="Patient not found")
    s = RehabilitationSession(
        patient_id=body.patient_id,
        protocol_name=body.protocol_name,
    )
    db.add(s)
    db.commit()
    db.refresh(s)
    return RehabSessionOut(
        id=s.id,
        patient_id=s.patient_id,
        protocol_name=s.protocol_name,
        started_at=s.started_at.isoformat() if s.started_at else None,
        ended_at=None,
    )


@router.post("/rehab-sessions/end", response_model=RehabSessionOut)
def end_rehab_session(body: RehabSessionEnd, db: Session = Depends(get_db)) -> RehabSessionOut:
    s = db.get(RehabilitationSession, body.session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Session not found")
    s.ended_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(s)
    return RehabSessionOut(
        id=s.id,
        patient_id=s.patient_id,
        protocol_name=s.protocol_name,
        started_at=s.started_at.isoformat() if s.started_at else None,
        ended_at=s.ended_at.isoformat() if s.ended_at else None,
    )


@router.get("/rehab-sessions/{patient_id}", response_model=List[RehabSessionOut])
def list_rehab_sessions(patient_id: int, skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    if not db.get(Patient, patient_id):
        raise HTTPException(status_code=404, detail="Patient not found")
    sessions = db.execute(
        select(RehabilitationSession)
        .where(RehabilitationSession.patient_id == patient_id)
        .order_by(RehabilitationSession.started_at.desc())
        .offset(skip).limit(limit)
    ).scalars().all()
    return [
        RehabSessionOut(
            id=s.id,
            patient_id=s.patient_id,
            protocol_name=s.protocol_name,
            started_at=s.started_at.isoformat() if s.started_at else None,
            ended_at=s.ended_at.isoformat() if s.ended_at else None,
        )
        for s in sessions
    ]


# ── Exercise endpoints ─────────────────────────────────────────────────────────

@router.post("/exercises", response_model=ExerciseOut)
def create_exercise(body: ExerciseCreate, db: Session = Depends(get_db)) -> ExerciseOut:
    if not db.get(RehabilitationSession, body.rehabilitation_session_id):
        raise HTTPException(status_code=404, detail="Rehabilitation session not found")
    ex = Exercise(
        rehabilitation_session_id=body.rehabilitation_session_id,
        exercise_type=body.exercise_type,
    )
    db.add(ex)
    db.commit()
    db.refresh(ex)
    return ExerciseOut(
        id=ex.id,
        rehabilitation_session_id=ex.rehabilitation_session_id,
        exercise_type=ex.exercise_type,
        started_at=ex.started_at.isoformat() if ex.started_at else None,
        completed_at=ex.completed_at.isoformat() if ex.completed_at else None,
    )


@router.get("/exercises/{session_id}", response_model=List[ExerciseOut])
def list_exercises(session_id: int, db: Session = Depends(get_db)):
    exercises = db.execute(
        select(Exercise)
        .where(Exercise.rehabilitation_session_id == session_id)
        .order_by(Exercise.id.asc())
    ).scalars().all()
    return [
        ExerciseOut(
            id=e.id,
            rehabilitation_session_id=e.rehabilitation_session_id,
            exercise_type=e.exercise_type,
            started_at=e.started_at.isoformat() if e.started_at else None,
            completed_at=e.completed_at.isoformat() if e.completed_at else None,
        )
        for e in exercises
    ]
