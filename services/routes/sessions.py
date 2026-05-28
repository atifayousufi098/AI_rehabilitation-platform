from __future__ import annotations

from typing import Dict

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from services.core.database import SessionLocal

router = APIRouter()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class SessionStartRequest(BaseModel):
    patient_id: int = Field(...)
    device_id: str = Field(..., description="Sensor device identifier (optional)")


@router.post("/session/start")
def session_start(
    req: SessionStartRequest, db: Session = Depends(get_db)
) -> Dict[str, int]:
    # Existing models only include Session table with id + user_id + created_at.
    from services.models.session import Session as SessionModel

    sess = SessionModel(user_id=req.patient_id)
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return {"session_id": int(sess.id)}


class SessionEndRequest(BaseModel):
    session_id: int


@router.post("/session/end")
def session_end(req: SessionEndRequest) -> Dict[str, str]:
    # Current schema does not include session end time; keep API non-breaking.
    return {"status": "ended"}
