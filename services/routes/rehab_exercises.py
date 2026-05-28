from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.core.database import SessionLocal
from services.models.rehab import (
    AIAnalysisResult,
    Exercise,
    ExerciseFrame,
    IMUSensorData,
    JointAngle,
    Patient,
    PoseLandmark,
    RehabilitationSession,
)

router = APIRouter(prefix="/rehab", tags=["rehab"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# -----------------
# Pydantic schemas
# -----------------


class JointAngleIn(BaseModel):
    joint_name: str = Field(..., min_length=1, max_length=128)
    angle_degrees: float
    confidence: float = Field(..., ge=0.0, le=1.0)


class PoseLandmarkIn(BaseModel):
    landmark_name: str = Field(..., min_length=1, max_length=128)
    x: float
    y: float
    z: float
    visibility: float = Field(..., ge=0.0, le=1.0)


class IMUSensorDataIn(BaseModel):
    sensor_type: str = Field(
        ..., min_length=1, max_length=64
    )  # e.g. "smartphone", "wearable"

    # Quaternion orientation
    qx: float
    qy: float
    qz: float
    qw: float

    # Accelerometer (m/s^2 or g depending on your convention)
    ax: float
    ay: float
    az: float

    # Gyroscope (rad/s or deg/s depending on your convention)
    gx: float
    gy: float
    gz: float

    confidence: float = Field(..., ge=0.0, le=1.0)


class AIAnalysisResultIn(BaseModel):
    model_name: str = Field(..., min_length=1, max_length=128)
    run_uuid: str | None = None

    correctness: str = Field(
        ..., min_length=1, max_length=64
    )  # "correct" / "incorrect"
    score: float = Field(..., ge=0.0)
    confidence: float = Field(..., ge=0.0, le=1.0)

    feedback: str = Field(..., min_length=1, max_length=10_000)
    created_at: datetime | None = None


class ExerciseFrameIn(BaseModel):
    frame_timestamp: datetime

    # Optional: allow ingest without all modalities
    joint_angles: List[JointAngleIn] = []
    pose_landmarks: List[PoseLandmarkIn] = []
    imu_data: List[IMUSensorDataIn] = []

    ai_result: AIAnalysisResultIn | None = None


class StoreExerciseMetricsRequest(BaseModel):
    patient_id: int
    session_id: int
    exercise_id: int

    # Server-side stable id for the overall ingest event
    ingest_uuid: str | None = None

    # frame sequence
    frames: List[ExerciseFrameIn] = Field(..., min_items=1)


class JointAngleOut(BaseModel):
    id: int
    joint_name: str
    angle_degrees: float
    confidence: float


class PoseLandmarkOut(BaseModel):
    id: int
    landmark_name: str
    x: float
    y: float
    z: float
    visibility: float


class IMUSensorDataOut(BaseModel):
    id: int
    sensor_type: str

    qx: float
    qy: float
    qz: float
    qw: float

    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float

    confidence: float


class AIAnalysisResultOut(BaseModel):
    id: int
    model_name: str
    run_uuid: str
    correctness: str
    score: float
    confidence: float
    feedback: str
    created_at: datetime


class ExerciseFrameOut(BaseModel):
    id: int
    frame_timestamp: datetime
    joint_angles: List[JointAngleOut] = []
    pose_landmarks: List[PoseLandmarkOut] = []
    imu_data: List[IMUSensorDataOut] = []
    ai_result: AIAnalysisResultOut | None = None


class ExerciseHistoryResponse(BaseModel):
    patient_id: int
    session_id: int
    exercise_id: int
    frames: List[ExerciseFrameOut]


# -----------------
# Endpoints
# -----------------


@router.post(
    "/sessions/{session_id}/exercises/{exercise_id}/frames/ingest",
    response_model=Dict[str, str],
)
def ingest_exercise_frames(
    session_id: int,
    exercise_id: int,
    req: StoreExerciseMetricsRequest,
    db: Session = Depends(get_db),
) -> Dict[str, str]:
    # Basic FK sanity checks
    patient = db.get(Patient, req.patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    session = db.get(RehabilitationSession, session_id)
    if not session or session.patient_id != req.patient_id:
        raise HTTPException(
            status_code=404, detail="RehabilitationSession not found for patient"
        )

    exercise = db.get(Exercise, exercise_id)
    if not exercise or exercise.rehabilitation_session_id != session_id:
        raise HTTPException(status_code=404, detail="Exercise not found for session")

    if exercise.id != req.exercise_id or session.id != req.session_id:
        # Keep client payload consistent
        raise HTTPException(
            status_code=400, detail="session_id/exercise_id mismatch with request body"
        )

    ingest_uuid = req.ingest_uuid or str(uuid.uuid4())

    created_at = datetime.now(timezone.utc)

    # Persist frames + children; use explicit flush boundaries for stable FKs.
    try:
        frame_models: List[ExerciseFrame] = []
        for frame_in in req.frames:
            frame = ExerciseFrame(
                exercise_id=exercise_id,
                frame_timestamp=frame_in.frame_timestamp,
            )
            db.add(frame)
            frame_models.append(frame)

        db.flush()  # populate frame ids

        for frame_in, frame_model in zip(req.frames, frame_models, strict=True):
            # Joint angles
            for ja in frame_in.joint_angles:
                db.add(
                    JointAngle(
                        exercise_frame_id=frame_model.id,
                        joint_name=ja.joint_name,
                        angle_degrees=ja.angle_degrees,
                        confidence=ja.confidence,
                    )
                )

            # Pose landmarks
            for lm in frame_in.pose_landmarks:
                db.add(
                    PoseLandmark(
                        exercise_frame_id=frame_model.id,
                        landmark_name=lm.landmark_name,
                        x=lm.x,
                        y=lm.y,
                        z=lm.z,
                        visibility=lm.visibility,
                    )
                )

            # IMU
            for imu in frame_in.imu_data:
                db.add(
                    IMUSensorData(
                        exercise_frame_id=frame_model.id,
                        sensor_type=imu.sensor_type,
                        qx=imu.qx,
                        qy=imu.qy,
                        qz=imu.qz,
                        qw=imu.qw,
                        ax=imu.ax,
                        ay=imu.ay,
                        az=imu.az,
                        gx=imu.gx,
                        gy=imu.gy,
                        gz=imu.gz,
                        confidence=imu.confidence,
                    )
                )

            # AI analysis
            if frame_in.ai_result is not None:
                ai_in = frame_in.ai_result
                db.add(
                    AIAnalysisResult(
                        exercise_frame_id=frame_model.id,
                        model_name=ai_in.model_name,
                        run_uuid=ai_in.run_uuid or str(uuid.uuid4()),
                        correctness=ai_in.correctness,
                        score=ai_in.score,
                        confidence=ai_in.confidence,
                        feedback=ai_in.feedback,
                        created_at=ai_in.created_at or created_at,
                    )
                )

        db.commit()

    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to persist frames: {e}")

    return {
        "status": "stored",
        "ingest_uuid": ingest_uuid,
        "frames": str(len(req.frames)),
    }


@router.get(
    "/patients/{patient_id}/sessions/{session_id}/exercises/{exercise_id}/history",
    response_model=ExerciseHistoryResponse,
)
def get_exercise_history(
    patient_id: int,
    session_id: int,
    exercise_id: int,
    limit: int = Query(100, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> ExerciseHistoryResponse:
    patient = db.get(Patient, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    session = db.get(RehabilitationSession, session_id)
    if not session or session.patient_id != patient_id:
        raise HTTPException(
            status_code=404, detail="RehabilitationSession not found for patient"
        )

    exercise = db.get(Exercise, exercise_id)
    if not exercise or exercise.rehabilitation_session_id != session_id:
        raise HTTPException(status_code=404, detail="Exercise not found for session")

    stmt = (
        select(ExerciseFrame)
        .where(ExerciseFrame.exercise_id == exercise_id)
        .order_by(ExerciseFrame.frame_timestamp.asc())
        .limit(limit)
    )

    frames = list(db.scalars(stmt).all())

    # Eager loading not configured; assemble manually using relationships.
    out_frames: List[ExerciseFrameOut] = []
    for f in frames:
        ja_out = [
            JointAngleOut(
                id=ja.id,
                joint_name=ja.joint_name,
                angle_degrees=ja.angle_degrees,
                confidence=ja.confidence,
            )
            for ja in f.joint_angles
        ]

        lm_out = [
            PoseLandmarkOut(
                id=lm.id,
                landmark_name=lm.landmark_name,
                x=lm.x,
                y=lm.y,
                z=lm.z,
                visibility=lm.visibility,
            )
            for lm in f.pose_landmarks
        ]

        imu_out = [
            IMUSensorDataOut(
                id=imu.id,
                sensor_type=imu.sensor_type,
                qx=imu.qx,
                qy=imu.qy,
                qz=imu.qz,
                qw=imu.qw,
                ax=imu.ax,
                ay=imu.ay,
                az=imu.az,
                gx=imu.gx,
                gy=imu.gy,
                gz=imu.gz,
                confidence=imu.confidence,
            )
            for imu in f.imu_data
        ]

        ai = f.ai_result[0] if f.ai_result else None
        ai_out = (
            AIAnalysisResultOut(
                id=ai.id,
                model_name=ai.model_name,
                run_uuid=ai.run_uuid,
                correctness=ai.correctness,
                score=ai.score,
                confidence=ai.confidence,
                feedback=ai.feedback,
                created_at=ai.created_at,
            )
            if ai
            else None
        )

        out_frames.append(
            ExerciseFrameOut(
                id=f.id,
                frame_timestamp=f.frame_timestamp,
                joint_angles=ja_out,
                pose_landmarks=lm_out,
                imu_data=imu_out,
                ai_result=ai_out,
            )
        )

    return ExerciseHistoryResponse(
        patient_id=patient_id,
        session_id=session_id,
        exercise_id=exercise_id,
        frames=out_frames,
    )
